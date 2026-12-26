"""MCP Tool wrapper for LangChain/LangGraph integration."""

import asyncio
import atexit
import concurrent.futures
import contextlib
import copy
import json
import threading
import time
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool, ToolException
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Tool as MCPTool

from mnemoai.client.mcp.mcp_startup import MCPStartup, ServerStatus
from mnemoai.utils import execution_context
from mnemoai.utils.config import config
from mnemoai.utils.console import print_error
from mnemoai.utils.logger import exception_line, log_file_hint, logger
from mnemoai.utils.paths import open_mcp_log

# Default upper bound for a single MCP tool call, in seconds. This is a FLOOR,
# not a ceiling: a tool that takes its own timeout argument raises the transport
# deadline above it (see _call_deadline), because a transport that gives up while
# the tool is still legitimately working can never let that call succeed.
MCP_CALL_TIMEOUT = config.get("LLM", {}).get("MCP_CALL_TIMEOUT", 300)
if TYPE_CHECKING:
    from mnemoai.client.mcp.remote_mcp import RemoteServer

_bound_schema: ContextVar[MCPTool | None] = ContextVar("mnemoai_bound_mcp_schema", default=None)

# Tool arguments that state how long the TOOL intends to run. The transport
# deadline is derived from these plus headroom, so `wait_for_task(1500)` isn't
# killed at the 300s default while the server is still dutifully waiting.
_TIMEOUT_ARGS = ("timeout_seconds", "timeout")

# Added to a tool's own timeout to get the transport deadline: the tool needs
# time to notice its deadline, build the timeout payload, and ship it back. Too
# small and we abort the very response we asked it to produce.
_TIMEOUT_HEADROOM = 30

# How long each slice of the blocking wait lasts. Short enough that Esc feels
# immediate, long enough that a multi-minute call isn't thousands of wakeups.
_CANCEL_POLL_INTERVAL = 0.2

# Hard ceiling on a DERIVED deadline. Nothing validates a tool's timeout argument
# on either side, so a hallucinated `timeout_seconds=999999999` would otherwise
# make the transport wait ~32 years. The old single 300s cap contained this by
# accident; deriving the deadline from the argument removed that safety net, so
# state the bound explicitly. One hour is far above any real tool wait and still
# guarantees the call eventually ends.
_MAX_DERIVED_TIMEOUT = 3600


def _call_deadline(
    arguments: object, default: float = MCP_CALL_TIMEOUT
) -> float:
    """Transport deadline for one call: the tool's own timeout + headroom, or the default.

    A single global cap is wrong for tools that are *asked* to wait: the client
    aborted `wait_for_task(timeout_seconds=1500)` after 300s with an empty
    `concurrent.futures.TimeoutError`, so a legitimate long wait could never
    complete and the failure carried no message explaining why.

    Never returns LESS than ``default`` — a tool declaring a short timeout still
    gets the normal transport budget, since the argument describes the tool's own
    internal deadline, not how long the round trip may take. And never more than
    ``_MAX_DERIVED_TIMEOUT``, because the argument is model-supplied and unvalidated
    at both ends.
    """
    for key in _TIMEOUT_ARGS:
        raw = arguments.get(key) if isinstance(arguments, dict) else None
        if raw is None:
            continue
        try:
            wanted = float(raw)
        except (TypeError, ValueError):
            continue  # a non-numeric timeout is the tool's problem, not ours
        if wanted > 0:
            # Clamp the DERIVED part only, then floor at `default`: the ceiling
            # guards against an absurd model-supplied argument, and must never
            # drag the budget below what the user explicitly configured.
            derived = min(wanted + _TIMEOUT_HEADROOM, _MAX_DERIVED_TIMEOUT)
            return max(default, derived)
    return default


class MCPCallTimeout(Exception):
    """A tool call exceeded the transport deadline.

    Exists because ``concurrent.futures.TimeoutError`` stringifies to the empty
    string: every log/raise site interpolates ``{e}``, so a timeout surfaced as
    a bare ``Tool execution error:`` with nothing after the colon — impossible to
    tell from a crash. This one always carries what timed out and what to change.
    """


class MCPToolWrapper(BaseTool):
    """Wrapper that converts an MCP tool to a LangChain tool."""

    name: str = ""
    description: str = ""
    mcp_tool: Any = None
    mcp_client: Any = None
    external_server: str = ""

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, mcp_tool: MCPTool, mcp_client: Any, **kwargs) -> None:
        """Initialize MCP tool wrapper.

        Args:
            mcp_tool: The MCP tool definition
            mcp_client: The MCP client for executing tools
            **kwargs: Additional arguments
        """
        args_schema = self._build_args_schema(mcp_tool)
        super().__init__(
            name=mcp_tool.name,
            description=mcp_tool.description or f"Tool: {mcp_tool.name}",
            mcp_tool=mcp_tool,
            mcp_client=mcp_client,
            args_schema=args_schema,
            **kwargs,
        )

    def _build_args_schema(self, mcp_tool: MCPTool) -> dict:
        """Preserve the complete JSON Schema; the MCP server validates arguments."""
        return copy.deepcopy(
            mcp_tool.inputSchema or {"type": "object", "properties": {}}
        )

    def _run(
        self,
        run_manager: Optional[CallbackManagerForToolRun] = None,
        **kwargs,
    ) -> str:
        """Execute the MCP tool synchronously.

        Args:
            run_manager: Callback manager for the tool run
            **kwargs: Tool arguments

        Returns:
            Tool execution result as string
        """
        token = _bound_schema.set(self.mcp_tool)
        try:
            # Call by the server-side tool name (mcp_tool.name), which is stable
            # even when `.name` is namespaced for collisions (e.g. server__tool).
            return self.mcp_client.call_tool_sync(self.mcp_tool.name, kwargs)
        except Exception as e:
            # `or repr(e)` because some exceptions (notably the stdlib
            # TimeoutError) have an EMPTY str(), which rendered this as a bare
            # "Tool execution error:" with nothing after the colon.
            detail = str(e) or repr(e)
            logger.error(f"Tool execution error: {detail}")
            raise ToolException(f"Error executing tool {self.name}: {detail}")
        finally:
            _bound_schema.reset(token)

    async def _arun(
        self,
        run_manager: Optional[CallbackManagerForToolRun] = None,
        **kwargs,
    ) -> str:
        """Execute the MCP tool asynchronously.

        Args:
            run_manager: Callback manager for the tool run
            **kwargs: Tool arguments

        Returns:
            Tool execution result as string
        """
        token = _bound_schema.set(self.mcp_tool)
        try:
            return await self.mcp_client.call_tool(self.mcp_tool.name, kwargs)
        except Exception as e:
            detail = str(e) or repr(e)  # see _run: some exceptions stringify to ""
            logger.error(f"Async tool execution error: {detail}")
            raise ToolException(f"Error executing tool {self.name}: {detail}")
        finally:
            _bound_schema.reset(token)


class MCPClientWrapper:
    """Wrapper for MCP client with background event loop."""

    on_task_progress: Callable[[str, str], None] | None
    server_name: str
    identity: Path | None
    descriptor: Path | None
    permission_rules: tuple
    default_permission: str
    file_transfers: tuple
    _catalog_revision: int = 0
    _listed_revision: int = 0
    _list_lock: asyncio.Lock | None = None
    _refresh_task: asyncio.Task | None = None
    output_session: str | None = None
    _builtin: bool

    def __init__(self, server_params: "StdioServerParameters | RemoteServer | None") -> None:
        """Initialize MCP client wrapper.

        Args:
            server_params: Parameters for the MCP server subprocess
        """
        self.server_params = server_params
        self._tools: List[MCPToolWrapper] = []
        self._catalog_revision = 0
        self._listed_revision = 0
        self.last_discovery = 0.0
        self.catalog_failed = False
        self._refresh_task = None
        self._list_lock = None
        self._connected = False

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._session = None
        self._errlog = None  # file handle for the subprocess's stderr
        # The single task that owns the stdio + session contexts, and the event
        # used to ask it to exit them. Both contexts must be entered and exited
        # on the SAME task (anyio cancel-scope affinity), so no other code may
        # touch them — see _serve_session.
        self._session_task: Optional[asyncio.Task] = None
        self._close: Optional[asyncio.Event] = None
        self._ready: Optional[asyncio.Future] = None
        # Callable returning True when the UI has asked to cancel the turn. Set by
        # the client once the agent exists; without it a blocking tool call can
        # only end at its deadline (see _run_coroutine).
        self._cancel_probe: Callable[[], bool] | None = None
        self._lifecycle_lock = threading.RLock()
        self._shutdown_requested = threading.Event()

        atexit.register(self.shutdown)

    def __enter__(self):
        """Sync context manager entry."""
        if not self._connected:
            self._start_background_loop()
            self._run_coroutine(self._connect())
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Sync context manager exit (teardown deferred to atexit shutdown)."""
        return False

    def _start_background_loop(self) -> None:
        """Start a background thread with its own event loop."""
        with self._lifecycle_lock:
            if self._shutdown_requested.is_set():
                raise RuntimeError("MCP client is closed")
            if self._loop is not None:
                return
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

    def _run_loop(self) -> None:
        """Run the event loop in the background thread."""
        loop = self._loop
        if loop is None:
            return
        asyncio.set_event_loop(loop)
        loop.run_forever()

    def _run_coroutine(
        self, coro, timeout: float = MCP_CALL_TIMEOUT, cancellable: bool = True
    ):
        """Run a coroutine on the background loop and wait, cancellably.

        Waits in short slices rather than one ``future.result(timeout)`` call,
        because that single wait is **uninterruptible**: it parks in
        ``threading.Condition.wait``, a C-level acquire that only notices the
        ``KeyboardInterrupt`` the UI injects when it RETURNS. So pressing Esc
        during a tool call did nothing until the deadline expired — measured, an
        interrupt injected 0.5s into an 8s wait landed at 8.0s. Since the
        deadline is now derived from the tool's own timeout, that window could be
        ten minutes (``execute_bash(timeout=600)`` → 630s) with the UI showing
        "(cancelling…)" the whole time.

        Slicing gives the interpreter a chance to deliver that async exception
        between slices, and lets us notice the cooperative cancel event even when
        no exception is delivered at all.

        Args:
            coro: Coroutine to run
            timeout: Max seconds to wait before cancelling the coroutine
            cancellable: Whether a pending UI cancel should abort this wait. False
                for teardown (see ``shutdown``), which must still run *after* the
                user cancelled a turn — otherwise the cancel flag that ended the
                turn also aborts the disconnect and orphans the subprocess.

        Returns:
            Result of the coroutine
        """
        # Schedule atomically with shutdown: a late startup thread cannot submit
        # work to an already-stopped loop or resurrect its subprocess.
        with getattr(self, "_lifecycle_lock", contextlib.nullcontext()):
            closing = getattr(self, "_shutdown_requested", None)
            if self._loop is None or (
                cancellable and closing is not None and closing.is_set()
            ):
                coro.close()
                raise RuntimeError(
                    "MCP client is closed or its background loop is not started"
                )
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        deadline = time.monotonic() + timeout
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                try:
                    return future.result(timeout=min(_CANCEL_POLL_INTERVAL, remaining))
                except TimeoutError:
                    if future.done():
                        # A completed coroutine's TimeoutError is not a polling
                        # timeout. Surface it immediately rather than busy-looping.
                        raise MCPCallTimeout(
                            "The MCP request reported a timeout"
                        ) from future.exception()
                    # This slice expired, not the call. Check for a cancel, then
                    # keep waiting — the loop's own deadline check ends it.
                    if cancellable and self._cancel_requested():
                        future.cancel()
                        raise KeyboardInterrupt from None
                    if cancellable and closing is not None and closing.is_set():
                        raise RuntimeError("MCP client is closed")
        except TimeoutError:
            # Cancel the orphaned coroutine on the background loop so it can't
            # keep mutating session state after we've given up on it.
            future.cancel()
            # Re-raise as something that has a message: the stdlib TimeoutError
            # renders as "" and made this failure indistinguishable from a crash.
            raise MCPCallTimeout(
                f"no response from the MCP server after {timeout:.0f}s"
            ) from None
        except BaseException:
            # Cancelled (injected KeyboardInterrupt landed between slices) or any
            # other abort: don't leave the coroutine running against a session
            # nobody is waiting on any more.
            future.cancel()
            raise

    def _cancel_requested(self) -> bool:
        """True if the UI asked to abort the running turn.

        Reads the agent's cooperative cancel event, which the Esc/Ctrl+C handler
        sets before injecting the KeyboardInterrupt. Consulting it here is what
        makes a cancel land *during* a blocking tool call rather than after it.
        Best-effort: no provider (embedded use, tests) simply means no cancel.
        """
        probe = self._cancel_probe
        if probe is None:
            return False
        try:
            return bool(probe())
        except Exception:  # noqa: BLE001 — a broken probe must not break the call
            return False

    @contextlib.asynccontextmanager
    async def _open_session(self):
        """Own a stdio transport and an initialized MCP session."""
        from mnemoai.client.mcp.remote_mcp import RemoteServer

        if isinstance(self.server_params, RemoteServer):
            async with self.server_params.connect(message_handler=self._catalog_message) as session:
                yield session
            return
        if self.server_params is None:
            raise RuntimeError("Missing stdio server parameters")
        errlog = None
        try:
            try:
                errlog = open_mcp_log()
            except OSError as e:
                logger.debug(f"Could not open MCP stderr log ({e}); using default")
            client_cm = (
                stdio_client(self.server_params, errlog=errlog)
                if errlog is not None
                else stdio_client(self.server_params)
            )
            async with client_cm as (read, write):
                context = (
                    ClientSession(read, write, message_handler=self._catalog_message)
                    if getattr(self, "server_name", "")
                    else ClientSession(read, write)
                )
                async with context as session:
                    await session.initialize()
                    yield session
        finally:
            if errlog is not None:
                with contextlib.suppress(OSError):
                    errlog.close()

    async def _serve_session(self, ready: "asyncio.Future") -> None:
        """Own the stdio + session contexts for the WHOLE life of the connection.

        This is the one place they may be entered and exited, and it is why the
        method exists: ``stdio_client`` and ``ClientSession`` are built on
        ``anyio`` task groups, whose cancel scopes are **task-affine** — exiting
        one from a different task than entered it raises ``RuntimeError:
        Attempted to exit cancel scope in a different task than it was entered
        in``. The previous design entered them in ``_connect()`` and exited them
        in ``_disconnect()``, each submitted through its own
        ``run_coroutine_threadsafe`` call and therefore running as a DIFFERENT
        task, so any reconnect after a server crash dumped that traceback into
        the user's terminal and left the dead subprocess's pipes unreaped.

        Keeping both `async with` blocks inside a single coroutine makes entry
        and exit the same task by construction. Callers no longer touch the
        contexts at all: they resolve ``ready`` to learn the session is usable,
        and set ``_close`` to ask for teardown.
        """
        try:
            async with self._open_session() as session:
                self._session = session
                self._connected = True
                if not ready.done():
                    ready.set_result(True)
                # Keep transport entry and teardown on this same owning task.
                assert self._close is not None  # created before the session task
                await self._close.wait()
        except BaseException as e:  # noqa: BLE001 — must reach the waiter
            # A startup failure (missing binary, server that exits immediately)
            # has to surface on the caller's thread, not vanish into a task
            # nobody awaits — MultiMCPClient relies on it to skip a bad server.
            if not ready.done():
                ready.set_exception(e)
            elif not isinstance(e, asyncio.CancelledError):
                logger.debug(f"MCP session task ended: {type(e).__name__}: {e}")
        finally:
            task = self._refresh_task
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                self._refresh_task = None
            self._connected = False
            self._session = None
            self._errlog = None
            # Unblock anyone waiting on teardown of a task that died on its own.
            if not ready.done():
                ready.set_result(False)

    async def _connect(self) -> None:
        """Start the session task and wait until the session is usable."""
        if self._connected:
            return
        loop = asyncio.get_running_loop()
        self._close = asyncio.Event()
        ready: asyncio.Future = loop.create_future()
        self._ready = ready
        # Strong reference: a bare create_task() can be garbage-collected
        # mid-flight, which would tear down the connection at random.
        self._session_task = loop.create_task(self._serve_session(ready))
        try:
            await ready  # raises whatever the task failed with
        except BaseException:
            # A timed-out/cancelled handshake still owns a subprocess.
            await self._disconnect()
            raise

    async def _disconnect(self) -> None:
        """Ask the session task to exit its contexts, and wait for it to finish.

        Only ever SIGNALS: the `__aexit__` itself happens inside
        ``_serve_session`` (see that method for why that distinction matters).
        """
        task = self._session_task
        ready = self._ready
        if task is None:
            self._connected = False
            self._session = None
            return
        if self._close is not None:
            self._close.set()
        if not self._connected and not task.cancelling():
            task.cancel()  # initialize() may never answer; do not wait ten seconds
        try:
            # Bounded: a wedged server must not hang shutdown forever. Cancelling
            # is safe here — the cancellation is delivered to the task that owns
            # the scopes, which is exactly what anyio requires.
            await asyncio.wait_for(asyncio.shield(task), timeout=10)
        except (asyncio.TimeoutError, TimeoutError):
            logger.debug("MCP session task did not exit in time; cancelling")
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        except BaseException as e:  # noqa: BLE001 — teardown must not propagate
            logger.debug(f"MCP session task teardown error (ignored): {e}")
        finally:
            # Keep the owner visible until teardown actually finishes. A timeout
            # may already be disconnecting when shutdown arrives on another task.
            if self._session_task is task:
                self._connected = False
                self._session = None
                if task.done():
                    self._session_task = None
            if ready is not None and not ready.done():
                ready.cancel()

    def list_tools_sync(self) -> List[MCPToolWrapper]:
        """Synchronously list available tools from the MCP server.

        Returns:
            List of LangChain-compatible tool wrappers
        """
        return self._run_coroutine(self._list_tools())

    async def _catalog_message(self, message):
        from mcp.types import ToolListChangedNotification

        if isinstance(getattr(message, "root", None), ToolListChangedNotification):
            self._catalog_revision += 1
            if self._refresh_task is None or self._refresh_task.done():
                self._refresh_task = asyncio.create_task(self._refresh_notifications())

    async def _refresh_notifications(self):
        # The receive loop must remain free to process the listing response.
        try:
            await asyncio.sleep(0.05)
            while self._session and self._catalog_revision != self._listed_revision:
                await asyncio.wait_for(self._list_tools(), MCP_CALL_TIMEOUT)
        except Exception:
            self.catalog_failed = True
            logger.warning("MCP tool list changed but discovery failed")

    async def _list_tools(self) -> List[MCPToolWrapper]:
        """List available tools from the MCP server.

        Returns:
            List of LangChain-compatible tool wrappers
        """
        if not self._session:
            raise RuntimeError("Not connected to MCP server")

        if self._list_lock is None:
            self._list_lock = asyncio.Lock()
        async with self._list_lock:
            session = self._session
            if session is None:
                raise RuntimeError("MCP connection closed")
            revision = self._catalog_revision
            from mcp.types import ServerCapabilities

            capabilities = session.get_server_capabilities() if hasattr(session, "get_server_capabilities") else None
            tools = [] if isinstance(capabilities, ServerCapabilities) and capabilities.tools is None else await self._tool_pages(session)
            if session is not self._session:
                raise RuntimeError("MCP connection changed during discovery")
            self._tools = [MCPToolWrapper(mcp_tool=tool, mcp_client=self) for tool in tools]
            self._listed_revision = revision
            self.last_discovery = time.time()
            self.catalog_failed = False
            if getattr(self, "descriptor", None):
                from mnemoai.client.mcp import mcp_inventory
                mcp_inventory.publish(self.descriptor, self._tools)
            return self._tools

    async def _tool_pages(self, session):
        discovered = []
        cursor = None
        seen = set()
        while True:
            result = await (
                session.list_tools(cursor=cursor)
                if cursor is not None
                else session.list_tools()
            )
            discovered.extend(result.tools)
            cursor = getattr(result, "nextCursor", None)
            if cursor is None:
                break
            if not isinstance(cursor, str) or cursor in seen:
                raise RuntimeError(
                    "MCP tool discovery returned an invalid or repeated pagination cursor"
                )
            seen.add(cursor)
        return discovered

    def call_tool_sync(self, name: str, arguments: Dict[str, Any]) -> str:
        """Synchronously call an MCP tool.

        Args:
            name: Tool name
            arguments: Tool arguments

        Returns:
            Tool execution result as string
        """
        deadline = _call_deadline(arguments)
        try:
            return self._run_coroutine(
                self.call_tool(name, arguments), timeout=deadline
            )
        except MCPCallTimeout as e:
            # Name the tool and the knob. Deliberately NOT retried: the request
            # was already delivered, so the tool may well have run — replaying it
            # would duplicate side effects (a second commit, a re-applied edit, a
            # second background build), and we publish no idempotency hints that
            # would let us tell a safe retry from a destructive one.
            raise MCPCallTimeout(
                f"'{name}' did not respond within {deadline:.0f}s. The call was "
                "not retried — it may already have run, so repeating it could "
                "duplicate its effects. Raise LLM.MCP_CALL_TIMEOUT if this tool "
                "legitimately needs longer."
            ) from e

    async def _reconnect(self) -> None:
        """Tear down a dead session and establish a fresh one.

        Called when a tool invocation fails with a transport-level error
        (e.g. the server subprocess crashed). Without this, a single crash
        would make every subsequent tool call fail for the rest of the session.
        """
        logger.warning("MCP session appears dead; attempting reconnect")
        # _disconnect only SIGNALS the session task, which exits the contexts on
        # the task that entered them — so this no longer raises anyio's
        # "exit cancel scope in a different task" and the dead subprocess's
        # pipes are actually closed instead of leaked.
        try:
            await self._disconnect()
        except Exception as e:
            logger.debug(f"Error during reconnect teardown (ignored): {e}")
        await self._connect()
        # Refresh tool handles bound to the new session.
        await self._list_tools()
        logger.info("MCP session reconnected")

    async def _reconnect_current(self, previous) -> None:
        """Only the first failing caller replaces a shared connection."""
        lock = getattr(self, "_reconnect_lock", None)
        if lock is None:
            self._reconnect_lock = lock = asyncio.Lock()
        async with lock:
            if self._session is previous or self._session is None:
                await self._reconnect()

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        """Call an MCP tool, reconnecting once if the session has died.

        Args:
            name: Tool name
            arguments: Tool arguments

        Returns:
            Tool execution result as string
        """
        closing = getattr(self, "_shutdown_requested", None)
        if closing is not None and closing.is_set():
            raise RuntimeError("MCP client is closed")
        loop = getattr(self, "_loop", None)
        if loop is not None and asyncio.get_running_loop() is not loop:
            # Memory streams and the session's response events belong to their
            # owning loop. Async LangChain callers may run on another loop.
            with self._lifecycle_lock:
                if self._shutdown_requested.is_set():
                    raise RuntimeError("MCP client is closed")
                future = asyncio.run_coroutine_threadsafe(
                    self.call_tool(name, arguments), loop
                )
            return await asyncio.wrap_future(future)
        if not self._session:
            await self._reconnect_current(None)

        if self._listed_revision != self._catalog_revision:
            await self._list_tools()
            if self._listed_revision != self._catalog_revision:
                raise ToolException("Tool catalog changed again. Discover the tool again.")
        expected = _bound_schema.get()
        if expected is not None and getattr(self, "server_name", None) and not any(
            tool.mcp_tool == expected for tool in self._tools
        ):
            raise ToolException(f"The schema for '{name}' changed. Discover the tool again.")
        logger.debug(f"Executing MCP tool: {name} with args: {arguments}")
        session = self._session
        try:
            workspace = execution_context.current()
            metadata = (
                {"meta": {execution_context.META_KEY: {"cwd": workspace.cwd}}}
                if getattr(self, "_builtin", False) and workspace is not None
                else {}
            )
            result = await self._request_tool(session, name, arguments, metadata)
        except (asyncio.CancelledError, KeyboardInterrupt):
            raise
        except Exception as e:
            # The operation may have committed before its response was lost.
            # Repair the connection for later calls, but never replay this one.
            try:
                await self._reconnect_current(session)
            except Exception:
                logger.debug("MCP reconnect failed", exc_info=True)
            raise ToolException(
                f"'{name}' failed ({str(e) or type(e).__name__}). It was not retried: "
                "the operation may already have run; check its effects before repeating it."
            ) from e

        return self._parse_tool_result(result)

    async def _request_tool(self, session, name, arguments, metadata):
        from mnemoai.client.mcp.remote_mcp import follow, task_caps

        tool = next(
            (t.mcp_tool for t in getattr(self, "_tools", ()) if t.name == name), None
        )
        caps = task_caps(session, tool)
        if caps is not None:
            accepted = await session.experimental.call_tool_as_task(
                name, arguments, **metadata
            )
            task = accepted.task
            self.last_task = (task.taskId, task.status, "")
            from mnemoai.client.tasks.durable_task import effect

            active = effect.get()
            if active:
                active[0].accept_remote(
                    active[1], self.server_name, task.taskId, str(self.identity)
                )
            return await follow(
                session, task.taskId, caps, self._task_progress, initial=task
            )
        return await session.call_tool(name, arguments, **metadata)

    def _task_progress(self, ident, status, detail):
        from mnemoai.client.mcp.mcp_inventory import task_handles

        self.last_task = (ident, status, detail)
        handles = getattr(self, "task_handles", {})
        if getattr(self, "identity", None) is not None and handles.get(ident) != status:
            handles = task_handles(self.identity, update=(ident, status))
        self.task_handles = {**dict(list(handles.items())[-99:]), ident: status}
        callback = getattr(self, "on_task_progress", None)
        if callback:
            callback(ident, status)

    def follow_task(self, ident):
        from mnemoai.client.mcp.remote_mcp import follow

        async def resume():
            if self._session is None:
                await self._reconnect_current(None)
            if self._session is None:
                raise RuntimeError("MCP session unavailable after reconnect")
            capabilities = self._session.get_server_capabilities()
            caps = capabilities.tasks if capabilities is not None else None
            if caps is None:
                raise ValueError("Server does not advertise task support")
            return self._parse_tool_result(
                await follow(self._session, ident, caps, self._task_progress)
            )

        return self._run_coroutine(resume(), timeout=MCP_CALL_TIMEOUT)

    @staticmethod
    def _parse_tool_result(result: Any) -> str:
        """Convert an MCP tool result into a plain string.

        Args:
            result: Raw MCP call_tool result

        Returns:
            Result content as string
        """
        if getattr(result, "isError", False):
            details = "\n".join(
                str(getattr(block, "text", block))
                for block in getattr(result, "content", [])
            )
            raise ToolException(details or "MCP tool reported an error")
        if getattr(result, "structuredContent", None) is not None and not getattr(
            result, "content", None
        ):
            return json.dumps(result.structuredContent, default=str)
        if hasattr(result, "content"):
            content = result.content
            if isinstance(content, list):
                text_parts = []
                for block in content:
                    if hasattr(block, "text"):
                        text_parts.append(block.text)
                    elif isinstance(block, dict) and "text" in block:
                        text_parts.append(block["text"])
                    else:
                        text_parts.append(str(block))
                return "\n".join(text_parts)
            return str(content)
        return (
            json.dumps(result, default=str) if not isinstance(result, str) else result
        )

    def shutdown(self) -> None:
        """Shutdown the background loop and disconnect.

        Disconnects first so the MCP server subprocess is terminated (its
        stdio context is exited) before the loop stops. This matters for an
        in-process restart (os.execv), which does NOT reap child processes:
        without the explicit disconnect the server subprocess would be
        orphaned.
        """
        with self._lifecycle_lock:
            if self._shutdown_requested.is_set():
                return
            self._shutdown_requested.set()
        if self._loop:
            if not self._loop.is_closed():
                try:
                    # 15s: _disconnect itself waits up to 10s for the session
                    # task to unwind before cancelling it, so a shorter budget
                    # here would abandon that teardown and orphan the subprocess.
                    # cancellable=False: shutdown often runs right after the user
                    # cancelled a turn, and that still-set cancel flag would
                    # otherwise abort the disconnect — leaking the subprocess.
                    self._run_coroutine(
                        self._disconnect(), timeout=15, cancellable=False
                    )
                except Exception as e:
                    logger.debug(f"MCP disconnect during shutdown failed: {e}")
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread:
                self._thread.join(timeout=5)
            if not self._loop.is_running():
                self._loop.close()
            self._loop = None
            self._thread = None
            self._connected = False
            self._session = None
            self._session_task = None


def _in_parallel(members, work):
    """Run ``work(wrapper)`` for every member at once; results in MEMBER order.

    Returns one ``(member, value, exception)`` triple per member, ordered as the
    members were given — so the caller keeps every order-sensitive decision (which
    name wins a collision, which failure is reported first, which one aborts the
    boot) on its own thread, where the ordering is the same whichever server
    answers first.

    A member that raises hands its exception back instead of aborting its
    siblings, matching what a sequential loop with a per-member ``try`` did.
    ``BaseException`` still propagates: a ``KeyboardInterrupt`` is not one
    member's failure.
    """
    if len(members) < 2:
        # The common case is the built-in server alone (no mcp.json): nothing to
        # overlap, so stay on the caller's thread rather than paying for a pool.
        out = []
        for member in members:
            try:
                out.append((member, work(member[1]), None))
            except Exception as e:
                out.append((member, None, e))
        return out

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(members), thread_name_prefix="mcp-member"
    ) as pool:
        futures = [pool.submit(work, wrapper) for _, wrapper in members]
        results = []
        for member, future in zip(members, futures):
            try:
                results.append((member, future.result(), None))
            except Exception as e:
                results.append((member, None, e))
    return results


class MultiMCPClient:
    """Aggregates the built-in MCP server with optional external ones.

    Presents the SAME interface the client already uses for a single server —
    the context-manager protocol (``with mcp_client:``) and
    ``list_tools_sync()`` — so callers don't change. Internally it owns one
    :class:`MCPClientWrapper` per server (built-in first, then each external
    server from ``mcp.json``), connects/disconnects them together, and merges
    their tools into one list.

    Resilience: a server that fails to connect (bad command, missing binary,
    crash on startup) is logged and skipped; the app still runs with the
    servers that did connect. Tool-name collisions are resolved by namespacing
    the EXTERNAL tool as ``servername__tool`` — the built-in tools keep their
    names so the app's core tools are never shadowed.
    """

    def __init__(self, builtin_params=None, external_servers=None) -> None:
        """Initialize with the built-in server params and optional externals.

        Args:
            builtin_params: Explicit stdio parameters, or None for in-process tools.
            external_servers: list of ExternalServer (name, params) from mcp.json.
        """
        # (display_name, wrapper). The built-in server has no namespace prefix.
        if builtin_params is None:
            from mnemoai.client.mcp.local_mcp import LocalMCPClient

            builtin = LocalMCPClient()
        else:
            builtin = MCPClientWrapper(builtin_params)
        self._members = [("builtin", builtin)]
        self._members[0][1]._builtin = True
        for server in external_servers or []:
            self.add_member(server)
        self._tools: List[MCPToolWrapper] = []
        self._cancel_probe: Callable[[], bool] | None = None
        self._startup = None
        self._startup_merged = False

    def add_member(self, server):
        wrapper = MCPClientWrapper(server.params)
        wrapper.server_name = server.name
        wrapper.identity = getattr(server, "descriptor", None)
        wrapper.descriptor = (
            wrapper.identity
            if config.get("MCP_TOOL_DISCOVERY", True)
            else None
        )
        wrapper.permission_rules = getattr(server, "permissions", ())
        wrapper.default_permission = getattr(server, "default_permission", "allow")
        wrapper.file_transfers = getattr(server, "file_transfers", ())
        self._members.append((server.name, wrapper))
        startup = getattr(self, "_startup", None)
        if startup is not None:
            with startup.lock:
                index = len(startup.members)
                startup.members.append((server.name, wrapper))
                startup.results.append(concurrent.futures.Future())
                startup.hints[index] = []
            self._startup_merged = False

    def connector(self, name, *, refresh=False):
        startup = self._startup
        if startup is None:
            raise ValueError("MCP is not running")
        for index, (server, wrapper) in enumerate(startup.members[1:], 1):
            if server != name:
                continue
            was_ready = startup.results[index].done() and startup.results[index].exception() is None
            if refresh:
                startup.retry_failed(index)
            startup.wait(self._cancel_probe, [index])
            startup.results[index].result()
            if not wrapper._connected:
                wrapper._run_coroutine(wrapper._reconnect_current(None))
            elif refresh and was_ready:
                wrapper._run_coroutine(wrapper._reconnect_current(wrapper._session))
            startup.hints[index] = [t.name for t in wrapper._tools]
            return wrapper
        raise ValueError(f"Unknown or disabled MCP server: {name}")

    def start_background(self):
        """Make built-ins ready now; discover external schemas in the background."""
        if self._startup is None:
            self._startup = MCPStartup(self._members)
            try:
                self._tools = self._startup.start()
            except BaseException:
                self.shutdown()
                raise
        return self._tools

    def set_output_session(self, session_id):
        builtin = self._members[0][1]
        builtin.output_session = session_id
        state = getattr(builtin, "_local_state", None)
        if state is not None:
            state.output_session = session_id

    def startup_status(self) -> tuple[ServerStatus, ...]:
        """A cached snapshot, safe to read from the terminal's paint callback."""
        startup = getattr(self, "_startup", None)
        return startup.snapshot() if startup is not None else ()

    def finish_startup(self, *, wait=True):
        """Publish all schemas together, in declaration order, on the caller."""
        startup = self._startup
        if startup is None:
            raise RuntimeError("MCP discovery has not started")
        if startup.closed.is_set():
            raise RuntimeError("MCP startup was closed")
        generations = tuple(getattr(w, "last_discovery", 0) for _, w in startup.members)
        if self._startup_merged and getattr(self, "_merged_generations", ()) == generations:
            return self._tools
        if not wait and any(not f.done() for f in startup.results):
            return self._tools
        startup.wait(self._cancel_probe)
        results = []
        for member, future in zip(startup.members, startup.results):
            exc = future.exception()
            if exc is not None and not isinstance(exc, Exception):
                raise exc
            results.append((member, None if exc else getattr(member[1], "_tools", future.result()), exc))
        self._tools = self._merge_tools(results)
        self._merged_generations = generations
        self._startup_merged = True
        self.set_cancel_probe(self._cancel_probe)
        return self._tools

    def catalog_tools(self, *, query="", server="", wait=False):
        """Wait for requested connectors only. Return live wrappers, never cached schemas."""
        from mnemoai.client import hooks
        from mnemoai.client.mcp import mcp_inventory

        startup = self._startup
        if startup is None:
            raise RuntimeError("MCP discovery has not started")
        if startup.closed.is_set():
            raise RuntimeError("MCP startup was closed")
        # Existing hooks may match historical collision names. Preserve that
        # namespace and its deterministic declaration-order merge in this case.
        if hooks.active():
            return [
                t
                for t in self.finish_startup(wait=wait)
                if getattr(t, "external_server", "")
                and (not server or t.external_server == server)
            ]
        members = [(i, n, w) for i, (n, w) in enumerate(startup.members) if i]
        if server:
            members = [(i, n, w) for i, n, w in members if n == server]
        elif query:
            matches = [
                (i, n, w)
                for i, n, w in members
                if query.casefold() == n.casefold()
                or any(
                    query.casefold()
                    in (raw.casefold(), mcp_inventory.qualified(n, raw).casefold())
                    for raw in (startup.hints.get(i) or ())
                )
            ]
            if matches:
                members = matches
        if wait:
            startup.wait(self._cancel_probe, [i for i, _, _ in members])
        out = []
        for i, n, w in members:
            future = startup.results[i]
            if future.done() and future.exception() is None:
                w._cancel_probe = self._cancel_probe
                for raw in getattr(w, "_tools", future.result()):
                    tool = copy.copy(raw)
                    tool.external_server = n
                    tool.name = mcp_inventory.qualified(n, raw.name)
                    out.append(tool)
        return out

    def login(self, name):
        from mnemoai.client.mcp.remote_mcp import RemoteServer

        for index, (server, wrapper) in enumerate(self._members[1:], start=1):
            if name != server:
                continue
            params = wrapper.server_params
            if not isinstance(params, RemoteServer) or not params.redirect_port:
                raise ValueError("Server does not use browser OAuth")

            async def authorize():
                async with params.connect(interactive=True) as session:
                    caps = session.get_server_capabilities()
                    if caps is None or caps.tools is not None:
                        await session.list_tools()
                    elif caps.resources is not None:
                        await session.list_resources()
                    elif caps.prompts is not None:
                        await session.list_prompts()

            asyncio.run(authorize())
            if self._startup:
                self._startup.retry_failed(index)
                self._startup_merged = False
            return
        raise ValueError("Unknown external server")

    def set_cancel_probe(self, probe) -> None:
        """Route the UI's cancel signal to every member wrapper.

        Without this an Esc during a tool call can't land until the call's
        deadline — a member wrapper has no other way to learn about it.
        """
        self._cancel_probe = probe
        for index, (_, wrapper) in enumerate(self._members):
            # Discovery outlives a cancelled first turn; tool calls become
            # cancellable once the schemas have been published.
            wrapper._cancel_probe = (
                None
                if index
                and getattr(self, "_startup", None) is not None
                and not self._startup_merged
                else probe
            )

    def __enter__(self):
        """Connect every server AT ONCE; skip (with a warning) any that fail.

        Connecting is almost entirely waiting: each server is a subprocess that
        has to be spawned and then answer ``initialize()``, and an ``npx``-based
        one may resolve a package first — seconds each, paid one after another
        before the first prompt appeared. They are independent (every wrapper owns
        its own loop, thread, subprocess and session), so the wait is shared
        instead of summed.

        Concurrency is deliberately unbounded: a connected member holds a thread
        for the whole session anyway, so N at once during boot is the thread count
        the process is about to have regardless — a cap would only make the boot
        longer without making it smaller.
        """
        if getattr(self, "_startup", None) is not None:
            return self
        results = _in_parallel(self._members, lambda wrapper: wrapper.__enter__())

        # Decided on THIS thread, in member order: which servers stay, what the
        # user is told and in which order, and whether startup goes on at all.
        live = [member for member, _value, exc in results if exc is None]
        builtin_exc = next(
            (exc for (name, _w), _v, exc in results if name == "builtin" and exc),
            None,
        )
        if builtin_exc is not None:
            # The built-in server is essential, so nothing will use the externals
            # that came up beside it — hand their subprocesses back now instead of
            # leaving them to atexit. (Connecting sequentially, none of them had
            # started yet when this failed, so there was nothing to release.)
            self._members = live
            self.shutdown()
            raise builtin_exc
        for (name, _wrapper), _value, exc in results:
            if exc is not None:
                self._report_member_failure(f"MCP server '{name}' failed to start", exc)
        self._members = live
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit every connected server's context."""
        for _, wrapper in self._members:
            try:
                wrapper.__exit__(exc_type, exc_val, exc_tb)
            except Exception as e:
                logger.debug(f"MCP server exit error (ignored): {e}")

    def list_tools_sync(self) -> List[MCPToolWrapper]:
        """List tools across all connected servers, namespacing collisions.

        Built-in tool names win; an external tool whose name already exists is
        renamed ``servername__tool`` so it stays callable without shadowing a
        core tool. The server-side call still uses the original name (see
        ``MCPToolWrapper._run``).

        The requests go out to every server at once — each is a round trip to a
        separate subprocess, so waiting for them one after another added the
        second startup delay after the connects. The MERGE stays sequential here:
        it decides which name wins a collision, and that must not depend on which
        server happened to answer first.
        """
        if getattr(self, "_startup", None) is not None:
            return self.finish_startup()
        results = _in_parallel(self._members, lambda wrapper: wrapper.list_tools_sync())
        self._tools = self._merge_tools(results)
        return self._tools

    def _merge_tools(self, results):
        """Keep provider definitions immutable and resolve even prefixed collisions."""
        merged: List[MCPToolWrapper] = []
        seen = {"discover_external_tools"}
        for index, ((name, _wrapper), tools, exc) in enumerate(results):
            if exc is not None:
                self._report_member_failure(
                    f"MCP server '{name}': could not list tools", exc
                )
                continue
            for tool in tools:
                original = getattr(getattr(tool, "mcp_tool", None), "name", tool.name)
                display = original
                if display in seen:
                    display = f"{name}__{original}"
                    suffix = 2
                    while display in seen:
                        display = f"{name}__{original}_{suffix}"
                        suffix += 1
                    logger.info(
                        "Tool name collision: '%s' from '%s' exposed as '%s'.",
                        tool.name,
                        name,
                        display,
                    )
                tool = copy.copy(tool)
                tool.name = display
                if index and isinstance(tool, MCPToolWrapper):
                    tool.external_server = name
                seen.add(display)
                merged.append(tool)
        return merged

    def shutdown(self) -> None:
        """Shut down every server's background loop."""
        startup = getattr(self, "_startup", None)
        if startup is not None:
            startup.close()
        for _, wrapper in self._members:
            try:
                wrapper.shutdown()
            except Exception as e:
                logger.debug(f"MCP server shutdown error (ignored): {e}")

    @staticmethod
    def _report_member_failure(what: str, exc: Exception) -> None:
        """Say what actually failed, and leave the traceback somewhere.

        Two defects in one line, both from reporting ``exc`` as-is: the MCP client
        stack fails inside NESTED anyio task groups, whose ``str()`` is the
        wrapper's own text (``unhandled errors in a TaskGroup (1
        sub-exception)``), so the message named the plumbing instead of the
        ``McpError`` two levels down — and with no log call beside it the
        traceback was written NOWHERE, for a failure the user is shown. A server
        skipped for a bad command was then indistinguishable from one skipped for
        a lapsed credential.

        One report: the record is file-only (``console: False``) and the red line
        below IS the user-facing error, with the pointer to the rest of it.
        """
        logger.error(
            "%s: %s",
            what,
            exception_line(exc),
            exc_info=(type(exc), exc, exc.__traceback__),
            extra={"console": False},
        )
        details = log_file_hint()
        print_error(
            f"{what}; skipping. ({exception_line(exc)})"
            f"{f'  Details: {details}' if details else ''}"
        )
