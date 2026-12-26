"""Background schema discovery; publication and failure reporting stay foreground."""

import threading
from concurrent.futures import Future
from dataclasses import dataclass


@dataclass(frozen=True)
class ServerStatus:
    name: str
    state: str
    tool_count: int = 0


class MCPStartup:
    """Discover external servers without holding the first interactive prompt."""

    def __init__(self, members):
        from mnemoai.client.mcp import mcp_inventory

        self.members = list(members)
        # Display names are not identities: an external entry may be "builtin".
        self.results = [Future() for _ in self.members]
        self.closed = threading.Event()
        self.threads = []
        self.hints = {
            i: mcp_inventory.read(getattr(wrapper, "descriptor", None))
            for i, (_, wrapper) in enumerate(self.members)
            if i
        }
        self.started = set()
        self.lock = threading.Lock()

    def _discover(self, index, wrapper):
        future = self.results[index]
        try:
            if self.closed.is_set():
                raise RuntimeError("MCP startup was closed")
            wrapper.__enter__()
            tools = wrapper.list_tools_sync()
            if index:
                from mnemoai.client.mcp import mcp_inventory

                mcp_inventory.publish(getattr(wrapper, "descriptor", None), tools)
            if self.closed.is_set():
                raise RuntimeError("MCP startup was closed")
            future.set_result(tools)
        except BaseException as exc:
            future.set_exception(exc)

    def ensure(self, index):
        with self.lock:
            if index in self.started or self.closed.is_set():
                return
            self.started.add(index)
            name, wrapper = self.members[index]
            thread = threading.Thread(
                target=self._discover,
                args=(index, wrapper),
                name=f"mcp-start-{name}",
                daemon=True,
            )
            self.threads.append(thread)
            thread.start()

    def start(self):
        for index in range(1, len(self.members)):
            if self.hints[index] is None:
                self.ensure(index)
        _, wrapper = self.members[0]
        self._discover(0, wrapper)
        # The built-in schema is essential, not an optional failed connection.
        return self.results[0].result()

    def retry_failed(self, index):
        with self.lock:
            future = self.results[index]
            if not future.done() or future.exception() is None:
                return
            self.results[index] = Future()
            self.started.discard(index)
        self.ensure(index)

    def snapshot(self):
        statuses = []
        for i, ((name, wrapper), future) in enumerate(zip(self.members, self.results)):
            if self.closed.is_set():
                state, count = "closed", 0
            elif i and i not in self.started:
                state, count = "deferred", len(self.hints.get(i) or ())
            elif not future.done():
                state, count = "connecting", 0
            elif future.exception() is not None:
                state, count = "failed", 0
            else:
                state = (
                    "ready" if getattr(wrapper, "_connected", True) else "disconnected"
                )
                tools = getattr(wrapper, "_tools", None)
                count = len(tools if isinstance(tools, list) else future.result())
            statuses.append(ServerStatus(name, state, count))
        return tuple(statuses)

    def wait(self, cancel_probe=None, indices=None):
        """Cancelling a turn stops its wait, not tool discovery for later turns."""
        indices = list(range(len(self.results)) if indices is None else indices)
        for index in indices:
            if index:
                self.ensure(index)
        for index in indices:
            future = self.results[index]
            while not future.done():
                if self.closed.wait(0.1):
                    raise RuntimeError("MCP startup was closed")
                if cancel_probe is not None and cancel_probe():
                    raise KeyboardInterrupt
        if self.closed.is_set():
            raise RuntimeError("MCP startup was closed")

    def close(self):
        self.closed.set()
