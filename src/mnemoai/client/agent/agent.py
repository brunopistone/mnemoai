"""LangGraph-based agent implementation."""

import operator
import os
import queue
import re
import sys
import threading
import time
from functools import wraps
from itertools import count
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    Mapping,
    NotRequired,
    Optional,
    Sequence,
    TypedDict,
)

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from mnemoai.client import hooks
from mnemoai.client.agent import (
    ask_user,
    cancellation,
    confirmation_gate,
    message_sanitizer,
    mid_turn,
    plan_policy,
    response_parsing,
    stream_policy,
    subagent_runner,
    supervised_turn,
    task_continuation,
    tool_formatting,
    tool_loop,
    tool_progress,
    turn_failure,
)
from mnemoai.client.agent.agent_activity import ActivitySink, AgentActivityStore
from mnemoai.client.agent.background_agents import BackgroundAgentRegistry
from mnemoai.client.agent.orchestrator import (
    get_aggregator_prompt,
    get_orchestrator_prompt,
    has_parallel_subtasks,
    parse_subtasks,
)
from mnemoai.client.agent.reasoning_utils import (
    disable_reasoning,
    restore_reasoning,
    without_reasoning,
)
from mnemoai.client.agent.router import ROUTE_TOOLS, QueryRouter
from mnemoai.client.context import usage_tracker
from mnemoai.client.context.usage_tracker import UsageTracker
from mnemoai.client.memory.playbook_context import (
    refresh_messages as refresh_playbook_messages,
)
from mnemoai.client.ui import review_view, turn_view
from mnemoai.client.workspace.file_ledger import FileLedger
from mnemoai.models import prompt_cache
from mnemoai.models.chat_models.tagged_stream import split_tagged_stream
from mnemoai.utils import execution_context
from mnemoai.utils.config import config, conversation_window
from mnemoai.utils.formatting.code_formatter import CodeFormatter
from mnemoai.utils.logger import logger
from mnemoai.utils.request_intent import explanation_followup
from mnemoai.utils.review_protocol import ReviewStopped, is_feedback

INTERRUPTED_MARKER = turn_failure.INTERRUPTED_MARKER


class _ContextOverflow(Exception):
    """Raised when a model call exceeds the context window, so the caller can
    compact history and re-invoke on the shrunken prompt (continue the task)
    rather than retry the same oversized prompt in a loop."""


class _StreamIdleTimeout(Exception):
    """Raised when a streaming response goes silent for longer than the idle
    timeout — no chunk arrived within the window. The socket is (or looks) dead
    (e.g. the laptop slept and the TCP connection died); the streaming read would
    otherwise block the worker thread forever. The retry wrapper discards the
    partial and re-runs the turn on a fresh connection."""


class _EmptyStream(Exception):
    """Wraps the failure of a stream that closed having yielded NOTHING.

    This is the one failure that arrives with no information at all: the socket
    opened, the provider sent zero chunks and closed cleanly, and langchain-core
    raises a bare ``No generation chunks were returned`` — so the reason the
    provider produced nothing is nowhere, not in the exception, not in the log.
    Distinguishing it by TYPE (rather than by matching that sentence) is what lets
    the caller ask the same question non-streamed, where the provider does answer
    with its real error. Wrapping keeps ``str()`` equal to the original's text, so
    every path that only reads the message is unaffected."""


# How long the diagnostic re-issue is given before it's abandoned. A provider that
# is REJECTING the request answers at validation time — before prefill — so this
# only has to cover uploading the body; a wait long enough to be useful for a
# healthy-but-slow model would just stall the failure the user is already seeing.
_DIAGNOSTIC_PROBE_SECONDS = 15.0


if TYPE_CHECKING:
    from mnemoai.client.context.request_budget import RequestBudget
    from mnemoai.client.reviews.review_evidence import Capture
    from mnemoai.client.reviews.work_review import WorkReview
    from mnemoai.client.sessions.session_log import SessionLog
    from mnemoai.client.tasks.durable_task import Task
    from mnemoai.client.workspace.provenance import ProvenanceLog


class AgentState(TypedDict):
    """State schema for the LangGraph agent."""

    messages: Annotated[list[BaseMessage], operator.add]
    thinking: NotRequired[str | None]
    route: NotRequired[str | None]
    # Subtasks the `decompose` node produced, read by `_route_after_decompose`
    # (route on count) and `_orchestrate` (execute). Plain LastValue channel — no
    # reducer, so it never touches the `messages` operator.add. Absent for
    # trivial/plan turns and for direct `_orchestrate` callers (which decompose
    # internally); readers use `state.get("subtasks")` so a missing key is safe.
    subtasks: NotRequired[List[Dict[str, Any]] | None]


class LangGraphAgent:
    """LangGraph-based agent with streaming support."""

    _confirm_ui: Callable[[str, str, str], str] | None
    _question_ui: Callable[[str, list[str], bool], object] | None
    reasoning_sink: turn_view.ReasoningStatus | None
    steps_sink: turn_view.StepStatus | None
    session_log: "SessionLog | None"
    provenance: "ProvenanceLog | None"
    _request_budget: "RequestBudget"
    _durable_task: "Task | None"
    _on_background_complete: Callable[[str], None]
    _execution_policy: Callable[[str, dict], str | None]
    _worker_compact_provider: Callable[..., list | None]
    _subagent_model_factory: Callable[[str], BaseChatModel | None]

    # Task-agnostic "meta" tools bound on EVERY route (incl. no-tools simple_qa),
    # since a matching query can classify onto any route: memory ("remember
    # this"), describe_image (any query may reference an image), fs_read
    # (universal read), use_skill (a skill-matching query may be simple_qa).
    _ALWAYS_AVAILABLE_TOOLS = {
        "memory",
        "describe_image",
        "fs_read",
        "read_tool_result",
        "use_skill",
        "exit_plan_mode",
        "spawn_agent",
        "resume_agent",
        "ask_user_question",
    }

    # Aliases keeping the historical class-attribute surface (used by unit tests
    # and the delegating methods) pointing at the single source in plan_policy.
    _PLAN_BLOCKED_TOOLS = plan_policy.PLAN_BLOCKED_TOOLS
    _PLAN_FILE_SUFFIX = plan_policy.PLAN_FILE_SUFFIX
    _READONLY_BASH_CMDS = plan_policy.READONLY_BASH_CMDS
    _BASH_MUTATION_OPS = plan_policy.BASH_MUTATION_OPS
    _READONLY_GIT_SUBCMDS = plan_policy.READONLY_GIT_SUBCMDS
    _BASH_MUTATING_FLAGS = plan_policy.BASH_MUTATING_FLAGS

    # --- Destructive-tool confirmation categories (gated by _confirm_tool) ---
    # Aliases keeping the class-attribute surface pointing at the single source
    # in confirmation_gate (the plan_policy alias pattern).
    _CONFIRM_BASH_TOOLS = confirmation_gate.CONFIRM_BASH_TOOLS
    _CONFIRM_WRITE_TOOLS = confirmation_gate.CONFIRM_WRITE_TOOLS
    _CONFIRM_MEMORY_TOOLS = confirmation_gate.CONFIRM_MEMORY_TOOLS

    # Tools that print their OWN live progress to the terminal, so animating our
    # spinner over them would collide on the same lines — for these we keep the
    # spinner stopped. Empty now: the web_crawler subprocess runs its browser
    # quietly (verbose=False) and any stderr goes to the MCP log (since 1.1.2), not
    # the terminal — so it shows a spinner like any other slow tool.
    _SELF_REPORTING_TOOLS: set = set()

    # --- Streaming error classification (used by _stream_response's retry) ---
    # Aliases keeping the historical class-attribute surface pointing at the
    # single source in stream_policy (the plan_policy alias pattern).
    _CONTEXT_OVERFLOW_MARKERS = stream_policy.CONTEXT_OVERFLOW_MARKERS
    _TRANSIENT_NETWORK_MARKERS = stream_policy.TRANSIENT_NETWORK_MARKERS
    _DETERMINISTIC_ERROR_MARKERS = stream_policy.DETERMINISTIC_ERROR_MARKERS
    # Sentinel the stream reader thread enqueues to signal a clean end of stream.
    _STREAM_DONE = object()
    # How often the idle-timeout stream wait re-checks the cancel event (seconds),
    # so a stalled-stream cancel is noticed promptly instead of after the full
    # idle window. Small enough to feel instant, large enough to be cheap.
    _CANCEL_POLL_SECONDS = 0.25

    # Ephemeral per-turn reminder blocks (the plan-mode banner, the steering block
    # from STEERING.md/CLAUDE.md) the client prepends: sent to the model this turn
    # but stripped before storage, so a reloaded conversation never carries a
    # stale banner and
    # compaction never summarizes always-on instructions into a lossy paraphrase
    # (they're re-injected verbatim from disk each turn instead).
    _EPHEMERAL_BLOCK_RE = re.compile(
        r"<(plan-mode-active|steering|episodic-context)>.*?</\1>\s*", re.DOTALL
    )

    def __init__(
        self,
        model: BaseChatModel,
        tools: Sequence[BaseTool],
        system_prompt: str = "",
        verbose: bool = False,
        callbacks: List[Any] | None = None,
        router: QueryRouter | None = None,
        tool_routes: Optional[Dict[str, Optional[List[str]]]] = None,
        orchestrator_enabled: bool = False,
        plan_mode_provider: Optional[Callable[[], bool]] = None,
        auto_approve_provider: Optional[Callable[[], str]] = None,
    ) -> None:
        """Initialize the LangGraph agent.

        Args:
            model: LangChain chat model
            tools: List of LangChain tools
            system_prompt: System prompt for the agent
            verbose: Enable verbose mode for thinking display
            callbacks: Optional streaming callback handlers
            router: Optional QueryRouter for classification
            tool_routes: Optional route-name → tool-name-list mapping
            orchestrator_enabled: Enable the orchestrator for independently actionable tasks
            plan_mode_provider: Callable returning True while plan mode is active
                (gates the mutating tools client-side).
            auto_approve_provider: Callable returning the session's auto-approve
                mode (see `auto_approve`), read by the confirmation gate.
        """
        self._plan_mode_provider = plan_mode_provider or (lambda: False)
        # Which confirmation categories run without a prompt this session. Read
        # per call so a mid-session toggle applies immediately (like plan mode).
        self._auto_approve_provider: Optional[Callable[[], str]] = auto_approve_provider
        # Plan-mode approval hooks, set by the client (like _confirm_ui). None on
        # bare test objects / non-TTY → exit_plan_mode auto-approves so scripted
        # runs never block. `_plan_approval_ui(plan) -> "approve"|"edit"|
        # "keep_planning"`; `_exit_plan_mode_provider(plan)` flips plan mode off +
        # persists the plan.
        self._plan_approval_ui: Optional[Callable[[str], tuple[str, str]]] = None
        self._exit_plan_mode_provider: Optional[Callable[[str], None]] = None
        # Commands pre-approved by an approved plan (exit_plan_mode allowed_bash):
        # they skip the per-command confirmation prompt during execution.
        self._preapproved_bash: List[str] = []
        # Set when a plan is approved: execution may need any tool, so per-turn
        # routing must not narrow the toolset (an approved implementation plan
        # re-classified as a read-only route would find its write/exec tools
        # unbound). Forces the full toolset until /clear or plan re-entry.
        self._execute_plan_route: bool = False
        # Set while THIS loop is itself a spawned sub-agent, to block nested
        # spawning (a sub-agent must not spawn its own sub-agents). Thread-local
        # (see the _spawn_depth property): parallel sub-agents run on separate
        # pool threads, and a shared counter would make one top-level spawn's
        # increment trip another's nested-guard check. Serializes confirm prompts
        # across concurrent sub-agents so two never prompt at once.
        self._spawn_depth_tl = threading.local()
        self._confirm_lock = threading.Lock()
        # Thread-local "this thread is a headless (background) sub-agent" flag.
        # Set on a background daemon thread so _confirm_tool auto-DENIES an
        # untrusted destructive tool there (it has no TTY to prompt on), while the
        # foreground turn on the main worker thread still prompts normally.
        self._headless_tl = threading.local()
        # Registry of background (run_in_background) sub-agents: they run on daemon
        # threads while the parent turn continues; their completions are drained
        # and injected into a later turn (see drain_background_completions).
        self._bg_agents = BackgroundAgentRegistry()
        # Live activity feed for ALL hidden sub-agent runs (foreground spawns,
        # background spawns, orchestrator subtask workers) — the pinned-TUI
        # "agents" panel + detail view read it. Always created (writers open a run
        # regardless of TTY); the on_change repaint hook is wired only on a TTY.
        self._activity = AgentActivityStore()
        self._workspace = execution_context.Workspace(os.getcwd())
        # Cooperative cancel: Esc/Ctrl+C sets this (via request_cancel) so the
        # blocking stream waits (idle-timeout queue get + network-retry backoff)
        # abort IMMEDIATELY, instead of waiting on an async KeyboardInterrupt that
        # can't preempt a thread parked in a C-level socket read / time.sleep.
        self._cancel_event = threading.Event()
        # A message the user submits while a turn is RUNNING: the turn takes it at
        # its next drain point instead of making it wait for a turn of its own
        # (see mid_turn.py). Written from the UI thread, read from the worker.
        self._mid_turn_queue: List[str] = []
        self._mid_turn_lock = threading.Lock()
        self._mid_turn_open = False
        # Set by the UI: called (on the worker thread) with the texts a drain point
        # just delivered, so the pinned block can drop them and echo them above
        # the answer that addresses them.
        self._on_mid_turn_delivered: Optional[Callable[[List[str]], None]] = None
        self.model = model
        self.tools = tools if isinstance(tools, list) else list(tools)
        self.system_prompt = system_prompt
        self._playbook_context_provider: Callable[[], str] | None = None
        self._review_capture: "Capture | None" = None
        self._review_excluded = threading.local()
        self._completion_supervisor: Callable[..., None] | None = None
        self._work_review: "WorkReview | None" = None
        self.verbose = verbose
        self.callbacks = callbacks or []
        # When True (pinned-input UI), reasoning is buffered into a collapsed
        # "Thought for Ns…" block and tool calls render as a styled name+↳arg
        # block; default False keeps the inline gray reasoning + [⚙ …] marker.
        self.styled_turn_view = False
        self._messages: List[BaseMessage] = []
        self._thinking: Optional[str] = None
        # Exact prompt-token count from the provider's own usage_metadata on the
        # last model turn — ground truth for "how big is my context"
        self._last_input_tokens: Optional[int] = None
        # How many messages this turn's graph state was SEEDED with, and the
        # compacted history to substitute for them if a compaction replaced live
        # history mid-turn. The graph's `messages` channel is append-only
        # (operator.add), so the seed index is the only way back to "what this
        # turn actually produced". Set per turn by invoke().
        self._turn_seed_len: int = 0
        self._mid_turn_compaction: Optional[tuple] = None
        # Cumulative reported token usage for the session (drives /usage). Lives on
        # the agent because every model-call path reaches it, including the ones
        # with no visible turn (sub-agents, orchestrator workers, the router).
        self.usage = UsageTracker()
        # Model name usage is attributed to; set by the client, which owns config.
        self.usage_model_name = ""
        # Optional own model for task decomposition (config AREA_MODELS.ORCHESTRATOR,
        # built by the client). None = decompose on the main model, as before.
        self.orchestrator_model: Optional[BaseChatModel] = None
        # Which files this session touched (drives /files, and marks /diff's own
        # edits). Beside `usage` for the same reason: every tool-call path reaches
        # the agent, including the ones with no visible turn.
        self.files = FileLedger()
        self._code_formatter = CodeFormatter()
        # Set True once a turn has STREAMED visible answer text to the terminal.
        # The display contract is "streaming prints the answer", so any path that
        # produces answer text WITHOUT a visible stream (orchestrator single
        # subtask, aggregation fallback, context-overflow / stream-error / recursion
        # terminal messages, empty-final salvage) would otherwise be a silent turn.
        # invoke() checks this flag and emits the answer if nothing was shown.
        self._answer_displayed = False
        self._last_turn_messages = []
        # Categories the user chose to trust this session (the "a = allow" option),
        # skipping re-prompts until restart.
        self._trusted_confirm_categories: set = set()
        self.router = router
        if router is not None:
            # Classification runs inline in the turn, so its retry backoff must
            # wake on Esc/Ctrl+C like every other wait on this thread. Tolerant:
            # the router is duck-typed here (tests pass a bare sentinel object,
            # which accepts no attributes).
            try:
                router.cancel_event = self._cancel_event
            except (AttributeError, TypeError):
                pass
        self.orchestrator_enabled = orchestrator_enabled and router is not None
        # Segment size for progress-checked continuation; a hard limit when
        # AUTO_CONTINUE_TASKS is disabled. Compaction bounds the request context.
        self.recursion_limit = config.get("LLM", {}).get("RECURSION_LIMIT", 200)
        self._auto_continue_tasks = config.get("LLM", {}).get(
            "AUTO_CONTINUE_TASKS", True
        )
        # Some endpoints (Bedrock Mantle reasoning models on the Responses API)
        # intermittently return a fully empty response; a retry recovers it.
        self._empty_response_retries = max(
            0, int(config.get("LLM", {}).get("MAX_RETRIES", 2))
        )
        # A turn cut off by the output-token limit (reasoning + answer exceeded
        # MAX_TOKENS) is auto-continued: the partial turn is fed back and the model
        # resumes, so the user never has to type "continue". Capped like Claude
        # Code's max_output_tokens recovery.
        self._max_continue_retries = max(
            0, int(config.get("LLM", {}).get("MAX_OUTPUT_CONTINUE_RETRIES", 3))
        )
        # Per-chunk idle timeout on a streaming read (seconds; 0 disables). A
        # streaming body that goes silent this long — e.g. the socket died when
        # the laptop slept — is abandoned so it can't block the worker thread
        # forever; the retry wrapper then re-runs the turn on a fresh connection.
        # The provider's own request timeout only covers getting response HEADERS,
        # not a stalled body, so this watchdog is what unwedges a dead stream.
        self._stream_idle_timeout = float(
            config.get("LLM", {}).get("STREAM_IDLE_TIMEOUT", 120)
        )
        # …but the wait for the FIRST chunk is not idleness: the provider prefills
        # and reasons over the whole prompt before emitting a byte, which on a big
        # context runs into minutes. Policing that with the per-chunk window kills
        # healthy turns on a large conversation, so it gets its own (longer) budget
        # derived from REQUEST_TIMEOUT. See stream_policy.first_token_timeout.
        self._stream_first_token_timeout = stream_policy.first_token_timeout(
            self._stream_idle_timeout,
            float(config.get("LLM", {}).get("REQUEST_TIMEOUT", 600)),
        )
        # Cap one tool result so a runaway (e.g. grep_search max_results=4000)
        # can't alone overflow the context window. Defaults to 10% of the context
        # window (converted tokens->chars at ~4 chars/token), so it scales with
        # the model instead of a fixed number; explicit config wins, 0 disables.
        _max_conv = conversation_window(config)
        self._max_tool_result_chars = int(
            config.get("LLM", {}).get(
                "MAX_TOOL_RESULT_CHARS", int(_max_conv * 0.10 * 4)
            )
        )
        # Set by the client to a sync compaction callable `(force=False) -> bool`;
        # the client owns the token-budget check. None on bare test objects
        # (guarded at every call site).
        self._compact_provider: Optional[Callable[..., bool]] = None
        # Upper bound on sub-agents run in parallel from one turn's tool calls
        # (a bounded pool; the rest queue). 1 = force sequential.
        self._max_subagent_concurrency = max(
            1, int(config.get("LLM", {}).get("SUBAGENT_MAX_CONCURRENCY", 4))
        )

        # Prompt-cache breakpoints for the providers that take them (see
        # models/prompt_cache.py). Read once here so every model binding below —
        # and every worker/sub-agent binding — carries the same policy.
        self._cache_policy = prompt_cache.policy(config.get("MODEL_ID"))
        if self._cache_policy.enabled:
            logger.info(
                "Prompt caching enabled (ttl=%s)", self._cache_policy.control.get("ttl")
            )

        self._tool_routes = tool_routes
        self.rebind_tools(tools)

        self.graph = self._build_graph()

    def rebind_tools(self, tools) -> None:
        """Publish newly discovered tools without replacing history or permissions."""
        model = self.model
        tool_routes = self._tool_routes
        model_with_tools = self._bind_tools(model, tools)
        # External (mcp.json) tools aren't in any route allowlist; tracked so the
        # orchestrator can describe them and they can be bound on every route.
        external_tools: List[BaseTool] = []

        # Build per-route tool subsets and model bindings.
        tools_by_route = None
        models_by_route = None
        if self.router and tool_routes:
            tools_by_route = {}
            models_by_route = {}
            # Meta tools reach every route (incl. simple_qa); excluded from
            # external_tools so the orchestrator doesn't re-describe them.
            always_tools = [t for t in tools if t.name in self._ALWAYS_AVAILABLE_TOOLS]
            # Any tool not in a route allowlist and not a meta tool is external.
            known_names = {n for names in tool_routes.values() if names for n in names}
            external_tools = [
                t
                for t in tools
                if t.name not in known_names
                and t.name not in self._ALWAYS_AVAILABLE_TOOLS
            ]
            for route_name, tool_names in tool_routes.items():
                if tool_names is None:
                    route_tools = tools  # 'full' already binds everything
                elif not tool_names:
                    # simple_qa: meta tools only, plus external tools (which must
                    # stay reachable even here — a factual question lands here).
                    route_tools = list(always_tools) + external_tools
                else:
                    matched = [t for t in tools if t.name in tool_names]
                    route_tools = matched + external_tools + always_tools
                tools_by_route[route_name] = route_tools
                models_by_route[route_name] = self._bind_tools(model, route_tools)
        # No partial update if a provider rejects a schema in any route.
        self._last_answer_route = None
        self.tools = tools if isinstance(tools, list) else list(tools)
        self.model_with_tools = model_with_tools
        self.external_tools = external_tools
        self.tools_by_route = tools_by_route
        self.models_by_route = models_by_route
        self._last_input_tokens = None  # new schemas change the next request size
        if getattr(self, "_request_budget", None) is not None:
            self._request_budget.schemas.clear()
            self._request_budget.reset()

    def _bind_tools(
        self, model: BaseChatModel, tools: Optional[Sequence[BaseTool]], *, policy=None
    ):
        """Bind a tool subset plus this provider's prompt-cache breakpoint.

        The single place tools are bound (main loop, per-route models, orchestrator
        workers, sub-agents), so the cache marker can't reach some request shapes
        and miss others. A bare test stub built via ``__new__`` has no policy and
        gets the plain binding.
        """
        if policy is None:
            policy = getattr(self, "_cache_policy", prompt_cache.OFF)
        bound = model.bind_tools(list(tools)) if tools else model
        return prompt_cache.bind(bound, policy)

    def _system_message(self, text: str | None = None) -> SystemMessage:
        """The system prompt as a message, carrying a cache breakpoint where the
        transport wants one (see :func:`prompt_cache.system_message`)."""
        return prompt_cache.system_message(
            self.system_prompt if text is None else text,
            getattr(self, "_cache_policy", prompt_cache.OFF),
        )

    def rebind_model(self, model: BaseChatModel) -> None:
        """Swap in a rebuilt model, re-deriving every binding that came off the old one.

        For an in-place config reload (``/params``), which must not disturb the
        conversation. Reassigning ``self.model`` alone is not enough: the tool-bound
        model and the per-route bindings are SEPARATE objects derived from it, and a
        stale one keeps calling the old model — so they are rebuilt from the tool
        subsets computed at construction. The graph holds no model reference of its
        own (it dispatches through these attributes), so it needs no rebuild.
        """
        # Re-read the cache policy too: the reload may have changed the model
        # name or PROMPT_CACHE, and a stale policy would mark a request the new
        # provider rejects (or silently drop caching).
        policy = prompt_cache.policy(config.get("MODEL_ID"))
        bound = self._bind_tools(model, self.tools, policy=policy)
        routes = self.models_by_route
        if routes is not None and self.tools_by_route is not None:
            routes = {
                route: self._bind_tools(model, route_tools, policy=policy)
                for route, route_tools in self.tools_by_route.items()
            }
        self.model = model
        self._cache_policy = policy
        self.model_with_tools = bound
        self.models_by_route = routes
        self._last_answer_route = None
        self._last_input_tokens = None
        if getattr(self, "_request_budget", None) is not None:
            from mnemoai.client.context.request_budget import RequestBudget

            self._request_budget = RequestBudget()

    @property
    def messages(self) -> List[BaseMessage]:
        """The message history."""
        return self._messages

    @messages.setter
    def messages(self, value: List[BaseMessage]) -> None:
        self._messages = value
        self._last_answer_route = None

    def request_cancel(self) -> None:
        """Signal a cooperative cancel of the running turn (called from the UI
        thread on Esc/Ctrl+C, alongside the async-exc injection).

        The async ``KeyboardInterrupt`` can't preempt a worker parked in a C-level
        blocking wait — a stalled-stream ``queue.get(timeout=…)`` or a network-retry
        ``time.sleep`` backoff — so it only fires when the wait finally returns
        (up to `STREAM_IDLE_TIMEOUT`/30s later), which is the "cancel takes ages"
        bug. This event is the mnemoai analog of an ``AbortSignal``: the blocking
        waits ``.wait()`` on it (waking instantly) and check it at each retry, so
        the turn tears down immediately. Delegates to
        :func:`cancellation.request_cancel`."""
        cancellation.request_cancel(self)

    def _cancelled(self) -> bool:
        """Delegates to :func:`cancellation.is_cancelled`."""
        return cancellation.is_cancelled(self)

    def accept_mid_turn(self, text: str) -> bool:
        """Offer a message the user submitted mid-turn to the RUNNING turn.

        True once this turn owns it (it will be delivered at the next drain
        point); False means the caller keeps it and runs it as its own turn — no
        turn is running, or this one is past its last drain point. Delegates to
        :func:`mid_turn.accept`."""
        return mid_turn.accept(self, text)

    def reclaim_mid_turn(self) -> List[str]:
        """Take back any mid-turn message this turn never delivered.

        The other half of what ``accept_mid_turn`` promises: a cancelled or failed
        turn hands the text back instead of the user's words vanishing with it.
        Delegates to :func:`mid_turn.reclaim`."""
        return mid_turn.reclaim(self)

    def withdraw_mid_turn(self, message_id: str) -> bool:
        """Withdraw one input only if it has not reached a model drain point."""
        return mid_turn.withdraw(self, message_id)

    def _deliver_mid_turn(self, state: AgentState) -> Dict[str, Any]:
        """Graph node: hand the model what the user sent as the turn was ending.

        The turn-end drain point. A message that arrived during the final,
        tool-call-free model call has no tool round left to ride on, so it gets
        one more pass through the model rather than leaking into the next turn —
        the structural hole that retired the first version of this feature."""
        messages = self.drain_background_completions() + mid_turn.drain(self)
        task = getattr(self, "_task_context", None)
        if not messages and task is not None and task.needs_follow_through:
            messages.append(task.follow_through())
        return {"messages": messages}

    def _is_headless(self) -> bool:
        """True in an unattended execution context (parallel/background work)."""
        tl = getattr(self, "_headless_tl", None)
        return bool(getattr(tl, "value", False)) if tl is not None else False

    def _set_headless(self, value: bool) -> None:
        """Mark the CURRENT thread headless (or not). Thread-local so a pool or
        daemon worker cannot change the foreground turn's approval context."""
        tl = getattr(self, "_headless_tl", None)
        if tl is not None:
            tl.value = value

    @property
    def _spawn_depth(self) -> int:
        """Per-thread nested-spawn depth (0 = not inside a sub-agent).

        Thread-local so parallel sub-agents on separate pool threads don't share
        a counter: each concurrent top-level spawn sees depth 0 on its own thread,
        while a nested spawn (same thread) sees >0 and is refused. Falls back to a
        plain attribute if the thread-local isn't set up (bare test objects built
        via ``__new__``), and tests can still assign ``a._spawn_depth = 1``.
        """
        tl = getattr(self, "_spawn_depth_tl", None)
        if tl is None:
            return getattr(self, "_spawn_depth_plain", 0)
        return getattr(tl, "value", 0)

    @_spawn_depth.setter
    def _spawn_depth(self, value: int) -> None:
        tl = getattr(self, "_spawn_depth_tl", None)
        if tl is None:
            self._spawn_depth_plain = value
        else:
            tl.value = value

    def _build_graph(self) -> CompiledStateGraph:
        """Build and compile the LangGraph state graph."""
        workflow = StateGraph(AgentState)

        if self.router:
            workflow.add_node(
                "classifier", self._tracked_node("classifier", self._classify)
            )

            if self.orchestrator_enabled:
                workflow.add_node(
                    "decompose", self._tracked_node("decompose", self._decompose)
                )
                workflow.add_node(
                    "orchestrator",
                    self._tracked_node("orchestrator", self._orchestrate),
                )
                # Only a positive parallel-work classification pays for planning.
                workflow.add_conditional_edges(
                    "classifier",
                    self._route_after_classify,
                    {"agent": "agent", "decompose": "decompose"},
                )
                # Keep atomic tasks and dependent workflows in the main loop;
                # use workers only when the plan has independent work.
                workflow.add_conditional_edges(
                    "decompose",
                    self._route_after_decompose,
                    {"agent": "agent", "orchestrator": "orchestrator"},
                )
                workflow.add_conditional_edges(
                    "orchestrator",
                    self._should_continue,
                    {"continue": "tools", "deliver": "deliver", "end": END},
                )
            else:
                workflow.add_edge("classifier", "agent")
        workflow.add_node("agent", self._tracked_node("agent", self._call_model))
        workflow.add_node("tools", self._tracked_node("tools", self._execute_tools))
        # Turn end is a drain point too, not just a tool-round boundary: a message
        # the user sent during the final, tool-call-free model call has no tool
        # results to ride along with, so it gets a node of its own and one more
        # pass through the model (see mid_turn.py).
        workflow.add_node(
            "deliver", self._tracked_node("deliver", self._deliver_mid_turn)
        )
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {"continue": "tools", "deliver": "deliver", "end": END},
        )
        workflow.add_conditional_edges(
            "tools",
            lambda state: (
                "end" if getattr(self, "_last_turn_stopped", False) else "continue"
            ),
            {"continue": "agent", "end": END},
        )
        workflow.add_edge("deliver", "agent")
        entries: dict[Hashable, str] = {name: name for name in ("agent", "tools", "deliver")}
        if self.router:
            entries["classifier"] = "classifier"
            if self.orchestrator_enabled:
                entries.update(decompose="decompose", orchestrator="orchestrator")
        workflow.set_conditional_entry_point(self._graph_entry, entries)
        self._checkpoint_graph = workflow.compile()
        return self._checkpoint_graph

    def _tracked_node(self, name, run):
        @wraps(run)
        def tracked(state):
            result = run(state)
            self._last_graph_node = name
            return result

        return tracked

    def _graph_entry(self, state):
        resume, self._resume_node = getattr(self, "_resume_node", None), None
        return resume or ("classifier" if self.router else "agent")

    def _next_checkpoint_node(self, state):
        node = getattr(self, "_last_graph_node", None)
        if node == "classifier":
            return (
                self._route_after_classify(state)
                if self.orchestrator_enabled
                else "agent"
            )
        if node == "decompose":
            return self._route_after_decompose(state)
        if node in {"tools", "deliver"}:
            return None if getattr(self, "_last_turn_stopped", False) else "agent"
        if node in {"agent", "orchestrator"}:
            return {"continue": "tools", "deliver": "deliver", "end": None}[
                self._should_continue(state)
            ]
        return None

    def _checkpoint_context(self, state, turn_log, *, pending=None, force=False, still_over_budget=None):
        """Commit the completed prefix once, then compact the actual live work.

        An unexecuted tool-call message stays outside compaction: sanitizing a
        summary's kept window must not erase an action we still need to execute.
        """
        messages = list(state["messages"])
        completed = messages[:-1] if pending is not None else messages
        new = self._commit_turn({**state, "messages": completed}, turn_log, log=False)
        self._task_progress.observe(new)
        self._turn_seed_len = len(completed)
        self._last_input_tokens = None  # recount the newly published tool results
        log = getattr(self, "session_log", None)
        if log is not None and callable(getattr(log, "begin_turn", None)):
            log.begin_turn(turn_log)
        compact = getattr(self, "_compact_provider", None)
        if compact is not None:
            if force:
                compact(force=True)
            elif still_over_budget is not None:
                compact(still_over_budget=still_over_budget)
            elif getattr(self, "_request_budget", None) is None:
                compact()
            task = vars(self).get("_task_context")
            if isinstance(task, task_continuation.TaskContext):
                task.remember_reads(turn_log)
        fresh = list(self._messages)
        if self.system_prompt:
            fresh = [self._system_message()] + fresh
        fresh = task_continuation.task_messages(self, fresh)
        self._mid_turn_compaction = (fresh, len(completed))
        return fresh + ([pending] if pending is not None else [])

    def _continue_checkpoint(self, state, turn_log):
        """Return the next segment's state, or refuse an unchanged activity loop."""
        if not getattr(self, "_auto_continue_tasks", False):
            return None
        if self.graph is not getattr(self, "_checkpoint_graph", None):
            return None  # embedded/custom graphs own their own continuation policy
        if self._cancelled():
            raise KeyboardInterrupt
        if supervised_turn.budget_for(self) is not None:
            return None  # explicit review budgets cannot renew themselves
        node = self._next_checkpoint_node(state)
        if node is None:
            return None
        self._task_progress.observe(state["messages"][self._turn_seed_len :])
        if not self._task_progress.take_progress():
            return None
        pending = state["messages"][-1] if node == "tools" else None
        fresh = self._checkpoint_context(state, turn_log, pending=pending)
        # The prefix is now part of the graph seed; pending calls are still new.
        self._turn_seed_len = len(fresh) - int(pending is not None)
        self._mid_turn_compaction = None
        self._resume_node = node
        if node == "agent" and (
            mid_turn.has_pending(self) or self.has_undelivered_background()
        ):
            self._resume_node = "deliver"
        mid_turn.open_window(self, reset=False)
        if not getattr(self, "_continuation_announced", False):
            self._stop_spinner()
            print(
                "\n\033[90mContinuing the task from the current step…\033[0m",
                flush=True,
            )
            self._continuation_announced = True
        return {**state, "messages": fresh}

    @classmethod
    def _last_human_query(cls, messages: Sequence[BaseMessage]) -> str:
        """The most recent HumanMessage's content, minus the ephemeral blocks.

        Routing must see what the USER asked. The graph runs on the full prompt
        (injected steering included, by design), so a routing decision made on
        the raw text is really made on the instruction file: an always-on block
        of any size buries a short query, and its file paths and extensions trip
        the deterministic signal patterns. "Hello" then stops looking trivial —
        so it is decomposed instead of answered.
        """
        for msg in reversed(messages or []):
            if isinstance(msg, HumanMessage) and not is_feedback(msg.content):
                if msg.additional_kwargs.get("mnemoai_control"):
                    continue
                if msg.additional_kwargs.get("mnemoai_user_input"):
                    return str(msg.content).strip()
                return cls._strip_ephemeral(str(msg.content)).strip()
        return ""

    def _route_after_classify(self, state: AgentState) -> str:
        """Plan only when the router identifies independently actionable work."""
        if getattr(self, "_execute_plan_route", False):
            return "agent"
        # A delivered report continues existing work; it is not a fresh task
        # to split into another automatic worker group.
        for message in reversed(state.get("messages") or []):
            if isinstance(message, HumanMessage) and not is_feedback(message.content):
                if message.additional_kwargs.get("mnemoai_background_report"):
                    return "agent"
                break
        return "decompose" if state.get("route") == "parallel" else "agent"

    def _route_after_decompose(self, state: AgentState) -> str:
        """Keep dependent workflows in the main agent; fan out independent work."""
        subtasks = state.get("subtasks") or []
        return "orchestrator" if has_parallel_subtasks(subtasks) else "agent"

    def _classify(self, state: AgentState) -> Dict[str, Any]:
        """Classify the query and set the route in state."""
        if self._greeting_only():
            return {"route": "simple_qa"}
        messages = state["messages"]
        if not messages:
            return {"route": "full"}

        query = self._last_human_query(messages)
        if getattr(self, "_execute_plan_route", False):
            return {"route": "full"}
        if (
            len(messages) >= 2
            and isinstance(messages[-1], HumanMessage)
            and not messages[-1].additional_kwargs.get("mnemoai_control")
            and not messages[-1].additional_kwargs.get("mnemoai_background_report")
            and not is_feedback(messages[-1].content)
            and isinstance(messages[-2], AIMessage)
            and not messages[-2].tool_calls
            and explanation_followup(query)
        ):
            # Reuse the preceding tool schemas on an unambiguous follow-up.
            logger.info(
                "Explanatory follow-up using the main agent directly", extra={"console": False}
            )
            return {"route": getattr(self, "_last_answer_route", None) or "simple_qa"}

        # A follow-up refers to the prior exchange. A research round may end
        # with many tool messages; those raw results are poor routing context.
        recent = []
        for message in reversed(messages[:-1]):
            if isinstance(message, HumanMessage):
                if (
                    message.additional_kwargs.get("mnemoai_control")
                    or message.additional_kwargs.get("mnemoai_background_report")
                    or is_feedback(message.content)
                ):
                    continue
                question = self._last_human_query([message])
                if question:
                    recent.append("User: " + question[:300])
                    break
            elif isinstance(message, AIMessage) and not message.tool_calls and not recent:
                answer = self._extract_visible(message.content)
                if answer:
                    recent.append("Assistant: " + answer[:400])
        context = "\n".join(reversed(recent))

        started = time.monotonic()
        route = self.router.classify(query, context) if self.router is not None else "full"
        logger.info(
            "Route %s selected in %.2fs", route, time.monotonic() - started, extra={"console": False}
        )
        return {"route": route}

    def _prior_history(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        """The REAL prior-conversation messages for the decomposer + every worker.

        The orchestrator route otherwise sees ONLY the current query, so a
        context-dependent follow-up ("write the issue to a file", "fix it") is
        decomposed and executed with no idea what "the issue"/"it" refers to and
        the worker fabricates content. We hand the decomposer and each worker the
        real message history. Workers may need exact source material; the planner
        builds a bounded text view at its own call boundary. Drop leading system
        prompts (workers and the planner carry their own) and the trailing current-query
        HumanMessage (passed separately as the subtask/decomposition prompt), then
        repairs orphaned tool-call/result pairs so strict providers don't 400.
        Returns [] on a first turn — every single-turn path is unchanged.
        """
        if not messages:
            return []
        history = list(messages)
        # Drop the trailing current-query HumanMessage (passed separately).
        for i in range(len(history) - 1, -1, -1):
            if isinstance(history[i], HumanMessage) and not is_feedback(
                history[i].content
            ):
                del history[i]
                break
        # Drop the leading system prompt(s) / any stray SystemMessage.
        history = [m for m in history if not isinstance(m, SystemMessage)]
        return self._sanitize_tool_pairs(history)

    def _decompose(self, state: AgentState) -> Dict[str, Any]:
        """Plan the independently actionable work identified by the router.

        Runs between the classifier and the agent-vs-orchestrator branch so the
        route decision (``_route_after_decompose``) can check independence.
        Atomic tasks and dependent sequences fall back to the normal agent.
        Writes ONLY the ``subtasks`` channel (no ``messages`` key) so the agent's
        conversation history stays pristine if the turn falls back to ``agent``.
        """
        messages = state["messages"]
        query = self._last_human_query(messages)
        if not query:
            return {"subtasks": []}
        # The planner builds a bounded view of this history; workers keep the originals.
        history = self._prior_history(messages)
        orchestrator_prompt = get_orchestrator_prompt()
        orchestrator_prompt += self._external_tools_prompt_block()
        started = time.monotonic()
        subtasks = self._decompose_task(
            query, orchestrator_prompt, set(ROUTE_TOOLS.keys()), history=history
        )
        logger.info(
            "Task planning completed in %.2fs (%d subtasks)",
            time.monotonic() - started, len(subtasks), extra={"console": False},
        )
        return {"subtasks": subtasks}

    def _orchestrate(self, state: AgentState) -> Dict[str, Any]:
        """Decompose the task into subtasks, run a worker per subtask, aggregate."""
        self._last_answer_route = None
        self._last_input_tokens = (
            None  # worker/aggregator prompts are not the parent context
        )
        # An orchestrated turn has no drain point — each subtask worker runs on its
        # own isolated context and the aggregator answers a fixed prompt — so stop
        # accepting mid-turn messages here. The UI then queues one as its own turn,
        # which is what would happen to it anyway, instead of promising this turn
        # will pick it up (anything already accepted is reclaimed at turn end).
        mid_turn.close(self)
        messages = state["messages"]
        # Extract user query (skip system prompt).
        query = self._last_human_query(messages)
        if not query:
            return {"messages": [AIMessage(content="No query found.")]}

        # The REAL prior-conversation messages (empty on a first turn), threaded
        # into BOTH the decomposer and every worker so a context-dependent
        # follow-up ("write the issue to a file") resolves its references against
        # the same conversation the main agent sees, instead of fabricating.
        history = self._prior_history(messages)

        # Step 1: reuse the subtasks the ``decompose`` node already produced. A
        # direct caller (tests, or any path that reaches _orchestrate without the
        # graph's decompose node) leaves the channel unset — decompose here so
        # those callers stay backward-compatible.
        subtasks = state.get("subtasks")
        if not subtasks:
            orchestrator_prompt = get_orchestrator_prompt()
            orchestrator_prompt += self._external_tools_prompt_block()
            logger.debug("Orchestrator: decomposing task")
            subtasks = self._decompose_task(
                query, orchestrator_prompt, set(ROUTE_TOOLS.keys()), history=history
            )
        logger.debug(f"Orchestrator: {len(subtasks)} subtasks")

        # Step 2: execute subtasks, scheduling by their ``depends_on`` graph —
        # independent subtasks run concurrently (bounded pool), dependents wait.
        self._orchestration_journal = {}
        try:
            results_by_index = self._run_subtasks_scheduled(subtasks, history)
        except BaseException:
            self._retain_orchestration(state)
            raise
        worker_results = [results_by_index[i] for i in range(len(subtasks))]

        # Collect all intermediate worker messages for conversation saving.
        all_worker_messages: List[BaseMessage] = []
        for wr in worker_results:
            all_worker_messages.extend(wr.get("messages", []))
        work_review = getattr(self, "_work_review", None)
        if work_review is not None:
            all_worker_messages.extend(work_review.wave_notes)

        # Step 3: aggregate.
        if len(subtasks) == 1:
            # Single subtask: its result IS the answer — no aggregator call.
            final_content = worker_results[0]["result"]
        else:
            print(
                "\n\033[90m[Synthesizing results...]\033[0m",
                flush=True,
            )
            try:
                final_content = self._aggregate_results(
                    query, worker_results, get_aggregator_prompt()
                )
            except Exception as e:
                # If synthesis fails, fall back to concatenating the per-step
                # results so the user still gets the work that was done.
                logger.error(f"Aggregation failed: {e}; concatenating results")
                self._stop_spinner()
                final_content = "\n\n".join(
                    f"### {r['task']}\n{r['result']}" for r in worker_results
                )
            except BaseException:
                self._retain_orchestration(state)
                raise

        return {"messages": all_worker_messages + [AIMessage(content=final_content)]}

    def _retain_orchestration(self, state):
        """Publish completed worker evidence even if the scheduling node never returns."""
        recovered = list(state["messages"])
        for _, entry in sorted(getattr(self, "_orchestration_journal", {}).items()):
            recovered.extend(entry.get("messages", [])[entry.get("seed", 0) :])
        self._interrupted_node_state = {**state, "messages": recovered}

    def _run_subtasks_scheduled(
        self,
        subtasks: List[Dict[str, Any]],
        history: Optional[List[BaseMessage]] = None,
    ) -> Dict[int, dict]:
        """Run subtasks respecting their ``depends_on`` graph.

        Repeatedly runs every not-yet-done subtask whose dependencies are all
        complete as one **concurrent wave** (bounded by ``SUBAGENT_MAX_CONCURRENCY``
        — the same pool the parallel sub-agents use), then feeds completed results
        into the dependents. A subtask with no deps runs in the first wave; a chain
        ``0 -> 1 -> 2`` runs strictly sequentially; two independent subtasks run
        together. Deadlock guard: if a wave would be empty while work remains (a
        dependency cycle survived sanitization, or all remaining deps failed), the
        remaining subtasks are forced to run so orchestration always completes.
        Returns ``{index: result_dict}``."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        total = len(subtasks)
        results: Dict[int, dict] = {}
        max_workers = getattr(self, "_max_subagent_concurrency", 1)
        remaining = set(range(total))
        review_history = list(history) if history is not None else None

        descriptions = [str(s.get("description", "")) for s in subtasks]

        # A live checklist (pinned UI) is the whole plan in ONE block whose rows
        # tick as work lands. Without one — the plain off-TTY loop has no transient
        # region — the block is re-printed per wave and each completion adds its
        # own line, because a printed block is frozen the moment it lands.
        steps = getattr(self, "steps_sink", None) if self.verbose else None
        if steps is not None:
            steps.start(descriptions)

        try:
            while remaining:
                if self._cancelled():
                    raise KeyboardInterrupt
                ready = [
                    i
                    for i in sorted(remaining)
                    if all(d in results for d in subtasks[i].get("depends_on", []))
                ]
                if not ready:  # broken/cyclic deps — force the rest so we never hang
                    ready = sorted(remaining)

                if steps is not None:
                    steps.set_running(ready)
                else:
                    # One checklist per WAVE, printed from this (single) scheduling
                    # thread: a parallel wave's workers run on pool threads, where
                    # interleaved prints would shred the block.
                    self._print_step_list(
                        descriptions, running=set(ready), done=set(results)
                    )

                # A PRINTED wave of several steps can't show progress through its
                # block (printed before any of them started), so each completion
                # ticks its own line; a lone step needs none — the next block, or
                # the closing one, marks it done a moment later. The live checklist
                # ticks the rows themselves, so it emits no extra line.
                tick = steps is None and len(ready) > 1

                if len(ready) == 1 or max_workers <= 1:
                    # Inline workers keep the caller's approval channel and any
                    # inherited headless/spawn restrictions. Foreground workers
                    # can prompt. Keep a spinner up while the quiet worker runs,
                    # without this the UI looks finished while the step is still going.
                    for i in ready:
                        if self._cancelled():
                            raise KeyboardInterrupt
                        desc = subtasks[i].get("description", "")
                        label = desc[:40] + ("…" if len(desc) > 40 else "")
                        if steps is not None:
                            # Sequential: only one of the wave is really running.
                            steps.set_running([i])
                        self._start_spinner(f"step {i + 1}/{total}: {label}")
                        try:
                            results[i] = self._run_subtask(
                                i, subtasks, results, review_history
                            )
                        finally:
                            self._stop_spinner()
                        if steps is not None:
                            steps.mark_done(i)
                        if tick:
                            self._print_step_done(descriptions, i, len(results), total)
                else:
                    self._start_spinner(self._wave_label(len(ready)))

                    # Parallel-wave workers run HEADLESS: several run at once on pool
                    # threads, and stacking interactive confirmation prompts on one
                    # terminal is unworkable — so an untrusted destructive tool
                    # auto-denies (same safety rule as background sub-agents), while a
                    # category the user already trusted this session still proceeds.
                    def _run_headless(idx):
                        self._set_headless(True)
                        try:
                            return idx, self._run_subtask(
                                idx, subtasks, results, review_history
                            )
                        finally:
                            self._set_headless(False)

                    try:
                        with ThreadPoolExecutor(
                            max_workers=min(max_workers, len(ready))
                        ) as pool:
                            # as_completed, not map: a tick must belong to the step
                            # that ACTUALLY finished, and map yields in submission
                            # order — so a late first step would hold every later
                            # one's line back until it lands.
                            futures = [pool.submit(_run_headless, i) for i in ready]
                            left = len(futures)
                            for future in as_completed(futures):
                                i, res = future.result()
                                results[i] = res
                                if steps is not None:
                                    steps.mark_done(i)
                                left -= 1
                                if tick:
                                    # Printing stops the spinner; bring it back for
                                    # whatever is still running.
                                    self._print_step_done(
                                        descriptions, i, len(results), total
                                    )
                                    if left:
                                        self._start_spinner(self._wave_label(left))
                    finally:
                        self._stop_spinner()
                remaining -= set(ready)
                work_review = getattr(self, "_work_review", None)
                if work_review is not None and remaining:
                    completed_messages = [
                        message
                        for i in ready
                        for message in results[i].get("messages", [])
                    ]
                    notes = work_review.after_batch(
                        list(review_history or []) + completed_messages,
                        wave=True,
                    )
                    if notes:
                        if review_history is None:
                            review_history = []
                        review_history.extend(notes)
        finally:
            # Hand the pinned region back even on a cancel or a failed step, else
            # the checklist stays above the prompt for the rest of the session.
            if steps is not None:
                steps.stop()

        # Closing state, and the plan's only permanent record when it ran live:
        # every printed block so far showed its wave still executing, so without
        # this the checklist ends on the last wave's green rows — a finished plan
        # that reads as stuck at N-1/N (or at 0/N, when one wave held it all).
        self._print_step_list(descriptions, running=(), done=set(results))
        return results

    @staticmethod
    def _wave_label(count: int) -> str:
        """Spinner label for a wave with ``count`` steps still running."""
        return f"{count} step{'s' if count != 1 else ''} running…"

    def _print_step_list(self, descriptions, running=(), done=()) -> None:
        """Print the multi-step checklist. SCHEDULING THREAD ONLY.

        Workers run on pool threads, where interleaved prints would shred the
        block; keep every call to this on the one thread that schedules waves.
        """
        if not self.verbose or not descriptions:
            return
        self._stop_spinner()
        print(
            "\n" + turn_view.render_step_list(descriptions, running=running, done=done),
            flush=True,
        )

    def _print_step_done(self, descriptions, index: int, done: int, total: int) -> None:
        """Tick one finished step of a multi-step wave. SCHEDULING THREAD ONLY."""
        if not self.verbose or not (0 <= index < len(descriptions)):
            return
        self._stop_spinner()
        print(
            turn_view.render_step_done(descriptions[index], done, total),
            flush=True,
        )

    def _run_subtask(
        self,
        i: int,
        subtasks: List[Dict[str, Any]],
        done: Dict[int, dict],
        history: Optional[List[BaseMessage]] = None,
    ) -> dict:
        """Run one orchestrator subtask and return its result dict.

        Binds the subtask's category tools, prepends the results of the subtasks
        it ``depends_on`` (only those — not every prior step), passes the real
        prior-conversation ``history`` to the worker loop (so a context-dependent
        subtask like "write the issue to a file" resolves its references), and
        runs the loop ``quiet`` (silent, concurrency-safe) so a parallel wave
        doesn't interleave output. A failure
        is captured, never aborting the wave."""
        desc = subtasks[i]["description"]
        category = subtasks[i]["category"]
        deps = subtasks[i].get("depends_on", [])

        # Label for the agents panel. No per-step PRINT here: the scheduler prints
        # the whole checklist once per wave (this runs on a pool thread during a
        # parallel wave, where interleaved prints would shred the block).
        short_desc = desc[:70] + ("..." if len(desc) > 70 else "")

        # Route-specific tools, bound onto a CALLBACK-FREE model copy: workers run
        # quiet, so (like sub-agents) they must not fire the shared spinner's
        # callbacks — else a parallel wave's workers tear down the "N steps
        # running…" spinner and race each other. Rebind per-subtask off the
        # stripped base rather than reusing the callback-carrying route models.
        base = self._callback_free_model()
        if category == "full" or not self.tools_by_route:
            worker_tools = self.tools
        else:
            worker_tools = self.tools_by_route.get(category, self.tools)
        worker_model = self._bind_tools(base, worker_tools)

        # Prepend ONLY the results this subtask declared a dependency on (falls
        # back to all completed steps when it declared none but some ran first,
        # preserving the old "context from prior steps" behavior for linear plans).
        context_sources = deps if deps else sorted(done.keys())
        worker_prompt = desc
        if context_sources:
            context_parts = [
                f"[Completed: {done[d]['task']}]\n{done[d]['result']}"
                for d in context_sources
                if d in done
            ]
            if context_parts:
                worker_prompt = (
                    "Context from completed steps:\n"
                    + "\n\n".join(context_parts)
                    + f"\n\nCurrent task: {desc}"
                )

        # Live activity run for the agents panel (orchestrator path bypasses
        # _run_one_subagent, so open/close the run here).
        sink = self._activity.open_run(category, short_desc, "orchestrator")
        journal = {}
        owner = getattr(self, "_orchestration_journal", None)
        if owner is not None:
            owner[i] = journal
        try:
            # The real prior conversation (uncapped; only via this orchestrator
            # path) is inserted between the worker's system prompt and this
            # subtask, so a context-dependent subtask resolves its references.
            with execution_context.fork(self):
                result, worker_msgs = self._run_worker_loop(
                    worker_model,
                    worker_tools,
                    worker_prompt,
                    quiet=True,
                    history=history,
                    activity=sink,
                    journal=journal,
                )
            sink.finish_ok(result)
        except KeyboardInterrupt:
            sink.finish("stopped")
            raise
        except Exception as e:
            logger.error(f"Worker for subtask {i + 1} failed: {e}")
            result = f"(This step could not be completed: {e})"
            worker_msgs = journal.get("messages", [])[journal.get("seed", 0) :]
            worker_msgs.append(AIMessage(content=result))
            sink.finish("failed")
        finally:
            # Backstop for a cancel (KeyboardInterrupt is BaseException, not
            # caught above) so a stopped subtask isn't shown "running" forever.
            sink.finish_if_running("failed")
        return {
            "task": desc,
            "category": category,
            "result": result,
            "messages": worker_msgs,
        }

    def _external_tools_prompt_block(self) -> str:
        """Prompt fragment listing external MCP tools for the decomposer.

        The orchestrator prompt only knows built-in categories, so external tools
        are listed here with an instruction to route subtasks needing them to
        'full'. Empty string when there are none.
        """
        if not self.external_tools:
            return ""

        lines = []
        for t in self.external_tools:
            desc = (t.description or "").strip().replace("\n", " ")
            if len(desc) > 120:
                desc = desc[:117] + "..."
            lines.append(f'  - "{t.name}": {desc}' if desc else f'  - "{t.name}"')
        tools_list = "\n".join(lines)
        return (
            "\n\n  <external_tools>\n"
            '  These additional tools are available via category "full" '
            "(which binds every tool):\n"
            f"{tools_list}\n"
            "  For any subtask that needs one of these tools, set its category "
            'to "full".\n'
            "  </external_tools>"
        )

    def _decompose_task(
        self,
        query: str,
        orchestrator_prompt: str,
        valid_categories: set,
        history: Optional[List[BaseMessage]] = None,
    ) -> List[Dict[str, Any]]:
        """Call the LLM to decompose a task into subtask dicts.

        ``history`` (the real prior conversation) is inserted between the
        orchestrator system prompt and the query so the decomposer can split a
        context-dependent request against the same conversation the main agent
        sees. None (the default) keeps the old system-prompt+query shape.

        This call binds NO tools, so any tool_use/tool_result block in ``history``
        has no matching schema — Bedrock Converse then warns and rewrites them
        (leaking a RuntimeWarning into the TUI) and a strict provider can 400. The
        decomposer only needs to know what ran, so tool blocks are flattened to
        text first.
        """
        messages: list[BaseMessage] = [SystemMessage(content=orchestrator_prompt)]
        if history:
            messages.extend(message_sanitizer.planning_history(history))
        messages.append(HumanMessage(content=query))

        # Decomposition is a short structured call, so it may warrant a different
        # model than the answer — a cheaper one, or a stronger one (a bad split
        # wastes the whole task). None (nothing configured for the area) means the
        # main model, which is what `_non_reasoning` already resolves it to.
        base = self.orchestrator_model

        # Reasoning off so the JSON subtask list lands in response.content
        # (reasoning models otherwise leave content empty and parsing fails), and
        # callbacks suppressed so this internal call doesn't drive the spinner.
        # On a twin both are just fields on a throwaway object; the in-place
        # fallback has to save and restore them on the shared model.
        aux = self._non_reasoning(base)
        if aux is not None:
            aux.callbacks = None
            try:
                response = self._aux_invoke(aux, messages, "Task decomposition")
                return parse_subtasks(response.content, query, valid_categories)
            except Exception as e:
                # A failed decomposition shouldn't crash the turn: fall back to
                # treating the whole query as a single 'full' subtask.
                logger.warning(f"Task decomposition failed: {e}; using single subtask")
                return [{"description": query, "category": "full"}]

        # Untwinnable: mutate in place, on the model actually being invoked.
        base = base or self.model
        saved_callbacks = getattr(base, "callbacks", None)
        saved_reasoning = None
        try:
            base.callbacks = None
            saved_reasoning = self._disable_reasoning(base)
            response = self._aux_invoke(base, messages, "Task decomposition")
            return parse_subtasks(response.content, query, valid_categories)
        except Exception as e:
            logger.warning(f"Task decomposition failed: {e}; using single subtask")
            return [{"description": query, "category": "full"}]
        finally:
            if saved_reasoning is not None:
                self._restore_reasoning(saved_reasoning, base)
            base.callbacks = saved_callbacks

    def _run_worker_loop(
        self,
        worker_model,
        worker_tools: List[BaseTool],
        prompt: str,
        max_iterations: int = 10,
        system_prompt: Optional[str] = None,
        quiet: bool = False,
        progress: Optional[Callable[[str], None]] = None,
        history: Optional[List[BaseMessage]] = None,
        activity: Optional[ActivitySink] = None,
        journal: Optional[dict] = None,
    ) -> tuple:
        """Run a worker agent loop until completion.

        Runs a self-contained model↔tool loop on its OWN local message list (never
        ``self._messages``), so its context is isolated from the parent turn.
        ``system_prompt`` overrides the parent's (used by spawned sub-agents, which
        carry their type's own prompt); defaults to ``self.system_prompt``.

        ``quiet=True`` (spawned sub-agents) still **streams** the model call — so
        it keeps the stalled-stream idle-timeout + network retry (a sub-agent whose
        socket dies on sleep must not hang) — but **suppresses all display** and
        touches no shared display state (via ``_stream_once_quiet``): no reasoning/
        tool markers, no ``print``, no shared ``_code_formatter``/spinner. So the
        sub-agent's trace stays out of the terminal (display isolation) AND it is
        safe to run several concurrently. Which streams sub-agent calls under
        the hood and merely drops the delta events. ``progress(label)`` is an optional
        callback invoked per tool call so a caller can drive a live "N tool calls…" line.

        Returns ``(final_text, worker_messages)`` where ``worker_messages`` holds
        the intermediate AI/Tool messages for saving.
        """
        worker_messages: List[BaseMessage] = []
        sys_prompt = system_prompt if system_prompt is not None else self.system_prompt
        if sys_prompt:
            worker_messages.append(self._system_message(sys_prompt))
        # Real prior-conversation messages (uncapped; passed ONLY by the
        # orchestrator via _run_subtask — spawn/resume sub-agents pass None, so
        # their context isolation is preserved) sit BETWEEN the system prompt and
        # this worker's own turn, so a context-dependent subtask resolves its
        # references. Everything up to here is injected CONTEXT, not this worker's
        # output: `_seed_len` marks the boundary so it's excluded from `saveable`
        # (else the whole prior conversation would be re-appended, once per
        # worker, into the saved history). When history is None/empty and a
        # system prompt is present this is byte-equivalent to the old behavior.
        if history:
            worker_messages.extend(history)
        _seed_len = len(worker_messages)
        worker_messages.append(HumanMessage(content=prompt))
        if journal is not None:
            journal.update(messages=worker_messages, seed=_seed_len)

        # A quiet sub-agent must NOT pass the parent's callbacks: those drive the
        # shared spinner (on_llm_new_token/on_tool_start → spinner.stop), so a
        # quiet stream would tear down the batch's "N running…" toolbar and race
        # sibling sub-agents. Empty config keeps the sub-agent's stream silent.
        config = (
            {} if quiet else ({"callbacks": self.callbacks} if self.callbacks else {})
        )
        tool_calls_made = 0
        progress_ledger = task_continuation.ProgressLedger()
        progress_start = _seed_len
        worker_task = task_continuation.TaskContext(prompt)
        file_refs = task_continuation.WorkerFileReferences(prompt)
        worker_guard = tool_progress.ToolProgressGuard()
        compacted_context = None
        overflow_retried = False

        def request_messages():
            if compacted_context is None:
                return list(worker_messages)
            prefix, consumed = compacted_context
            return list(prefix) + worker_messages[consumed:]

        def outgoing_messages():
            messages = request_messages()
            if getattr(self, "_auto_continue_tasks", False):
                messages = worker_task.restore_reads(worker_task.apply(messages))
                if iteration and iteration % max(1, max_iterations) == 0:
                    messages = [*messages, HumanMessage(
                        content="Continue the original assignment. Reuse completed reads and "
                        "copy any required identifiers directly from tool results. "
                        "Finish any remaining operations before returning your report.",
                        additional_kwargs={"mnemoai_control": True},
                    )]
            return file_refs.present(task_continuation.compact_read_repetitions(messages))

        def compact_worker_context(force):
            try:
                fresh = task_continuation.compact_worker(
                    getattr(self, "_worker_compact_provider", None),
                    request_messages(),
                    force=force,
                    cancelled=lambda: self._cancelled()
                    or (activity is not None and activity.is_cancelled()),
                    timeout=getattr(self, "_stream_first_token_timeout", 600) or 600,
                )
                if fresh is not None:
                    worker_task.remember_reads(worker_messages[_seed_len:])
                return fresh
            except KeyboardInterrupt:
                if (
                    activity is not None
                    and activity.is_cancelled()
                    and not self._cancelled()
                ):
                    return None  # the worker's stop must not cancel its parent
                raise
            except Exception:
                logger.debug("Worker compaction unavailable", exc_info=True)
                return None

        for iteration in count():
            review_budget = supervised_turn.budget_for(self)
            if iteration and iteration % max(1, max_iterations) == 0:
                progress_ledger.observe(worker_messages[progress_start:])
                progress_start = len(worker_messages)
                if (
                    not getattr(self, "_auto_continue_tasks", False)
                    or review_budget is not None
                    or not progress_ledger.take_progress()
                ):
                    break
                fresh = compact_worker_context(False)
                if fresh is not None:
                    compacted_context = (fresh, len(worker_messages))
            if max_iterations <= 0:
                break
            if review_budget is not None:
                review_budget.take_step()
            # Cooperative cancel: either the whole turn was cancelled (Esc/Ctrl+C
            # → global _cancel_event) OR this specific agent was stopped from the
            # panel (x / stop-all → its per-run cancel Event). Sub-agents run on
            # pool/daemon threads the injected KeyboardInterrupt can't reach, so
            # they must poll — else a stopped agent keeps looping (tools climbing,
            # timer ticking) after the UI said it stopped.
            if self._cancelled() or (activity is not None and activity.is_cancelled()):
                if not quiet:
                    self._stop_spinner()
                saveable = worker_messages[_seed_len:]
                partial = self._last_visible_from(worker_messages)
                return (partial or "(cancelled)", saveable)

            if not quiet:
                self._start_spinner()

            try:
                # Both stream (so quiet sub-agents keep the idle-timeout + network
                # retry); quiet just suppresses display + touches no shared state
                # (streams, drops deltas), making it concurrency-safe.
                stream_options = {"model": worker_model, "quiet": quiet}
                if activity is not None:
                    stream_options["stop_requested"] = activity.is_cancelled
                response, _ = self._stream_response(
                    outgoing_messages(), config, **stream_options
                )
                if (
                    response is not None and not response.tool_calls and quiet
                    and getattr(self, "_auto_continue_tasks", False)
                    and review_budget is None and iteration >= max_iterations
                    and any(isinstance(m, ToolMessage) for m in worker_messages[_seed_len:])
                ):
                    # Crossing a worker checkpoint does not establish completion.
                    # Let the worker test its draft against its original stopping
                    # condition, with the actual tool evidence still in context.
                    self._record_usage(response, model=worker_model)
                    verify = HumanMessage(content=(
                        "Check your tentative report against this assignment:\n" + prompt
                        + "\nCompare the most recent tool result with the requested stopping "
                        "condition. If it points to remaining work, use the permitted tool "
                        "now. Copy identifiers exactly from the result. If the condition "
                        "has been met, return the complete report. Explain any genuine blocker."
                    ), additional_kwargs={"mnemoai_control": True})
                    response, _ = self._stream_response(
                        [*outgoing_messages(), response, verify], config, **stream_options
                    )
            except KeyboardInterrupt:
                if (
                    activity is not None
                    and activity.is_cancelled()
                    and not self._cancelled()
                ):
                    # Stopping one worker must not interrupt its parent turn.
                    if not quiet:
                        self._stop_spinner()
                    partial = self._last_visible_from(worker_messages)
                    note = "(Worker stopped; preceding results are partial.)"
                    return (
                        f"{partial}\n\n{note}" if partial else note,
                        worker_messages[_seed_len:],
                    )
                raise
            except _ContextOverflow as overflow:
                if (
                    getattr(self, "_auto_continue_tasks", False)
                    and review_budget is None
                    and not overflow_retried
                ):
                    fresh = compact_worker_context(True)
                    if fresh is not None:
                        compacted_context = (fresh, len(worker_messages))
                        overflow_retried = True
                        continue
                    if activity is not None and activity.is_cancelled():
                        partial = self._last_visible_from(worker_messages)
                        return (partial or "(cancelled)", worker_messages[_seed_len:])
                # A worker's own history overflowed. Workers run on a local
                # message list (not self._messages), so end this worker with
                # what it has rather than crash the orchestration.
                logger.warning(f"Worker context overflow: {overflow}; ending worker")
                if not quiet:
                    self._stop_spinner()
                saveable = worker_messages[_seed_len:]  # exclude system + history
                partial = self._last_visible_from(worker_messages)
                return (
                    task_continuation.IncompleteResult(
                        (partial + "\n\n" if partial else "")
                        + "This subtask exceeded the context window before completing."
                    ),
                    saveable,
                )

            if response is None:
                self._record_usage(None, model=worker_model)
                if review_budget is not None:
                    raise ReviewStopped(
                        "Sub-agent returned no usable response within supervision"
                    )
                # Fallback invoke bypasses _stream_response, so scrub here too.
                response = self._invoke_accounted(
                    worker_model,
                    self._strip_malformed_reasoning(outgoing_messages()),
                    config=config,
                )
            else:
                # Private worker usage must never replace the parent's context size.
                self._record_usage(response, model=worker_model)

            overflow_retried = False
            if isinstance(response, AIMessage) and response.tool_calls:
                response = file_refs.resolve(response)
            worker_messages.append(response)

            # No tool calls → worker is done.
            if not isinstance(response, AIMessage) or not response.tool_calls:
                visible = self._extract_visible(response.content)
                # Reasoning-only/empty turn: salvage a visible reply so the
                # orchestrator doesn't surface a blank answer. (Quiet sub-agents
                # use a silent — streamed, no-display — re-ask.)
                if not visible:
                    if quiet:
                        visible = self._salvage_empty_worker_quiet(
                            worker_messages, worker_model
                        )
                    else:
                        visible = self._salvage_empty_worker_turn(
                            worker_messages, config, worker_model
                        )
                if not quiet:
                    self._stop_spinner()
                saveable = worker_messages[_seed_len:]  # exclude system + history
                return visible or str(response.content), saveable

            if not quiet:
                self._stop_spinner()
                if self.verbose:
                    for tc in response.tool_calls:
                        self._print_tool_marker(tc)
            else:
                tool_calls_made += len(response.tool_calls)
                if progress is not None:
                    progress(
                        f"{tool_calls_made} tool call"
                        f"{'s' if tool_calls_made != 1 else ''}…"
                    )
            # The SAME loop the main graph runs (gates included) — a sub-agent must
            # not be a way around the confirmation gate. A worker runs any spawn
            # inline, so no batched spawn_results here.
            self._run_tool_calls(
                response.tool_calls,
                worker_tools,
                worker_messages,
                quiet=quiet,
                activity=activity,
                log_label="Worker tool",
                strict_tools=True,
                guard=worker_guard,
            )
            worker_task.tool_round()
            if worker_guard.exhausted:
                break

        if not quiet:
            self._stop_spinner()
        saveable = worker_messages[_seed_len:]  # exclude system + injected history
        # Salvage the last visible output and flag the step as truncated.
        partial = self._last_visible_from(worker_messages)
        truncated_note = (
            worker_guard.stopped_message()
            if worker_guard.exhausted
            else (
                f"(Step stopped after {max_iterations} tool iterations without "
                "finishing.)"
            )
        )
        result = task_continuation.IncompleteResult(
            f"{partial}\n\n{truncated_note}" if partial else truncated_note
        )
        return result, saveable

    def _salvage_empty_worker_turn(
        self, worker_messages: List[BaseMessage], config: dict, worker_model
    ) -> str:
        """Recover a visible answer when a worker turn produced none.

        Mirrors :meth:`_call_model`'s guarantee: retry once with reasoning
        disabled (streamed), else print and return a visible fallback. The
        recovered message is appended to ``worker_messages``. Never returns empty.
        """
        logger.debug("Worker produced no visible content; salvaging.")
        retry_messages = list(worker_messages) + [
            HumanMessage(
                content=(
                    "You provided reasoning but no visible response. "
                    "Please provide your answer."
                )
            )
        ]
        self._start_spinner()
        # Disable reasoning on the model we're about to CALL. Mutating self.model
        # here reached a different object entirely — on the scalar-attribute
        # providers the retry then ran with reasoning still on, i.e. the exact
        # failure it exists to fix, while corrupting the shared model.
        retry_model = self._non_reasoning(worker_model)
        saved = None if retry_model is not None else self._disable_reasoning()
        try:
            retry_response, _ = self._stream_response(
                retry_messages,
                config,
                print_reasoning=False,
                model=retry_model or worker_model,
                mark_answer=True,
            )
            self._record_usage(retry_response, model=retry_model or worker_model)
        except _ContextOverflow:
            retry_response = None  # fall through to the fallback message below
        finally:
            if saved is not None:
                self._restore_reasoning(saved)

        if retry_response is not None:
            visible = self._extract_visible(retry_response.content)
            if visible:
                worker_messages.append(retry_response)
                return visible

        # Still nothing usable: surface a fallback (never a silent turn). No
        # ad-hoc print — the fallback becomes the worker's result and, via the
        # orchestrator, the turn's AIMessage, which the central net (invoke() →
        # _emit_answer) renders exactly once; printing here too would double it.
        fallback = (
            "I wasn't able to produce a response for that. "
            "Could you rephrase or give me a bit more detail?"
        )
        self._stop_spinner()
        worker_messages.append(AIMessage(content=fallback))
        return fallback

    def _salvage_empty_worker_quiet(
        self, worker_messages: List[BaseMessage], worker_model
    ) -> str:
        """Recover a visible answer for a quiet sub-agent whose turn was reasoning-
        only — a single silent (streamed, no-display) re-ask. Never returns empty."""
        retry_messages = list(worker_messages) + [
            HumanMessage(
                content=(
                    "You provided reasoning but no visible response. "
                    "Please provide your answer."
                )
            )
        ]
        # A twin, not a mutation: this runs on a pool/daemon thread, so touching
        # the shared self.model would reach into whatever the main turn is doing.
        retry_model = self._non_reasoning(worker_model)
        saved = None if retry_model is not None else self._disable_reasoning()
        try:
            retry_response, _ = self._stream_response(
                retry_messages, {}, model=retry_model or worker_model, quiet=True
            )
            self._record_usage(retry_response, model=retry_model or worker_model)
        except Exception:
            retry_response = None
        finally:
            if saved is not None:
                self._restore_reasoning(saved)

        if retry_response is not None:
            visible = self._extract_visible(retry_response.content)
            if visible:
                worker_messages.append(retry_response)
                return visible
        fallback = "(The sub-agent did not produce a usable response.)"
        worker_messages.append(AIMessage(content=fallback))
        return fallback

    def _aggregate_results(
        self,
        original_query: str,
        worker_results: List[Dict[str, Any]],
        aggregator_prompt: str,
    ) -> str:
        """Aggregate worker results into a final response via the LLM."""
        results_text = "\n\n".join(
            f"## Subtask: {r['task']}\n{r['result']}" for r in worker_results
        )

        messages = [
            SystemMessage(content=aggregator_prompt),
            HumanMessage(
                content=(
                    f"Original request: {original_query}\n\n"
                    f"Completed subtask results:\n\n{results_text}"
                )
            ),
        ]

        config = {"callbacks": self.callbacks} if self.callbacks else {}

        self._start_spinner()
        try:
            response, _ = self._stream_response(messages, config, mark_answer=True)
            if response is None:
                self._record_usage(None)
        except _ContextOverflow:
            # Aggregation prompt overflowed; force-compact and let the retry (or
            # the None-fallback invoke below) run on the shrunken prompt.
            rebuilt = self._compact_and_rebuild(messages)
            response = None
            if rebuilt is not None:
                messages = rebuilt
                try:
                    response, _ = self._stream_response(
                        messages, config, mark_answer=True
                    )
                    if response is None:
                        self._record_usage(None)
                except _ContextOverflow:
                    response = None

        if response is None:
            # Fallback invoke bypasses _stream_response's reasoning scrub.
            response = self._invoke_accounted(
                self.model, self._strip_malformed_reasoning(messages), config=config
            )
        else:
            self._record_usage(response)

        self._stop_spinner()
        return self._extract_visible(response.content) or str(response.content)

    def _effective_route(self, state: AgentState) -> Optional[str]:
        """The route to bind tools for, honoring plan-execution override.

        After a plan is approved, execution may call any tool, so we ignore the
        per-turn classifier and bind the full toolset — otherwise an approved
        implementation plan re-classified as a read-only route (e.g. a docs
        question) would find `file_edit`/`fs_write`/`execute_bash` unbound.
        """
        if getattr(self, "_execute_plan_route", False):
            return "full"
        route = state.get("route")
        return "full" if route == "parallel" else route

    def _get_route_model(self, state: AgentState):
        """The model binding for the current route (falls back to all tools)."""
        if self._greeting_only():
            return self.model
        route = self._effective_route(state)
        if route and self.models_by_route:
            return self.models_by_route.get(route, self.model_with_tools)
        return self.model_with_tools

    def _get_route_tools(self, state: AgentState) -> List[BaseTool]:
        """The tool list for the current route (falls back to all tools)."""
        if self._greeting_only():
            return []
        route = self._effective_route(state)
        if route and self.tools_by_route:
            return self.tools_by_route.get(route, self.tools)
        return self.tools

    def _greeting_only(self):
        task = vars(self).get("_task_context")
        return bool(task and task.request and not task.guidance and
                    len(getattr(self, "_messages", ())) == 1
                    and not getattr(self, "_execute_plan_route", False)
                    and task_continuation.obvious_conversation(task.request))

    @staticmethod
    def _sanitize_tool_pairs(messages: List[BaseMessage]) -> List[BaseMessage]:
        """Delegates to :func:`message_sanitizer.sanitize_tool_pairs`."""
        return message_sanitizer.sanitize_tool_pairs(messages)

    @staticmethod
    def _strip_malformed_reasoning(messages: List[BaseMessage]) -> List[BaseMessage]:
        """Delegates to :func:`message_sanitizer.strip_malformed_reasoning` — the
        provider-agnostic egress guard against re-feeding an invalid reasoning
        block (thinking-only scrub, no tool-pair repair)."""
        return message_sanitizer.strip_malformed_reasoning(messages)

    def _capture_input_tokens(
        self, response: Any, *, record_usage: bool = True
    ) -> None:
        """Record the provider's exact prompt-token count from a response's
        ``usage_metadata`` (LangChain normalizes it across Anthropic/OpenAI/
        Bedrock). This is ground truth for the current context size — far more
        accurate than re-estimating — and drives the compaction decision.

        Also feeds the session usage totals (``/usage``). Note the two differ by
        design: ``_last_input_tokens`` is the LATEST prompt size (it's overwritten,
        and reset to None whenever history is rewritten), while the tracker
        ACCUMULATES every call for the whole session.
        """
        if record_usage:
            self._record_usage(response)
        input_tokens = None
        try:
            um = getattr(response, "usage_metadata", None) or {}
            it = um.get("input_tokens")
            if it is not None and int(it) > 0:
                input_tokens = int(it)
        except Exception:
            pass
        self._last_input_tokens = input_tokens
        budget = getattr(self, "_request_budget", None)
        if budget is not None:
            budget.observe(input_tokens)

    def _record_usage(self, response: Any, *, model=None) -> None:
        """Add one model call to the session usage totals (best-effort).

        Separate from :meth:`_capture_input_tokens` because the quiet paths
        (sub-agents, orchestrator workers) must count toward usage WITHOUT
        touching ``_last_input_tokens`` — their prompt is a private worker context,
        so letting it set the main conversation's "current context size" would
        corrupt the compaction trigger.
        """
        tracker = getattr(self, "usage", None)
        if tracker is None:
            return  # bare test stub built via __new__
        tracker.record(
            response,
            usage_tracker.model_name(
                model,
                getattr(self, "usage_model_name", "") or "",
            ),
        )

    def _invoke_accounted(self, model, messages, config=None, cancel_event=None):
        """Record exactly one non-streamed attempt, including failed requests."""
        record = usage_tracker.recorder(
            getattr(self, "usage", None),
            model,
            getattr(self, "usage_model_name", ""),
        )
        response = None
        attempted = False

        def invoke():
            nonlocal attempted
            attempted = True
            return model.invoke(messages, config=config or {})

        try:
            response = stream_policy.cancellable_call(invoke, cancel_event)
            return response
        finally:
            if attempted:
                record(response)

    def _record_file_activity(self, name: str, args: Dict[str, Any]) -> None:
        """Note the file a completed tool call touched (drives ``/files``, ``/why``).

        Called from the single tool chokepoint AFTER the call succeeded, so a
        refused or failed call leaves no trace. Best-effort, like ``_record_usage``.
        Both records are fed from here rather than per-caller, which is what makes
        them account for work nobody watched (a background sub-agent, a parallel
        wave) without either of them knowing such callers exist.
        """
        ledger = getattr(self, "files", None)
        if ledger is not None:  # None on a bare test stub built via __new__
            ledger.record_tool(name, args)

        provenance = getattr(self, "provenance", None)
        if provenance is None:
            return
        log = getattr(self, "session_log", None)
        provenance.record(
            name,
            args,
            turn=getattr(log, "next_turn", 0) if log is not None else 0,
            prompt=getattr(self, "_turn_prompt", "") or "",
            session=getattr(log, "session_id", "") if log is not None else "",
        )

    def _call_model(self, state: AgentState) -> Dict[str, Any]:
        """Call the model with the current state, streaming the response."""
        # Keep the last measured input size while waiting for the next response.
        # Clearing it here makes the footer jump to a conservative estimate.
        messages = list(state["messages"])

        # Swap in the compacted history if a compaction replaced it mid-turn.
        # Applied to the RAW state list — which is only ever appended to, so the
        # seed boundary still lines up — before sanitizing reorders anything.
        messages = self._apply_mid_turn_compaction(messages)

        # Repair orphaned tool call/result pairs — an orphan from earlier history
        # would make the provider reject every subsequent turn.
        messages = self._sanitize_tool_pairs(messages)

        if self.system_prompt and (
            not messages or not isinstance(messages[0], SystemMessage)
        ):
            messages = [self._system_message()] + messages

        config = {"callbacks": self.callbacks} if self.callbacks else {}

        # Spin while awaiting the first token (stopped once text/reasoning streams
        # or tools start). Started here so the gap after the last tool result
        # never shows a frozen terminal. Idempotent.
        self._start_spinner()

        active_model = self._get_route_model(state)
        budget = getattr(self, "_request_budget", None)
        task = getattr(self, "_task_context", None)
        research = None
        if (
            isinstance(task, task_continuation.TaskContext)
            and len(messages) > 2
            and getattr(self, "tools", None)
        ):
            from mnemoai.client.context.research_history import ResearchHistory

            profile = getattr(self.model, "profile", None) or {}
            if profile.get("tool_calling") is not False and any(
                t.name == "read_tool_result" and not getattr(t, "external_server", "")
                for t in self._get_route_tools(state)
            ):
                if task.research_history is None:
                    task.research_history = ResearchHistory()
                research = task.research_history

        def answer_history(history):
            return research.project(history) if research is not None else history

        def measure(request_budget, pending):
            assembled = subagent_runner.with_background_status(
                self, task_continuation.request_messages(self, self._strip_malformed_reasoning(pending))
            )
            return request_budget.measure(
                assembled, self._get_route_tools(state), bound_model=active_model,
                cancel_event=getattr(self, "_cancel_event", None),
            )

        messages = answer_history(messages)
        if budget is not None:
            previous_over_limit = budget.reported_over_limit()
            measured = measure(budget, messages)
            limit = budget.compaction_limit(measured)

            def still_over_budget():
                remaining = list(self._messages)
                if self.system_prompt:
                    remaining.insert(0, self._system_message())
                return budget.should_compact(measure(budget, answer_history(remaining)), limit)

            if (
                len(messages) > 2
                and (budget.should_compact(measured, limit) or
                     (not measured["native"] and previous_over_limit))
                and getattr(self, "_task_turn_log", None) is not None
                and supervised_turn.budget_for(self) is None
            ):
                messages = self._checkpoint_context(
                    state, self._task_turn_log, still_over_budget=still_over_budget
                )
                messages = answer_history(messages)
                measure(budget, messages)
            # Token estimates can exceed the provider's actual count. The
            # existing overflow handler handles an irreducible first input.
        try:
            response, had_reasoning = self._stream_response(
                messages, config, model=active_model, mark_answer=True
            )
        except _ContextOverflow as overflow:
            self._last_input_tokens = None
            if supervised_turn.budget_for(self) is not None:
                raise ReviewStopped(
                    "Correction exceeded the model context; compact before retrying"
                ) from overflow
            # The prompt exceeded the context window. Compact history and retry
            # ONCE on the shrunken prompt so the in-flight task continues instead
            # of dead-ending. If it still overflows (or nothing could be
            # compacted), surface a terminal message rather than loop.
            turn_log = getattr(self, "_task_turn_log", None)
            if turn_log is not None and callable(
                getattr(self, "_compact_provider", None)
            ):
                rebuilt = self._checkpoint_context(state, turn_log, force=True)
                if sum(len(str(m.content)) for m in rebuilt) >= sum(
                    len(str(m.content)) for m in messages
                ):
                    rebuilt = None
            else:
                rebuilt = self._compact_and_rebuild(messages)
            if rebuilt is None:
                self._last_turn_stopped = True
                logger.warning(f"Context overflow: {overflow}; could not compact")
                return {
                    "messages": [
                        AIMessage(
                            content=(
                                "The conversation grew past the model's context "
                                "window and I couldn't compact it further. Use "
                                "/clear to start fresh, or /compact <focus>."
                            )
                        )
                    ],
                    "thinking": None,
                }
            logger.warning(f"Context overflow: {overflow}; compacted and retrying")
            # Keep the compacted history for the REST of the turn, not just this
            # retry. The graph state is append-only, so without this the next
            # model call re-reads the pre-compaction prompt and overflows again —
            # by then there is nothing left to compact, so the turn dead-ends on
            # "couldn't compact it further" over a history that is already small.
            self._mid_turn_compaction = (rebuilt, getattr(self, "_turn_seed_len", 0))
            # Rebuild through the same substitution so the tool calls and results
            # this turn already produced survive the retry instead of being
            # dropped (the model would otherwise redo that work).
            messages = self._sanitize_tool_pairs(
                self._apply_mid_turn_compaction(list(state["messages"]))
            )
            messages = answer_history(messages)
            if budget is not None:
                measure(budget, messages)
            self._start_spinner()
            try:
                response, had_reasoning = self._stream_response(
                    messages, config, model=active_model, mark_answer=True
                )
            except _ContextOverflow as overflow2:
                self._last_turn_stopped = True
                logger.error(f"Context overflow persists after compaction: {overflow2}")
                self._stop_spinner()
                return {
                    "messages": [
                        AIMessage(
                            content=(
                                "The conversation is still too large after "
                                "compaction. Please use /clear to start fresh."
                            )
                        )
                    ],
                    "thinking": None,
                }
        except (KeyboardInterrupt, ReviewStopped):
            self._last_input_tokens = None
            raise  # user cancel — propagate so the turn rolls back cleanly
        except Exception as e:
            self._last_input_tokens = None
            # A stream error that survived the retry wrapper. Two families:
            #  - transient (dead/stalled connection, 5xx/overloaded) exhausted its
            #    abortable retries — e.g. the network is still down after a sleep;
            #  - a non-transient API error (the streaming call raised something the
            #    retry wrapper won't retry) — previously this was swallowed by a
            #    BLOCKING non-streaming invoke here, which couldn't be cancelled and
            #    wedged the turn (the reported bug). We no longer do that.
            # Either way, END the turn with a clear, non-crashing message: the
            # history is intact, so the user can just send again (a transient issue
            # then re-runs on a fresh connection). Tailor the wording per family.
            self._stop_spinner()
            if supervised_turn.budget_for(self) is not None:
                raise ReviewStopped(
                    f"Chat model correction failed ({type(e).__name__})"
                ) from e
            self._last_turn_stopped = True
            if isinstance(e, _StreamIdleTimeout) or self._is_transient_network_error(e):
                # The line names the CAUSE (the prose below can't — it's the turn's
                # answer); exc_info sends the trace to the log file, not the screen.
                logger.error(
                    f"Stream failed after retries (connection issue): {e}",
                    exc_info=True,
                )
                msg = (
                    "I lost the connection to the model and couldn't reconnect after "
                    "several retries (this can happen after the machine sleeps or the "
                    "network drops). Your conversation is intact — just send your "
                    "message again and I'll continue."
                )
                # A read timeout on a LARGE context is not a flaky network: the
                # first response byte simply takes longer than the per-request
                # ceiling (prefill + reasoning scale with prompt size), so every
                # retry re-pays the same doomed wait. Name the knob instead of
                # leaving the user to guess.
                if "read timed out" in str(e).lower():
                    msg += (
                        "\n\nIf this keeps happening on a long conversation, the "
                        "request is timing out before the model's first token "
                        "rather than dropping — raise LLM.REQUEST_TIMEOUT (or "
                        "/compact to shrink the prompt)."
                    )
            else:
                # A stream that closed empty says nothing about WHY; ask the same
                # question without streaming, where the provider does answer, and
                # report whichever error actually names the cause.
                probed = self._diagnose_empty_stream(active_model, messages, e)
                cause = probed if probed is not None else e
                logger.error(f"Model request failed: {cause}", exc_info=True)
                # NAME the recovery. "Can't recover automatically" is true and
                # useless on its own: the commands that resolve each class of
                # failure all exist and nothing pointed at any of them.
                msg = (
                    "The model request failed with an error I can't recover from "
                    "automatically. "
                ) + (
                    turn_failure.recovery_advice(cause)
                    or "Your conversation is intact — please try again."
                )
            return {"messages": [AIMessage(content=msg)], "thinking": None}

        self._last_answer_route = self._effective_route(state)
        if response is None:
            self._last_input_tokens = None
            self._record_usage(None)
            if supervised_turn.budget_for(self) is not None:
                raise ReviewStopped(
                    "Chat model returned no correction or counterevidence"
                )
            response = self._invoke_accounted(active_model, messages, config=config)
            self._capture_input_tokens(response, record_usage=False)
        else:
            self._capture_input_tokens(response)
        thinking = self._extract_thinking(response)
        visible = self._extract_visible(response.content)

        # Streaming chunks carry no response_metadata, so a token-truncated turn
        # is invisible while streaming. On an empty streamed turn, do one
        # authoritative non-streaming invoke to get definitive content + metadata.
        if not visible and not response.tool_calls:
            if supervised_turn.budget_for(self) is not None:
                raise ReviewStopped(
                    "Chat model returned no visible correction or counterevidence"
                )
            authoritative = self._invoke_accounted(
                active_model, messages, config=config
            )
            self._capture_input_tokens(authoritative, record_usage=False)
            if authoritative is not None:
                response = authoritative
                thinking = self._extract_thinking(response)
                visible = self._extract_visible(response.content)

        # Turn cut short by the output-token limit (reasoning + a partial answer
        # or tool call exceeded MAX_TOKENS), leaving no completed tool call. Checked
        # BEFORE the reasoning-retry. Instead of dead-ending (which forced the user
        # to type "continue"), AUTO-CONTINUE: feed the partial turn back and let the
        # model resume until it finishes or we hit the retry cap. Only when the turn
        # didn't already produce a tool call — a truncated-but-valid tool call flows
        # to the graph, which just executes it.
        if not response.tool_calls and self._was_truncated_by_tokens(response):
            if self._max_continue_retries > 0:
                continued = self._continue_truncated_turn(
                    messages, response, visible, thinking, active_model, config
                )
                if continued is not None:
                    return continued
            # Continuation disabled or it produced nothing usable. If we at least
            # have partial visible text, keep it; else surface an actionable hint.
            if not visible:
                logger.warning(
                    "Model response truncated by the output-token limit and could "
                    "not be auto-continued — increase MODEL_ID.MAX_TOKENS (reasoning "
                    "models need headroom to reason and answer)."
                )
                truncated = AIMessage(
                    content=(
                        "My response was cut off by the output-token limit before I "
                        "could finish, and I couldn't auto-continue. This model "
                        "reasons before replying, so it needs more room — increase "
                        "`MAX_TOKENS` (e.g. via /params or in config.yaml) and try "
                        "again."
                    )
                )
                if thinking:
                    truncated.additional_kwargs["reasoning_content"] = thinking
                # No ad-hoc print — the central net (invoke() → _emit_answer) renders
                # this returned AIMessage exactly once; printing here too would
                # double it (nothing streamed, so _answer_displayed is still False).
                self._stop_spinner()
                return {"messages": [truncated], "thinking": thinking}

        # Only reasoning, no visible content: retry once with reasoning disabled.
        if thinking and not visible and not response.tool_calls:
            if not response.additional_kwargs.get("reasoning_content"):
                response.additional_kwargs["reasoning_content"] = thinking

            logger.debug("Model produced only reasoning, retrying without thinking")

            if had_reasoning:
                print("", flush=True)
            self._start_spinner()

            retry_messages = messages + [
                response,
                HumanMessage(
                    content=(
                        "You provided reasoning but no visible response. "
                        "Please provide your answer."
                    )
                ),
            ]

            # `active_model` is the TOOL-BOUND model, not self.model — so the old
            # in-place disable never reached the object being invoked on the
            # scalar-attribute providers, and the retry re-ran with reasoning on.
            retry_model = self._non_reasoning(active_model)
            saved = None if retry_model is not None else self._disable_reasoning()
            try:
                retry_response, _ = self._stream_response(
                    retry_messages,
                    config,
                    print_reasoning=False,
                    model=retry_model or active_model,
                    mark_answer=True,
                )
                self._capture_input_tokens(retry_response)
            except _ContextOverflow:
                retry_response = None  # degrade: keep the reasoning-only response
            finally:
                if saved is not None:
                    self._restore_reasoning(saved)

            if retry_response is not None:
                retry_visible = self._extract_visible(retry_response.content)
                if retry_visible or retry_response.tool_calls:
                    if not retry_response.additional_kwargs.get("reasoning_content"):
                        retry_response.additional_kwargs["reasoning_content"] = thinking
                    return {"messages": [retry_response], "thinking": thinking}

            # Both attempts yielded nothing usable: surface a fallback (never silent).
            # No ad-hoc print here — the fallback flows back as the turn's AIMessage
            # and the central net (invoke() → _emit_answer) renders it exactly once,
            # with the ● marker; printing here too would double it (nothing streamed,
            # so _answer_displayed is still False).
            fallback = AIMessage(
                content=(
                    "I wasn't able to produce a response for that. "
                    "Could you rephrase or give me a bit more detail?"
                )
            )
            fallback.additional_kwargs["reasoning_content"] = thinking
            self._stop_spinner()
            return {"messages": [fallback], "thinking": thinking}

        return {"messages": [response], "thinking": thinking}

    def _continue_truncated_turn(
        self, messages, response, visible, thinking, active_model, config
    ) -> Optional[Dict[str, Any]]:
        """Auto-continue a turn cut off by the output-token limit.

        The model ran out of output budget mid-turn (typically reasoning + a
        partial answer). Feed the partial turn back with a short continuation
        instruction and re-stream, accumulating visible text, up to
        ``_max_continue_retries`` times — so the user never has to type
        "continue". Stops early when a turn finishes cleanly (not truncated) or
        emits a tool call (returned so the graph executes it).

        Returns the state dict to return from ``_call_model``, or None if nothing
        usable was produced (the caller then falls back to its message).
        """
        accumulated = visible or ""
        convo = list(messages)
        last_thinking = thinking

        for attempt in range(self._max_continue_retries):
            logger.debug(
                "Output-token truncation: auto-continuing (attempt %d/%d)",
                attempt + 1,
                self._max_continue_retries,
            )
            # Hand the partial assistant turn back, then ask it to keep going. The
            # nudge is phrased so the model resumes rather than restarts.
            convo = convo + [
                response,
                HumanMessage(
                    content=(
                        "Your previous response was cut off by the output length "
                        "limit. Continue exactly where you left off — do not repeat "
                        "what you already wrote."
                    )
                ),
            ]
            self._start_spinner()
            try:
                response, _ = self._stream_response(
                    convo, config, model=active_model, mark_answer=True
                )
            except _ContextOverflow:
                break  # the continuation prompt overflowed; give up gracefully

            if response is None:
                self._capture_input_tokens(None)
                break

            self._capture_input_tokens(response)
            last_thinking = self._extract_thinking(response) or last_thinking
            part = self._extract_visible(response.content)
            if part:
                accumulated = (accumulated + part) if accumulated else part

            # A tool call means the model is ready to act — let the graph run it.
            if response.tool_calls:
                if accumulated and not self._extract_visible(response.content):
                    # Preserve the text gathered so far alongside the tool call.
                    response.content = accumulated
                if last_thinking and not response.additional_kwargs.get(
                    "reasoning_content"
                ):
                    response.additional_kwargs["reasoning_content"] = last_thinking
                return {"messages": [response], "thinking": last_thinking}

            # Finished cleanly (not truncated again): return the assembled answer.
            if not self._was_truncated_by_tokens(response):
                if accumulated:
                    final = AIMessage(content=accumulated)
                    if last_thinking:
                        final.additional_kwargs["reasoning_content"] = last_thinking
                    return {"messages": [final], "thinking": last_thinking}
                return None
            # Still truncated → loop and continue again (budget permitting).

        # Retries exhausted while still truncated. Keep whatever we assembled.
        if accumulated:
            final = AIMessage(content=accumulated)
            if last_thinking:
                final.additional_kwargs["reasoning_content"] = last_thinking
            return {"messages": [final], "thinking": last_thinking}
        return None

    def _apply_mid_turn_compaction(self, messages: list) -> list:
        """Substitute the compacted history into a raw graph-state message list.

        A compaction mid-turn replaces ``self._messages``, but the graph's
        ``messages`` channel is ``operator.add`` — append-only — so the running
        turn keeps re-reading the history it was seeded with. Fixing only the
        retry prompt is not enough: the model call AFTER the next tool result
        overflows on the same prompt, and that second attempt finds nothing left
        to compact, so the turn dies telling the user to ``/clear`` a
        conversation whose live history is already tiny.

        No-op until a compaction actually happens; then it keeps everything the
        turn has appended since it started and puts the compacted history in
        front of it.
        """
        stash = getattr(self, "_mid_turn_compaction", None)
        if not stash:
            return messages
        compacted, seed = stash
        return list(compacted) + list(messages[seed:])

    def _compact_and_rebuild(self, current_messages: list) -> Optional[list]:
        """Force-compact history, then rebuild the model's message list from the
        compacted state so the current turn can be retried on a smaller prompt.

        Returns the new message list, or None if nothing could be compacted (so
        the caller stops instead of looping on an unshrinkable prompt).
        """
        compact = getattr(self, "_compact_provider", None)
        if compact is None:
            return None
        # Token count before/after tells us whether compaction actually helped;
        # if it couldn't shrink anything, retrying is pointless.
        before = len(self._messages)
        try:
            compact(force=True)
        except Exception as ce:
            logger.error(f"Forced compaction failed: {ce}")
            return None
        if len(self._messages) >= before:
            return None  # nothing summarized away — don't loop

        # Rebuild: fresh system prompt (now carrying the summary) + the compacted
        # history. sanitize_tool_pairs repairs any tool call/result orphaned by
        # the split so strict providers accept the retry.
        rebuilt = self._sanitize_tool_pairs(list(self._messages))
        if self.system_prompt:
            rebuilt = [self._system_message()] + rebuilt
        return rebuilt

    def _stream_response(
        self,
        messages: list,
        config: dict,
        print_reasoning: bool = True,
        model=None,
        mark_answer: bool = False,
        quiet: bool = False,
        stop_requested=None,
    ) -> tuple:
        """Stream a model response, handling spinner and output.

        Retries a completely empty turn (transient endpoint hiccup) up to
        ``_empty_response_retries`` times, AND re-runs the turn on a dead/stalled
        stream — an idle-timeout or transient network error (e.g. the socket died
        when the laptop slept) — with exponential backoff, so a wedged connection
        recovers on wake instead of hanging the worker. ``mark_answer`` prints a
        marker before the answer on user-facing turns. ``quiet`` streams silently
        (spawned sub-agents) — still idle-timeout/retry-protected, no display.
        Returns ``(response, had_reasoning)``.
        """
        active_model = model or self.model_with_tools
        record_discarded = usage_tracker.recorder(
            getattr(self, "usage", None),
            active_model,
            getattr(self, "usage_model_name", ""),
        )
        # Provider-agnostic egress guard: repair any invalid reasoning block before
        # it's re-fed (see message_sanitizer.strip_malformed_reasoning). This is
        # the single chokepoint for the streamed paths — main, quiet sub-agent,
        # salvage, continue-truncated, aggregate — so no path replays a block the
        # provider would reject (e.g. Anthropic's thinking.thinking: Field
        # required). Thinking-only: unlike sanitize_tool_pairs it does NOT drop
        # orphan tool pairs, which mid-continuation are legitimately in flight.
        messages = self._strip_malformed_reasoning(messages)
        attempts = getattr(self, "_empty_response_retries", 0) + 1
        for attempt in range(attempts):
            if self._cancelled() or (stop_requested is not None and stop_requested()):
                raise KeyboardInterrupt("sub-agent stopped before stream retry")
            try:
                request_messages = (
                    subagent_runner.with_background_status(
                        self,
                        task_continuation.request_messages(self, messages),
                    )
                    if mark_answer and not quiet
                    else messages
                )
                response, had_reasoning = self._stream_once(
                    active_model,
                    request_messages,
                    config,
                    print_reasoning,
                    mark_answer,
                    quiet=quiet,
                    **(
                        {"stop_requested": stop_requested}
                        if stop_requested is not None
                        else {}
                    ),
                )
            except ReviewStopped:
                raise
            except KeyboardInterrupt:
                record_discarded(None)
                raise
            except Exception as e:
                record_discarded(None)  # failed attempt; no complete usage report
                # Context overflow is the caller's to handle — never retry it here.
                if isinstance(e, _ContextOverflow):
                    raise
                if attempt == 0 and attempts > 1 and "prediction aborted, token repeat limit reached" in str(e).lower():
                    # Ollama discarded this generation. No tool from its partial
                    # response has been dispatched. Retry only the model step.
                    messages = [*messages, HumanMessage(
                        content="The previous generation stopped while repeating tokens. "
                        "Continue from the last confirmed tool result. Produce the next "
                        "required tool call or give a concise final answer.",
                        additional_kwargs={"mnemoai_control": True},
                    )]
                    continue
                retriable = isinstance(e, _StreamIdleTimeout) or (
                    self._is_transient_network_error(e)
                )
                if not retriable or attempt == attempts - 1:
                    raise
                delay = self._transient_retry_delay(e, attempt)
                logger.warning(
                    "Stream connection failed (%s); retrying turn on a fresh "
                    "connection in %.1fs (attempt %d/%d)",
                    e,
                    delay,
                    attempt + 1,
                    attempts,
                )
                # Abortable backoff: wait ON the cancel event, not time.sleep — so
                # Esc/Ctrl+C wakes it INSTANTLY (an async KeyboardInterrupt can't
                # preempt a C-level time.sleep, which is why cancel felt stuck for
                # the whole backoff). If cancelled mid-wait, abort the turn now.
                remaining = delay
                while True:
                    if stop_requested is not None and stop_requested():
                        raise KeyboardInterrupt(
                            "sub-agent stopped during retry backoff"
                        )
                    interval = (
                        min(remaining, 0.1) if stop_requested is not None else remaining
                    )
                    if self._sleep_or_cancel(interval):
                        raise KeyboardInterrupt("cancelled during retry backoff")
                    remaining -= interval
                    if remaining <= 0:
                        break
                if not quiet:  # quiet runs may be concurrent — don't touch spinner
                    self._start_spinner()
                continue
            # Retry only a completely empty turn; the reasoning-only case is the
            # caller's responsibility.
            if self._cancelled() or (stop_requested is not None and stop_requested()):
                record_discarded(response)
                raise KeyboardInterrupt("cancelled before accepting the model response")
            if not self._is_empty_response(response) or attempt == attempts - 1:
                return response, had_reasoning
            record_discarded(
                response
            )  # only discarded attempts; caller records the final response
            logger.debug(
                "Empty model response (attempt %d/%d); retrying",
                attempt + 1,
                attempts,
            )
            if not quiet:
                self._start_spinner()
        raise RuntimeError("Stream retry loop ended without an outcome")

    def _diagnose_empty_stream(
        self, active_model, messages: list, exc: Exception
    ) -> Optional[BaseException]:
        """Re-ask non-streamed, purely to learn why an empty stream was empty.

        Only for :class:`_EmptyStream` — the one failure that carries no reason at
        all (see that class). Streaming is forced ON for the families where this
        happens, so the provider's real error (a ``ValidationException`` naming
        what it refused) exists but is never seen: the streamed call reports a bare
        ``No generation chunks were returned`` and the non-streamed one answers
        properly. Returns the provider's exception, or ``None`` when there is
        nothing better to say than what we already have.

        Deliberately NOT a fallback that could produce the turn's answer. That is
        what used to live in ``_stream_once`` and it wedged turns: a blocking
        ``invoke`` can't be preempted by Esc, so an unresponsive provider held the
        worker for the whole request timeout. Here the call is fire-and-forget on a
        daemon thread with a short deadline — abandoned, never awaited to
        completion — and it runs only AFTER the turn has already failed, so at
        worst it delays a message the user is going to read anyway. A probe that
        SUCCEEDS is discarded, and is itself the finding: the request is fine and
        the failure is specific to streaming.
        """
        if not isinstance(exc, _EmptyStream):
            return None
        outcome: Dict[str, BaseException] = {}
        # No callbacks: a diagnostic must not touch the spinner, the code
        # formatter, or anything else that renders — the turn's own error message
        # is the only thing the user should see from this path.
        body = self._strip_malformed_reasoning(list(messages))

        def _probe() -> None:
            try:
                self._invoke_accounted(active_model, body, config={})
            except BaseException as probe_exc:  # noqa: BLE001 — this IS the payload
                outcome["error"] = probe_exc

        thread = threading.Thread(
            target=_probe, name="empty-stream-diagnostic", daemon=True
        )
        thread.start()
        # Poll rather than one long join so Esc lands during the wait: the turn has
        # already failed, and nobody should have to sit through a diagnostic.
        deadline = time.monotonic() + _DIAGNOSTIC_PROBE_SECONDS
        while thread.is_alive() and time.monotonic() < deadline:
            if self._cancelled():
                return None
            thread.join(0.2)
        if thread.is_alive():
            logger.debug(
                "Empty-stream diagnostic gave no answer within %.0fs; abandoning it",
                _DIAGNOSTIC_PROBE_SECONDS,
            )
            return None
        probed = outcome.get("error")
        if probed is None:
            logger.warning(
                "The streamed request returned no chunks, but the same request "
                "succeeded WITHOUT streaming — the failure is specific to the "
                "streaming path for this model."
            )
            return None
        return probed

    def _network_retry_delay(self, attempt: int) -> float:
        """Jittered exponential backoff (seconds) for a network-error stream retry,
        using the same LLM.RETRY_DELAY / RETRY_BACKOFF knobs as the rest of the app.

        The config read stays here (tests patch this module's ``config``); the
        capped-exponential math delegates to :func:`stream_policy.network_retry_delay`.
        """
        llm = config.get("LLM", {})
        return stream_policy.network_retry_delay(
            attempt,
            float(llm.get("RETRY_DELAY", 1.0)),
            float(llm.get("RETRY_BACKOFF", 2.0)),
            jitter=stream_policy.RETRY_JITTER,
        )

    def _transient_retry_delay(self, exc: Exception, attempt: int) -> float:
        """Backoff for retrying ``exc``, preferring the provider's own retry-after
        header (it knows its own load) over our exponential guess."""
        hinted = stream_policy.retry_after_seconds(exc)
        return hinted if hinted is not None else self._network_retry_delay(attempt)

    def _aux_invoke(self, model, messages: list, label: str):
        """Invoke ``model`` for a non-streamed auxiliary call, retrying a transient
        provider failure (529/overloaded) before the caller's fallback kicks in.

        These calls degrade gracefully, which is exactly why they used to take the
        fallback on the FIRST 529 — silently dropping the decomposition while the
        streamed turn beside them recovered on its second attempt. Fewer attempts
        than a streamed turn (:data:`stream_policy.AUX_RETRY_ATTEMPTS`): a working
        fallback makes a quick second chance better than a long stall.
        """
        llm = config.get("LLM", {})
        return stream_policy.call_with_transient_retry(
            lambda: self._invoke_accounted(
                model,
                messages,
                config={"callbacks": []},
                cancel_event=getattr(self, "_cancel_event", None),
            ),
            attempts=stream_policy.aux_attempts(llm.get("MAX_RETRIES", 2)),
            base=float(llm.get("RETRY_DELAY", 1.0)),
            factor=float(llm.get("RETRY_BACKOFF", 2.0)),
            cancel_event=getattr(self, "_cancel_event", None),
            on_retry=lambda e, delay, n, total: logger.debug(
                stream_policy.retry_notice(label, e, delay, n, total)
            ),
        )

    def _sleep_or_cancel(self, delay: float) -> bool:
        """Delegates to :func:`stream_policy.sleep_or_cancel` with this agent's
        cancel event (``None`` on a bare object → a plain short sleep)."""
        budget = supervised_turn.budget_for(self)
        if budget is not None:
            budget.check()
            delay = min(delay, budget.remaining())
        cancelled = stream_policy.sleep_or_cancel(
            getattr(self, "_cancel_event", None), delay
        )
        if budget is not None:
            budget.check()
        return cancelled

    @staticmethod
    def _is_context_overflow_error(exc: Exception) -> bool:
        """Delegates to :func:`stream_policy.is_context_overflow_error`."""
        return stream_policy.is_context_overflow_error(exc)

    @staticmethod
    def _is_transient_network_error(exc: Exception) -> bool:
        """Delegates to :func:`stream_policy.is_transient_network_error`."""
        return stream_policy.is_transient_network_error(exc)

    def _is_empty_response(self, response) -> bool:
        """True if a response carries no content, no reasoning, no tool calls."""
        if response is None:
            return True
        if getattr(response, "tool_calls", None):
            return False
        if self._extract_visible(response.content):
            return False
        if self._extract_thinking(response):
            return False
        return True

    def _iter_stream_with_idle_timeout(
        self, active_model, messages, config, stop_requested=None
    ):
        """Yield stream chunks, but raise :class:`_StreamIdleTimeout` if no chunk
        arrives within ``self._stream_idle_timeout`` seconds.

        ``model.stream()`` is a blocking C-level socket read; if the connection
        dies silently (laptop sleep), it can park the worker thread forever — which
        also freezes the (FIFO, single-worker) UI. We run the stream on a daemon
        reader thread feeding a queue and time each ``get``. On timeout we raise and
        ABANDON the reader thread (it's a daemon; it unwinds when its socket finally
        errors) rather than blocking on it — the whole point is not to wait. When
        the timeout is 0/disabled, we iterate directly with no extra thread.

        The window before the first real PAYLOAD is deliberately a different, longer
        one (``_stream_first_token_timeout``): that wait is the provider prefilling
        and reasoning over the whole prompt, not a stalled socket, and on a large
        context it legitimately outlasts the per-chunk budget. A contentless chunk
        does not end it (``stream_policy.chunk_has_payload``) — an OpenAI-shaped
        server primes the stream with one on acceptance, before prefill starts."""
        idle = getattr(self, "_stream_idle_timeout", 0) or 0
        review_budget = supervised_turn.budget_for(self)
        if review_budget is not None:
            review_budget.check()
            idle = (
                min(idle, review_budget.remaining())
                if idle > 0
                else review_budget.remaining()
            )

        def cancelled():
            return self._cancelled() or (
                stop_requested is not None and stop_requested()
            )

        if (
            idle <= 0
            and stop_requested is None
            and getattr(self, "_cancel_event", None) is None
        ):
            messages = refresh_playbook_messages(
                messages, getattr(self, "_playbook_context_provider", None)
            )
            if cancelled():
                raise KeyboardInterrupt
            yield from split_tagged_stream(active_model.stream(messages, config=config))
            return
        if idle <= 0:
            idle = float("inf")  # disabling timeouts must not disable cancellation
        # Falls back to `idle` when unset, so a hand-built agent (tests) behaves as
        # before rather than inheriting a 10-minute first-token wait.
        first_token = getattr(self, "_stream_first_token_timeout", 0) or idle
        if review_budget is not None:
            first_token = min(first_token, review_budget.remaining())

        q: "queue.Queue" = queue.Queue()
        abandoned = threading.Event()

        def _reader():
            try:
                fresh = refresh_playbook_messages(
                    messages, getattr(self, "_playbook_context_provider", None)
                )
                if abandoned.is_set():
                    return  # a slow refresh must not start an abandoned request
                if review_budget is not None:
                    review_budget.check()
                if cancelled():
                    raise KeyboardInterrupt
                logger.info("Model stream request starting", extra={"console": False})
                for chunk in split_tagged_stream(active_model.stream(fresh, config=config)):
                    if abandoned.is_set():
                        return
                    q.put((None, chunk))
            except BaseException as e:  # propagate the stream's own error verbatim
                q.put((e, None))
            else:
                q.put((self._STREAM_DONE, None))

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        # Poll in short slices so a cancel (Esc/Ctrl+C) is noticed within
        # ~POLL seconds instead of after the full `idle` window — a blocking
        # queue.get(timeout=120) can't be preempted by the async KeyboardInterrupt,
        # which is why a stalled-stream cancel felt stuck. We still only declare an
        # idle-timeout once the whole budget has truly elapsed with no payload.
        poll = min(idle, self._CANCEL_POLL_SECONDS)
        budget = first_token  # widened window until the stream actually starts
        started = False
        # A wall-clock deadline, not an accumulator: a server that emits
        # contentless keep-alives faster than `poll` would otherwise never let the
        # window expire, since only an EMPTY poll advanced the count.
        deadline = time.monotonic() + budget
        try:
            while True:
                if review_budget is not None:
                    review_budget.check()
                if cancelled():
                    raise KeyboardInterrupt("cancelled while waiting for stream")
                if time.monotonic() >= deadline:
                    # Nothing for `budget` seconds — the stream is wedged (likely a
                    # dead socket after sleep). Abandon the reader; let retry re-run.
                    raise _StreamIdleTimeout(
                        f"No {'stream data' if started else 'first token'} for "
                        f"{budget:.0f}s (connection likely dropped)"
                    )
                try:
                    wait = (
                        min(poll, review_budget.remaining())
                        if review_budget is not None
                        else poll
                    )
                    item, chunk = q.get(timeout=max(0.001, wait))
                except queue.Empty:
                    continue
                if item is self._STREAM_DONE:
                    return
                if item is not None:  # the reader captured an exception — re-raise it
                    raise item
                # Real data resets the clock and, the first time, narrows the window from
                # the first-token budget to the per-chunk one. A contentless priming/
                # keep-alive chunk does NEITHER — an OpenAI-shaped server emits one the
                # moment it ACCEPTS the request, long before prefill produces a token,
                # and treating that as the stream starting forfeits the whole window.
                fresh = started or stream_policy.chunk_has_payload(chunk)
                if fresh:
                    if not started:
                        logger.info(
                            "First model payload received", extra={"console": False}
                        )
                    started, budget = True, idle
                yield chunk
                if fresh:
                    # Timed from AFTER the consumer returns, so the window covers the
                    # wait for the NEXT chunk, not the time spent rendering this one.
                    deadline = time.monotonic() + budget
        finally:
            abandoned.set()

    def _stream_once_quiet(
        self, active_model, messages: list, config: dict, stop_requested=None
    ) -> tuple:
        """Stream a turn SILENTLY, accumulating the response with no display.

        Used by quiet (spawned) sub-agents: it drives the same idle-timeout stream
        iterator as the visible path — so a dead/stalled socket still raises
        ``_StreamIdleTimeout`` and gets retried by ``_stream_response`` — but emits
        nothing and touches no shared display state, so N of these can run on
        concurrent threads without corrupting the terminal. Returns
        ``(response, had_reasoning=False)`` to match ``_stream_once``'s shape."""
        response = None
        try:
            for chunk in self._iter_stream_with_idle_timeout(
                active_model,
                messages,
                config,
                **(
                    {"stop_requested": stop_requested}
                    if stop_requested is not None
                    else {}
                ),
            ):
                response = chunk if response is None else response + chunk
        except Exception as e:
            if self._is_context_overflow_error(e):
                raise _ContextOverflow(e) from e
            raise
        return response, False

    def _stream_once(
        self,
        active_model,
        messages: list,
        config: dict,
        print_reasoning: bool = True,
        mark_answer: bool = False,
        quiet: bool = False,
        stop_requested=None,
    ) -> tuple:
        """Single streaming attempt (see _stream_response for the retry wrapper).

        ``quiet=True`` (spawned sub-agents) STILL streams — so it inherits the
        stalled-stream idle-timeout + network retry (a sub-agent whose socket dies
        on laptop-sleep must not hang) — but suppresses ALL display and touches NO
        shared display state (no ``self._code_formatter``, spinner, ``print``, or
        reasoning sink), accumulating chunks with a LOCAL formatter-free loop so it
        is safe to run several concurrently.
        """
        if quiet:
            return self._stream_once_quiet(
                active_model,
                messages,
                config,
                **(
                    {"stop_requested": stop_requested}
                    if stop_requested is not None
                    else {}
                ),
            )
        first_token = True
        had_reasoning = False
        building_tool_args = False
        response = None
        styled = getattr(self, "styled_turn_view", False)
        sink = getattr(self, "reasoning_sink", None) if styled else None
        answer_prefix = self._answer_prefix() if mark_answer else ""
        # The pinned UI appends complete lines. Providers can still send reasoning
        # after that point; the aggregated response retains those deltas for replay.
        show_reasoning = self.verbose and print_reasoning
        pending_answer: List[str] = []
        reasoning_buf: List[str] = []
        reasoning_started = None
        reasoning_seconds = 0.0
        formatter = None
        printed_partial = False

        def write_answer(text):
            nonlocal formatter
            if formatter is None:
                formatter = CodeFormatter(prefix=answer_prefix)
                self._code_formatter = formatter
            formatter.process_chunk(text)
            if text.strip():
                self._answer_displayed = True

        try:
            for chunk in self._iter_stream_with_idle_timeout(
                active_model,
                messages,
                config,
                **(
                    {"stop_requested": stop_requested}
                    if stop_requested is not None
                    else {}
                ),
            ):
                chunk_content, reasoning_content = self._extract_content(chunk)

                # The pinned spinner stays active during the reasoning preview.
                will_show_reasoning = (
                    reasoning_content and show_reasoning and not styled
                )
                if (
                    first_token
                    and (chunk_content or will_show_reasoning)
                    and self.callbacks
                ):
                    first_token = False
                    self._stop_spinner()

                if reasoning_content and show_reasoning:
                    if styled:
                        # Buffer for the final block; also feed the live sink.
                        if reasoning_started is None:
                            reasoning_started = time.monotonic()
                        if sink is None:
                            reasoning_buf.append(reasoning_content)
                    else:
                        print(f"\033[90m{reasoning_content}\033[0m", end="", flush=True)
                    had_reasoning = True

                # Tool-arg chunks carry no visible content — a long silent stretch
                # for a big arg. Re-raise a "Preparing …" spinner so it doesn't
                # look frozen until the tool marker prints.
                if (
                    not chunk_content
                    and self.callbacks
                    and getattr(chunk, "tool_call_chunks", None)
                    and not building_tool_args
                ):
                    building_tool_args = True
                    self._start_spinner("Preparing tool call")

                if chunk_content:
                    # Real answer text after tool-arg chunks (interleaved) — drop
                    # the preparing spinner first.
                    if building_tool_args:
                        building_tool_args = False
                        self._stop_spinner()
                    if show_reasoning:
                        if reasoning_started is not None:
                            reasoning_seconds += time.monotonic() - reasoning_started
                            reasoning_started = None
                        if sink is None:
                            pending_answer.append(chunk_content)
                    elif sink is None:
                        write_answer(chunk_content)

                if sink is not None and (chunk_content or (show_reasoning and reasoning_content)):
                    ready = sink.update(
                        reasoning_content if show_reasoning else "",
                        chunk_content,
                        started=reasoning_started,
                        seconds=reasoning_seconds,
                        prefix=answer_prefix,
                    )
                    if ready:
                        sys.stdout.write(ready)
                        sys.stdout.flush()
                        printed_partial = True
                response = chunk if response is None else response + chunk

            if sink is not None:
                transcript, answered = sink.final_output(time.monotonic())
                if transcript:
                    # patch_stdout commits the final partial line on a newline.
                    sys.stdout.write(transcript + "\n")
                    sys.stdout.flush()
                if answered:
                    self._answer_displayed = True
                printed_partial = False
                return response, had_reasoning and not answered
            if reasoning_buf:
                if reasoning_started is not None:
                    reasoning_seconds += time.monotonic() - reasoning_started
                self._flush_reasoning_block(reasoning_buf, reasoning_seconds)
            if pending_answer:
                text = "".join(pending_answer)
                if text.strip():
                    if had_reasoning:
                        print("\n" if styled else "\n\n", end="", flush=True)
                        text = text.lstrip("\n")
                    write_answer(text)
                    had_reasoning = False
            if formatter is not None:
                formatter.flush()
                if styled:
                    print(flush=True)
        except (KeyboardInterrupt, ReviewStopped):
            raise
        except Exception as e:
            self._stop_spinner()
            # Context-window overflow: let the caller (_call_model) handle it — it
            # can compact and re-invoke on the shrunken history so the in-flight
            # task CONTINUES, instead of this turn dead-ending. Re-raise a typed
            # marker so the caller distinguishes it from a generic stream error.
            if self._is_context_overflow_error(e):
                raise _ContextOverflow(e) from e
            # A stream that yielded NOTHING is the one failure with no provider
            # detail in it (see _EmptyStream). Mark it by type so the caller can
            # ask again non-streamed and learn the actual reason. A transient
            # failure stays UNWRAPPED whatever it produced — it has to keep
            # reaching the retry wrapper, which re-runs the turn on a fresh
            # connection rather than diagnosing anything.
            if (
                response is None
                and not isinstance(e, _StreamIdleTimeout)
                and not self._is_transient_network_error(e)
                and not stream_policy.is_tool_result_identity_error(e)
            ):
                raise _EmptyStream(e) from e
            # Any other stream error (idle timeout, transient network drop, or a
            # mid-stream API error like a 500/overloaded/api_error): RE-RAISE so
            # the retry wrapper (_stream_response) re-runs the turn on a fresh
            # streaming connection with abortable backoff. We deliberately do NOT
            # fall back to a blocking `active_model.invoke()` here: that call can't
            # be cancelled (Esc/Ctrl+C can't preempt a C-level request), so it
            # wedged the turn on exactly the errors seen in the field. A retry
            # starts a fresh response. The pinned UI keeps any committed lines
            # marked as partial and discards the unfinished tail.
            raise
        finally:
            # Never leave a lingering transient block (cancel / error / no flush).
            if sink is not None:
                sink.stop()
            if printed_partial:
                print("\033[90m· partial answer interrupted\033[0m", flush=True)

        return response, had_reasoning

    @staticmethod
    def _answer_marker() -> str:
        """The cyan ● prefix for a streamed answer (prepended to the first chunk)."""
        return "\033[36m●\033[0m "

    def _answer_prefix(self) -> str:
        """A reply is a draft until the optional supervisor has finished."""
        if getattr(self, "_completion_supervisor", None) is not None:
            return review_view.draft_prefix() + self._answer_marker()
        return self._answer_marker()

    def _emit_answer(self, text: str | None) -> None:
        """Display an answer that was PRODUCED WITHOUT STREAMING, rendered exactly
        like a streamed one (``●`` marker + markdown via ``CodeFormatter``).

        The turn's answer is normally shown live inside ``_stream_once``. A few
        paths instead compute the final text without a visible stream — the
        orchestrator single-subtask result, the aggregation-fallback concatenation,
        and the context-overflow / stream-error / recursion terminal messages —
        and would otherwise reach the user as a silent turn (only ``[Context: N]``
        prints). ``invoke()`` calls this as a safety net when ``_answer_displayed``
        is still False, so every path shows its answer. Idempotent-safe: it sets
        ``_answer_displayed`` so it can't double-print."""
        if not text or self._answer_displayed:
            return
        self._stop_spinner()
        fmt = CodeFormatter(prefix=self._answer_prefix())
        fmt.process_chunk(text)
        fmt.flush()
        # Commit the final line to scrollback (patch_stdout only commits on a
        # newline; the pinned UI would otherwise erase an uncommitted tail).
        if getattr(self, "styled_turn_view", False):
            print(flush=True)
        self._answer_displayed = True

    def _flush_reasoning_block(self, parts: list, seconds: float) -> None:
        """Commit the completed reasoning channel before the visible answer."""
        block = turn_view.render_reasoning_block("".join(parts), seconds)
        if block:
            print(block, flush=True)

    def _stop_spinner(self) -> None:
        """Stop the spinner and mark first token received."""
        for cb in getattr(self, "callbacks", None) or []:
            if hasattr(cb, "first_token_received"):
                cb.first_token_received = True
            if hasattr(cb, "spinner") and cb.spinner:
                lock = getattr(cb, "spinner_lock", None)
                if lock:
                    with lock:
                        cb.spinner.stop()
                else:
                    cb.spinner.stop()

    def _start_spinner(self, label: str = "Thinking") -> None:
        """Restart the spinner (with ``label``) and reset the first-token flag."""
        for cb in getattr(self, "callbacks", None) or []:
            if hasattr(cb, "spinner") and cb.spinner:
                lock = getattr(cb, "spinner_lock", None)
                if lock:
                    with lock:
                        cb.spinner.start(label)
                        if hasattr(cb, "first_token_received"):
                            cb.first_token_received = False
                else:
                    cb.spinner.start(label)
                    if hasattr(cb, "first_token_received"):
                        cb.first_token_received = False

    def _tool_progress_label(self, tool_name: str, tool_args: dict) -> str:
        """A short 'still working' label shown while a slow tool runs."""
        if tool_name == "execute_bash":
            cmd = str(tool_args.get("command", "")).strip().replace("\n", " ")
            if len(cmd) > 50:
                cmd = cmd[:47] + "…"
            return f"Running: {cmd}" if cmd else "Running command"
        if tool_name in ("fs_write", "file_edit"):
            # Both spellings — file_edit uses file_path, fs_write uses path.
            path = plan_policy.write_target(tool_args).strip()
            return f"Writing {path}" if path else "Writing file"
        labels = {
            "web_crawler": "Crawling the page",
            "web_search": "Searching the web",
            "tavily_extract": "Reading web pages",
            "tavily_crawl": "Exploring the website",
            "tavily_map": "Finding website pages",
            "describe_image": "Analyzing image",
            "start_background_task": "Starting background task",
        }
        return labels.get(tool_name, f"Running {tool_name}")

    def _invoke_tool(self, tool, tool_name: str, tool_args: dict, quiet: bool = False):
        """Invoke a tool with a progress spinner, unless it's self-reporting
        (``_SELF_REPORTING_TOOLS`` emit their own progress → spinner left off).

        ``quiet=True`` (a spawned sub-agent's tool call) touches NO spinner: the
        run may be one of several concurrent sub-agents, and the parent/batch owns
        the shared spinner — per-tool start/stop from a pool thread would clobber
        it (and race the other sub-agents)."""
        if quiet:
            result = tool.invoke(tool_args)
        elif tool_name in self._SELF_REPORTING_TOOLS:
            self._stop_spinner()
            result = tool.invoke(tool_args)
        else:
            self._start_spinner(self._tool_progress_label(tool_name, tool_args))
            try:
                result = tool.invoke(tool_args)
            finally:
                self._stop_spinner()
        # A tool that can only detect danger server-side refuses and asks for
        # confirmation in its RESULT. Resolve that with the user here — the model
        # must not be the one that approves it.
        return self._confirm_tool_result(tool, tool_name, tool_args, result)

    def _extract_thinking(self, response) -> Optional[str]:
        """Delegates to :func:`response_parsing.extract_thinking`."""
        return response_parsing.extract_thinking(response)

    @staticmethod
    def _was_truncated_by_tokens(response) -> bool:
        """Delegates to :func:`response_parsing.was_truncated_by_tokens`."""
        return response_parsing.was_truncated_by_tokens(response)

    def _extract_visible(self, content) -> str:
        """Delegates to :func:`response_parsing.extract_visible`."""
        return response_parsing.extract_visible(content)

    def _disable_reasoning(self, model=None) -> dict:
        """Temporarily disable reasoning on ``model`` (default ``self.model``);
        returns saved state for _restore."""
        return disable_reasoning(self.model if model is None else model)

    def _restore_reasoning(self, saved: dict, model=None) -> None:
        """Restore reasoning settings saved by _disable_reasoning()."""
        restore_reasoning(self.model if model is None else model, saved)

    def _non_reasoning(self, model=None):
        """A reasoning-disabled twin of ``model`` (default ``self.model``).

        Preferred over the ``_disable_reasoning``/``_restore_reasoning`` pair for
        an auxiliary call: it mutates nothing, so a concurrent worker or the
        shared ``QueryRouter`` can't see the disable — and it applies to the model
        actually being invoked. Returns None when no twin can be built; callers
        fall back to the in-place pair. See
        :func:`reasoning_utils.without_reasoning`.
        """
        return without_reasoning(self.model if model is None else model)

    def _extract_content(self, chunk) -> tuple[str, str]:
        """Delegates to :func:`response_parsing.extract_content`."""
        return response_parsing.extract_content(chunk)

    @staticmethod
    def _elide_middle(text: str, limit: int = 72) -> str:
        """Delegates to :func:`tool_formatting.elide_middle`."""
        return tool_formatting.elide_middle(text, limit)

    @staticmethod
    def _format_tool_call(tool_call: Mapping[str, Any]) -> str:
        """Delegates to :func:`tool_formatting.format_tool_call`."""
        return tool_formatting.format_tool_call(tool_call)

    def _print_tool_marker(self, tool_call: Mapping[str, Any]) -> None:
        """Print one tool-call marker: the styled name + ↳arg block (pinned UI)
        or the plain ``[⚙ …]`` marker. Shared by both tool-exec chokepoints so
        the main loop and the worker loop render identically."""
        # Client-side meta tools whose own UI renders the content: the approval
        # block for exit_plan_mode, the picker for ask_user_question. A flattened
        # ↳ plan=… / ↳ question=… marker would just duplicate it.
        if tool_call.get("name") in ("exit_plan_mode", "ask_user_question"):
            return
        if getattr(self, "styled_turn_view", False):
            print(
                "\n"
                + turn_view.render_tool_call(
                    tool_call.get("name", "tool"),
                    self._normalize_tool_args(tool_call.get("args") or {}),
                )
                + "\n",
                flush=True,
            )
        else:
            print(
                f"\n\033[90m[⚙ {self._format_tool_call(tool_call)}]\033[0m\n",
                flush=True,
            )

    @staticmethod
    def _normalize_tool_args(args: Any) -> Any:
        """Delegates to :func:`tool_formatting.normalize_tool_args`."""
        return tool_formatting.normalize_tool_args(args)

    def _truncate_tool_result(self, text: str) -> str:
        """Cap a tool result to the configured char budget (0 disables)."""
        return tool_formatting.truncate_tool_result(
            text, getattr(self, "_max_tool_result_chars", 100_000)
        )

    def _is_blocked_by_plan_mode(self, tool_name: str, tool_args: dict | None = None) -> bool:
        """True when plan mode is active and this tool/call would mutate.

        Thin wrapper over :func:`plan_policy.is_blocked_by_plan_mode` that reads
        the live plan-mode flag from ``self._plan_mode_provider`` (the MCP server
        can't see client state, so this is enforced client-side at the tool
        chokepoints).
        """
        return plan_policy.is_blocked_by_plan_mode(
            tool_name,
            tool_args,
            plan_active=self._plan_mode_provider(),
            readonly_hint=tool_name == "discover_external_tools"
            or any(
                t.name == tool_name
                and getattr(
                    getattr(getattr(t, "mcp_tool", None), "annotations", None),
                    "readOnlyHint",
                    False,
                )
                is True
                for t in getattr(self, "tools", [])
            ),
        )

    @staticmethod
    def _plan_mode_block_message(tool_name: str) -> str:
        """Delegates to :func:`plan_policy.plan_mode_block_message`."""
        return plan_policy.plan_mode_block_message(tool_name)

    def _handle_exit_plan_mode(self, plan: str, allowed_bash: list | None = None) -> str:
        """Drive the plan-approval flow for an ``exit_plan_mode`` call; returns
        the ToolMessage content the model sees next.

        Shows the plan + an inline approval prompt via ``_plan_approval_ui``
        (approve|edit|keep_planning). On approve, ``_exit_plan_mode_provider``
        flips plan mode off + persists the plan, and the model is told to execute
        it now. Without a UI hook (non-TTY/tests) it auto-approves so scripted
        runs never block. ``edit`` is resolved inside the UI (it re-prompts after
        editing), so only approve/keep_planning reach here.

        ``allowed_bash`` (from the tool call) is the list of commands the plan
        pre-declared; on approval they are registered so they auto-confirm during
        execution instead of re-prompting per command."""
        if self._is_headless() or self._spawn_depth > 0:
            return confirmation_gate.PLAN_APPROVAL_UNAVAILABLE
        plan = (plan or "").strip()
        allowed_bash = [str(c).strip() for c in (allowed_bash or []) if str(c).strip()]
        presented = plan
        if allowed_bash:
            presented += (
                "\n\n## Shell command permissions\n\n"
                "Approving this unchanged plan also approves these command prefixes:\n"
                + "\n".join(f"- `{command}`" for command in allowed_bash)
                + "\n\nEditing the plan revokes these permissions; commands will ask separately."
            )
        ui = getattr(self, "_plan_approval_ui", None)
        if ui is not None:
            verdict, edited = ui(presented)
            if edited != presented:
                allowed_bash = []
                plan = edited
        else:
            verdict = "approve"  # non-TTY/tests: auto-approve

        if verdict != "approve":
            return (
                "The user wants to keep planning — plan mode is still ON "
                "(read-only). Refine the plan based on their feedback and call "
                "exit_plan_mode again when it's ready."
            )
        # approve (the default, incl. the no-UI auto-approve path).
        provider = getattr(self, "_exit_plan_mode_provider", None)
        if provider is not None:
            try:
                provider(plan)
            except Exception as e:
                logger.error(f"exit_plan_mode approval provider failed: {e}")
                return "Blocked: the approved plan could not be applied. Plan permissions were not granted."
        if getattr(self, "_plan_mode_provider", lambda: False)():
            return (
                "Blocked: plan mode is still ON. The approval transition did not take effect, "
                "so no execution permissions were granted. Present the plan and explain that "
                "user approval is still needed. Do not execute it or repeat this approval request."
            )
        # Pin the full toolset for the execution turns: routing must not narrow
        # tools now that the model may edit/run anything to carry out the plan.
        self._execute_plan_route = True
        # Pre-approved commands auto-confirm during execution (plan mode is now
        # off, so they'd otherwise hit the per-command Proceed? gate).
        self._preapproved_bash = list(allowed_bash)
        note = ""
        if allowed_bash:
            note = (
                "\n\nThese commands were pre-approved and will run without a "
                "confirmation prompt: " + ", ".join(allowed_bash)
            )
        return (
            "The user APPROVED the plan. Plan mode is now OFF — you may make "
            "changes. Execute the approved plan now, following it step by step. "
            "The approved plan:\n\n" + plan + note
        )

    def _handle_ask_user_question(self, question, options, multiple: bool | None = False) -> str:
        """Delegates to :func:`ask_user.ask`."""
        return ask_user.ask(self, question, options, multiple)

    def _subagent_tools(self, agent) -> List[BaseTool]:
        """Delegates to :func:`subagent_runner.subagent_tools` (``agent`` here is
        the sub-agent type definition)."""
        return subagent_runner.subagent_tools(self, agent)

    def _run_spawn_batch(self, tool_calls: list) -> Dict[str, str]:
        """Delegates to :func:`subagent_runner.run_spawn_batch`."""
        return subagent_runner.run_spawn_batch(self, tool_calls)

    def _handle_spawn_agent(
        self,
        agent_type: str,
        prompt: str,
        description: str = "",
        in_batch: bool = False,
        run_in_background: bool = False,
    ) -> str:
        """Delegates to :func:`subagent_runner.handle_spawn_agent`."""
        return subagent_runner.handle_spawn_agent(
            self,
            agent_type,
            prompt,
            description,
            in_batch=in_batch,
            run_in_background=run_in_background,
        )

    @staticmethod
    def _wrap_subagent_result(
        agent_name: str, result: str, resumed: bool = False
    ) -> str:
        """Delegates to :func:`subagent_runner.wrap_subagent_result`."""
        return subagent_runner.wrap_subagent_result(agent_name, result, resumed=resumed)

    def _launch_background_subagent(self, agent, prompt: str, label: str) -> str:
        """Delegates to :func:`subagent_runner.launch_background_subagent`
        (``agent`` here is the sub-agent type definition)."""
        return subagent_runner.launch_background_subagent(self, agent, prompt, label)

    def _handle_resume_agent(
        self, agent_id: str, prompt: str, run_in_background: bool = True
    ) -> str:
        """Delegates to :func:`subagent_runner.handle_resume_agent`."""
        return subagent_runner.handle_resume_agent(
            self, agent_id, prompt, run_in_background=run_in_background
        )

    def drain_background_completions(self) -> List[BaseMessage]:
        """Delegates to :func:`subagent_runner.drain_background_completions`."""
        return subagent_runner.drain_background_completions(self)

    def has_undelivered_background(self) -> bool:
        """Delegates to :func:`subagent_runner.has_undelivered_background`."""
        return subagent_runner.has_undelivered_background(self)

    def background_status(self) -> tuple[int, int]:
        """Counts used to distinguish interim output from completed work."""
        return subagent_runner.background_status(self)

    def _callback_free_model(self):
        """Delegates to :func:`subagent_runner.callback_free_model`."""
        return subagent_runner.callback_free_model(self)

    def _subagent_base_model(self, agent):
        """Delegates to :func:`subagent_runner.subagent_base_model` (``agent``
        here is the sub-agent type definition)."""
        return subagent_runner.subagent_base_model(self, agent)

    def _run_one_subagent(
        self,
        agent,
        prompt: str,
        label: str,
        drive_spinner: bool = True,
        kind: str = "spawn",
    ) -> str:
        """Delegates to :func:`subagent_runner.run_one_subagent` (``agent`` here
        is the sub-agent type definition)."""
        return subagent_runner.run_one_subagent(
            self, agent, prompt, label, drive_spinner=drive_spinner, kind=kind
        )

    @staticmethod
    def _tool_error_message(tool_name: str, exc: Exception) -> str:
        """Delegates to :func:`tool_formatting.tool_error_message`."""
        return tool_formatting.tool_error_message(tool_name, exc)

    def _run_tool_calls(
        self,
        tool_calls,
        tools,
        messages: List[BaseMessage],
        quiet: bool = False,
        activity: Optional[ActivitySink] = None,
        spawn_results: Optional[Dict[str, str]] = None,
        log_label: str = "Tool execution",
        strict_tools: bool = False,
        guard=None,
    ) -> None:
        """Delegates to :func:`tool_loop.run_tool_calls` (appends in place)."""
        tool_loop.run_tool_calls(
            self,
            tool_calls,
            tools,
            messages,
            quiet=quiet,
            activity=activity,
            spawn_results=spawn_results,
            log_label=log_label,
            strict_tools=strict_tools,
            guard=(
                guard if guard is not None else getattr(self, "_tool_loop_guard", None)
            ),
        )

    def _run_hooks(
        self,
        event: str,
        tool_name: str,
        tool_input: dict,
        tool_response: Optional[str] = None,
        quiet: bool = False,
    ) -> hooks.Outcome:
        """Run the user's hooks for one tool call and surface what they said.

        Display lives here rather than in ``tool_loop`` for the same reason
        ``_invoke_tool``'s does: a sub-agent (``quiet``) must stay silent, and a
        hook that fires invisibly is the bug class this feature would otherwise
        introduce — so anything a hook decides, blocks, or prints is echoed.
        """
        log = getattr(self, "session_log", None)
        workspace = execution_context.for_agent(self)
        outcome = hooks.run_event(
            event,
            tool_name,
            tool_input,
            tool_response=tool_response,
            session_id=getattr(log, "session_id", "") or "",
            cwd=workspace.cwd if workspace is not None else os.getcwd(),
        )
        if not quiet:
            for notice in outcome.notices:
                print(turn_view.render_hook_notice(notice))
        return outcome

    @staticmethod
    def _hook_deny_message(tool_name: str, reason: str) -> str:
        """What the model is told when a hook blocked its call."""
        detail = reason.strip() or "no reason given"
        return (
            f"'{tool_name}' was blocked by a local hook: {detail}\n"
            "This is a rule configured by the user, not a transient failure — do not "
            "retry the same call. Adapt, or ask the user how to proceed."
        )

    def _is_preapproved_bash(self, command: str) -> bool:
        """Delegates to :func:`confirmation_gate.is_preapproved_bash`."""
        return confirmation_gate.is_preapproved_bash(self, command)

    def _confirm_tool(self, tool_name: str, tool_args: dict) -> bool:
        """Delegates to :func:`confirmation_gate.confirm`."""
        return confirmation_gate.confirm(self, tool_name, tool_args)

    def _confirm_tool_result(self, tool, tool_name: str, tool_args: dict, result):
        """Delegates to :func:`confirmation_gate.confirm_result`."""
        return confirmation_gate.confirm_result(
            self, tool, tool_name, tool_args, result
        )

    def _prompt_confirm(self, header: str, detail: str, category: str) -> bool:
        """Delegates to :func:`confirmation_gate.prompt_confirm`."""
        return confirmation_gate.prompt_confirm(self, header, detail, category)

    def _spinner_snapshot(self) -> tuple:
        """Return ``(active, label)`` for the shared spinner, or ``(False, …)``.

        Reads the pinned-UI sink when present (the spinner's own ``spinning`` flag
        stays False in sink mode), else the stdout spinner's own state.
        """
        for cb in getattr(self, "callbacks", None) or []:
            sp = getattr(cb, "spinner", None)
            if sp is None:
                continue
            sink = getattr(sp, "_sink", None)
            if sink is not None:
                return sink.snapshot()
            return getattr(sp, "spinning", False), getattr(sp, "label", "Thinking")
        return False, "Thinking"

    def _client_side_tool_message(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        tool_id: str,
        spawn_results: Optional[Dict[str, str]] = None,
    ) -> Optional[ToolMessage]:
        """Dispatch the client-side stub tools (exit_plan_mode / spawn_agent /
        resume_agent / ask_user_question) intercepted here rather than routed via MCP.

        Returns the ToolMessage to append for one of those, or None if ``tool_name``
        isn't client-side (the caller then runs it as a normal tool). When
        ``spawn_results`` holds ``tool_id`` (a batched, possibly parallel spawn),
        that precomputed result is used instead of spawning inline.
        """
        if tool_name == "ask_user_question":
            content = self._handle_ask_user_question(
                tool_args.get("question"),
                tool_args.get("options"),
                tool_args.get("multiple"),
            )
        elif tool_name == "exit_plan_mode":
            content = self._handle_exit_plan_mode(
                str(tool_args.get("plan", "")),
                tool_args.get("allowed_bash"),
            )
        elif tool_name == "spawn_agent":
            content = (
                spawn_results[tool_id]
                if spawn_results and tool_id in spawn_results
                else self._handle_spawn_agent(
                    str(tool_args.get("agent_type", "")),
                    str(tool_args.get("prompt", "")),
                    str(tool_args.get("description", "")),
                    run_in_background=tool_args.get("run_in_background", True),
                )
            )
        elif tool_name == "resume_agent":
            content = self._handle_resume_agent(
                str(tool_args.get("agent_id", "")),
                str(tool_args.get("prompt", "")),
                run_in_background=tool_args.get("run_in_background", True),
            )
        else:
            return None
        return ToolMessage(
            content=content,
            tool_call_id=tool_id,
            name=tool_name,
            status=(
                "error"
                if isinstance(content, task_continuation.IncompleteResult)
                else "success"
            ),
        )

    def _execute_tools(self, state: AgentState) -> Dict[str, Any]:
        """Execute the tool calls on the last AI message."""
        last_message = state["messages"][-1]

        if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
            return {"messages": []}

        self._stop_spinner()

        route_tools = self._get_route_tools(state)

        # Visible tool marker so reasoning before/after a call is separated.
        if self.verbose:
            for tool_call in last_message.tool_calls:
                self._print_tool_marker(tool_call)

        # If the model requested several sub-agents in ONE turn, run them
        # concurrently (bounded pool) and stash each result by tool_id; the loop
        # below then just picks up its precomputed result. A single spawn is run
        # inline by the loop (no pool overhead).
        review_budget = supervised_turn.budget_for(self)
        guard = getattr(self, "_tool_loop_guard", None)
        spawn_calls = [
            call
            for call in last_message.tool_calls
            if guard is None
            or (
                not guard.exhausted
                and not guard.repeated(
                    call["name"], self._normalize_tool_args(call["args"])
                )
            )
        ]
        spawn_results = (
            {}
            if review_budget is not None or vars(self).get("_execution_policy") or self._greeting_only()
            or (any(c["name"] == "spawn_agent" for c in spawn_calls)
                and hooks.matching(hooks.active(), hooks.PRE_TOOL_USE, "spawn_agent"))
            else self._run_spawn_batch(spawn_calls)
        )

        tool_results: List[BaseMessage] = []
        try:
            self._run_tool_calls(
                last_message.tool_calls,
                route_tools,
                tool_results,
                spawn_results=spawn_results,
            )
            if guard is not None and guard.exhausted:
                self._last_turn_stopped = True
                self._answer_displayed = False
                tool_results.extend(
                    [
                        AIMessage(content=turn_failure.STEP_LIMIT_MARKER),
                        AIMessage(content=guard.stopped_message()),
                    ]
                )
                return {"messages": tool_results}
            self._start_spinner()
            # All tool replies precede mid-turn guidance; providers require
            # every tool_call_id to be answered before the next human message.
            task = getattr(self, "_task_context", None)
            if task is not None:
                task.tool_round()
            tool_results.extend(self.drain_background_completions())
            tool_results.extend(mid_turn.drain(self))
            work_review = getattr(self, "_work_review", None)
            if work_review is not None:
                tool_results.extend(
                    work_review.after_batch(list(state["messages"]) + tool_results)
                )
                tool_results.extend(mid_turn.drain(self))
            return {"messages": tool_results}
        except BaseException:
            state["messages"].extend(tool_results)
            self._interrupted_node_state = dict(state)
            raise

    def _should_continue(self, state: AgentState) -> str:
        """ "continue" if the last AI message has tool calls, "deliver" if the turn
        still owes the user a mid-turn message, else "end".

        A cancelled turn ends immediately even with pending tool calls — else the
        graph loops back into another model call after the tools (or a stopped
        spawn batch) return, so "stop all" wouldn't actually stop the turn. The
        worker/stream loops already honor the cancel; this closes the graph loop.

        No tool calls means this was the turn's LAST model call, so it is also the
        last chance to deliver a mid-turn message. Closing the acceptance window
        and testing the queue in ONE critical section (`close_if_empty`) is what
        makes that true: a message accepted after this point would have no drain
        point left, which is exactly how the first version of the feature leaked
        one into the next turn."""
        if self._cancelled() or getattr(self, "_last_turn_stopped", False):
            return "end"
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "continue"
        if self.has_undelivered_background():
            return "deliver"
        task = getattr(self, "_task_context", None)
        if (
            getattr(self, "_auto_continue_tasks", False)
            and task is not None
            and task.needs_follow_through
            and supervised_turn.budget_for(self) is None
        ):
            return "deliver"
        if mid_turn.close_if_empty(self):
            return "end"
        return "deliver"

    def __call__(self, prompt: str) -> str:
        """Invoke the agent with a prompt."""
        return self.invoke(prompt)

    @classmethod
    def _strip_ephemeral(cls, text: str) -> str:
        """Remove ephemeral per-turn reminder blocks from a prompt for storage."""
        return cls._EPHEMERAL_BLOCK_RE.sub("", text)

    def invoke(self, prompt: str, *, request: str | None = None) -> str:
        """Run one task with instructions that survive its execution checkpoints."""
        context = (
            prompt[: -len(request)] if request and prompt.endswith(request) else ""
        )
        self._task_context = task_continuation.TaskContext(
            prompt if request is None else request,
            context=context,
            explicit_request=request is not None,
        )
        self._task_progress = task_continuation.ProgressLedger()
        self._tool_loop_guard = tool_progress.ToolProgressGuard()
        self._last_turn_stopped = False
        self._last_graph_node = None
        self._resume_node = None
        self._continuation_announced = False
        self._task_logged = False
        self._task_turn_log = None
        if getattr(self, "_request_budget", None) is not None:
            self._request_budget.last = None
        try:
            return self._invoke_task(prompt)
        except BaseException as error:
            self._last_turn_stopped = True
            # Preflight compaction occurs before the graph's error handler.
            # It must not leave accepted user input absent from the transcript.
            if not self._task_logged and self._task_turn_log:
                marker = AIMessage(
                    content=(
                        INTERRUPTED_MARKER
                        if isinstance(error, KeyboardInterrupt)
                        else turn_failure.failure_marker(error)
                    )
                )
                self._messages.append(marker)
                self._task_turn_log.append(marker)
                self._log_turn(self._task_turn_log)
            raise
        finally:
            mid_turn.close(self)
            self._task_context = None
            self._tool_loop_guard = None
            self._task_turn_log = None
            self._resume_node = None

    def _invoke_task(self, prompt: str) -> str:
        """Invoke the agent with a prompt; returns the response string.

        A **delivery-only** turn (empty ``prompt`` with pending background
        completions) is supported: the finished sub-agent reports become the
        turn's input and the model addresses them with no user message. This is
        how a background completion auto-triggers a turn while the user is idle.
        """
        self._last_turn_messages = []
        # Fresh cancel token for this turn (see request_cancel): a stale set flag
        # from a prior cancelled turn must not abort this one.
        cancel_ev = getattr(self, "_cancel_event", None)
        if cancel_ev is not None:
            cancel_ev.clear()

        # Start accepting messages the user submits WHILE this turn runs; the
        # graph delivers them at its drain points (see mid_turn.py). Also discards
        # anything a previous turn left undelivered — the UI reclaims those and
        # runs them itself, so they must not be answered inside this turn.
        mid_turn.open_window(self)

        # Stamp hidden runs spawned from here on with a new turn number, so the
        # live agents panel shows THIS turn's agents instead of accumulating every
        # earlier turn's finished ones (all of which stay browsable via Ctrl+A).
        activity = getattr(self, "_activity", None)
        if activity is not None:
            activity.begin_turn()

        # Reset the "answer shown" flag: streaming sets it True as it prints; the
        # safety net at the end of this method emits the answer if it's still False.
        self._answer_displayed = False

        # Deliver any background sub-agent that finished since the last turn: its
        # report is folded into history as a user message so THIS turn's model
        # call addresses it alongside the prompt (or on its own, if empty).
        bg = getattr(self, "drain_background_completions", None)
        delivered = 0
        turn_log: List[BaseMessage] = []
        self._task_turn_log = turn_log
        if bg is not None:
            for m in bg():
                self._messages.append(m)
                turn_log.append(m)
                delivered += 1

        # Buffer this turn's messages for the session log and flush ONCE at the
        # end. Buffering (rather than slicing _messages by a start index) is what
        # makes the log survive compaction: compaction REPLACES _messages
        # mid-turn, which would invalidate any index taken here.
        self._interrupted_node_state = None

        task = getattr(self, "_task_context", None)
        stored_prompt = (
            task.request
            if task is not None and task.explicit_request
            else self._strip_ephemeral(prompt)
        )
        # What the change index quotes as the cause of this turn's edits: the
        # prompt as STORED, so a tool call fired from a sub-agent or a parallel
        # wave still names the request the user actually made.
        self._turn_prompt = stored_prompt
        if not stored_prompt.strip():
            if delivered == 0:
                # Nothing to do — no prompt and no completion to deliver.
                return ""
            # Delivery-only turn: the drained completion messages ARE the input;
            # don't append an empty user turn.
        else:
            # Model sees the full prompt this turn; only the clean prompt is stored.
            user_msg = HumanMessage(content=stored_prompt)
            self._messages.append(user_msg)
            turn_log.append(user_msg)

        log = getattr(self, "session_log", None)
        begin_turn = getattr(log, "begin_turn", None)
        if callable(begin_turn):
            begin_turn(turn_log)

        # Pre-flight compaction: shrink the accumulated history before it seeds this
        # turn's graph run if it's over the high-water mark. The client provider owns
        # the token-budget check and summarizes older turns into the system prompt.
        # In-turn growth is bounded by the per-result cap (_truncate_tool_result) and
        # the overflow backstop.
        compact = getattr(self, "_compact_provider", None)
        if compact is not None and getattr(self, "_request_budget", None) is None:
            compact()

        # The turn the model runs on: clean history + the full current prompt.
        # Delivery-only turn (no user prompt): the history already ends with the
        # drained completion message(s) — run on it as-is, no prompt substitution.
        if not stored_prompt.strip():
            model_messages = list(self._messages)
        else:
            task = getattr(self, "_task_context", None)
            model_prompt = (
                stored_prompt if task is not None and task.context else prompt
            )
            model_messages = self._messages[:-1] + [
                HumanMessage(
                    content=model_prompt,
                    additional_kwargs=(
                        {"mnemoai_user_input": True}
                        if task is not None and task.explicit_request
                        else {}
                    ),
                )
            ]
        initial_state: AgentState = {
            "messages": model_messages,
            "thinking": None,
            "route": None,
            "subtasks": None,
        }

        if self.system_prompt:
            initial_state["messages"] = [self._system_message()] + list(
                initial_state["messages"]
            )
        initial_state["messages"] = task_continuation.task_messages(
            self, initial_state["messages"]
        )

        # Where this turn's own messages begin. The graph state only ever grows
        # (operator.add), so this index is what lets a mid-turn compaction reach
        # the running turn (_apply_mid_turn_compaction) and keeps _commit_turn
        # from re-committing the seeded history. Reset the stash: a compaction
        # from a PREVIOUS turn must not substitute itself into this one.
        self._turn_seed_len = len(initial_state["messages"])
        self._mid_turn_compaction = None

        # recursion_limit is a runaway guard; hitting it means a likely stuck loop.
        #
        # STREAM the graph instead of `invoke()`ing it, purely so hitting that
        # limit doesn't destroy the turn: `GraphRecursionError` carries no state
        # and `invoke()` returns nothing, so every tool call and assistant
        # message the turn produced would be lost — the user's follow-up then
        # arrives with no record that the work ever happened. `stream_mode=
        # "values"` yields the full accumulated state after each step, so the
        # last snapshot before the limit IS the work so far.
        result = None
        steps_used = 0
        run_config: RunnableConfig = {"recursion_limit": self.recursion_limit}
        # `stream` is the compiled-graph API; fall back to `invoke` for any
        # graph-like object that only implements that (keeps a minimal stub or an
        # embedded custom graph working — it just can't recover a limit hit).
        streamer = getattr(self.graph, "stream", None)
        try:
            preparation_steps = 0
            work_review = getattr(self, "_work_review", None)
            if work_review is not None:
                result = initial_state  # preserve strategy/guidance if interrupted before graph execution
                preparation_steps = work_review.prepare(
                    initial_state, self.recursion_limit
                )
                run_config["recursion_limit"] = max(
                    1, self.recursion_limit - preparation_steps
                )
            if streamer is None:
                result = self.graph.invoke(initial_state, config=run_config)
                steps_used = 1
            else:
                segment = initial_state
                while True:
                    steps_used = 0
                    try:
                        for snapshot in streamer(
                            segment, config=run_config, stream_mode="values"
                        ):
                            result = snapshot
                            steps_used += 1
                        steps_used = max(0, steps_used - 1)
                        break
                    except GraphRecursionError:
                        if (
                            getattr(self, "_auto_continue_tasks", False)
                            and self.graph is getattr(self, "_checkpoint_graph", None)
                            and getattr(self, "_last_graph_node", None)
                            in {"agent", "orchestrator"}
                            and not self._cancelled()
                            and self._next_checkpoint_node(result) is None
                        ):
                            # LangGraph may reach its limit on the same superstep
                            # that produced the final answer. Nothing is pending.
                            steps_used = max(0, steps_used - 1)
                            break
                        segment = (
                            self._continue_checkpoint(result, turn_log)
                            if result
                            else None
                        )
                        if segment is None:
                            raise
                        run_config = {"recursion_limit": self.recursion_limit}
                        preparation_steps = 0
            steps_used += preparation_steps
            supervisor = getattr(self, "_completion_supervisor", None)
            if (
                supervisor is not None
                and result is not None
                and not self._last_turn_stopped
            ):
                if self._cancelled():
                    raise KeyboardInterrupt
                supervisor(result, max(0, self.recursion_limit - steps_used))
        except KeyboardInterrupt:
            self._last_turn_stopped = True
            # User cancelled mid-turn (the UI injects KeyboardInterrupt into this
            # worker thread). CLOSE the turn out rather than deleting it: keep the
            # user message and append an explicit interrupted marker.
            result = getattr(self, "_interrupted_node_state", None) or result
            if result:
                self._commit_turn(result, turn_log, log=False)
            marker = AIMessage(content=INTERRUPTED_MARKER)
            self._messages.append(marker)
            # Log the cancelled turn too — resuming should show the question was
            # asked and interrupted, matching what the live history says.
            turn_log.append(marker)
            self._log_turn(turn_log)
            self._last_input_tokens = None  # stale after the appended marker
            raise
        except GraphRecursionError:
            self._last_turn_stopped = True
            logger.warning(
                "Agent stopped after the safety step limit (%d); the task may be "
                "looping. Raise LLM.RECURSION_LIMIT if a legitimate task needs "
                "more steps.",
                self.recursion_limit,
            )
            self._stop_spinner()
            # KEEP the work: everything the turn produced before the limit is in
            # the last streamed snapshot, so it goes into history exactly as a
            # completed turn's would. Losing it meant the user's next message
            # arrived with no record that any of the work had happened.
            # `log=False`: both branches below may still append to `turn_log`, and
            # ONE turn must produce ONE record — two would be counted as two turns
            # by everything downstream (the picker's count, `discard_if_empty`).
            recovered = self._commit_turn(result, turn_log, log=False) if result else []
            # Only fall back to salvaging text when the turn produced NOTHING —
            # and then scan only this turn's messages, never the whole history
            # (`_last_visible_from(self._messages)` would return the PREVIOUS
            # turn's answer: a confident reply to a different question).
            partial = self._last_visible_from(recovered) if recovered else ""
            note = (
                f"\n\n_(I stopped after the safety step limit of "
                f"{self.recursion_limit} steps — the work above is what I "
                "completed. Raise `LLM.RECURSION_LIMIT` in config if the task "
                "legitimately needs more steps.)_"
            )
            if partial:
                msg = partial + note
            else:
                msg = (
                    f"I hit my safety step limit ({self.recursion_limit} steps) "
                    "before producing anything for that request. Raise "
                    "LLM.RECURSION_LIMIT in config if the task legitimately "
                    "needs more steps, or ask for a narrower slice of it."
                )
            # This was a guard, not a user cancellation. Preserve that distinction
            # even when the turn had already streamed a partial answer.
            marker = AIMessage(content=turn_failure.STEP_LIMIT_MARKER)
            self._messages.append(marker)
            turn_log.append(marker)
            self._log_turn(turn_log)
            self._last_input_tokens = None  # stale after this turn's rewrite
            self._emit_answer(msg)  # never streamed on this path — show it
            return msg

        except Exception as e:
            # ANY other mid-turn failure (a dropped provider connection, an MCP
            # error, a bug). Whatever the turn produced stays in LIVE history and
            # the user keeps talking, so the transcript MUST record it too:
            # otherwise the log silently stops at the last SUCCESSFUL turn while
            # the conversation runs on for another hour, and `--resume` restores
            # a fraction of it even though `/save` has the whole thing.
            # Log-then-re-raise — the caller still owns the error; this only
            # makes the record agree with the history the user can see.
            # CLOSE the turn out, as a cancel does. Without a marker the history
            # ends on a dangling user message: nothing says the question went
            # unanswered, and the provider adapters merge consecutive user
            # messages — so the failed prompt would silently ride along as a
            # prefix of the next one. Committed with `log=False` so the marker
            # lands in the SAME turn record as the work above it (a second record
            # would count as a second turn everything downstream reads).
            self._last_turn_stopped = True
            result = getattr(self, "_interrupted_node_state", None) or result
            if result:
                self._commit_turn(result, turn_log, log=False)
            marker = AIMessage(content=turn_failure.failure_marker(e))
            self._messages.append(marker)
            turn_log.append(marker)
            self._log_turn(turn_log)
            self._last_input_tokens = None
            raise

        finally:
            # Stop accepting mid-turn messages: every drain point is inside the
            # graph, so one accepted from here on would sit unanswered. Whatever
            # slipped in — or was pending when a cancel/failure ended the turn —
            # the UI takes back (reclaim_mid_turn) and runs as its own turn.
            mid_turn.close(self)

        if result is None:
            raise RuntimeError("The agent graph returned no state")
        final_messages = result["messages"]
        self._thinking = result.get("thinking")
        self._commit_turn(result, turn_log)

        # Prefer the most recent AI turn with visible text. Emit it if the turn
        # produced it WITHOUT streaming (orchestrator single-subtask, aggregation
        # fallback, context-overflow / stream-error terminal messages) — the safety
        # net that guarantees no silent turn. `_emit_answer` is a no-op when the
        # answer already streamed (`_answer_displayed`), so a normal turn isn't
        # double-printed.
        for msg in reversed(final_messages):
            if isinstance(msg, AIMessage) and not msg.tool_calls:
                visible = self._extract_visible(msg.content)
                if visible:
                    self._emit_answer(visible)
                    return visible

        # Empty final turn: salvage the last tool result rather than return "".
        last_tool = self._last_tool_result(final_messages)
        if last_tool:
            salvaged = f"The last tool reported:\n{last_tool}"
            self._emit_answer(salvaged)
            return salvaged
        fallback = (
            "I wasn't able to produce a response for that. Could you rephrase "
            "or give me a bit more detail?"
        )
        self._emit_answer(fallback)
        return fallback

    def _commit_turn(
        self, result: Mapping[str, Any], turn_log: List[BaseMessage], log: bool = True
    ) -> List[BaseMessage]:
        """Move a graph run's NEW messages into history + the session log.

        Shared by the normal path and the recursion-limit path — the latter
        commits the work recovered from the last streamed snapshot, so hitting
        the step limit keeps everything the turn produced instead of discarding
        it. Returns the messages that were added.

        ``log=False`` buffers into ``turn_log`` without writing it: the failure
        path appends its marker afterwards and writes ONE record for the whole
        turn, since anything downstream that counts records would read two as two
        turns.

        Skips System/Human: the user turn was already stored as the clean prompt,
        so the reminder-bearing ``HumanMessage`` the model ran on must not be
        re-added. Mid-turn messages and background reports are exceptions — produced
        INSIDE the turn and existing nowhere else, so dropping them would leave live
        history and the transcript holding an answer to a question neither of them
        contains; it is stored in the position it was delivered, as the user's own
        text (``mid_turn.stored_text`` strips the framing the model needed), which
        is the same ``stored_prompt`` vs ``prompt`` asymmetry ``invoke`` applies to
        the turn's own prompt.

        Sliced at the turn's seed boundary because the append-only graph state
        still carries the history the turn started from, and the ``not in
        self._messages`` dedup below stops recognizing it the moment compaction
        or tool-result eviction REPLACES that list mid-turn: every message
        compaction just summarized away would be appended back — undoing the
        compaction and re-logging it to the transcript as this turn's work.

        A run that produced NOTHING is still logged. ``stream_mode="values"``
        yields the seeded state before any node runs, so a turn that failed on its
        very first model call arrives here with a truthy ``result`` and no new
        messages — and an early return skipped ``_log_turn`` entirely, dropping
        the user's own prompt from the transcript while it stayed in live history.
        The two then disagreed until the next ``--resume`` produced a conversation
        missing the question, and a session whose only turn failed was deleted
        outright by ``discard_if_empty``.
        """
        produced = list((result or {}).get("messages", []))[
            getattr(self, "_turn_seed_len", 0) :
        ]
        new_messages: List[BaseMessage] = []
        for m in produced:
            if isinstance(m, HumanMessage) and m.additional_kwargs.get(
                "mnemoai_control"
            ):
                continue
            if isinstance(m, (SystemMessage, HumanMessage)):
                if isinstance(m, HumanMessage) and (
                    is_feedback(m.content)
                    or m.additional_kwargs.get("mnemoai_background_report")
                ):
                    if m not in self._messages:
                        new_messages.append(m)
                    continue
                typed = mid_turn.stored_text(m)
                if typed:
                    # Deliberately NOT dedup'd: the same words sent twice in one
                    # turn are two real messages.
                    new_messages.append(HumanMessage(content=typed))
                continue
            if m not in self._messages:
                new_messages.append(m)
        self._messages.extend(new_messages)
        turn_log.extend(new_messages)
        if log:
            self._log_turn(turn_log)
        return new_messages

    def _log_turn(self, messages: List[BaseMessage]) -> None:
        """Append this turn to the session log, if one is attached (best-effort).

        The client sets ``session_log`` when session persistence is on; a plain
        agent (unit tests, embedded use) has none and this is a no-op.
        """
        self._task_logged = True
        self._last_turn_messages = list(messages)
        log = getattr(self, "session_log", None)
        if log is None or not messages:
            return
        try:
            log.log_turn(messages)
        except Exception as e:  # noqa: BLE001 — a log must never break a turn
            logger.debug(f"Session log write failed: {e}")

    def _last_visible_from(self, messages: List[BaseMessage]) -> str:
        """Most recent visible AI text (to salvage a cut-short answer), or ""."""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                visible = self._extract_visible(msg.content)
                # A marker is bookkeeping, not an answer — never surface either of
                # them to the user as "the work so far".
                if (
                    visible
                    and visible.strip() != INTERRUPTED_MARKER
                    and not turn_failure.is_failure_marker(visible)
                ):
                    return visible
        return ""

    def _last_tool_result(self, messages: List[BaseMessage]) -> str:
        """Most recent ToolMessage content (trimmed to 500 chars), or "" — to
        salvage something useful when the model ends on an empty post-tool turn."""
        for msg in reversed(messages):
            if isinstance(msg, ToolMessage):
                text = str(msg.content).strip()
                if text:
                    return text[:500]
        return ""

    def clear_messages(self) -> None:
        """Clear the message history."""
        self._messages.clear()
        self._last_answer_route = None
        self._thinking = None
        self._last_input_tokens = None  # context is small again
        if getattr(self, "_request_budget", None) is not None:
            self._request_budget.reset()
        self._preapproved_bash = []  # plan-scoped approvals don't outlive a clear
        self._execute_plan_route = False  # plan-execution route pin is plan-scoped
        self.retire_background_work()

    def retire_background_work(self) -> None:
        """Prevent jobs from the replaced conversation delivering into its successor."""
        self._activity.clear()
        registry = getattr(self, "_bg_agents", None)
        if registry is not None:
            registry.reset_delivery()
