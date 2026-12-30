"""LangGraph-based client implementation."""

import asyncio
import json
import os
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage
from mcp import StdioServerParameters

from mnemoai.client import doctor, hooks
from mnemoai.client.agent import auto_approve, mid_turn, supervised_turn, turn_failure
from mnemoai.client.agent.agent import LangGraphAgent
from mnemoai.client.agent.message_codec import (
    convert_langchain_messages_to_strands,
    convert_strands_messages_to_langchain,
)
from mnemoai.client.agent.reasoning_utils import (
    extract_visible_text,
    without_reasoning,
)
from mnemoai.client.agent.router import ROUTE_TOOLS, QueryRouter
from mnemoai.client.context import context_injection, context_report, usage_tracker
from mnemoai.client.managers.agent_conversation_manager import (
    AgentConversationManager,
    CompactionError,
    messages_to_dict_list,
)
from mnemoai.client.managers.user_profile_manager import UserProfileManager
from mnemoai.client.mcp.mcp_config import load_external_servers
from mnemoai.client.mcp.mcp_tool_wrapper import MultiMCPClient
from mnemoai.client.memory.episodic_compaction import compact_stores
from mnemoai.client.memory.episodic_memory import EpisodicMemoryManager
from mnemoai.client.memory.learning import LearningQueue, exchange_context
from mnemoai.client.memory.memory_store import MemoryStore
from mnemoai.client.memory.model_dir_merge import learning_directory, model_learning_key
from mnemoai.client.memory.playbook_context import split_prompt
from mnemoai.client.memory.playbook_store import PlaybookStore
from mnemoai.client.memory.reflector import Reflector, current_turn_messages
from mnemoai.client.memory.steering_store import SteeringState, state_for
from mnemoai.client.reviews import review, work_review
from mnemoai.client.sessions import (
    restart_state,
    rewind,
    session_artifacts,
    transcript_export,
)
from mnemoai.client.sessions.session_log import (
    SessionLog,
    branch_session,
    first_user_prompt,
    read_session,
    session_lease,
    turn_summaries,
)
from mnemoai.client.ui import clipboard, review_view, turn_view
from mnemoai.client.ui.command_feedback import render_steering_notices
from mnemoai.client.ui.spinner import WRAP_UP_LABEL, Spinner
from mnemoai.client.ui.streaming_callback import StreamingCallbackHandler
from mnemoai.client.workspace import diff_report, file_ledger, provenance
from mnemoai.models import area_models
from mnemoai.models.controllers.llm_controller import LangChainLLMController
from mnemoai.utils.atomic_write import atomic_write_text
from mnemoai.utils.config import config, conversation_window
from mnemoai.utils.exceptions import leaf_exception
from mnemoai.utils.logger import exception_line, log_file_hint, logger
from mnemoai.utils.paths import (
    LOG_MAX_AGE_DAYS,
    SESSION_MAX_AGE_DAYS,
    conversations_dir,
    instance_id,
    plans_dir,
    sanitize_model_name,
    sweep_old_logs,
    sweep_old_plans,
    sweep_old_rag_artifacts,
    sweep_old_sessions,
)
from mnemoai.utils.review_protocol import is_feedback


class LangGraphClient:
    """LangGraph-based client for AI assistant."""

    def __init__(
        self,
        verbose: bool = False,
    ) -> None:
        self.verbose_mode = verbose
        self._steering_state = SteeringState()
        self._steering_revision = 0

        # Keep standalone server parameters available to callers that explicitly
        # need stdio. The interactive client uses the same tools in-process.
        import mnemoai

        pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(mnemoai.__file__)))
        # Pin this instance's id BEFORE copying the env so the MCP subprocess
        # inherits the same MNEMOAI_INSTANCE_ID — both halves then resolve the
        # same per-instance session-pointer file (multiple tabs don't clobber).
        instance_id()
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = pkg_parent + (os.pathsep + existing if existing else "")

        self.server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mnemoai.server.server"],
            env=env,
        )
        # Built-ins use memory transport; external servers retain their own
        # processes and their tools are merged as before.
        external_servers = load_external_servers()
        self.mcp_client = MultiMCPClient(None, external_servers)

        # Snapshot the tool hooks now: any complaint about the file belongs at
        # startup, not in the middle of a turn, and the snapshot is what runs for
        # the rest of the session (see client/hooks.py).
        hooks.active()

        self._learning_model = dict(config.get("MODEL_ID", {}) or {})
        self._learning_profile = config.get("PROFILE", {}).get("NAME", "default")
        self._learned_blocks: tuple[str, str] = ("", "")
        self._learning_dir: Path | None = None
        self._memory_queue = LearningQueue()
        self._profile_memory = MemoryStore()
        self.profile_manager = UserProfileManager(model_scope=model_learning_key(self._learning_model))
        self.system_prompt = self._build_system_prompt()

        self.session_id = self._new_session_id()

        self.agent: Optional[LangGraphAgent] = None
        self.tools = None
        self.model = None

        # User-toggled (/plan), enforced client-side: hard-blocks mutating/exec
        # tools and tells the model to research + present a plan.
        self.plan_mode_active: bool = False

        # User-toggled (/auto), plan mode's opposite: which confirmation
        # categories run WITHOUT asking. A tier name from `auto_approve.MODES`,
        # read per tool call by the confirmation gate. Session-scoped and
        # restored only for an internal configuration restart; an ordinary new
        # run starts back at "off".
        self.auto_approve_mode: str = auto_approve.DEFAULT_MODE
        self.reviewer = review.Reviewer(
            enabled=config.get("ENABLE_REVIEW", False) is True
        )

        # Set by the pinned UI, which shows the context size in its footer: the
        # per-turn `[Context: N tokens]` line then has nothing left to add and is
        # suppressed (see :meth:`_print_context_size`).
        self.status_footer_active: bool = False

        self.llm_controller = LangChainLLMController(verbose=self.verbose_mode)
        # Cache of same-provider models built for a custom sub-agent's 'model'
        # override (keyed by model name), so repeated spawns don't rebuild.
        self._subagent_model_cache = {}
        # Cache of per-area models (config AREA_MODELS), keyed by area name. A None
        # entry is a real answer — "this area has no override, or building it
        # failed" — so a failure is reported once, not on every turn.
        self._area_model_cache = {}

        self.conversation_manager = AgentConversationManager(
            max_tokens=conversation_window(config)
        )

        self.spinner = Spinner()
        self.spinner_lock = threading.Lock()
        self.callback_handler = StreamingCallbackHandler(
            spinner=self.spinner,
            spinner_lock=self.spinner_lock,
        )

        self.episodic_memory = None
        if config.get("ENABLE_EPISODIC_MEMORY", False):
            try:
                self._initialize_episodic_memory()
            except Exception as e:
                logger.warning("Episodic memory is unavailable this session: %s", e)

        self.reflector = None
        self.playbook = None
        if config.get("ENABLE_PLAYBOOK", True):
            self._initialize_playbook()

        self.previous_query = None
        self.previous_response = None
        self.previous_messages = None

        # The currently-"open" conversation file: set on load or first save so a
        # bare /save overwrites it; reset by /clear.
        self.current_conversation_path = None

    def _build_system_prompt(self) -> str:
        """Delegates to :func:`context_injection.build_system_prompt`."""
        return context_injection.build_system_prompt(self)

    def _system_prompt_with_playbook(self) -> str:
        """``system_prompt`` plus the playbook block, as handed to the agent."""
        if not self.playbook:
            return self.system_prompt
        playbook_context = self._get_playbook_context()
        if not playbook_context:
            return self.system_prompt
        return f"{self.system_prompt}\n\n{playbook_context}"

    def refresh_playbook_context(self):
        """Replace only generated notes; preserve the conversation and its summary."""
        agent = getattr(self, "agent", None)
        if agent is None:
            return
        self.system_prompt = "\n\n".join(filter(None, split_prompt(self.system_prompt)))
        base, summary = split_prompt(agent.system_prompt)
        block = self._get_playbook_context()
        agent.system_prompt = "\n\n".join(filter(None, (base, block, summary)))
        for i, msg in enumerate(agent.messages):
            if isinstance(msg, SystemMessage):
                agent.messages[i] = agent._system_message()

    @staticmethod
    def _sanitize_for_path(name: str | None) -> str:
        """Delegate to ``utils.paths.sanitize_model_name`` (kept for callers)."""
        return sanitize_model_name(name)

    def _model_scoped_dir(self) -> str:
        """``<app_home>/{profile}/models/{model}/`` (created) — episodic memory
        and the playbook are model-scoped so switching models doesn't mix them."""
        if self._learning_dir is None:
            self._learning_dir = learning_directory(self._learning_model, self._learning_profile)
        return str(self._learning_dir)

    def model_memory_store(self) -> MemoryStore:
        """Curated behavioral lessons for this client’s original model and profile."""
        return MemoryStore(path=Path(self._model_scoped_dir()) / "MEMORY.md")

    def _initialize_episodic_memory(self) -> None:
        """Initialize episodic memory (model-scoped)."""
        logger.debug("Initializing episodic memory...")

        embed_model_config = config.get("RAG", {}).get("EMBED_MODEL_ID")
        if not embed_model_config:
            raise ValueError(
                "RAG.EMBED_MODEL_ID must be configured for episodic memory"
            )

        # Model-scoped so switching models doesn't contaminate the vector store.
        episodic_path = os.path.join(self._model_scoped_dir(), "episodic_memory")
        os.makedirs(episodic_path, exist_ok=True)

        # Reclaim the legacy per-episode tool payload BEFORE any store is opened:
        # the repair is raw SQL on a closed database (the Chroma API would append
        # a write-ahead record per update and grow what it shrinks). Every model's
        # store, not just this session's — those bytes are the same bytes, and a
        # store nobody opens again would keep them forever. Best-effort.
        try:
            compact_stores(Path(self._model_scoped_dir()).parent)
        except Exception as e:
            logger.debug(f"Episodic storage compaction skipped: {e}")

        store_type = (
            config.get("EPISODIC_MEMORY", {}).get("STORE_TYPE", "chromadb").lower()
        )

        from mnemoai.models.controllers.embeddings_controller import (
            EmbeddingsController,
        )

        embeddings_controller = EmbeddingsController(embed_model_config)

        self.episodic_memory = EpisodicMemoryManager(
            persist_path=episodic_path,
            store_type=store_type,
            embeddings_controller=embeddings_controller,
        )
        self.episodic_memory.cleanup(max_episodes=1000, max_age_days=90)
        logger.debug(f"✓ {store_type.upper()} episodic memory initialized")

    def _initialize_playbook(self) -> None:
        """Initialize the local learner and playbook store."""
        self._playbook_error = None
        try:
            self._open_playbook()
        except Exception as e:
            self.reflector = self.playbook = None
            self._playbook_error = str(e)
            logger.warning(
                "Playbook unavailable; conversation remains available: %s",
                e,
                extra={"console": False},
            )

    def _open_playbook(self) -> None:
        """Open optional learning stores; the caller owns graceful degradation."""
        logger.debug("Initializing ACE Playbook...")

        # Model-scoped so one model's strategies don't leak into another's runs.
        playbook_path = os.path.join(self._model_scoped_dir(), "playbook")
        os.makedirs(playbook_path, exist_ok=True)

        self.reflector = Reflector(persist_path=playbook_path)
        self.playbook = PlaybookStore(
            persist_path=playbook_path,
            max_entries=config.get("PLAYBOOK", {}).get("MAX_ENTRIES", 500),
        )

        if self.playbook.error:
            self._playbook_error = self.playbook.error
            return
        stats = self.playbook.get_stats()
        self._playbook_error = None
        logger.debug(f"✓ Playbook initialized ({stats['total_entries']} entries)")

    def reload_playbook_settings(self) -> bool:
        """Apply playbook-only tuning without replacing models or the conversation."""
        try:
            config.reload()
            if not config.get("ENABLE_PLAYBOOK", True):
                self.playbook = self.reflector = None
                self._playbook_error = None
            else:
                settings = config.get("PLAYBOOK", {}) or {}
                limit = int(settings.get("MAX_ENTRIES", 500))
                if limit < 1:
                    raise ValueError("Invalid playbook capacity")
                if self.playbook is None:
                    self._open_playbook()
                if self.playbook is None:
                    raise RuntimeError("Playbook did not open")
                self.playbook.max_entries = limit
            self.refresh_playbook_context()
            if self.playbook is not None and getattr(self.playbook, "error", None):
                return False
            return True
        except Exception as e:
            logger.warning("Could not apply playbook settings: %s", e)
            return False

    def start(self, verbose: bool = False) -> None:
        """Start the client and initialize the agent."""
        try:
            self.verbose_mode = verbose
            self.refresh_steering()

            # Startup housekeeping: prune stale approved-plan files so the plans
            # dir doesn't grow without bound (best-effort, never blocks startup).
            try:
                sweep_old_plans()
            except Exception as e:
                logger.debug(f"Plan sweep skipped: {e}")

            # Prune ORPHANED per-session RAG/chunk artifacts left behind by an
            # instance that never got to clean up (a closed terminal tab, a kill).
            # Reclaimed as soon as the pid in the name is gone, else by age — a
            # concurrently-running instance's files are never deleted under either
            # rule (the multi-tab delete-all bug: exit no longer wildcard-sweeps).
            try:
                sweep_old_rag_artifacts()
            except Exception as e:
                logger.debug(f"RAG artifact sweep skipped: {e}")

            # Expire old resumable session transcripts (age-based, every project
            # dir). `/save` files live elsewhere and are never swept.
            try:
                sweep_old_sessions(self._session_max_age_days())
            except Exception as e:
                logger.debug(f"Session sweep skipped: {e}")

            # Expire old log files. Rotation bounds one noisy run; only age
            # bounds a year of quiet ones.
            try:
                sweep_old_logs(self._log_max_age_days())
            except Exception as e:
                logger.debug(f"Log sweep skipped: {e}")

            # Fail fast if prompts.yaml is missing a required prompt (a feature's
            # prompt is required when that feature is enabled).
            config.validate_prompts(
                routing=config.get("ENABLE_ROUTING", False),
                orchestration=config.get("ENABLE_ORCHESTRATION", False),
            )

            # The model and the MCP servers have nothing to say to each other, so
            # they are built at the same time. Both are mostly WAITING — the
            # servers on subprocesses that have to spawn and answer
            # `initialize()`, the model on the provider SDK's import plus
            # credential and endpoint resolution — and in line the user paid the
            # sum of the two before the first prompt appeared.
            starting = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model")
            try:
                model_ready = starting.submit(
                    self.llm_controller.initialize_model,
                    callbacks=[self.callback_handler],
                )
                background_tools = (
                    self.mcp_client.start_background()
                    if isinstance(self.mcp_client, MultiMCPClient)
                    else None
                )
                with self.mcp_client:
                    self.tools = (
                        background_tools
                        if background_tools is not None
                        else self.mcp_client.list_tools_sync()
                    )
                    logger.info(f"Loaded {len(self.tools)} tools from MCP server")

                    if config.get("ENABLE_RAG", False):
                        self._initialize_rag_session()
                    self._initialize_chunk_cache()

                    # Joined here, at the first line that needs the model: a
                    # provider that can't be reached still fails startup, with the
                    # same exception and from the same place as before.
                    model_ready.result()
                    self.model = self.llm_controller.get_model()

                    # Append playbook context to the system prompt.
                    system_prompt_with_context = self._system_prompt_with_playbook()

                    router = None
                    tool_routes = None
                    if config.get("ENABLE_ROUTING", False):
                        # Classification is one label per turn, so it may run on its own
                        # (typically smaller) model; None falls back to the main one.
                        router = QueryRouter(self._area_model("ROUTER") or self.model)
                        tool_routes = ROUTE_TOOLS
                        logger.info("Query routing enabled")

                    # Orchestration requires routing.
                    orchestrator_enabled = (
                        config.get("ENABLE_ORCHESTRATION", False) and router is not None
                    )
                    if orchestrator_enabled:
                        logger.info("Orchestrator enabled for complex tasks")

                    self._external_catalog = None
                    startup = getattr(self.mcp_client, "_startup", None)
                    members = getattr(startup, "members", ())
                    for _, wrapper in members[1:]:
                        wrapper.on_task_progress = lambda ident, status: self.spinner.set_label(
                            f"MCP task {ident[:32]}: {status}")
                    if len(members) > 1 and config.get("MCP_TOOL_DISCOVERY", True):
                        from mnemoai.client.mcp.tool_catalog import ExternalToolCatalog

                        self._external_catalog = ExternalToolCatalog(
                            self, self.tools, [name for name, _ in members[1:]]
                        )
                        self.tools = self._external_catalog.binding()
                    self.agent = LangGraphAgent(
                        model=self.model,
                        tools=self.tools,
                        system_prompt=system_prompt_with_context,
                        verbose=self.verbose_mode,
                        callbacks=[self.callback_handler],
                        router=router,
                        tool_routes=tool_routes,
                        orchestrator_enabled=orchestrator_enabled,
                        plan_mode_provider=lambda: self.plan_mode_active,
                        auto_approve_provider=lambda: self.auto_approve_mode,
                    )
                    self.agent._playbook_context_provider = self._get_playbook_context
                    # Mid-loop compaction hook: the agent calls this (sync) before a
                    # model call when history exceeds its high-water mark, reusing the
                    # same manager as the post-turn /compact path.
                    self.agent._compact_provider = self._compact_now
                    from mnemoai.client.context.request_budget import RequestBudget
                    self.agent._request_budget = RequestBudget()
                    self._worker_compaction_slot = threading.BoundedSemaphore(1)
                    self.agent._worker_compact_provider = self._compact_worker_context
                    # Attribute usage to the configured model, and let the router
                    # (a model call the user never sees) count toward the same totals.
                    self.agent.usage_model_name = self.model_name_for_log() or "model"
                    if router is not None:
                        router.usage = self.agent.usage
                        # Under its own model the router's tokens are attributed to THAT
                        # model, so /usage shows what each area actually cost.
                        router.usage_model_name = self._area_usage_name("ROUTER")
                    # Own model for task decomposition, when configured (None = main).
                    self.agent.orchestrator_model = self._area_model("ORCHESTRATOR")
                    # Per-agent model override (custom sub-agent frontmatter 'model'):
                    # build a same-provider model with the NAME swapped, on demand.
                    self.agent._subagent_model_factory = self._subagent_model_factory
                    # Append-only session transcript for `--resume`, scoped to the
                    # launch directory. Independent of /save (user-curated, never
                    # swept); this one expires on age.
                    self._attach_session_log()
                    # Let a blocking MCP tool call notice Esc. The worker parks in an
                    # uninterruptible wait, so without this probe a cancel can't land
                    # until the call's deadline — up to ten minutes on a long tool.
                    probe = getattr(self.mcp_client, "set_cancel_probe", None)
                    if probe is not None:
                        probe(
                            lambda: self.agent is not None and self.agent._cancelled()
                        )

            finally:
                # Nothing left to join: the result was either collected above
                # or startup is already failing. Don't hold the boot for a
                # thread whose work nobody is waiting on any more.
                starting.shutdown(wait=False)

        except Exception as e:
            # exc_info, not format_exc(): the traceback belongs in the log file,
            # and the console formatter keeps the screen to one line.
            logger.error(f"Client start failed: {e}", exc_info=True)
            shutdown = getattr(self.mcp_client, "shutdown", None)
            if shutdown is not None:
                shutdown()
            raise e

    def refresh_tools(self, *, wait=False) -> None:
        """Adopt a complete discovery snapshot only between model turns."""
        if not isinstance(self.mcp_client, MultiMCPClient):
            return
        if self.mcp_client._startup is None:
            return
        if getattr(self, "_external_catalog", None) is not None:
            # Status refreshes may discover schemas, but never change the tools
            # published for the current turn.
            self.mcp_client.finish_startup(wait=wait)
            return
        if wait and any(
            s.state == "connecting" for s in self.mcp_client.startup_status()
        ):
            self.spinner.set_label("Connecting external tools")
        tools = self.mcp_client.finish_startup(wait=wait)
        if wait:
            self.spinner.set_label("Thinking")
        if tools is not self.tools and self.agent is not None:
            self.agent.rebind_tools(tools)
            self.tools = tools

    def query(self, prompt: str) -> str:
        """Send a query to the agent and return its response."""
        user_request = prompt
        self._learning_context = ""
        if not self.agent:
            raise RuntimeError("Client not started. Call start() first.")
        budget = getattr(getattr(self.agent, "usage", None), "token_budget", 0)
        if isinstance(budget, int) and budget > 0 and self.agent.usage.totals()["total_tokens"] >= budget:
            self.agent._last_turn_stopped = True
            message = "Reported session token budget reached. Use /budget to change it."
            print(message)
            return message
        if isinstance(self.agent, LangGraphAgent):
            self.agent._last_turn_stopped = False

        self.callback_handler.reset()
        with self.spinner_lock:
            self.spinner.start()

        # Delivery-only turn (empty prompt): a background sub-agent finished and
        # we're auto-triggering a turn to surface it. Skip the per-turn prompt
        # injections (episodic/plan/steering) — there's no user prompt to frame —
        # and let the agent run on the drained completion messages alone.
        delivery_only = not (prompt or "").strip()
        journal = vars(self.agent).get("_durable_task")
        review_capture = None
        review_work = None
        review_context = []

        try:
            self.refresh_steering(notify=True)
            self._playbook_task = prompt
            if isinstance(self.agent, LangGraphAgent):
                # invoke() normally resets this, but discovery precedes invoke.
                self.agent._cancel_event.clear()
                catalog = getattr(self, "_external_catalog", None)
                if catalog is None:
                    self.refresh_tools(wait=True)
                else:
                    catalog.prepare(user_request)
            reviewer = getattr(self, "reviewer", None)
            if reviewer is not None and reviewer.enabled:
                if not delivery_only and not work_review.obvious_conversation(prompt):
                    try:
                        if isinstance(self.agent, LangGraphAgent):
                            review_work = work_review.WorkReview(
                                self, prompt, review_context
                            )
                        else:
                            # Compatibility for embedded agents without lifecycle hooks.
                            review_capture = reviewer.begin(prompt)
                            self._publish_review("waiting", announce=False)
                        review_context.append(
                            {
                                "id": "initial-policy",
                                "kind": "execution_constraints",
                                "text": f"At task start: plan mode={self.plan_mode_active}; "
                                f"auto tier={getattr(self, 'auto_approve_mode', 'off')}.",
                            }
                        )
                        for message in list(self.agent.messages)[-6:]:
                            kind = getattr(message, "type", "")
                            if kind in {"human", "ai"} and getattr(
                                message, "content", None
                            ):
                                visible = extract_visible_text(message.content)
                                if kind == "human":
                                    visible = turn_view.user_prompt_text(visible)
                                if not visible:
                                    continue
                                review_context.append(
                                    {
                                        "id": f"prior-{len(review_context) + 1}",
                                        "kind": (
                                            "prior_user_request"
                                            if kind == "human"
                                            else "prior_actor_statement"
                                        ),
                                        "text": visible,
                                    }
                                )
                    except Exception as e:
                        logger.error(
                            "Review evidence unavailable (%s)",
                            type(e).__name__,
                            exc_info=True,
                            extra={"console": False},
                        )
                        reviewer.incomplete(
                            "Evidence capture unavailable; no review performed."
                        )["unavailable"] = True
                        self._publish_review("complete", reviewer.last)
                else:
                    reviewer.reset(clear_task=False)
            self.agent._work_review = review_work
            self.agent._review_capture = review_capture
            self.agent._completion_supervisor = (
                (
                    lambda state, steps: self._supervise_turn(
                        review_capture, state, review_context, steps
                    )
                )
                if review_capture is not None
                else None
            )
            self.refresh_learned_context()
            self._reflection_messages = []
            if getattr(self, "playbook", None):
                self.refresh_playbook_context()
                self._playbook_exposed_ids = list(
                    getattr(self, "_playbook_selected_ids", [])
                )
                log = getattr(self.agent, "session_log", None)
                self._learning_turn = getattr(self, "_learning_turn", 0) + 1
                self._reflection_source = {
                    "session_id": getattr(log, "session_id", None) or self.session_id,
                    "turn": log.next_turn if log is not None else self._learning_turn,
                }
            if not delivery_only and self.episodic_memory:
                try:
                    prompt = self._inject_episodic_context(prompt)
                except Exception as e:
                    logger.warning(
                        "Episodic recall unavailable; continuing this request: %s", e
                    )

            # Plan mode: remind the model per-turn that it's read-only (the
            # system prompt is frozen at session start).
            if not delivery_only and self.plan_mode_active:
                prompt = self._plan_mode_reminder() + prompt

            # STEERING.md/CLAUDE.md: user-authored always-on instructions, prepended
            # last so they LEAD the prompt (highest priority). Re-read each turn;
            # stripped before storage, so compaction never summarizes them away.
            if not delivery_only:
                steering = self._steering_reminder()
                if steering:
                    prompt = steering + prompt
                    if review_capture is not None or review_work is not None:
                        review_context.append(
                            {
                                "id": "steering",
                                "kind": "user_steering",
                                "text": steering,
                            }
                        )

            if journal is not None and not delivery_only:
                prompt = ("<task-journal>Local execution history. Reuse completed work; "
                          "verify interrupted work before retrying.\n" + journal.context()
                          + "\n</task-journal>\n" + prompt)
            with self.mcp_client:
                before = list(self.agent.messages)
                if playbook := getattr(self, "playbook", None):
                    try:
                        playbook.record_exposure(self._playbook_exposed_ids)
                    except Exception:
                        logger.warning(
                            "Could not record playbook exposure",
                            exc_info=True,
                            extra={"console": False},
                        )
                try:
                    response = (
                        self.agent.invoke(prompt, request=user_request)
                        if isinstance(self.agent, LangGraphAgent)
                        else self.agent(prompt)
                    )
                finally:
                    self.agent._completion_supervisor = None
                    if review_work is not None:
                        review_capture = review_work.capture
                    if (
                        getattr(self, "reflector", None)
                        and self.agent.messages != before
                    ):
                        turn = getattr(self.agent, "_last_turn_messages", None)
                        self._reflection_messages = (
                            list(turn)
                            if isinstance(turn, list)
                            else current_turn_messages(self.agent.messages)
                        )
                if (not delivery_only and config.get("ENABLE_MEMORY", True)
                        and config.get("ENABLE_MEMORY_AUTO_EXTRACTION", False)):
                    turn = getattr(self.agent, "_last_turn_messages", None)
                    current = turn if isinstance(turn, list) else current_turn_messages(self.agent.messages)
                    self._learning_context = exchange_context(before, current)
                if review_capture is not None:
                    if review_work is not None:
                        review_work.finalize()
                    if self.reviewer.last is None:
                        if isinstance(self.agent, LangGraphAgent):
                            self.reviewer.incomplete(
                                "The actor stopped before normal completion; no correction was started."
                            )
                            self._save_review_report(self.reviewer.last)
                            self._publish_review("complete", self.reviewer.last)
                        else:
                            # An embedded/custom agent may not implement the turn hook.
                            self._finish_review(
                                review_capture, response, review_context
                            )
                    else:
                        self._save_review_report(self.reviewer.last)
                elif review_work is not None and self.reviewer.last is not None:
                    self._save_review_report(self.reviewer.last)

                if hasattr(self.agent, "_code_formatter"):
                    self.agent._code_formatter.flush()

                if review_capture is not None:
                    # Drafts may have streamed before the verdict was known. End
                    # with the returned actor answer, never with reviewer prose.
                    try:
                        pending = any(
                            getattr(self.agent, "background_status", lambda: (0, 0))()
                        )
                        print(
                            "\n"
                            + review_view.final_answer(
                                response,
                                self.reviewer.last,
                                pending_agents=pending,
                            ),
                            flush=True,
                        )
                    except Exception:
                        logger.debug("Could not render reviewed answer", exc_info=True)

                # The answer has streamed, but the prompt is NOT free yet — and
                # the stream stopped the spinner at its first token (text was
                # visible then, so that stop is right). What follows holds the
                # turn for as long as the conversation is large: building the
                # summary twin, counting the whole history against the budget,
                # evicting old tool results, possibly a full LLM summary, then
                # profile learning. Without a spinner here the app goes silent
                # with no answer yet marked complete and reads as hung.
                with self.spinner_lock:
                    self.spinner.start(WRAP_UP_LABEL)
                try:
                    try:
                        asyncio.run(
                            self.conversation_manager.manage_messages(
                                self, self._summary_model(), self.agent
                            )
                        )
                    except CompactionError as e:
                        logger.warning(
                            "Post-answer compaction failed; keeping the answer: %s", e
                        )

                    self._profile_turn()
                finally:
                    # Stopped HERE, not in the outer finally: the context line
                    # below prints, and in the stdout spinner mode (the only one
                    # that prints it) an animating frame would overwrite it.
                    with self.spinner_lock:
                        self.spinner.stop()

                self._print_context_size()

                if self.episodic_memory:
                    self.previous_query = prompt
                    self.previous_response = response
                    self.previous_messages = self.agent.messages.copy()

                if journal is not None:
                    if self.agent._last_turn_stopped:
                        journal.stop("paused")
                    else:
                        journal.finish(response, pending=any(self.agent.background_status()))
                    if journal.owner.closed:
                        if journal.data["status"] == "paused":
                            self.agent._last_turn_stopped = True
                            print(f"Task {journal.data['id']} paused with unresolved work. Use /task status.")
                        self.agent._durable_task = None
                return response

        except KeyboardInterrupt:
            if journal is not None and not journal.owner.closed:
                journal.stop("cancelled")
                self.agent._durable_task = None
            if isinstance(self.agent, LangGraphAgent):
                self.agent._last_turn_stopped = True
            with self.spinner_lock:
                self.spinner.stop()
            if review_work is not None and review_capture is None:
                self.reviewer.view = None
            if review_capture is not None:
                self._publish_review(
                    "complete",
                    self.reviewer.incomplete(
                        "Actor execution cancelled; completed work is retained.",
                        preserve=True,
                    ),
                )
                self._save_review_report(self.reviewer.last)
            return "Operation was cancelled."

        except Exception as e:
            # Clean user-facing message for any model/MCP/runtime failure.
            if journal is not None and not journal.owner.closed:
                journal.stop("paused")
                self.agent._durable_task = None
            if isinstance(self.agent, LangGraphAgent):
                self.agent._last_turn_stopped = True
            with self.spinner_lock:
                self.spinner.stop()
            if review_capture is not None:
                self._publish_review(
                    "complete",
                    self.reviewer.incomplete(
                        "Actor execution failed; completed work is retained.",
                        preserve=True,
                    ),
                )
                self._save_review_report(self.reviewer.last)
            # ONE report per failure: the print below IS the user-facing error,
            # so the record is file-only — a second red line about the same
            # exception is noise. The traceback never leaves the log file.
            logger.error(
                f"Query failed: {exception_line(e)}",
                exc_info=True,
                extra={"console": False},
            )
            # NAME the recovery rather than implying it. Which command actually
            # unsticks this depends on the failure (see turn_failure), and a turn
            # that dies without saying leaves the user to guess between /rewind,
            # /compact, /models and starting over.
            recovery = turn_failure.recovery_advice(e) or (
                "Your conversation is intact — please try again or rephrase."
            )
            msg = (
                "Something went wrong while processing that request "
                f"({type(leaf_exception(e)).__name__}). {recovery}"
            )
            # The turn errored before/without streaming an answer, so PRINT this
            # (nothing else will) — otherwise the turn ends silently with only
            # the traceback in the log and no user-facing message. Two lines in
            # the app's own shape: what failed, then what to do about it.
            details = log_file_hint()
            print(
                f"\n\033[91m✗ {exception_line(e)}\033[0m\n"
                f"\033[90m  {recovery}"
                f"{f'  Details: {details}' if details else ''}\033[0m",
                flush=True,
            )
            return msg

        finally:
            self.agent._review_capture = None
            self.agent._completion_supervisor = None
            self.agent._work_review = None
            with self.spinner_lock:
                self.spinner.stop()

    def _supervise_turn(self, capture, state, context, steps, time_limit=None):
        """The hook runs before the agent commits this single user turn."""
        if self.agent is None:
            raise RuntimeError("Client not started. Call start() first.")
        fresh = state["messages"][getattr(self.agent, "_turn_seed_len", 0) :]
        response = self.agent._last_visible_from(fresh)
        if not response or mid_turn.has_pending(self.agent):
            self.reviewer.incomplete(
                "No completed answer, or new user guidance is pending; supervision stopped."
            )
            self._publish_review("complete", self.reviewer.last)
            return
        self.agent._emit_answer(response)
        self._finish_review(
            capture, response, context, state=state, steps=steps, time_limit=time_limit
        )

    def _save_review_report(self, report):
        log = getattr(self.agent, "session_log", None)
        if log is not None:
            try:
                log.log_review(report)
            except Exception:
                logger.warning(
                    "Could not persist the peer-review record; report remains available."
                )

    def _publish_review(self, phase, report=None, revision=0, *, announce=True):
        """Publish bounded display text without changing review decisions or history."""
        reviewer = getattr(self, "reviewer", None)
        if reviewer is None:
            return
        if report is not None and report is not reviewer.last:
            return  # a reset/replaced task must not publish a late UI verdict
        try:
            generation = reviewer._generation
            previous = reviewer.view
            display = review_view.snapshot(
                (id(reviewer), generation),
                phase,
                report,
                revision,
                details=review.render(report) if report else "",
            )
            if generation != reviewer._generation:
                return
            reviewer.view = display
            if report and report.get("unavailable"):
                if announce and reviewer.unavailable_notice():
                    print(
                        "\n\033[90mPeer review unavailable; continuing without it.\033[0m",
                        flush=True,
                    )
                return
            repeated = (
                phase == "complete"
                and previous is not None
                and previous.label == display.label
                and previous.summary == display.summary
            )
            if announce and not repeated:
                print(
                    "\n"
                    + review_view.compact(
                        display,
                        shutil.get_terminal_size().columns,
                    ),
                    flush=True,
                )
        except Exception:
            logger.debug("Could not render peer-review status", exc_info=True)

    def _review_options(self, context, checkpoint="completion") -> dict:
        """Use the same isolated reviewer, usage accounting and policy at every checkpoint."""
        try:
            overrides = area_models.reviewer_overrides()
            usage_name = str(overrides.get("NAME") or self.llm_controller.model_name)
            label = area_models.label(
                overrides,
                self.llm_controller.model_name,
                self.llm_controller.model_type,
            )
        except Exception:
            usage_name = "reviewer unavailable"
            label = "configured reviewer (unavailable)"
        tracker = getattr(self.agent, "usage", None)
        usage_epoch = getattr(self, "_review_usage_epoch", 0)

        def account(result):
            if tracker is not None and usage_epoch == getattr(
                self, "_review_usage_epoch", 0
            ):
                tracker.record(result, usage_name)

        event = getattr(self.agent, "_cancel_event", None)

        def policy_context():
            return [
                *context,
                {
                    "id": "current-policy",
                    "kind": "execution_constraints",
                    "text": f"At {checkpoint}: plan mode={self.plan_mode_active}; "
                    f"auto tier={getattr(self, 'auto_approve_mode', 'off')}. "
                    "Refused/pending actions are not approved by this review.",
                },
            ]

        return dict(
            model_factory=lambda: self._area_model("REVIEWER"),
            model_label=label,
            context=policy_context,
            cancel=(lambda: event.is_set()) if event is not None else None,
            usage=account,
        )

    def _finish_review(
        self, capture, response, context, *, state=None, steps=0, time_limit=None
    ):
        """Completion review, including bounded corrections by the foreground actor."""
        self._publish_review("reviewing", announce=False)
        with self.spinner_lock:
            self.spinner.start("Reviewing completed work…")
        try:
            options = self._review_options(context)
            if state is None:
                report = self.reviewer.finish(
                    capture, response, time_limit=time_limit, **options
                )
                self._save_review_report(report)
            else:

                def progress(kind, item, revision):
                    with self.spinner_lock:
                        self.spinner.stop()
                    if kind == "review":
                        self._publish_review("feedback", item, revision)
                    else:
                        self._publish_review(
                            "correcting", item, revision, announce=False
                        )
                        print(
                            f"\n\033[90mChat model · draft correction {revision} "
                            "(review pending)\033[0m\n",
                            flush=True,
                        )

                self.reviewer.supervise(
                    capture,
                    response,
                    steps=steps,
                    actor=lambda feedback, budget: supervised_turn.continue_work(
                        self.agent, state, feedback, budget
                    ),
                    progress=progress,
                    time_limit=time_limit,
                    **options,
                )
                report = self.reviewer.last
        except Exception as exc:
            # Optional review must not turn a completed answer into a query failure.
            logger.error(
                "Review unavailable (%s); answer preserved",
                type(exc).__name__,
                exc_info=True,
                extra={"console": False},
            )
            report = self.reviewer.incomplete(
                f"Review unavailable ({type(exc).__name__}); task continues."
            )
            report["unavailable"] = True
        finally:
            with self.spinner_lock:
                self.spinner.stop()
        self._publish_review("complete", report)
        with self.spinner_lock:
            self.spinner.start(WRAP_UP_LABEL)

    def reload_review_settings(self):
        """Apply review limits in place without changing the session's on/off choice."""
        try:
            config.reload()
            review.settings()
            self.reviewer.reset()
            return True
        except Exception:
            return False

    def compact_conversation(self, focus_instructions: str = "") -> bool:
        """Manually compact the conversation (/compact); True if it ran.

        Summarizes older messages, keeping recent turns verbatim.
        ``focus_instructions`` optionally guides what the summary emphasizes.
        """
        if not self.agent:
            return False
        return asyncio.run(
            self.conversation_manager.compact(
                self, self._summary_model(), self.agent, focus_instructions
            )
        )

    def reload_inference_params(self) -> bool:
        """Re-read config and rebuild the model in place; True if it took effect.

        Backs ``/params`` for chat and auxiliary chat models only. Vision and
        embeddings are owned/cached separately, including in the MCP process;
        their saved changes require a restart and must not claim to apply here.

        A fresh controller is REQUIRED, not an ``initialize_model()`` on the
        existing one: ``LangChainLLMController.__init__`` snapshots every param off
        config, while ``initialize_model`` only dispatches on the already-captured
        values — so reusing the controller silently keeps the OLD temperature.

        Every holder of a built model must be re-pointed or the change half-applies:
        the tool-bound ``model_with_tools`` and each entry of ``models_by_route``
        are derived bindings, the router keeps its own reference, and the summary
        twin, the per-area models and the sub-agent overrides are separate cached
        builds (dropped so they rebuild lazily off the new config).
        """
        if not self.agent:
            return False
        try:
            config.reload()
            controller = LangChainLLMController(verbose=self.verbose_mode)
            # Same streaming handler the boot path wires in, so tokens keep
            # reaching the UI on the rebuilt model.
            cbs: list[BaseCallbackHandler] | None = [self.callback_handler] if self.callback_handler else None
            controller.initialize_model(callbacks=cbs)
            model = controller.get_model()
            self.agent.rebind_model(model)
        except Exception as e:
            logger.error(f"Could not apply the new inference params: {e}")
            return False

        self.llm_controller = controller
        self.model = model
        # Rebuilt from the (now reloaded) config on next use.
        self._subagent_model_cache.clear()
        self._rederive_area_models()
        logger.info("Applied new inference params without restarting")
        return True

    def reload_area_models(self) -> bool:
        """Re-read config and re-point the per-area models; True if it took effect.

        Backs ``/models`` on an ``AREA_MODELS`` row. Such an edit says only which
        model an internal call runs on (classification, decomposition, the
        compaction summary) — the provider, name and connection of the model that
        writes the answer are untouched, as is everything the MCP subprocess fixed
        at boot — so replacing the process, and discarding the conversation with
        it, costs more than the change is worth.

        Deliberately narrower than :meth:`reload_inference_params`: the main model
        is NOT rebuilt, because its ``MODEL_ID`` block didn't change and each area
        variant is built through a peer controller that re-reads the config itself.
        """
        if not self.agent:
            return False
        try:
            config.reload()
            self._rederive_area_models()
        except Exception as e:
            logger.error(f"Could not apply the new area model: {e}")
            return False
        logger.info("Applied the new area model without restarting")
        return True

    def _rederive_area_models(self) -> None:
        """Drop the cached area models and re-point every holder from config.

        Shared by ``/params`` and ``/models``-on-an-area so the two can't drift.
        Clearing comes FIRST: reading an area before dropping its cache would
        re-install the pre-reload model. ``SUMMARY`` has no holder to re-point —
        ``_summary_model()`` rebuilds it lazily off the dropped cache.
        """
        self._area_model_cache = {}
        if hasattr(self, "_summary_model_cached"):
            del self._summary_model_cached
        if getattr(self, "reviewer", None) is not None:
            self.reviewer.reset()
        router = getattr(self.agent, "router", None)
        if router is not None:
            router.model = self._area_model("ROUTER") or self.model
            router.usage_model_name = self._area_usage_name("ROUTER")
        if self.agent is not None:
            self.agent.orchestrator_model = self._area_model("ORCHESTRATOR")

    def _summary_model(self):
        """The model used for compaction summaries.

        Defaults to a reasoning-DISABLED variant of the main model (built once,
        lazily): a summary doesn't benefit from a slow extended-thinking pass, and
        on a max-reasoning model that pass is the dominant cost of compaction.
        Provider-agnostic (the controller clears REASONING/REASONING_EFFORT, a
        no-op for providers without thinking). Set ``LLM.SUMMARIZATION_THINK: true``
        to keep thinking on (then the main model is reused). Falls back to the main
        model if building the variant fails.

        ``AREA_MODELS.SUMMARY`` overrides which model that variant is built from —
        compaction is a long, purely internal call, so it is the area where running
        a cheaper model pays most. The reasoning-off treatment still applies on top;
        ``SUMMARIZATION_THINK`` short-circuits to the main model and so ignores the
        override, since it means "summarize with the full model, thinking and all".
        """
        if config.get("LLM", {}).get("SUMMARIZATION_THINK", False):
            return self.model
        cached = getattr(self, "_summary_model_cached", "unset")
        if cached == "unset":
            try:
                cached = self.llm_controller.build_non_reasoning_model(
                    overrides=area_models.overrides_for("SUMMARY") or None
                )
            except Exception as e:
                logger.warning(
                    f"Non-reasoning summary model unavailable, using main model: {e}"
                )
                cached = self.model
            self._summary_model_cached = cached
        return cached

    def _forget_context_size(self) -> None:
        """Discard request measurements when the conversation history is replaced."""
        if self.agent is not None and hasattr(self.agent, "_last_input_tokens"):
            self.agent._last_input_tokens = None
            budget = getattr(self.agent, "_request_budget", None)
            if budget is not None:
                budget.reset()
        # /load, /resume, /branch and /rewind replace the task context too.
        self._playbook_task = ""
        if getattr(self, "reviewer", None) is not None:
            self.reviewer.reset()

    def _compact_worker_context(
        self, messages, *, force=False, cancelled=lambda: False
    ):
        """Summarize a worker's private context without changing the parent.

        Summaries share the existing summary model/accounting. Serialize worker
        compactions so each worker cannot independently fan out a full map pool.
        No memory learning, tool execution or parent history mutation occurs.
        """
        from mnemoai.client.agent.task_continuation import compact_read_repetitions

        manager = AgentConversationManager(
            max_tokens=self.conversation_manager.max_tokens
        )
        encoded = messages_to_dict_list(messages)
        before = manager.count_tokens(encoded)
        if not force and before < int(manager.max_tokens * 0.7):
            return None
        system = (
            messages[:1] if messages and isinstance(messages[0], SystemMessage) else []
        )
        body = messages[len(system) :]
        split = manager._split_keep_recent(body, 6)
        if split < 2:
            return None
        slot = getattr(self, "_worker_compaction_slot", None)
        acquired = False
        try:
            if slot is not None:
                while not cancelled():
                    if slot.acquire(timeout=0.1):
                        acquired = True
                        break
            if cancelled():
                return None
            model = self._summary_model()

            class CheckedModel:
                def __getattr__(self, name):
                    method = getattr(model, name)
                    # Advertise only call methods the underlying provider has.
                    if name == "ainvoke":

                        async def invoke_async(*args, **kwargs):
                            if cancelled():
                                raise CompactionError("Worker summary was cancelled")
                            return await method(*args, **kwargs)

                        return invoke_async
                    if name == "invoke":

                        def invoke_sync(*args, **kwargs):
                            if cancelled():
                                raise CompactionError("Worker summary was cancelled")
                            return method(*args, **kwargs)

                        return invoke_sync
                    return method

            summary = asyncio.run(
                manager.generate_summary(
                    messages_to_dict_list(compact_read_repetitions(body[:split])),
                    CheckedModel(),
                    "Preserve the worker's task, constraints, completed actions, failures, "
                    "remaining work and next action. This is a continuation, not task completion.",
                    record_usage=usage_tracker.recorder(
                        getattr(self.agent, "usage", None),
                        model,
                        getattr(self.agent, "usage_model_name", ""),
                    ),
                )
            )
            if cancelled() or self.agent is None:
                return None
            recent = self.agent._sanitize_tool_pairs(body[split:])
            fresh = (
                system
                + [
                    HumanMessage(
                        content="<worker-context-summary>\n"
                        + summary
                        + "\n</worker-context-summary>"
                    )
                ]
                + recent
            )
            if manager.count_tokens(messages_to_dict_list(fresh)) >= before:
                return None
            return fresh
        finally:
            if acquired and slot is not None:
                slot.release()

    def _compact_now(self, force: bool = False, *, still_over_budget=None) -> bool:
        """Mid-loop compaction hook the agent calls before each model call.

        Compacts when history exceeds the high-water mark (default 80% of
        ``MAX_CONVERSATION_TOKENS``; ``LLM.COMPACT_HIGH_WATER_TOKENS`` overrides,
        0 disables the proactive check). ``force`` (the overflow backstop) skips
        the budget check and keeps a smaller recent window. Safe to call from the
        synchronous agent loop — no event loop runs on this thread during
        ``agent(prompt)`` (MCP has its own daemon-thread loop). Returns True if it
        summarized anything."""
        if not self.agent:
            return False
        mgr = self.conversation_manager
        if not force:
            high_water = config.get("LLM", {}).get(
                "COMPACT_HIGH_WATER_TOKENS", int(mgr.max_tokens * 0.8)
            )
            if still_over_budget is None:
                if high_water <= 0 or self._estimate_context_tokens() <= high_water:
                    return False

            # Cheapest layer first: evict OLD tool-result bodies (no LLM call).
            # Eviction shrinks history and nulls the provider's exact count, so
            # re-measure with the (conservative) estimate; if that alone brings us
            # back under the high-water mark, skip the expensive full summary.
            if mgr.evict_old_tool_results(self.agent):
                remains_over = (
                    still_over_budget()
                    if still_over_budget is not None
                    else self._estimate_context_tokens() > high_water
                )
                if not remains_over:
                    self._log_eviction_checkpoint()
                    return True
        keep = 2 if force else config.get("LLM", {}).get("KEEP_RECENT_MESSAGES", 6)
        try:
            return asyncio.run(
                mgr._compact(self, self._summary_model(), self.agent, keep_recent=keep)
            )
        except Exception as e:
            logger.error(f"Mid-loop compaction failed: {e}")
            return False

    def _log_eviction_checkpoint(self) -> None:
        """Checkpoint an eviction-only compaction in the session transcript.

        Eviction is the one path that shrinks the context without summarizing
        anything, so ``_compact`` (which writes its own checkpoint) never runs and
        the transcript kept every tool result at its ORIGINAL size — a resume then
        replayed those and gave back exactly the tokens eviction had reclaimed,
        the same defect a summary checkpoint fixed one release earlier. Recorded
        with no summary: nothing was summarized away, the history is simply
        smaller. Best-effort, like every other transcript write.
        """
        log = getattr(self.agent, "session_log", None)
        if self.agent is None or log is None or not self.agent.messages:
            return
        try:
            log.log_compaction(kept=list(self.agent.messages))
        except Exception as e:  # noqa: BLE001 — never break a compaction
            logger.debug(f"Session log eviction checkpoint failed: {e}")

    def reflect_and_learn(self, task: str) -> None:
        """Learn locally from completed tool evidence; never build or invoke a model."""
        if not config.get("ENABLE_PLAYBOOK", True):
            return
        playbook = self.playbook
        if (
            not self.reflector
            or not playbook
            or getattr(self.playbook, "error", None)
        ):
            return

        if not self.agent:
            return

        try:
            messages = getattr(self, "_reflection_messages", None)
            if messages is None:
                messages = current_turn_messages(self.agent.messages)
            if not any(self.reflector._extract_tool_calls(msg) for msg in messages):
                return
            source = getattr(self, "_reflection_source", {})
            source_key = (source.get("session_id"), source.get("turn"))
            if source and source_key == getattr(self, "_last_reflected_source", None):
                return
            self._last_reflected_source = source_key
            failed_before = self.reflector.metrics["failed_calls"]
            total_before = self.reflector.metrics["total_tool_calls"]
            scope = os.path.realpath(os.getcwd())
            entries = self.reflector.reflect_on_trajectory(
                messages=messages,
                task=task,
                source=source,
                scope=scope,
                scope_to_last_turn=False,
                evidence_filter=lambda evidence: playbook.filter_learning_evidence(
                    evidence, scope
                ),
            )
            if self.reflector.metrics["total_tool_calls"] > total_before:
                playbook.record_exposure(
                    getattr(self, "_playbook_exposed_ids", []),
                    success=self.reflector.metrics["failed_calls"] == failed_before,
                )
            if entries:
                stored = playbook.append_batch(entries)
                logger.debug(
                    "Local learning: %d observations; %d records stored/updated",
                    len(entries),
                    stored,
                )
        except Exception as e:
            self.reflector.last_error = (
                f"Local learning unavailable ({type(e).__name__})"
            )
            logger.error(
                "Local learning failed: %s", e, exc_info=True, extra={"console": False}
            )

    def auto_extract_memory(self, query: str, response: str) -> None:
        """Distill durable facts from the last exchange into MEMORY.md, in the
        background (the auto-learning counterpart to the model calling the
        ``memory`` tool itself).

        Opt-in via ``ENABLE_MEMORY_AUTO_EXTRACTION`` (default off): unlike the
        ``memory`` tool, this writes WITHOUT a confirmation prompt, so it's gated
        behind its own toggle and confined to ``MEMORY.md`` (it can only add /
        consolidate scoped memory). Runs on an ordered background
        queue so the turn-end path doesn't block the UI on an extra model call.
        No-op when memory or the toggle is disabled, or the model isn't ready.
        """
        if not config.get("ENABLE_MEMORY", True):
            return
        if not config.get("ENABLE_MEMORY_AUTO_EXTRACTION", False):
            return
        if not self.model or not query or not response:
            return

        if response == "Operation was cancelled." or getattr(self.agent, "_last_turn_stopped", False) is True:
            return
        context = getattr(self, "_learning_context", "")
        stores = {"profile": self._profile_memory, "model": self.model_memory_store()}
        self._memory_queue.submit(
            self._profile_memory.path.parent,
            lambda: self._auto_extract_memory_worker(query, response, context, stores),
        )

    def finish_memory_learning(self) -> None:
        """Finish accepted turns before a normal quit or process replacement."""
        queue = getattr(self, "_memory_queue", None)
        if queue is not None:
            queue.finish()
            # A failed exec leaves this client running and able to learn again.
            self._memory_queue = LearningQueue()

    def _auto_extract_memory_worker(
        self, query: str, response: str, context: str = "",
        stores: dict[str, MemoryStore] | None = None,
    ) -> None:
        """Distill a completed exchange against the latest committed lessons."""
        try:
            template = config.prompt("MEMORY_EXTRACTION_PROMPT")
            if not template:
                return
            if stores is None:
                stores = {"profile": MemoryStore()}
            snapshots = {scope: store.read(strict=True) for scope, store in stores.items()}
            existing = "\n\n".join(
                f"{scope} memory:\n{snapshot.strip() or '(empty)'}"
                for scope, snapshot in snapshots.items()
            )
            exchange = f"User: {query}\n\nAssistant: {response}"
            if context:
                exchange = f"Context for interpreting the latest exchange:\n{context}\n\nLatest exchange:\n{exchange}"
            raw = self._invoke_model_once(template.format(existing_memory=existing, exchange=exchange))
            operations = self._parse_memory_ops(raw)
            for scope, store in stores.items():
                scoped = [op for op in operations if op.get("scope", "profile") == scope]
                if scoped:
                    store.apply_extracted(snapshots[scope], scoped)
        except Exception:
            logger.exception("Auto memory extraction failed", extra={"console": False})

    def refresh_learned_context(self) -> None:
        """Publish committed learning at the next user turn, retaining the active summary."""
        if self.agent is None or not hasattr(self, "_learned_blocks"):
            return
        try:
            if context_injection.learned_blocks(self) == self._learned_blocks:
                return
            base = self._build_system_prompt()
            _, summary = split_prompt(self.agent.system_prompt)
            self.system_prompt = "\n\n".join(filter(None, (base, summary)))
            self.agent.system_prompt = self.system_prompt
            for i, message in enumerate(self.agent.messages):
                if isinstance(message, SystemMessage):
                    self.agent.messages[i] = self.agent._system_message()
        except Exception:
            logger.warning("Could not refresh learned context", exc_info=True, extra={"console": False})

    def _subagent_model_factory(self, model_name: str):
        """Build a callback-free chat model for a custom sub-agent's ``model``
        override. Reuses the configured provider/TYPE/params, swapping only
        ``MODEL_ID.NAME`` (provider-agnostic — a cheap sub-agent runs a cheaper
        model of the SAME provider). Cached by name; returns None on failure so
        the caller falls back to the parent model."""
        if model_name in self._subagent_model_cache:
            return self._subagent_model_cache[model_name]
        model = None
        try:
            model = self.llm_controller.build_model_variant({"NAME": model_name})
        except Exception as e:
            logger.error(
                f"Sub-agent model override '{model_name}' failed to build; "
                f"using the default model: {e}"
            )
        self._subagent_model_cache[model_name] = model
        return model

    def _area_usage_name(self, area: str) -> str:
        """The model name ``/usage`` should attribute this area's calls to."""
        main = self.agent.usage_model_name if self.agent else ""
        if self._area_model(area) is None:
            return main or "model"
        name = str(area_models.overrides_for(area).get("NAME") or "").strip()
        return name or main or "model"

    def _area_model(self, area: str):
        """The model configured for an internal ``area``, or None for the main one.

        Backs ``AREA_MODELS`` (see :mod:`mnemoai.models.area_models`): the router,
        the decomposer and the summarizer each make a short, invisible call that
        needn't run on the model that writes the answer. Cached per area — these are
        built once at startup and reused for every turn.

        None selects the main model for routing/decomposition only. REVIEWER
        instead treats it as unavailable: optional analysis must not
        silently substitute a model or break the working chat turn.
        """
        if area not in area_models.AREAS:
            return None  # includes the retired REFLECTOR model setting
        cache = self._area_model_cache
        if area in cache:
            return cache[area]
        model = None
        overrides = (
            area_models.reviewer_overrides()
            if area == "REVIEWER"
            else area_models.overrides_for(area)
        )
        if overrides or area == "REVIEWER":
            try:
                # No callbacks: these calls are internal, and the streaming handler
                # belongs to the visible turn.
                actual = (
                    {"MAX_TOKENS": review.DEFAULT_OUTPUT_TOKENS, **overrides}
                    if area == "REVIEWER"
                    else overrides
                )
                model = (
                    self.llm_controller.build_model_variant(
                        actual,
                        callbacks=[],
                        non_reasoning=not bool(overrides),
                    )
                    if area == "REVIEWER"
                    else self.llm_controller.build_model_variant(overrides)
                )
                logger.info(
                    "%s uses %s",
                    area_models.DESCRIPTIONS.get(area, area).capitalize(),
                    area_models.label(overrides, self.llm_controller.model_name),
                )
            except Exception as e:
                fallback = (
                    "review unavailable"
                    if area == "REVIEWER"
                    else "using the main model"
                )
                logger.error(f"{area} model override failed to build; {fallback}: {e}")
        cache[area] = model
        return model

    def _invoke_model_once(self, prompt: str) -> str:
        """Run a single, isolated model call for ``prompt`` and return its text.

        Used for background side-tasks (memory extraction) — deliberately does NOT
        touch the agent's conversation state. Use a reasoning-disabled copy when
        supported, preserving the visible chat model's settings. Supports both
        the LangChain (``invoke``) and Strands (``stream``) model shapes.
        """
        model = self.model
        if model is None:
            return ""
        auxiliary_model = without_reasoning(model)
        if auxiliary_model is not None:
            model = auxiliary_model
        try:
            model = model.model_copy(update={"callbacks": None})
        except (AttributeError, TypeError):
            pass  # legacy/custom model; do not mutate a shared model in place
        agent = getattr(self, "agent", None)
        record = usage_tracker.recorder(
            getattr(agent, "usage", None),
            model,
            getattr(agent, "usage_model_name", ""),
        )
        if hasattr(model, "invoke"):
            result = None
            try:
                from langchain_core.messages import HumanMessage

                result = model.invoke([HumanMessage(content=prompt)])
                return extract_visible_text(getattr(result, "content", result))
            except Exception as e:
                logger.debug(f"Single model invoke failed: {e}")
                return ""
            finally:
                record(result)

        # Compatibility for legacy models that expose only an async stream.
        try:
            text = ""

            async def _run() -> str:
                nonlocal text
                legacy_stream = getattr(model, "stream")
                async for event in legacy_stream(
                    [{"role": "user", "content": [{"text": prompt}]}]
                ):
                    delta = (
                        event.get("contentBlockDelta", {}).get("delta", {}).get("text")
                    )
                    if delta:
                        text += delta
                return text

            return asyncio.run(_run())
        except Exception as e:
            logger.debug(f"Single model invoke failed: {e}")
            return ""
        finally:
            record(None)  # legacy streams lack normalized usage metadata

    @staticmethod
    def _parse_memory_ops(raw: str) -> list:
        """Parse the extractor's reply into a list of memory-op dicts.

        Tolerant: strips code fences, extracts the outermost JSON array, and
        returns [] on anything malformed (a background task must never raise).
        """
        if not raw:
            return []
        text = raw.strip()
        # Strip ```json … ``` fences if the model added them despite instructions.
        if text.startswith("```"):
            text = text.split("```", 2)[1] if text.count("```") >= 2 else text
            if text.lstrip().startswith("json"):
                text = text.lstrip()[4:]
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end == -1 or end <= start:
            return []
        try:
            ops = json.loads(text[start : end + 1])
        except (json.JSONDecodeError, ValueError):
            return []
        return (
            [op for op in ops if isinstance(op, dict)] if isinstance(ops, list) else []
        )

    def _inject_memory_context(self) -> str:
        """Delegates to :func:`context_injection.inject_memory_context`."""
        return context_injection.inject_memory_context(self)

    def _get_playbook_context(self) -> str:
        """Delegates to :func:`context_injection.get_playbook_context`."""
        return context_injection.get_playbook_context(self)

    def _plan_mode_reminder(self) -> str:
        """Delegates to :func:`context_injection.plan_mode_reminder`."""
        return context_injection.plan_mode_reminder(self)

    def _steering_reminder(self) -> str:
        """Delegates to :func:`context_injection.steering_reminder`."""
        return context_injection.steering_reminder(self)

    def refresh_steering(self, *, notify: bool = False) -> None:
        """Refresh at a foreground boundary; readers and painters never emit notices."""
        context_injection.refresh_steering(self)
        if notify:
            notices = state_for(self).take_notices()
            if notices:
                print(render_steering_notices(notices), flush=True)

    def set_auto_approve_mode(self, mode: Optional[str]) -> str:
        """Set the session's auto-approve tier and return the mode now in force.

        The two modes are mutually exclusive by necessity, not by taste: plan
        mode blocks the mutating tools ABOVE the confirmation gate, so leaving it
        on while auto-approve is raised would silently do nothing — the writes
        stay blocked and the mode reads as broken. Raising a tier therefore
        drops plan mode (and vice versa in ``/plan``).
        """
        resolved = auto_approve.normalize(mode)
        self.auto_approve_mode = resolved
        if resolved != auto_approve.DEFAULT_MODE:
            self.plan_mode_active = False
        return resolved

    def _approve_plan(self, plan: str) -> None:
        """Approve the current plan (the agent's _exit_plan_mode_provider): turn
        plan mode OFF and persist the approved plan to the plans dir so it
        survives compaction and is re-readable later. Execution follows the
        in-context plan handed back by the exit_plan_mode tool result."""
        self.plan_mode_active = False
        try:
            ts = self.session_id.split("_", 1)[1] if "_" in self.session_id else ""
            fname = f"plan_{ts}.md" if ts else "plan.md"
            path = plans_dir() / fname
            path.write_text((plan or "").strip() + "\n")
            logger.info("Approved plan saved to %s", path)
            print(f"\n\033[92m🔓 Plan approved\033[0m — saved to {path}\n")
        except Exception as e:
            logger.error(f"Failed to persist approved plan: {e}")
            print("\n\033[92m🔓 Plan approved\033[0m — executing now.\n")

    def _inject_episodic_context(self, prompt: str) -> str:
        """Delegates to :func:`context_injection.inject_episodic_context`."""
        return context_injection.inject_episodic_context(self, prompt)

    def _count_context_tokens(self) -> int:
        """Delegates to :func:`context_injection.count_context_tokens`."""
        return context_injection.count_context_tokens(self)

    def _estimate_context_tokens(self) -> int:
        """Full-prompt fallback, also used after an eviction invalidates usage."""
        return context_report.estimate(self)

    def _print_context_size(self) -> None:
        """Print ``[Context: N tokens]`` — only where nothing else shows it.

        The pinned UI keeps the same number in its footer, live, so printing it
        per turn would just repeat it into scrollback. Off a TTY (``--no-verbose``
        pipelines, the plain ``input()`` loop) there is no footer, and the count is
        the only signal of how large the conversation has grown.
        """
        if getattr(self, "status_footer_active", False):
            return
        tokens, estimated = context_report.request_readout(self) or (
            self._count_context_tokens(),
            not bool(context_report.reported_input_tokens(self)),
        )
        label = (
            f"{'~' if estimated else ''}{tokens} tokens"
            if tokens
            else "awaiting request"
        )
        print(f"\n\033[90m[Context: {label}]\033[0m")

    def clear_context(self, *, start_new_session: bool = True) -> None:
        """Clear conversation history and start a separate resumable conversation.

        Shutdown uses ``start_new_session=False``: it needs the same in-memory
        and artifact cleanup, but must not create another transcript on the way
        out.
        """
        self._playbook_task = ""
        if self.agent:
            journal = vars(self.agent).get("_durable_task")
            if journal and not journal.owner.closed:
                journal.stop("paused")
            self.agent._durable_task = None
            self.agent.clear_messages()
            if start_new_session:
                self._reset_session_recording()

        # Flush THIS session's RAG/chunk artifacts (capture the id before we mint
        # a new one) — never a wildcard sweep, which would delete other live
        # instances' data.
        old_session_id = self.session_id
        if config.get("ENABLE_RAG", False):
            self._flush_rag_store(old_session_id)
        self._flush_chunk_cache_store(old_session_id)

        self.session_id = self._new_session_id()
        self.system_prompt = self._build_system_prompt()
        # The rebuilt prompt drops the compaction summary block, so the manager's
        # copy of it must go too: it is fed to the next compaction's reduce step and
        # persisted by /save, either of which would carry a cleared conversation's
        # history into the new one.
        self.conversation_manager.previous_summary = None
        self.conversation_manager.summary_text = ""
        if self.agent:
            # Mirror start(): the AGENT's prompt carries the playbook, while
            # self.system_prompt stays playbook-free (session-log replay uses it).
            # Without this, /clear silently drops the playbook block.
            self.agent.system_prompt = self._system_prompt_with_playbook()

        # Fresh conversation: the next /save makes a new file.
        self.current_conversation_path = None

        # /usage counts THIS conversation, so a cleared context starts from zero.
        if getattr(self, "reviewer", None) is not None:
            self.reviewer.reset()
        self._review_usage_epoch = getattr(self, "_review_usage_epoch", 0) + 1
        tracker = getattr(self.agent, "usage", None) if self.agent else None
        if tracker is not None:
            tracker.reset()

        # …and so does /files: the touches belong to the conversation, not the run.
        ledger = getattr(self.agent, "files", None) if self.agent else None
        if ledger is not None:
            ledger.reset()

    def _reset_session_recording(self) -> None:
        """Detach the old conversation before opening its successor's transcript."""
        if self.agent is None:
            return
        previous = getattr(self.agent, "session_log", None)
        lease = getattr(self, "_session_lease", None)
        if lease is not None:
            lease.close()
            self._session_lease = None
        # Clear these first: if opening a new log fails, later turns must never
        # fall back to appending to the conversation the user just cleared.
        self.agent.session_log = None
        import uuid
        self._set_shell_output_session(uuid.uuid4().hex)
        self.agent.provenance = None
        if previous is not None:
            try:
                previous.discard_if_empty()
            except Exception as e:  # noqa: BLE001 — recording is best-effort
                logger.debug(f"Empty session cleanup failed: {e}")
        self._attach_session_log()

    def _new_session_id(self) -> str:
        """Delegates to :func:`session_artifacts.new_session_id`."""
        return session_artifacts.new_session_id(self)

    def _initialize_rag_session(self) -> None:
        """Delegates to :func:`session_artifacts.initialize_rag_session`."""
        session_artifacts.initialize_rag_session(self)

    def _initialize_chunk_cache(self) -> None:
        """Delegates to :func:`session_artifacts.initialize_chunk_cache`."""
        session_artifacts.initialize_chunk_cache(self)

    def _flush_chunk_cache_store(self, session_id: str | None = None) -> None:
        """Delegates to :func:`session_artifacts.flush_chunk_cache_store`."""
        session_artifacts.flush_chunk_cache_store(self, session_id)

    def _flush_rag_store(self, session_id: str | None = None) -> None:
        """Delegates to :func:`session_artifacts.flush_rag_store`."""
        session_artifacts.flush_rag_store(self, session_id)

    def save_conversation(self, timestamp: str | None = None, path: str | None = None) -> None:
        """Save the conversation to a JSON file.

        ``path`` may be a directory (saves ``conversation_<ts>.json`` there) or a
        file path (``.json`` added if missing); omitted → the profile's
        ``conversations/`` dir (or the open conversation, if any).
        """
        if not self.agent:
            logger.error("Agent not initialized")
            return

        try:
            timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
            default_name = f"conversation_{timestamp}.json"

            if path:
                expanded = os.path.expanduser(path)
                # Directory if it exists as one or ends with a separator.
                if os.path.isdir(expanded) or path.endswith(("/", os.sep)):
                    os.makedirs(expanded, exist_ok=True)
                    filepath = os.path.join(expanded, default_name)
                else:
                    parent = os.path.dirname(expanded)
                    if parent:
                        os.makedirs(parent, exist_ok=True)
                    filepath = (
                        expanded if expanded.endswith(".json") else expanded + ".json"
                    )
            elif self.current_conversation_path:
                # Overwrite the open conversation rather than spawn a copy.
                filepath = self.current_conversation_path
            else:
                filepath = os.path.join(str(conversations_dir()), default_name)

            strands_messages = convert_langchain_messages_to_strands(
                self.agent.messages
            )
            conversation_data = {
                "messages": [
                    {"role": "system", "content": [{"text": self.system_prompt}]}
                ]
                + strands_messages,
                # The active compaction summary, recorded separately from the system
                # prompt it is embedded in: a save made after a /compact holds only
                # the kept window, so without this /load restores those few messages
                # with no trace of the history they follow.
                "summary": getattr(self.conversation_manager, "summary_text", "") or "",
                "tools": (
                    [{"name": t.name, "description": t.description} for t in self.tools]
                    if self.tools
                    else []
                ),
            }

            serialized = json.dumps(conversation_data, indent=2, default=str)
            atomic_write_text(
                os.path.realpath(filepath), serialized, preserve_mode=True
            )

            # Remember it so a bare /save updates it in place.
            self.current_conversation_path = filepath

            print(f"Conversation saved to {filepath}")

        except Exception as e:
            logger.error(f"Failed to save conversation: {e}")

    def list_saved_conversations(self) -> list:
        """``Path`` objects for saved ``*.json`` conversations, newest first."""
        try:
            d = conversations_dir()
            files = [p for p in d.glob("*.json") if p.is_file()]
            files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return files
        except Exception as e:
            logger.error(f"Failed to list saved conversations: {e}")
            return []

    def delete_conversation(self, file_path) -> bool:
        """Delete a saved conversation file; True on success.

        Guarded to only remove a regular ``*.json`` file inside the profile's
        ``conversations/`` dir (so a bad/hand-typed path can't delete something
        elsewhere). If the deleted file is the currently-open conversation, forget
        it so a later bare ``/save`` starts fresh."""
        try:
            p = Path(os.path.expanduser(str(file_path))).resolve()
            conv_dir = conversations_dir().resolve()
            if p.parent != conv_dir or p.suffix != ".json" or not p.is_file():
                logger.warning(f"Refusing to delete non-conversation path: {p}")
                return False
            p.unlink()
            if (
                self.current_conversation_path
                and Path(self.current_conversation_path).resolve() == p
            ):
                self.current_conversation_path = None
            logger.info(f"Deleted conversation: {p.name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete conversation: {e}")
            return False

    @staticmethod
    def conversation_title(file_path, max_len: int = 60) -> str:
        """A short title from a saved conversation's first real user message;
        "" if unreadable/empty.

        Skips injected context (episodic-memory block, plan-mode reminder) so the
        title is the user's actual words, not a prepended block.
        """
        try:
            with open(os.path.expanduser(str(file_path)), "r") as f:
                data = json.load(f)
            messages = data if isinstance(data, list) else data.get("messages", [])
            # Same extraction the --resume picker uses, so a conversation and a
            # session transcript of the same chat get the same label.
            return first_user_prompt(messages, max_len=max_len)
        except Exception:
            pass
        return ""

    def load_conversation(self, file_path: str) -> bool:
        """Load a conversation from ``file_path``; True on success."""
        try:
            normalized_path = os.path.expanduser(file_path)
            if not os.path.exists(normalized_path):
                logger.error(f"File not found: {normalized_path}")
                return False

            with open(normalized_path, "r") as f:
                conversation_data = json.load(f)

            messages = (
                conversation_data
                if isinstance(conversation_data, list)
                else conversation_data.get("messages", [])
            )
            conversation_messages = [m for m in messages if m.get("role") != "system"]
            langchain_messages = self._decode_restored(conversation_messages)
            summary = (
                conversation_data.get("summary", "")
                if isinstance(conversation_data, dict)
                else ""
            )

            if self.agent:
                getattr(self.agent, "retire_background_work", lambda: None)()
                self.agent.messages.clear()
                self.agent.messages.extend(langchain_messages)
                self._forget_context_size()
                self.conversation_manager.apply_restored_summary(
                    self, self.agent, summary
                )
                # Mark as open so a bare /save writes back to the same file.
                self.current_conversation_path = normalized_path
                self._seed_session_log(
                    langchain_messages,
                    normalized_path,
                    summary=summary,
                    # A saved conversation holds the LIVE state, so the seeded
                    # history already IS what a restore wants; the checkpoint
                    # exists only to carry the summary it stands on.
                    kept=langchain_messages,
                )
                logger.info(
                    f"Loaded {len(langchain_messages)} messages from {normalized_path}"
                )
                # Replay the transcript to scrollback.
                transcript = turn_view.render_conversation(langchain_messages)
                if transcript:
                    print("\n" + transcript)
                self._print_context_size()
                return True

            logger.error("Agent not initialized")
            return False

        except Exception as e:
            logger.error(f"Failed to load conversation: {e}")
            return False

    def snapshot_for_restart(self, draft: str = "") -> dict:
        """Capture the live conversation without saving over a loaded JSON file."""
        if self.agent is None:
            raise RuntimeError("Client not started. Call start() first.")
        messages = [m for m in self.agent.messages if not isinstance(m, SystemMessage)]
        encoded = convert_langchain_messages_to_strands(messages)
        if len(encoded) != len(messages) or len(self._decode_restored(encoded)) != len(
            messages
        ):
            raise ValueError("Some conversation messages could not be preserved")
        log = getattr(self.agent, "session_log", None)
        path = getattr(log, "path", None)
        opened = getattr(self, "current_conversation_path", None)
        return restart_state.validate(
            {
                "restart_version": 1,
                "messages": encoded,
                "summary": getattr(self.conversation_manager, "summary_text", "") or "",
                "conversation_path": os.path.abspath(opened) if opened else None,
                "session_path": str(path) if path else None,
                "label": self.session_label(),
                "cwd": os.getcwd(),
                "draft": draft,
                "auto_mode": auto_approve.normalize(
                    getattr(self, "auto_approve_mode", "off")
                ),
                "plan_mode": bool(getattr(self, "plan_mode_active", False)),
            }
        )

    def restore_after_restart(self, data: dict) -> bool:
        """Restore current context with the new model and preserve the /save target."""
        restart_state.validate(data)
        if self.agent is None:
            raise RuntimeError("Client not started. Call start() first.")
        messages = self._decode_restored(data["messages"])
        if len(messages) != len(data["messages"]):
            raise ValueError("Restart messages could not be restored completely")
        replayed = messages
        source = data["session_path"]
        if source:
            try:
                previous = read_session(source)
                self._continue_shell_output(previous)
                if (
                    previous["messages"] == data["messages"]
                    and previous["summary"] == data["summary"]
                ):
                    replayed = self._decode_restored(previous["all_messages"])
            except Exception:
                logger.debug(
                    "Restart replay unavailable; using the live snapshot", exc_info=True
                )
        self.agent.messages[:] = messages
        self._forget_context_size()
        applied = self.conversation_manager.apply_restored_summary(
            self, self.agent, data["summary"]
        )
        if data["summary"] and not applied:
            raise ValueError("The saved compaction summary could not be restored")
        self.current_conversation_path = data["conversation_path"]
        self.set_auto_approve_mode("off" if data["plan_mode"] else data["auto_mode"])
        self.plan_mode_active = data["plan_mode"]
        continued = bool(messages or data["summary"])
        if continued:
            self._seed_session_log(
                replayed,
                source or data["conversation_path"] or "",
                label=data["label"],
                summary=data["summary"],
                kept=messages if data["summary"] or replayed != messages else None,
            )
            transcript = turn_view.render_conversation(replayed)
            if transcript:
                print("\n" + transcript)
            self._print_context_size()
        return continued

    def _session_max_age_days(self) -> int:
        """Days a resumable session log is kept (0 disables persistence).

        Falls back to a code default so the knob reaches existing installs
        without rewriting their ``config.yaml``.
        """
        try:
            return int(config.get("SESSION_MAX_AGE_DAYS", SESSION_MAX_AGE_DAYS))
        except (TypeError, ValueError):
            return SESSION_MAX_AGE_DAYS

    def _log_max_age_days(self) -> int:
        """Days a log file is kept (0 disables the sweep). Same fallback rule."""
        try:
            return int(config.get("LOG_MAX_AGE_DAYS", LOG_MAX_AGE_DAYS))
        except (TypeError, ValueError):
            return LOG_MAX_AGE_DAYS

    def _continue_shell_output(self, previous):
        meta = previous.get("meta") or {}
        ident = meta.get("output_session") or meta.get("session_id")
        if isinstance(ident, str) and ident:
            self._set_shell_output_session(ident)
            log = getattr(self.agent, "session_log", None)
            if isinstance(log, SessionLog):
                log.set_output_session(ident)

    def _set_shell_output_session(self, ident):
        setter = getattr(getattr(self, "mcp_client", None), "set_output_session", None)
        if setter is not None:
            setter(ident)

    def _attach_session_log(self) -> None:
        """Start this session's transcript and attach it to the agent.

        Best-effort and opt-out: ``SESSION_MAX_AGE_DAYS: 0`` disables session
        persistence entirely (nothing is written), matching the way the sweep
        knob turns the feature off. The ``/why`` change index rides the same knob
        — it records what the user typed, so switching persistence off must
        switch it off too — but in its own ``try``, since it is derived from the
        transcript and must not be able to prevent one.
        """
        if not self.agent or self._session_max_age_days() <= 0:
            return
        # Keep subsequent /clear conversations in the original launch directory,
        # even if a caller has since changed this process's working directory.
        if not getattr(self, "_session_log_cwd", None):
            self._session_log_cwd = os.getcwd()
        try:
            self.agent.session_log = SessionLog(
                cwd=self._session_log_cwd, model=self.model_name_for_log()
            )
            self._session_lease = session_lease(self.agent.session_log.path)
            self._set_shell_output_session(self.agent.session_log.session_id)
        except Exception as e:  # noqa: BLE001 — never block startup
            logger.debug(f"Session log unavailable: {e}")
        try:
            self.agent.provenance = provenance.ProvenanceLog(cwd=self._session_log_cwd)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Change index unavailable: {e}")

    def model_name_for_log(self) -> str:
        """Best-effort model id, recorded in the session log's meta record."""
        try:
            return str(config.get("MODEL_ID", {}).get("NAME", "") or "")
        except Exception:  # noqa: BLE001
            return ""

    @staticmethod
    def _decode_restored(raw: list) -> list:
        """Decode stored messages into live history, minus a stale plan-mode block.

        The ``<plan-mode-active>`` reminder is ephemeral — injected per turn and
        stripped before storage — so a copy left in an older transcript must not
        make a restored chat believe it is still in plan mode.
        """
        messages = convert_strands_messages_to_langchain(raw)
        for m in messages:
            content = getattr(m, "content", None)
            if isinstance(content, str) and "<plan-mode-active>" in content:
                m.content = LangGraphAgent._strip_ephemeral(content)
        return messages

    def _seed_session_log(
        self,
        messages: list,
        source: str = "",
        label: str = "",
        summary: str = "",
        kept: list | None = None,
    ) -> None:
        """Copy a just-restored conversation into THIS run's transcript.

        Both ``--resume`` and ``/load`` replace the live history wholesale, so
        without this the new session file records only what happens afterwards —
        resuming it later would restore a fragment of the conversation the user
        can plainly see on screen. Best-effort: a transcript must never break a
        restore that already succeeded.

        A ``/rename`` title carries across with the history: a resume continues the
        SAME conversation in a new file, so a name the user gave it must not be lost
        the first time they resume (a ``/branch`` deliberately doesn't inherit it —
        that's a different conversation, and it would then be indistinguishable
        from its parent in the picker).

        ``messages`` is the full conversation (the new file keeps the whole text);
        ``summary``/``kept`` re-state the compaction checkpoint, so resuming THIS
        file restores the compacted context rather than the history behind it.
        """
        log = getattr(self.agent, "session_log", None)
        if log is None:
            return
        try:
            log.seed_history(messages, source=source, summary=summary, kept=kept)
            if label:
                log.set_label(label)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Session log seed failed: {e}")

    def _profile_turn(self) -> None:
        """Feed THIS turn to the user profile (no-op when profiling is off).

        Extracted from ``query`` so it can be tested directly: the scoping is the
        whole point of the method, and a test that scopes its own input before
        calling ``analyze_conversation`` proves nothing about the real call path.

        Profiling runs after every turn while ``agent.messages`` holds the whole
        session, so passing all of it re-analyzed every earlier prompt:
        ``interaction_count`` grew as N²/2 (an observed profile reached 62,977) and
        the trait EMAs washed out from folding the same messages repeatedly. Same
        bug, same fix, as the reflector's ``scope_to_last_turn``.
        """
        if not config.get("PROFILE", {}).get("USE_PROFILING", False):
            return
        if not self.agent or not self.agent.messages:
            return
        try:
            messages_for_profile = convert_langchain_messages_to_strands(
                [
                    m
                    for m in current_turn_messages(self.agent.messages)
                    if not is_feedback(getattr(m, "content", ""))
                ]
            )
            self.profile_manager.analyze_conversation(messages_for_profile)
        except Exception as e:  # noqa: BLE001
            # Profiling is a side effect of a turn the user has ALREADY seen
            # answered; it must never surface as "something went wrong".
            logger.debug(f"Profiling this turn failed: {e}")

    def context_report(self) -> str:
        """The ``/context`` report: what the next turn's prompt is made of.

        The counterpart to ``usage_report`` — that one is cumulative spend, this
        one is the standing cost of the window right now.
        """
        return context_report.report(self)

    def hooks_report(self) -> str:
        """The ``/hooks`` report: which tool hooks this session is running."""
        return hooks.render()

    def doctor_report(self) -> str:
        """The ``/doctor`` report: is anything about this install broken."""
        return doctor.report(self)

    def usage_report(self) -> str:
        """The ``/usage`` report: reported token totals for this session."""
        tracker = getattr(self.agent, "usage", None) if self.agent else None
        if tracker is None:
            return "Usage tracking is unavailable (no agent running)."
        tokens, estimated = context_report.request_readout(self) or (
            self._count_context_tokens(),
            not bool(context_report.reported_input_tokens(self)),
        )
        report = usage_tracker.render(tracker, tokens, estimated=estimated)
        if not tokens:
            report += "\nCurrent context: estimated next input unavailable until a request is assembled."
        if getattr(tracker, "token_budget", 0):
            total = tracker.totals()["total_tokens"]
            report += (
                f"\nSession token budget: {total:,}/{tracker.token_budget:,} reported"
            )
        for model, limits in tracker.reported_limits().items():
            report += f"\nProvider limits ({model}): " + ", ".join(
                f"{k}={v}" for k, v in limits.items()
            )
        return report

    def files_report(self) -> str:
        """The ``/files`` report: which files this session read, changed, attached."""
        return file_ledger.report(self)

    def diff_report(self, path: str = "") -> str:
        """The ``/diff`` report: uncommitted changes, this session's edits marked."""
        return diff_report.report(self, path)

    def why_report(self, path: str = "") -> str:
        """The ``/why`` report: which prompt asked for the changes in a file.

        ``/diff`` says what is different and ``/files`` what was touched; this one
        answers the question those two leave open — why a line of code is there.
        """
        return provenance.report(self, path)

    def copy_last(self, arg: str = "") -> str:
        """``/copy [code|N]``: put an answer on the clipboard; returns the notice."""
        return clipboard.report(self, arg)

    def rewind_turn(self) -> str:
        """``/rewind``: take back the last exchange; returns the notice.

        The conversation only — files on disk are never touched, the same
        boundary ``/branch`` draws. Refuses (with a reason) rather than
        half-succeed; see :mod:`mnemoai.client.sessions.rewind`.
        """
        return rewind.withdraw(self)

    def export_transcript(
        self, path: str | None = None, fmt: str | None = None, include_reasoning: bool = False
    ) -> Optional[str]:
        """Write a shareable Markdown/text transcript; returns the path written.

        Unlike ``save_conversation`` (re-importable JSON for ``/load``), this is a
        one-way human-readable artifact for pasting into a bug report or PR — so it
        defaults to the CURRENT DIRECTORY, not the profile's conversations dir: an
        export you can't find is useless. Returns None when there's nothing
        visible to export, so the caller can say so rather than write an empty file.
        """
        if not self.agent:
            logger.error("Agent not initialized")
            return None
        messages = list(self.agent.messages or [])
        # An explicit extension picks the format; otherwise Markdown.
        if not fmt and path:
            suffix = os.path.splitext(os.path.expanduser(path))[1].lstrip(".").lower()
            if suffix in ("md", "txt"):
                fmt = suffix
        fmt = (fmt or "md").lower().lstrip(".")

        # Title from the LIVE messages (conversation_title reads a saved FILE).
        try:
            title = first_user_prompt(
                convert_langchain_messages_to_strands(messages), max_len=60
            )
        except Exception:  # noqa: BLE001 — a title is cosmetic
            title = ""

        text = transcript_export.render(
            messages,
            fmt,
            title=title,
            model=self.model_name_for_log(),
            include_reasoning=include_reasoning,
        )
        if not text.strip():
            return None

        default_name = transcript_export.suggest_filename(messages, fmt)
        try:
            if path:
                expanded = os.path.expanduser(path)
                if os.path.isdir(expanded) or path.endswith(("/", os.sep)):
                    os.makedirs(expanded, exist_ok=True)
                    filepath = os.path.join(expanded, default_name)
                else:
                    parent = os.path.dirname(expanded)
                    if parent:
                        os.makedirs(parent, exist_ok=True)
                    filepath = (
                        expanded
                        if os.path.splitext(expanded)[1]
                        else f"{expanded}.{fmt}"
                    )
            else:
                filepath = os.path.join(os.getcwd(), default_name)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(text)
            return filepath
        except OSError as e:
            logger.error(f"Failed to export transcript: {e}")
            return None

    def branch_conversation(self, through_turn: int | None = None) -> Optional[str]:
        """Fork THIS session at ``through_turn`` and switch the live chat to it.

        Returns the new session's path. The current transcript is copied (the
        source file is never modified, so the original stays resumable), the live
        history is truncated to the branch point, and this run keeps writing into
        the new file — so continuing here diverges without disturbing what came
        before.

        Requires a session log: with ``SESSION_MAX_AGE_DAYS: 0`` there is no
        transcript to fork, and a branch of nothing would silently look like it
        worked.
        """
        log = getattr(self.agent, "session_log", None) if self.agent else None
        if self.agent is None or log is None or log.path is None:
            return None
        try:
            new_path = branch_session(log.path, through_turn)
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to branch session: {e}")
            return None
        if new_path is None:
            return None

        # Re-point this run at the branch and rehydrate the truncated history, so
        # the live context matches the file we're now appending to.
        try:
            data = read_session(new_path)
            raw = [m for m in data["messages"] if m.get("role") != "system"]
            messages = self._decode_restored(raw)
            getattr(self.agent, "retire_background_work", lambda: None)()
            self.agent.messages.clear()
            self.agent.messages.extend(messages)
            self._forget_context_size()
            self.conversation_manager.apply_restored_summary(
                self, self.agent, data["summary"]
            )
            self.agent.session_log = SessionLog.reopen(new_path)
            self._session_lease = session_lease(new_path)
            self._set_shell_output_session(self.agent.session_log.session_id)
            # A branch is not the open /save file — a bare /save must not
            # overwrite the conversation this was forked from.
            self.current_conversation_path = None
        except Exception as e:  # noqa: BLE001
            logger.error(f"Branch created but could not be opened: {e}")
            return None
        return str(new_path)

    def session_turns(self) -> list:
        """Per-turn labels for the ``/branch`` picker (empty when not recording)."""
        log = getattr(self.agent, "session_log", None) if self.agent else None
        if log is None or log.path is None:
            return []
        try:
            return turn_summaries(log.path)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Could not read turn summaries: {e}")
            return []

    def session_label(self) -> str:
        """This session's ``/rename`` title, or "" (also "" when not recording)."""
        log = getattr(self.agent, "session_log", None) if self.agent else None
        if log is None or log.path is None:
            return ""
        try:
            return read_session(log.path).get("label", "")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Could not read session label: {e}")
            return ""

    def rename_session(self, title: str) -> bool:
        """Name this session for the ``--resume`` picker; True if recorded.

        The picker otherwise labels every row with its first prompt, which is the
        one thing a resumed conversation and its parent have in common — so after a
        few sessions in one project the rows stop being distinguishable. An empty
        ``title`` clears the name (back to the first-prompt preview).
        """
        log = getattr(self.agent, "session_log", None) if self.agent else None
        if log is None or log.path is None:
            return False
        try:
            return log.set_label(" ".join(str(title).split()))
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Could not rename session: {e}")
            return False

    def resume_session(self, path: str, *, new_conversation: bool = False) -> bool:
        """Rehydrate a session transcript into the live agent; True on success.

        Reuses the same decode + replay path as ``/load`` so a resumed chat looks
        identical to a loaded one. Deliberately does NOT set
        ``current_conversation_path`` — a resumed session is not an open ``/save``
        file, so a bare ``/save`` must not overwrite one.

        **What is restored is the state the session ENDED in, compaction
        included.** A transcript keeps every turn's full text, so replaying it
        verbatim rebuilt the raw pre-compaction history — a context the user had
        already shrunk, often past the model's window — and the first turn back had
        to summarize the whole thing again. The live history therefore comes from
        the checkpoint (``messages`` + ``summary``) while the on-screen replay still
        shows the whole conversation (``all_messages``).
        """
        try:
            data = read_session(path)
            full = [m for m in data["all_messages"] if m.get("role") != "system"]
            raw = [m for m in data["messages"] if m.get("role") != "system"]
            if not full:
                logger.error(f"Session has no messages: {path}")
                return False
            if not self.agent:
                logger.error("Agent not initialized")
                return False

            messages = self._decode_restored(raw)
            replayed = self._decode_restored(full) if data["checkpoint"] else messages

            if new_conversation:
                # Rotate the source transcript and reset conversation-scoped state
                # only after the selected file has been successfully decoded.
                self.clear_context()
                if config.get("ENABLE_RAG", False):
                    self._initialize_rag_session()
                self._initialize_chunk_cache()
            else:
                getattr(self.agent, "retire_background_work", lambda: None)()
                self.agent.messages.clear()
            self.agent.messages.extend(messages)
            self._forget_context_size()
            self.conversation_manager.apply_restored_summary(
                self, self.agent, data["summary"]
            )
            self._seed_session_log(
                replayed,
                str(path),
                label=data.get("label", ""),
                summary=data["summary"],
                # Only when there IS a checkpoint: otherwise the restorable state
                # already equals the seeded history, and re-stating it would write
                # the whole conversation into the file a second time.
                kept=messages if data["checkpoint"] else None,
            )
            self._continue_shell_output(data)
            logger.info(f"Resumed {len(messages)} messages from {path}")

            # The conversation replays in full; what it came back as (the kept
            # window plus a summary, or everything) is deliberately NOT announced —
            # a resume reads the same whether or not the session was compacted.
            transcript = turn_view.render_conversation(replayed)
            if transcript:
                print("\n" + transcript)
            self._print_context_size()
            return True
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to resume session: {e}")
            return False

    def __enter__(self):
        """Context manager entry."""
        self.start(verbose=self.verbose_mode)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        pass
