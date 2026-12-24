"""Unit tests for Phase 4: background sub-agents + resume + headless confirm.

Covers the registry (client/agent/background_agents.py) and the agent-side
launch/drain/resume + headless auto-deny — on a bare agent with stubbed loops,
no LLM.
"""

import json
import threading
import time
from typing import cast
from unittest.mock import Mock

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph

from mnemoai.client.agent import mid_turn, subagent_runner, subagents
from mnemoai.client.agent.agent import LangGraphAgent
from mnemoai.client.agent.background_agents import BackgroundAgentRegistry
from tests.assertions import require_value

_MISSING_STOP = "Incomplete Bedrock response stream: missing messageStop event."


@pytest.mark.parametrize("boundary", ["answer", "tools", "orchestrator"])
def test_report_arriving_during_turn_is_consumed_and_persisted(tmp_path, monkeypatch, boundary):
    """Real graph: late reports reach synthesis once and survive the turn log."""
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    requests = []
    tool_calls = []

    class Read:
        name = "fs_read"

        def invoke(self, args):
            tool_calls.append(args)
            finish_reports()
            return "read successfully"

    class Model:
        def bind_tools(self, tools, **kwargs):
            return self

        def stream(self, messages, config=None):
            requests.append(list(messages))
            if len(requests) == 1 and boundary != "orchestrator":
                if boundary == "tools":
                    yield AIMessageChunk(content="", tool_call_chunks=[{
                        "name": "fs_read", "id": "read-once", "index": 0, "args": "{}",
                    }])
                else:
                    finish_reports()
                    # Concurrent user steering must still be delivered.
                    assert agent.accept_mid_turn("Keep the answer concise.")
                    yield AIMessageChunk(content="Interim findings.")
            else:
                yield AIMessageChunk(content="Consolidated findings, including the failed check.")

    agent = LangGraphAgent(cast(BaseChatModel, Model()), [cast(BaseTool, Read())], "Inspect the fixture.", verbose=False)
    first = agent._bg_agents.register("explore", "code review", "inspect code")
    second = agent._bg_agents.register("explore", "test review", "inspect tests")
    def finish_reports():
        agent._bg_agents.complete(first.agent_id, "UNIQUE-CODE-FINDING")
        agent._bg_agents.complete(second.agent_id, "UNIQUE-FAILED-CHECK", failed=True)

    if boundary == "orchestrator":
        agent.router = Mock()
        agent.orchestrator_enabled = True
        agent._classify = lambda state: {"route": "full"}
        agent._route_after_classify = lambda state: "decompose"
        agent._decompose = lambda state: {"subtasks": [{}, {}]}
        def aggregate(state):
            finish_reports()
            return {"messages": [AIMessage(content="Interim aggregation.")]}
        agent._orchestrate = aggregate
        agent.graph = agent._build_graph()

    answer = agent.invoke("Review the code and tests.")
    assert "Consolidated" in answer
    last = requests[-1]
    for marker in ("UNIQUE-CODE-FINDING", "UNIQUE-FAILED-CHECK"):
        assert sum(marker in str(m.content) for m in last) == 1
        assert sum(marker in str(m.content) for m in agent.messages) == 1
        assert sum(marker in str(m.content) for m in agent._last_turn_messages) == 1
    assert not agent.has_undelivered_background()
    assert agent.background_status() == (0, 0)
    assert all("background-agent-status" not in str(m.content) for m in agent.messages)
    if boundary == "tools":
        tool_index = next(i for i, m in enumerate(last) if isinstance(m, ToolMessage))
        report_index = next(i for i, m in enumerate(last) if "UNIQUE-CODE-FINDING" in str(m.content))
        assert tool_index < report_index
        assert len(tool_calls) == 1
    elif boundary == "answer":
        assert any(m.content == "Keep the answer concise." for m in agent.messages)


def test_pending_status_is_ephemeral_and_does_not_block_or_poll(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    seen = []
    class Model:
        def bind_tools(self, tools, **kwargs):
            return self
        def stream(self, messages, config=None):
            seen.append(list(messages))
            yield AIMessageChunk(content="Interim update: the delegated check is pending.")

    agent = LangGraphAgent(cast(BaseChatModel, Model()), [], "SYS", verbose=False)
    job = agent._bg_agents.register("explore", "pending check", "check")
    assert "Interim" in agent.invoke("Review this.")
    assert len(seen) == 1
    assert "1 delegated agents are running" in str(seen[0][-1].content)
    assert agent.background_status() == (1, 0)
    assert all("background-agent-status" not in str(m.content) for m in agent.messages)
    # A reset retires even a thread that has not stopped yet.
    agent._bg_agents.reset_delivery()
    agent._bg_agents.complete(job.agent_id, "old conversation")
    assert agent.background_status() == (0, 0)
    assert not agent.has_undelivered_background()


def test_cancel_does_not_resume_the_graph_for_pending_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    agent = _agent(tmp_path)
    job = agent._bg_agents.register("explore", "check", "check")
    agent._bg_agents.complete(job.agent_id, "finished")
    agent._cancel_event = threading.Event()
    agent._cancel_event.set()
    assert agent._should_continue({"messages": [AIMessage(content="stopped")]}) == "end"
    assert agent.has_undelivered_background()


def test_pending_guidance_does_not_rewrite_input_or_hide_tool_pairs(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    agent = _agent(tmp_path)
    agent._bg_agents.register("explore", "check", "check")
    messages = [AIMessage(content="", tool_calls=[{"name": "fs_read", "args": {}, "id": "r"}]),
                ToolMessage(content="contents", tool_call_id="r")]
    outgoing = subagent_runner.with_background_status(agent, messages)
    assert outgoing[:-1] == messages
    assert len(messages) == 2
    assert isinstance(outgoing[-1], HumanMessage)


def test_delivered_report_survives_cancelled_turn_commit(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    agent = _agent(tmp_path)
    agent._messages = []
    agent._turn_seed_len = 0
    job = agent._bg_agents.register("explore", "check", "check")
    agent._bg_agents.complete(job.agent_id, "retained evidence")
    mid_turn.open_window(agent)
    delivered = agent._deliver_mid_turn({"messages": []})
    log = []
    agent._commit_turn(delivered, log, log=False)
    assert len(log) == 1 and "retained evidence" in log[0].content
    assert agent.messages == log


class TestInterruptedStreamRecovery:
    """Retry only the unfinished generation, not the tools already completed."""

    def _launch(self, tmp_path, monkeypatch, *, drops=2, retries=2, error=_MISSING_STOP, cancel=False,
                stop_after_write=False):
        monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path / "app"))
        written = tmp_path / "completed-work.txt"
        calls = []

        class Write:
            name = "fs_write"

            def invoke(self, args):
                calls.append(args)
                with written.open("a") as output:
                    output.write(args["file_text"])
                if stop_after_write:
                    agent._activity.request_stop_all()
                return '{"success":true}'

        class Model:
            requests = 0

            def __init__(self):
                self.contexts = []

            def bind_tools(self, tools):
                return self

            def stream(self, messages, config=None):
                self.requests += 1
                self.contexts.append(list(messages))
                if self.requests == 1:
                    yield AIMessageChunk(content="", tool_call_chunks=[{
                        "name": "fs_write", "id": "completed-call", "index": 0,
                        "args": json.dumps({"path": str(written), "file_text": "once\n"}),
                    }])
                elif self.requests <= drops + 1:
                    # Even a completely parsed tool call is not executable if
                    # its enclosing response never finished.
                    yield AIMessageChunk(content="Unconfirmed partial response.")
                    yield AIMessageChunk(content="", tool_call_chunks=[{
                        "name": "fs_write", "id": "discard-this-call", "index": 0,
                        "args": json.dumps({"path": str(written), "file_text": "DUPLICATE\n"}),
                    }])
                    raise ValueError(error)
                else:
                    yield AIMessageChunk(content="Completed without replaying work.")

        model = Model()
        agent = LangGraphAgent(cast(BaseChatModel, model), [cast(BaseTool, Write())], "Perform the fixture task.", verbose=False)
        agent._empty_response_retries = retries
        agent._stream_idle_timeout = 0
        agent._transient_retry_delay = lambda exc, attempt: 0
        agent._trusted_confirm_categories.add("write")  # explicit fixture authorization
        agent._prompt_confirm = lambda *a, **kw: pytest.fail("Background work must not prompt")
        statuses = []

        def wait(delay):
            statuses.append((agent._activity.snapshot()[0].status, agent._bg_agents.list_all()[0].status))
            if cancel:
                agent._cancel_event.set()
                return True
            return False

        agent._sleep_or_cancel = wait
        done = threading.Event()
        agent._on_background_complete = lambda ident: done.set()
        agent._launch_background_subagent(subagents.get_subagent("general-purpose"), "finish the fixture", "retry")
        assert done.wait(5), "background run did not finish"
        return agent, model, calls, written, statuses

    def test_retries_without_failing_activity_or_replaying_prior_tools(self, tmp_path, monkeypatch):
        agent, model, calls, written, statuses = self._launch(tmp_path, monkeypatch)
        assert model.requests == 4  # completed tool turn, two dropped attempts, recovered response
        assert len(calls) == 1 and written.read_text() == "once\n"
        assert statuses == [("running", "running"), ("running", "running")]
        assert agent._activity.snapshot()[0].status == "done"
        record = agent._bg_agents.list_all()[0]
        assert record.status == "done" and record.result == "Completed without replaying work."
        for context in model.contexts[1:]:
            assert any(isinstance(m, ToolMessage) and m.tool_call_id == "completed-call" for m in context)
            assert all("Unconfirmed partial" not in str(m.content) for m in context)
            assert all(tc["id"] != "discard-this-call" for m in context for tc in getattr(m, "tool_calls", []))

    @pytest.mark.parametrize("retries,requests", [(0, 2), (2, 4)])
    def test_exhaustion_is_finite_and_the_registry_reports_failure(self, tmp_path, monkeypatch, retries, requests):
        agent, model, calls, written, _ = self._launch(tmp_path, monkeypatch, drops=100, retries=retries)
        assert model.requests == requests
        assert len(calls) == 1 and written.read_text() == "once\n"
        assert agent._activity.snapshot()[0].status == "failed"
        record = agent._bg_agents.list_all()[0]
        assert record.result is not None
        assert record.status == "failed" and _MISSING_STOP in record.result
        assert not agent._bg_agents.any_running()

    def test_a_deterministic_failure_is_not_retried(self, tmp_path, monkeypatch):
        agent, model, calls, _, statuses = self._launch(
            tmp_path, monkeypatch, drops=100, error="ValidationException: invalid tool schema",
        )
        assert model.requests == 2 and len(calls) == 1
        assert statuses == []
        assert agent._bg_agents.list_all()[0].status == "failed"

    def test_cancel_during_retry_does_not_leave_a_running_background_job(self, tmp_path, monkeypatch):
        agent, model, calls, written, _ = self._launch(tmp_path, monkeypatch, drops=100, cancel=True)
        assert model.requests == 2 and len(calls) == 1
        assert written.read_text() == "once\n"
        assert agent._activity.snapshot()[0].status == "stopped"
        assert not agent._bg_agents.any_running()
        record = agent._bg_agents.list_all()[0]
        assert record.result is not None
        assert record.status == "failed" and "stopped" in record.result
        assert len(agent.drain_background_completions()) == 1
        assert agent.drain_background_completions() == []

    def test_stop_between_iterations_is_not_reported_as_success(self, tmp_path, monkeypatch):
        agent, model, calls, written, _ = self._launch(tmp_path, monkeypatch, stop_after_write=True)
        assert model.requests == 1 and len(calls) == 1
        assert written.read_text() == "once\n"
        assert agent._activity.snapshot()[0].status == "stopped"
        assert agent._bg_agents.list_all()[0].status == "failed"


class TestRegistry:
    def test_register_is_running(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "mnemoai.client.agent.background_agents.tasks_dir", lambda: tmp_path
        )
        reg = BackgroundAgentRegistry()
        rec = reg.register("explore", "map routing", "investigate routing")
        assert rec.status == "running"
        assert rec.agent_id.startswith("explore-1-")
        assert reg.any_running()

    def test_complete_marks_done(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "mnemoai.client.agent.background_agents.tasks_dir", lambda: tmp_path
        )
        reg = BackgroundAgentRegistry()
        rec = reg.register("explore", "d", "p")
        reg.complete(rec.agent_id, "the report")
        got = reg.get(rec.agent_id)
        assert got is not None
        assert got.status == "done" and got.result == "the report"
        assert not reg.any_running()

    def test_complete_failed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "mnemoai.client.agent.background_agents.tasks_dir", lambda: tmp_path
        )
        reg = BackgroundAgentRegistry()
        rec = reg.register("plan", "d", "p")
        reg.complete(rec.agent_id, "boom", failed=True)
        assert require_value(reg.get(rec.agent_id)).status == "failed"

    def test_drain_returns_each_completion_once(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "mnemoai.client.agent.background_agents.tasks_dir", lambda: tmp_path
        )
        reg = BackgroundAgentRegistry()
        r1 = reg.register("explore", "d1", "p1")
        r2 = reg.register("explore", "d2", "p2")
        reg.complete(r1.agent_id, "res1")
        first = reg.drain_completed_unnotified()
        assert [r.agent_id for r in first] == [r1.agent_id]
        # r1 already notified → not returned again; r2 still running.
        assert reg.drain_completed_unnotified() == []
        reg.complete(r2.agent_id, "res2")
        second = reg.drain_completed_unnotified()
        assert [r.agent_id for r in second] == [r2.agent_id]

    def test_ids_are_unique_per_type_counter(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "mnemoai.client.agent.background_agents.tasks_dir", lambda: tmp_path
        )
        reg = BackgroundAgentRegistry()
        a = reg.register("explore", "d", "p")
        b = reg.register("plan", "d", "p")
        assert a.agent_id.startswith("explore-1-") and b.agent_id.startswith("plan-2-")
        assert a.agent_id != b.agent_id

    def test_persisted_report_survives_a_new_registry(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "mnemoai.client.agent.background_agents.tasks_dir", lambda: tmp_path
        )
        first, second = BackgroundAgentRegistry(), BackgroundAgentRegistry()
        a = first.register("explore", "first", "task one")
        first.complete(a.agent_id, "report one")
        b = second.register("explore", "second", "task two")
        assert a.agent_id != b.agent_id
        assert require_value(second.load_from_disk(a.agent_id)).result == "report one"

    def test_any_undelivered_tracks_finished_unnotified(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "mnemoai.client.agent.background_agents.tasks_dir", lambda: tmp_path
        )
        reg = BackgroundAgentRegistry()
        rec = reg.register("explore", "d", "p")
        assert not reg.any_undelivered()  # still running
        reg.complete(rec.agent_id, "res")
        assert reg.any_undelivered()  # finished, not yet surfaced
        reg.drain_completed_unnotified()  # marks notified
        assert not reg.any_undelivered()


def _agent(tmp_path):
    from mnemoai.client.agent.agent_activity import AgentActivityStore

    a = LangGraphAgent.__new__(LangGraphAgent)
    a._headless_tl = threading.local()
    a._bg_agents = BackgroundAgentRegistry()
    a._activity = AgentActivityStore()  # background run opens an activity run
    a._spawn_depth_tl = threading.local()
    a.verbose = False
    a.tools = []
    return a


def test_background_jobs_honor_the_configured_concurrency_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    agent = _agent(tmp_path)
    agent._max_subagent_concurrency = 1
    release, entered, finished = threading.Event(), threading.Event(), threading.Event()
    lock = threading.Lock()
    active, maximum, completed = [0], [0], []
    def worker(agent, prompt, label, drive_spinner=True, kind="spawn"):
        with lock:
            active[0] += 1
            maximum[0] = max(maximum[0], active[0])
        try:
            entered.set()
            assert release.wait(5)
            return label
        finally:
            with lock:
                active[0] -= 1
    agent._run_one_subagent = worker
    def notify(ident):
        with lock:
            completed.append(ident)
            if len(completed) == 3:
                finished.set()
    agent._on_background_complete = notify
    spec = subagents.get_subagent("explore")
    try:
        for i in range(3):
            agent._launch_background_subagent(spec, "fixture", str(i))
        assert entered.wait(2)
        time.sleep(0.05)
        assert maximum[0] == 1
    finally:
        release.set()
    assert finished.wait(5)
    assert maximum[0] == 1 and all(r.status == "done" for r in agent._bg_agents.list_all())


def test_queued_background_cancellation_does_not_wait_for_or_start_a_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    agent = _agent(tmp_path)
    agent._max_subagent_concurrency = 1
    release, entered, stopped = threading.Event(), threading.Event(), threading.Event()
    first_finished = threading.Event()
    queued_id: list[str | None] = [None]
    calls = []
    def worker(agent, prompt, label, drive_spinner=True, kind="spawn"):
        calls.append(label)
        entered.set()
        assert release.wait(5)
        return "done"
    agent._run_one_subagent = worker
    agent._on_background_complete = lambda ident: stopped.set() if ident == queued_id[0] else first_finished.set()
    spec = subagents.get_subagent("explore")
    agent._launch_background_subagent(spec, "first", "first")
    try:
        assert entered.wait(2)
        agent._launch_background_subagent(spec, "queued", "queued")
        queued = agent._bg_agents.list_all()[1]
        queued_id[0] = queued.agent_id
        runs = agent._activity.snapshot()
        assert len(runs) == 2, "queued jobs must remain visible and cancellable"
        assert agent._activity.request_stop(runs[1].run_id)
        assert stopped.wait(2), "queued cancellation must not wait for the running model"
        assert queued.status == "failed"
        assert calls == ["first"]
    finally:
        release.set()
        assert first_finished.wait(2)


class TestHeadlessConfirm:
    def _agent(self):
        a = LangGraphAgent.__new__(LangGraphAgent)
        a._headless_tl = threading.local()
        a._trusted_confirm_categories = set()
        a._CONFIRM_BASH_TOOLS = LangGraphAgent._CONFIRM_BASH_TOOLS
        a._CONFIRM_WRITE_TOOLS = LangGraphAgent._CONFIRM_WRITE_TOOLS
        a._CONFIRM_MEMORY_TOOLS = LangGraphAgent._CONFIRM_MEMORY_TOOLS
        a._preapproved_bash = []
        return a

    def test_headless_denies_unapproved_mutations_without_prompting(self, monkeypatch):
        from mnemoai.client.agent import agent as agent_mod

        monkeypatch.setattr(agent_mod.config, "get", lambda k, d=None: True)
        a = self._agent()
        a._set_headless(True)
        a._prompt_confirm = Mock(side_effect=AssertionError("delegated tools must not prompt"))
        a._auto_approve_provider = lambda: "off"
        assert a._confirm_tool("execute_bash", {"command": "make test"}) is False
        assert a._confirm_tool("fs_write", {"path": "output.txt"}) is False
        assert a._confirm_tool("start_background_task", {"command": "make test"}) is False

    def test_headless_inherits_the_explicit_auto_tier(self, monkeypatch, tmp_path):
        from mnemoai.client.agent import agent as agent_mod

        monkeypatch.setattr(agent_mod.config, "get", lambda key, default=None: True)
        monkeypatch.chdir(tmp_path)
        a = self._agent()
        a._set_headless(True)
        a._auto_approve_provider = lambda: "edits"
        assert a._confirm_tool("fs_write", {"path": str(tmp_path / "output.txt")})
        assert not a._confirm_tool("execute_bash", {"command": "make test"})
        a._auto_approve_provider = lambda: "all"
        assert a._confirm_tool("start_background_task", {"command": "make test"})

    def test_foreground_subagent_also_denies_unapproved_mutations(self, monkeypatch):
        from mnemoai.client.agent import agent as agent_mod

        monkeypatch.setattr(agent_mod.config, "get", lambda key, default=None: True)
        a = self._agent()
        a._spawn_depth = 1
        a._prompt_confirm = Mock(side_effect=AssertionError("no prompt"))
        assert not a._confirm_tool("fs_write", {"path": "output.txt"})

    def test_headless_allows_pretrusted_category(self, monkeypatch):
        from mnemoai.client.agent import agent as agent_mod

        monkeypatch.setattr(agent_mod.config, "get", lambda k, d=None: True)
        a = self._agent()
        a._set_headless(True)
        a._trusted_confirm_categories = {"bash"}  # pre-approved this session
        assert a._confirm_tool("execute_bash", {"command": "ls"}) is True

    def test_headless_flag_is_thread_local(self):
        a = self._agent()
        a._set_headless(True)
        seen = {}

        def _worker():
            seen["child"] = a._is_headless()  # a fresh thread is NOT headless

        t = threading.Thread(target=_worker)
        t.start()
        t.join()
        assert a._is_headless() is True
        assert seen["child"] is False

    def test_non_destructive_tool_always_proceeds(self):
        a = self._agent()
        a._set_headless(True)
        assert a._confirm_tool("grep_search", {}) is True


class TestBackgroundLaunchAndDrain:
    def _agent(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "mnemoai.client.agent.background_agents.tasks_dir", lambda: tmp_path
        )
        a = _agent(tmp_path)
        return a

    def test_launch_returns_immediately_with_id(self, tmp_path, monkeypatch):
        a = self._agent(tmp_path, monkeypatch)
        done = threading.Event()

        # Stub the runner so the daemon finishes deterministically.
        def _run_one(agent, prompt, label, drive_spinner=True, kind="spawn"):
            done.set()
            return "BG REPORT"

        a._run_one_subagent = _run_one
        agent = subagents.get_subagent("explore")
        ack = a._launch_background_subagent(agent, "investigate", "map it")
        assert "Started background sub-agent" in ack
        assert "explore-1" in ack
        done.wait(timeout=5)
        # After the daemon completes, the registry has the result.
        rec = a._bg_agents.list_all()[0]
        assert rec is not None and rec.result == "BG REPORT"

    def test_drain_completions_returns_wrapped_messages(self, tmp_path, monkeypatch):
        a = self._agent(tmp_path, monkeypatch)
        rec = a._bg_agents.register("explore", "map it", "investigate")
        a._bg_agents.complete(rec.agent_id, "the findings")
        msgs = a.drain_background_completions()
        assert len(msgs) == 1
        assert isinstance(msgs[0], HumanMessage)
        assert "the findings" in msgs[0].content
        assert rec.agent_id in msgs[0].content
        # Drained once → not delivered again.
        assert a.drain_background_completions() == []

    def test_headless_set_during_background_run(self, tmp_path, monkeypatch):
        a = self._agent(tmp_path, monkeypatch)
        captured = {}
        done = threading.Event()

        def _run_one(agent, prompt, label, drive_spinner=True, kind="spawn"):
            captured["headless"] = a._is_headless()
            done.set()
            return "R"

        a._run_one_subagent = _run_one
        a._launch_background_subagent(
            subagents.get_subagent("explore"), "p", "l"
        )
        done.wait(timeout=5)
        assert captured["headless"] is True  # daemon thread ran headless


class TestDeliveryOnlyTurn:
    """invoke('') runs a delivery-only turn when a background completion is
    pending, and returns '' (no-op) when nothing is pending."""

    def _agent(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "mnemoai.client.agent.background_agents.tasks_dir", lambda: tmp_path
        )
        a = LangGraphAgent.__new__(LangGraphAgent)
        a._headless_tl = threading.local()
        a._bg_agents = BackgroundAgentRegistry()
        a._messages = []
        a.system_prompt = "SYS"
        a.recursion_limit = 50
        a._thinking = None
        a._compact_provider = None
        # Capture what the graph ran on; return a simple assistant message.
        captured = {}

        class _Graph:
            def invoke(self, state, config=None):
                captured["messages"] = state["messages"]
                return {"messages": state["messages"] + [AIMessage(content="ok")],
                        "thinking": None}

        a.graph = cast(CompiledStateGraph, _Graph())
        return a, captured

    def test_empty_prompt_no_pending_is_noop(self, tmp_path, monkeypatch):
        a, captured = self._agent(tmp_path, monkeypatch)
        assert a.invoke("") == ""
        assert "messages" not in captured  # graph never ran

    def test_empty_prompt_with_pending_delivers(self, tmp_path, monkeypatch):
        a, captured = self._agent(tmp_path, monkeypatch)
        rec = a._bg_agents.register("explore", "map it", "task")
        a._bg_agents.complete(rec.agent_id, "the findings")
        out = a.invoke("")  # delivery-only turn
        assert out == "ok"
        # The completion report was the input to the graph (no empty user turn).
        ran = captured["messages"]
        assert any(
            isinstance(m, HumanMessage) and "the findings" in m.content for m in ran
        )
        # No empty HumanMessage was appended.
        assert all(
            not isinstance(m, HumanMessage) or (isinstance(m.content, str) and m.content.strip())
            for m in ran
        )

    def test_has_undelivered_reflects_state(self, tmp_path, monkeypatch):
        a, _ = self._agent(tmp_path, monkeypatch)
        assert not a.has_undelivered_background()
        rec = a._bg_agents.register("explore", "d", "p")
        a._bg_agents.complete(rec.agent_id, "r")
        assert a.has_undelivered_background()


class TestResumeAgent:
    def _agent(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "mnemoai.client.agent.background_agents.tasks_dir", lambda: tmp_path
        )
        a = _agent(tmp_path)
        a._run_one_subagent = (
            lambda agent, prompt, label, drive_spinner=True, kind="spawn": f"RESUMED<{prompt[:20]}>"
        )
        return a

    def test_resume_unknown_id(self, tmp_path, monkeypatch):
        a = self._agent(tmp_path, monkeypatch)
        out = a._handle_resume_agent("nope-9", "keep going")
        assert "Unknown agent_id" in out

    def test_resume_empty_prompt(self, tmp_path, monkeypatch):
        a = self._agent(tmp_path, monkeypatch)
        rec = a._bg_agents.register("explore", "d", "p")
        a._bg_agents.complete(rec.agent_id, "prior")
        assert "non-empty" in a._handle_resume_agent(rec.agent_id, "  ")

    def test_resume_running_is_refused(self, tmp_path, monkeypatch):
        a = self._agent(tmp_path, monkeypatch)
        rec = a._bg_agents.register("explore", "d", "p")  # still running
        out = a._handle_resume_agent(rec.agent_id, "more")
        assert "still running" in out

    def test_resume_from_disk_after_restart(self, tmp_path, monkeypatch):
        # Simulate a restart: a fresh registry (empty in-memory) but a persisted
        # record on disk from a prior session. resume must find it via disk.
        monkeypatch.setattr(
            "mnemoai.client.agent.background_agents.tasks_dir", lambda: tmp_path
        )
        import json
        (tmp_path / "subagent_explore-9.json").write_text(json.dumps({
            "agent_id": "explore-9",
            "agent_type": "explore",
            "description": "map routing",
            "prompt": "the original task",
            "status": "done",
            "result": "the prior findings",
        }))
        a = self._agent(tmp_path, monkeypatch)  # fresh empty registry
        assert a._bg_agents.get("explore-9") is None  # not in memory
        seen = {}
        a._run_one_subagent = (
            lambda agent, prompt, label, drive_spinner=True, kind="spawn": seen.update(p=prompt)
            or "OK"
        )
        out = a._handle_resume_agent(
            "explore-9", "now check tests", run_in_background=False
        )
        assert "not shown to the user" in out
        assert "the original task" in seen["p"]
        assert "the prior findings" in seen["p"]
        assert "now check tests" in seen["p"]

    def test_resume_unknown_when_no_disk_record(self, tmp_path, monkeypatch):
        a = self._agent(tmp_path, monkeypatch)
        out = a._handle_resume_agent("ghost-1", "go")
        assert "no live or persisted record" in out

    def test_resume_ignores_still_running_disk_record(self, tmp_path, monkeypatch):
        # A stale record left 'running' by a crashed process is not resumable.
        monkeypatch.setattr(
            "mnemoai.client.agent.background_agents.tasks_dir", lambda: tmp_path
        )
        import json
        (tmp_path / "subagent_explore-8.json").write_text(json.dumps({
            "agent_id": "explore-8", "agent_type": "explore", "description": "d",
            "prompt": "p", "status": "running", "result": None,
        }))
        a = self._agent(tmp_path, monkeypatch)
        assert a._bg_agents.load_from_disk("explore-8") is None

    def test_resume_threads_prior_context(self, tmp_path, monkeypatch):
        a = self._agent(tmp_path, monkeypatch)
        seen = {}
        a._run_one_subagent = (
            lambda agent, prompt, label, drive_spinner=True, kind="spawn": seen.update(p=prompt)
            or "OK"
        )
        rec = a._bg_agents.register("explore", "map routing", "original task")
        a._bg_agents.complete(rec.agent_id, "prior report text")
        out = a._handle_resume_agent(
            rec.agent_id, "now check tests", run_in_background=False
        )
        assert "not shown to the user" in out
        # The resume prompt carries the original task, prior report, and follow-up.
        assert "original task" in seen["p"]
        assert "prior report text" in seen["p"]
        assert "now check tests" in seen["p"]

    def test_resume_defaults_to_background(self, tmp_path, monkeypatch):
        # Resuming defaults to background (matches the original background run):
        # returns an ack immediately, launches on a daemon thread.
        a = self._agent(tmp_path, monkeypatch)
        launched = {}
        a._launch_background_subagent = (
            lambda agent, prompt, label: launched.update(p=prompt, label=label)
            or f"Started background sub-agent 'x' ({label})."
        )
        rec = a._bg_agents.register("explore", "map routing", "original task")
        a._bg_agents.complete(rec.agent_id, "prior findings")
        out = a._handle_resume_agent(rec.agent_id, "keep going")  # no flag → bg
        assert "Started background sub-agent" in out
        # It went through the background launcher, re-briefed with prior context.
        assert "prior findings" in launched["p"]
        assert "keep going" in launched["p"]
        assert "resumed" in launched["label"]


class TestToolInterceptionCoverage:
    """spawn_agent AND resume_agent must be intercepted at BOTH tool chokepoints
    (the top-level _execute_tools AND the orchestrator/worker _run_worker_loop),
    else the orchestrator path can't resume/spawn (it hit 'tool not found')."""

    def _agent_stub_worker_loop(self):
        a = LangGraphAgent.__new__(LangGraphAgent)
        a.verbose = False
        a.callbacks = []
        a.system_prompt = "SYS"
        a.tools = []
        a._extract_visible = lambda content: content if isinstance(content, str) else ""
        a._normalize_tool_args = lambda args: args
        a._is_blocked_by_plan_mode = lambda tool_name, tool_args=None: False
        # Record which client-side handlers the worker loop invokes.
        calls = {}
        def resume(agent_id, prompt, run_in_background=True):
            calls["resume"] = (agent_id, prompt)
            return "RESUMED"

        a._handle_resume_agent = resume
        a._handle_spawn_agent = (
            lambda *aa, **kw: calls.setdefault("spawn", aa) or "SPAWNED"
        )
        return a, calls

    def test_worker_cannot_intercept_resume_outside_its_tool_scope(self):
        a, calls = self._agent_stub_worker_loop()
        turns = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "resume_agent",
                        "id": "t1",
                        "args": {"agent_id": "explore-1", "prompt": "keep going"},
                    }
                ],
            ),
            AIMessage(content="final"),
        ]
        state = {"i": 0}

        def _stream(msgs, config, model=None, quiet=False, **k):
            r = turns[state["i"]]
            state["i"] += 1
            return r, False

        a._stream_response = Mock(side_effect=_stream)
        text, _ = a._run_worker_loop(object(), [], "resume it", quiet=True)
        assert text == "final"
        # resume_agent was handled client-side (not "tool not found").
        assert "resume" not in calls

    def test_resume_agent_in_always_available_tools(self):
        assert "resume_agent" in LangGraphAgent._ALWAYS_AVAILABLE_TOOLS
def test_reset_stops_old_generation_without_delivering_late_completion(tmp_path, monkeypatch):
    from mnemoai.client.agent.background_agents import BackgroundAgentRegistry

    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    registry = BackgroundAgentRegistry()
    old = registry.register("explore", "old conversation", "old task")
    registry.reset_delivery()
    assert old.cancel.is_set()
    registry.complete(old.agent_id, "late result")
    assert not registry.any_undelivered()
    assert registry.drain_completed_unnotified() == []
    assert require_value(registry.get(old.agent_id)).result == "late result"  # explicit resume remains possible
    new = registry.register("explore", "new conversation", "new task")
    assert not new.cancel.is_set()
    registry.complete(new.agent_id, "new result")
    assert registry.drain_completed_unnotified() == [new]
