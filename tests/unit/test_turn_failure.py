"""A turn that dies must leave a RECORD and name a way out.

Three defects are pinned here, each of which made a failed turn worse than the
failure itself:

* the user's prompt reached live history but not the transcript, because
  ``_commit_turn`` returned before logging when the turn produced nothing — so
  the two disagreed until the next ``--resume``;
* nothing marked the turn as failed, leaving history ending on a dangling user
  message that the provider adapters MERGE with the next prompt;
* the user was told the failure couldn't be recovered from automatically and
  never told which command recovers it manually.

Plus the diagnostic that makes the first two legible: a stream which closes
having yielded nothing carries no reason at all, so the same request is re-issued
non-streamed purely to obtain the provider's real error.
"""

import time
from typing import cast
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from mnemoai.client.agent import turn_failure
from mnemoai.client.agent.agent import (
    LangGraphAgent,
    _EmptyStream,
    _StreamIdleTimeout,
)
from mnemoai.client.sessions.session_log import SessionLog


class _Log:
    def __init__(self):
        self.turns = []

    def log_turn(self, messages):
        self.turns.append([str(m.content) for m in messages])


class _OkGraph:
    def invoke(self, state, config=None):
        return {
            "messages": list(state["messages"]) + [AIMessage(content="done")],
            "thinking": None,
        }


class _SeededBoom:
    """The shape that hid the bug: `stream_mode="values"` yields the SEEDED state
    before any node runs, so a turn that dies on its first model call arrives at
    `_commit_turn` with a truthy result and no new messages."""

    def stream(self, state, config=None, stream_mode=None):
        yield {"messages": list(state["messages"]), "thinking": None}
        raise ValueError("No generation chunks were returned")


class _RecordingAgent(LangGraphAgent):
    transcript: _Log


def _agent(graph=None):
    a = _RecordingAgent.__new__(_RecordingAgent)
    a._messages = []
    a.system_prompt = ""
    a.recursion_limit = 50
    a._thinking = None
    a._last_input_tokens = None
    a.graph = cast(CompiledStateGraph, graph)
    a.transcript = _Log()
    a.session_log = cast(SessionLog, a.transcript)
    a._stop_spinner = lambda: None
    a._emit_answer = Mock(return_value=None)
    a._extract_visible = Mock(side_effect=lambda c: c if isinstance(c, str) else "")
    return a


class TestFailureMarkerText:
    def test_marker_names_the_exception_class(self):
        class ValidationException(Exception):
            pass

        marker = turn_failure.failure_marker(ValidationException("a long body"))
        assert "ValidationException" in marker

    def test_marker_accepts_an_exception_or_a_resolved_name(self):
        # The diagnostic probe can name the failure better than the exception that
        # escaped, so a caller must be able to pass the better name directly.
        assert turn_failure.failure_marker(
            ValueError("x")
        ) == turn_failure.failure_marker("ValueError")

    def test_marker_carries_no_provider_prose(self):
        # It IS sent to the model, so a provider's error body must stay out of it.
        body = "ValidationException: " + "x" * 5000
        marker = turn_failure.failure_marker(RuntimeError(body))
        assert "x" * 50 not in marker
        assert len(marker) < 120

    def test_a_nameless_failure_still_produces_a_marker(self):
        assert turn_failure.is_failure_marker(turn_failure.failure_marker(""))

    def test_recognizes_its_own_marker_and_nothing_else(self):
        assert turn_failure.is_failure_marker(turn_failure.failure_marker("Boom"))
        assert not turn_failure.is_failure_marker("Turn failed, sorry")
        assert not turn_failure.is_failure_marker(None)
        assert not turn_failure.is_failure_marker(12)


class TestClassification:
    @pytest.mark.parametrize(
        "text,expected",
        [
            (
                "glimmer: tool message has no name or call ID (status code: 500)",
                turn_failure.REJECTED,
            ),
            ("prompt is too long: 1200000 tokens", turn_failure.OVERSIZED),
            ("input is too long", turn_failure.OVERSIZED),
            ("ValidationException: messages.216 unsupported", turn_failure.REJECTED),
            ("invalid_request_error", turn_failure.REJECTED),
            ("stop_reason: refusal", turn_failure.REJECTED),
            (
                "Connection was closed before we received a valid response",
                turn_failure.CONNECTION,
            ),
            ("ThrottlingException", turn_failure.CONNECTION),
            ("503 model_load_error: no such file", turn_failure.UNSERVED),
            ("something nobody has seen before", turn_failure.UNKNOWN),
        ],
    )
    def test_classes(self, text, expected):
        assert turn_failure.classify(Exception(text)) == expected

    def test_the_class_name_alone_is_enough(self):
        # A provider names a condition after its exception CLASS, and a class name
        # has no spaces — the same trap stream_policy documents.
        class ValidationException(Exception):
            pass

        assert turn_failure.classify(ValidationException("")) == turn_failure.REJECTED

    def test_oversized_wins_over_rejected(self):
        # Both are deterministic; "too long" is the more specific and more
        # actionable reading, so it must not be shadowed by a generic "invalid".
        exc = Exception("invalid request: prompt is too long")
        assert turn_failure.classify(exc) == turn_failure.OVERSIZED

    def test_an_empty_stream_is_not_guessed_at(self):
        # `No generation chunks were returned` says nothing; claiming a cause here
        # would send the user to the wrong command.
        exc = _EmptyStream(ValueError("No generation chunks were returned"))
        assert turn_failure.classify(exc) == turn_failure.UNKNOWN


class TestRecoveryAdvice:
    def test_oversized_names_compact(self):
        advice = turn_failure.recovery_advice(Exception("prompt is too long"))
        assert "/compact" in advice

    def test_rejected_names_rewind_and_model(self):
        advice = turn_failure.recovery_advice(Exception("ValidationException"))
        assert "/rewind" in advice and "/models" in advice

    def test_rejected_says_retrying_is_pointless(self):
        # The one thing the old wording got actively wrong: "please try again" on
        # a deterministic rejection sends the user around the same loop.
        advice = turn_failure.recovery_advice(Exception("ValidationException")).lower()
        assert "same way" in advice or "fail the same" in advice

    def test_an_unloadable_model_is_not_a_conversation_problem(self):
        # It arrives as a 503, so the old reading was "connection" (send it again)
        # and, once that was fixed, "unknown" (/rewind) — both point at the
        # conversation, which is the one thing that is fine here.
        advice = turn_failure.recovery_advice(
            Exception("503 - {'type': 'model_load_error'}")
        )
        assert "/models" in advice and "/doctor" in advice
        assert "/rewind" not in advice

    def test_connection_defers_to_the_caller(self):
        # "Just send it again" already IS the recovery there; a list of repair
        # commands beside it would imply the conversation needs fixing.
        assert turn_failure.recovery_advice(Exception("connection reset")) == ""

    def test_unknown_still_names_something(self):
        advice = turn_failure.recovery_advice(Exception("???"))
        assert "/rewind" in advice

    def test_no_backticks_anywhere(self):
        # This text is rendered both through the markdown formatter and as a plain
        # ANSI line; only one of the two would render ticks away.
        for text in ("prompt is too long", "ValidationException", "???"):
            assert "`" not in turn_failure.recovery_advice(Exception(text))


class TestFailedTurnReachesTheTranscript:
    def test_a_turn_that_produced_nothing_is_still_logged(self):
        # The defect, at its own level: `stream_mode="values"` yields the SEEDED
        # state before any node runs, so a turn that died on its first model call
        # reached _commit_turn with a truthy result and no new messages — and the
        # early return skipped _log_turn, leaving the prompt in live history and
        # absent from the transcript.
        a = _agent()
        a._messages = [HumanMessage(content="q")]
        a._turn_seed_len = 1
        seeded = {"messages": [HumanMessage(content="q")], "thinking": None}
        assert a._commit_turn(seeded, [HumanMessage(content="q")]) == []
        assert a.session_log is not None
        assert a.transcript.turns == [["q"]], "the turn never reached the transcript"

    def test_log_false_buffers_without_writing(self):
        # The failure path appends its marker AFTER committing, then writes one
        # record for the whole turn.
        a = _agent()
        turn_log: list[BaseMessage] = [HumanMessage(content="q")]
        result = {"messages": [HumanMessage(content="q"), AIMessage(content="partial")]}
        a._turn_seed_len = 1
        a._commit_turn(result, turn_log, log=False)
        assert a.session_log is not None
        assert a.transcript.turns == []
        assert [str(m.content) for m in turn_log] == ["q", "partial"]

    def test_prompt_is_logged_when_the_turn_dies_immediately(self):
        a = _agent(_SeededBoom())
        with pytest.raises(ValueError):
            a.invoke("summarize the customization scripts")
        assert a.session_log is not None
        assert a.transcript.turns, "the failed turn never reached the transcript"
        assert "summarize the customization scripts" in a.transcript.turns[0]

    def test_transcript_matches_live_history_exactly(self):
        a = _agent(_SeededBoom())
        with pytest.raises(ValueError):
            a.invoke("q")
        assert a.session_log is not None
        assert a.transcript.turns[0] == [str(m.content) for m in a._messages]

    def test_one_record_for_one_turn(self):
        # The marker rides in the SAME record: anything counting records reads two
        # as two turns (the picker's turn count, `discard_if_empty`).
        a = _agent(_SeededBoom())
        with pytest.raises(ValueError):
            a.invoke("q")
        assert a.session_log is not None
        assert len(a.transcript.turns) == 1

    def test_a_step_limit_hit_with_no_work_writes_one_record(self):
        # Same invariant on the neighbouring path: the limit branch appends its own
        # marker, so committing must NOT also log or the turn is recorded twice.
        from langgraph.errors import GraphRecursionError

        class _SeededLimit:
            def stream(self, state, config=None, stream_mode=None):
                yield {"messages": list(state["messages"]), "thinking": None}
                raise GraphRecursionError("limit")

        a = _agent(_SeededLimit())
        a._last_tool_result = Mock(return_value="")
        a.invoke("a big task")
        assert a.session_log is not None
        assert len(a.transcript.turns) == 1
        assert a.transcript.turns[0] == [str(m.content) for m in a._messages]

    def test_a_successful_turn_is_unaffected(self):
        a = _agent(_OkGraph())
        a.invoke("hello")
        assert a.session_log is not None
        assert a.transcript.turns == [["hello", "done"]]


@pytest.mark.parametrize("limit", [1, 2, 3, 4])
def test_step_limit_followup_reaches_provider_without_replaying_tools(limit):
    """Actual graph cutoffs before/after tools; inspect the next wire request."""
    adapter = pytest.importorskip("langchain_aws.chat_models.bedrock_converse")
    a = _agent()
    a.recursion_limit = limit
    a.router = None
    a.callbacks = []
    a.verbose = False
    a._start_spinner = Mock(return_value=None)
    a._get_route_model = lambda state: None
    a._get_route_tools = lambda state: []
    a._run_spawn_batch = Mock(side_effect=lambda calls: {})
    requests, executions = [], []
    finishing = False

    def stream(messages, config, **kwargs):
        wire, _ = adapter._messages_to_bedrock(messages)
        calls = [
            b["toolUse"]["toolUseId"]
            for m in wire
            for b in m["content"]
            if "toolUse" in b
        ]
        results = [
            b["toolResult"]["toolUseId"]
            for m in wire
            for b in m["content"]
            if "toolResult" in b
        ]
        assert calls == results == executions
        requests.append(wire)
        if finishing:
            return (
                AIMessage(
                    content="continued without restarting", id=f"reply_{len(requests)}"
                ),
                False,
            )
        ident = f"call_{len(requests)}"
        return (
            AIMessage(
                content=[{"type": "tool_use", "id": ident, "name": "x", "input": {}}],
                tool_calls=[{"id": ident, "name": "x", "args": {}}],
            ),
            False,
        )

    def tools(calls, route_tools, messages, **kwargs):
        for call in calls:
            executions.append(call["id"])
            messages.append(
                ToolMessage(content="completed work", tool_call_id=call["id"])
            )

    a._stream_response = Mock(side_effect=stream)
    a._run_tool_calls = Mock(side_effect=tools)
    a.graph = a._build_graph()
    assert "step limit" in a.invoke("large task")
    assert len(executions) == limit // 2
    assert a.session_log is not None
    assert len(a.transcript.turns) == 1
    history = list(a._messages)
    finishing = True
    # The same running agent handles both a user follow-up and a background
    # completion. Neither can bypass the safety limit or repeat completed tools.
    assert a.invoke("continue").startswith("continued without restarting")
    a.drain_background_completions = lambda: [
        HumanMessage(content="[background work finished]")
    ]
    assert a.invoke("").startswith("continued without restarting")
    assert len(executions) == limit // 2
    assert (
        a._messages[: len(history)] == history
    ), "request repair must not erase the record"
    assert len(a.transcript.turns) == 3


class TestFailedTurnIsClosedOut:
    def test_marker_is_appended_to_history(self):
        a = _agent(_SeededBoom())
        with pytest.raises(ValueError):
            a.invoke("do the thing")
        last = a._messages[-1]
        assert isinstance(last, AIMessage)
        assert turn_failure.is_failure_marker(str(last.content))

    def test_the_prompt_survives(self):
        a = _agent(_SeededBoom())
        with pytest.raises(ValueError):
            a.invoke("the question that failed")
        humans = [m.content for m in a._messages if isinstance(m, HumanMessage)]
        assert humans == ["the question that failed"]

    def test_the_next_prompt_is_not_glued_to_the_failed_one(self):
        # The reason a marker is needed at all: the provider adapters MERGE
        # consecutive user messages (langchain-aws joins two HumanMessages into one
        # Bedrock `user` block), so without something between them the failed
        # prompt silently becomes a prefix of the next question.
        a = _agent(_SeededBoom())
        with pytest.raises(ValueError):
            a.invoke("first question (failed)")
        a.graph = cast(CompiledStateGraph, _OkGraph())
        seen = {}

        def _capture(state, config=None):
            seen["messages"] = list(state["messages"])
            return _OkGraph().invoke(state, config)

        a.graph.invoke = Mock(side_effect=_capture)
        a.invoke("second question")

        kinds = [type(m).__name__ for m in seen["messages"]]
        first_human = kinds.index("HumanMessage")
        assert (
            kinds[first_human + 1] != "HumanMessage"
        ), f"two adjacent user messages would be merged by the provider: {kinds}"

    def test_the_model_can_see_that_the_turn_failed(self):
        a = _agent(_SeededBoom())
        with pytest.raises(ValueError):
            a.invoke("q1")
        a.graph = cast(CompiledStateGraph, _OkGraph())
        seen = {}
        a.graph.invoke = Mock(
            side_effect=lambda state, config=None: (
                seen.setdefault("t", [str(m.content) for m in state["messages"]]),
                _OkGraph().invoke(state, config),
            )[1]
        )
        a.invoke("q2")
        assert any(turn_failure.is_failure_marker(c) for c in seen["t"])

    def test_marker_is_never_surfaced_as_an_answer(self):
        a = _agent(_SeededBoom())
        with pytest.raises(ValueError):
            a.invoke("q")
        assert a._last_visible_from(a._messages) == ""

    def test_a_real_partial_answer_still_wins_over_the_marker(self):
        a = _agent()
        a._messages = [
            HumanMessage(content="q"),
            AIMessage(content="the partial answer"),
            AIMessage(content=turn_failure.failure_marker("Boom")),
        ]
        assert a._last_visible_from(a._messages) == "the partial answer"

    def test_two_failures_each_close_their_own_turn(self):
        a = _agent(_SeededBoom())
        for q in ("first", "second"):
            with pytest.raises(ValueError):
                a.invoke(q)
        kinds = [type(m).__name__ for m in a._messages]
        assert kinds == ["HumanMessage", "AIMessage"] * 2

    def test_stale_token_count_is_reset(self):
        a = _agent(_SeededBoom())
        a._last_input_tokens = 999
        with pytest.raises(ValueError):
            a.invoke("q")
        assert a._last_input_tokens is None

    def test_the_error_still_propagates(self):
        # Recording must not swallow the failure the caller has to report.
        a = _agent(_SeededBoom())
        with pytest.raises(ValueError, match="No generation chunks"):
            a.invoke("q")


class TestEmptyStreamIsMarked:
    """A stream that yields NOTHING must be distinguishable by type.

    It is the only failure with no provider detail in it, and it is the one worth
    re-asking non-streamed. Detected by "did we accumulate anything", never by
    matching langchain's sentence — that string is a library's, not a contract.
    """

    def _streaming_agent(self, chunks=(), error=None):
        a = _agent()
        a.callbacks = []
        a.verbose = False
        a.styled_turn_view = False
        a._start_spinner = lambda *_a, **_k: None
        a._extract_content = lambda chunk: (getattr(chunk, "content", ""), "")

        def _iter(model, messages, config):
            for c in chunks:
                yield c
            if error is not None:
                raise error

        a._iter_stream_with_idle_timeout = Mock(side_effect=_iter)
        return a

    def test_zero_chunks_then_an_error_is_wrapped(self):
        a = self._streaming_agent(
            error=ValueError("No generation chunks were returned")
        )
        with pytest.raises(_EmptyStream):
            a._stream_once(object(), [], {})

    def test_the_original_message_survives_the_wrapping(self):
        a = self._streaming_agent(
            error=ValueError("No generation chunks were returned")
        )
        with pytest.raises(_EmptyStream) as caught:
            a._stream_once(object(), [], {})
        # Every path that only reads str(exc) must be unaffected.
        assert str(caught.value) == "No generation chunks were returned"

    def test_a_failure_after_real_content_is_not_wrapped(self):
        # Something arrived, so the provider did answer; this is a mid-stream drop.
        a = self._streaming_agent(
            chunks=[AIMessage(content="partial")], error=RuntimeError("boom")
        )
        with pytest.raises(RuntimeError):
            a._stream_once(object(), [], {})

    def test_a_transient_failure_stays_unwrapped(self):
        # It has to keep reaching the retry wrapper, which re-runs the turn on a
        # fresh connection rather than diagnosing anything.
        a = self._streaming_agent(error=OSError("Connection reset by peer"))
        with pytest.raises(OSError):
            a._stream_once(object(), [], {})

    def test_an_idle_timeout_stays_unwrapped(self):
        a = self._streaming_agent(error=_StreamIdleTimeout("No stream data for 120s"))
        with pytest.raises(_StreamIdleTimeout):
            a._stream_once(object(), [], {})

    def test_a_context_overflow_still_wins(self):
        from mnemoai.client.agent.agent import _ContextOverflow

        a = self._streaming_agent(error=ValueError("prompt is too long"))
        with pytest.raises(_ContextOverflow):
            a._stream_once(object(), [], {})


class TestEmptyStreamDiagnostic:
    def _probe_agent(self):
        a = _agent()
        a._strip_malformed_reasoning = Mock(side_effect=lambda m: list(m))
        a._cancelled = lambda: False
        return a

    class _Model:
        def __init__(self, error=None, delay=0.0):
            self.error = error
            self.delay = delay
            self.calls = 0
            self.configs = []

        def invoke(self, messages, config=None):
            self.calls += 1
            self.configs.append(config)
            if self.delay:
                time.sleep(self.delay)
            if self.error is not None:
                raise self.error
            return AIMessage(content="fine")

    def test_the_providers_real_error_is_returned(self):
        a = self._probe_agent()
        real = RuntimeError("ValidationException: messages.216 unsupported content")
        model = self._Model(error=real)
        got = a._diagnose_empty_stream(
            model, [HumanMessage(content="q")], _EmptyStream(ValueError("no chunks"))
        )
        assert got is real
        assert model.calls == 1

    def test_only_an_empty_stream_is_probed(self):
        # Every other failure already says what went wrong; re-issuing the request
        # would cost a second one for nothing.
        a = self._probe_agent()
        model = self._Model(error=RuntimeError("x"))
        assert a._diagnose_empty_stream(model, [], RuntimeError("boom")) is None
        assert model.calls == 0

    def test_a_probe_that_succeeds_reports_nothing(self):
        # The finding is in the log, not in the return: the request is fine and the
        # failure is specific to streaming. The answer is deliberately discarded.
        a = self._probe_agent()
        model = self._Model()
        assert (
            a._diagnose_empty_stream(model, [], _EmptyStream(ValueError("no chunks")))
            is None
        )

    def test_the_probe_never_renders(self):
        # No callbacks: a diagnostic must not touch the spinner or the formatter.
        a = self._probe_agent()
        model = self._Model(error=RuntimeError("ValidationException"))
        a._diagnose_empty_stream(model, [], _EmptyStream(ValueError("x")))
        assert model.configs == [{}]

    def test_a_hanging_probe_is_abandoned_not_awaited(self, monkeypatch):
        # The failure it must never reproduce: a blocking invoke can't be preempted
        # by Esc, so waiting on one wedged the turn for the whole request timeout.
        monkeypatch.setattr("mnemoai.client.agent.agent._DIAGNOSTIC_PROBE_SECONDS", 0.3)
        a = self._probe_agent()
        started = time.monotonic()
        got = a._diagnose_empty_stream(
            self._Model(delay=30), [], _EmptyStream(ValueError("x"))
        )
        assert got is None
        assert time.monotonic() - started < 5, "the diagnostic blocked the turn"

    def test_a_cancel_ends_the_wait(self):
        a = self._probe_agent()
        a._cancelled = lambda: True
        started = time.monotonic()
        assert (
            a._diagnose_empty_stream(
                self._Model(delay=30), [], _EmptyStream(ValueError("x"))
            )
            is None
        )
        assert time.monotonic() - started < 5

    def test_a_broken_probe_never_raises(self):
        # It runs on an already-failed turn; a diagnostic that throws would replace
        # the real error with its own.
        a = self._probe_agent()

        class _Hostile:
            def invoke(self, messages, config=None):
                raise BaseException("not even an Exception")  # noqa: TRY002

        got = a._diagnose_empty_stream(_Hostile(), [], _EmptyStream(ValueError("x")))
        assert isinstance(got, BaseException)

    def test_the_probed_error_drives_the_advice(self):
        # The whole chain: an empty stream says nothing (UNKNOWN), while the error
        # the probe recovers names the cause — and so names the right command.
        opaque = _EmptyStream(ValueError("No generation chunks were returned"))
        assert "/models" not in turn_failure.recovery_advice(opaque)
        probed = RuntimeError("ValidationException: unsupported content block")
        assert "/models" in turn_failure.recovery_advice(probed)


class TestTheUserIsToldWhatToDo:
    """The advice has to reach the message the user actually reads.

    `_call_model` turns a dead stream into the turn's ANSWER, so this text is the
    entire report — "an error I can't recover from automatically" was all of it.
    """

    def _agent_for_call_model(self, model):
        a = _agent()
        a.verbose = False
        a.callbacks = []
        a.styled_turn_view = False
        a.system_prompt = "SYS"
        a._start_spinner = lambda label="Thinking": None
        a._get_route_model = lambda state: model
        a._sanitize_tool_pairs = Mock(side_effect=lambda msgs: list(msgs))
        a._extract_thinking = Mock(return_value=None)
        a._was_truncated_by_tokens = Mock(return_value=False)
        a._strip_malformed_reasoning = Mock(side_effect=lambda m: list(m))
        a._cancelled = lambda: False
        return a

    class _RejectingModel:
        """Fails deterministically with a provider rejection, on both paths."""

        def stream(self, messages, config=None):
            raise RuntimeError("ValidationException: messages.216 unsupported block")
            yield  # pragma: no cover — makes this a generator

        def invoke(self, messages, config=None):
            raise RuntimeError("ValidationException: messages.216 unsupported block")

    def _answer(self, model):
        a = self._agent_for_call_model(model)
        out = a._call_model({"messages": [HumanMessage(content="hi")]})
        assert isinstance(out["messages"][0], AIMessage)
        return out["messages"][0].content

    def test_the_answer_names_the_commands(self):
        text = self._answer(self._RejectingModel())
        assert "/rewind" in text and "/models" in text

    def test_the_answer_still_says_what_happened(self):
        text = self._answer(self._RejectingModel())
        assert "can't recover" in text

    def test_an_empty_stream_is_diagnosed_before_reporting(self):
        # The point of the probe: the streamed call says only "no chunks", so
        # without re-asking there is nothing to base the advice on.
        class _SilentThenHonest:
            def stream(self, messages, config=None):
                # What langchain-core actually raises for a stream that closed
                # having yielded nothing — a bare ValueError with no cause in it.
                raise ValueError("No generation chunks were returned")
                yield  # pragma: no cover — makes this a generator

            def invoke(self, messages, config=None):
                raise RuntimeError("ValidationException: unsupported content block")

        text = self._answer(_SilentThenHonest())
        assert "/models" in text, f"the probe's finding never reached the user: {text}"

    def test_an_undiagnosable_failure_still_gets_a_usable_line(self):
        class _Odd:
            def stream(self, messages, config=None):
                raise RuntimeError("something nobody has seen before")
                yield  # pragma: no cover

            def invoke(self, messages, config=None):
                raise RuntimeError("something nobody has seen before")

        text = self._answer(_Odd())
        assert "conversation is intact" in text
