"""Follow-ups preserve exact research evidence without resending it on every call."""

import json
import re
from typing import cast
from unittest.mock import Mock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool

from mnemoai.client.agent.agent import LangGraphAgent
from mnemoai.client.agent.message_codec import (
    convert_langchain_messages_to_strands,
    convert_strands_messages_to_langchain,
)
from mnemoai.client.agent.message_sanitizer import planning_history
from mnemoai.client.agent.router import QueryRouter
from mnemoai.client.agent.turn_failure import INTERRUPTED_MARKER, failure_marker
from mnemoai.client.context.request_budget import RequestBudget
from mnemoai.client.context.research_history import ResearchHistory
from mnemoai.utils.request_intent import explanation_followup


def exchange(text, *, name="web_crawler", status="success", answer="I found a source."):
    return [
        HumanMessage(content="Find the source."),
        AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": "web"}]),
        ToolMessage(
            content=text,
            tool_call_id="web",
            name=name,
            status=status,
            additional_kwargs={"provider_data": "retained"},
        ),
        AIMessage(content=answer),
    ]


def reference(content):
    match = re.search(r'reference="([a-f0-9]+)"', content)
    assert match is not None
    return match[1]


QUESTION = (
    "can you give to me a concrete example? I just want to understand how does it work"
)


@pytest.mark.parametrize(
    "prompt",
    [
        QUESTION,
        "Can you explain that in more detail?",
        "Mi fai un esempio concreto? Voglio solo capire come funziona.",
    ],
)
def test_explanations_can_skip_auxiliary_calls(prompt):
    assert explanation_followup(prompt)


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "Explain that and edit main.py",
        "Can you give me an example? Search for current sources.",
        "Can you show me an example from report.pdf?",
        "Mi fai un esempio concreto e salvalo sul disco?",
        "Run both benchmarks in parallel",
    ],
)
def test_mixed_or_actionable_followups_keep_routing(prompt):
    assert not explanation_followup(prompt)


def test_resume_and_exact_unicode_paging_leave_original_transcript_unchanged():
    text = "Early details\n" + "雪🌼abc\n" * 1800 + "final exact quotation"
    prior = exchange(text)
    wire = convert_langchain_messages_to_strands(prior)
    references = []
    for messages in (
        prior,
        convert_strands_messages_to_langchain(json.loads(json.dumps(wire))),
    ):
        history = ResearchHistory()
        # An eligible result and an identical fresh one with a reused model call
        # ID are different evidence. Keep the current turn's entire result.
        request = messages + exchange(text)[:3]
        projected = history.project(request)
        assert projected[-1] is request[-1]
        old = projected[2]
        assert isinstance(old, ToolMessage)
        assert (
            old.tool_call_id == "web"
            and old.additional_kwargs == messages[2].additional_kwargs
        )
        assert len(str(old.content)) < 1100
        ref = reference(old.content)
        references.append(ref)
        chunks = []
        offset = 0
        while True:
            page = json.loads(history.read(ref, offset))
            assert page["offset"] == offset
            chunks.append(page["content"])
            offset = page["next_offset"]
            if offset is None:
                break
        assert "".join(chunks) == text
        assert messages[2].content == text
        for invalid in (-1, len(text) + 1, True):
            assert json.loads(history.read(ref, invalid))["error"]
    assert references[0] == references[1]
    assert json.loads(ResearchHistory().read(references[0]))["error"]
    assert convert_langchain_messages_to_strands(prior) == wire


@pytest.mark.parametrize(
    "opts",
    [
        {"name": "fs_read"},
        {"status": "error"},
        {"answer": INTERRUPTED_MARKER},
        {"answer": failure_marker("RuntimeError")},
        {"answer": ""},
    ],
)
def test_protected_results_keep_their_full_body(opts):
    prior = exchange("evidence " * 1800, **opts)
    outgoing = ResearchHistory().project([*prior, HumanMessage(content=QUESTION)])
    assert outgoing[2] is prior[2]


def test_planner_sees_bounded_text_and_the_latest_decision():
    old = exchange("large source body " * 10000)
    history = old * 8 + [
        HumanMessage(content="Use the green component."),
        AIMessage(content="Agreed."),
    ]
    bounded = planning_history(history)
    assert sum(len(m.content) for m in bounded) <= 8192
    assert bounded[-2].content == "Use the green component."
    assert all(
        type(m) in (AIMessage, HumanMessage) and isinstance(m.content, str)
        for m in bounded
    )
    assert old[2].content == "large source body " * 10000


def test_followup_uses_one_answer_loop_and_can_reopen_a_missing_detail(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    text = "x" * 5000 + " The signed-off number is 7642. " + "y" * 150
    prior = exchange(text)
    sent = []
    counted = []

    class Model:
        def bind_tools(self, tools, **kwargs):
            return self

        def stream(self, messages, config=None):
            sent.append(messages)
            if len(sent) == 1:
                ref = reference(messages[2 + 1].content)
                yield AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "id": "read",
                            "name": "read_tool_result",
                            "args": json.dumps({"reference": ref, "offset": 4990}),
                            "index": 0,
                        }
                    ],
                )
            else:
                assert "7642" in messages[-1].content
                yield AIMessageChunk(content="The agreed number was 7642.")

    lookup = Mock(name="history_tool")
    lookup.name = "read_tool_result"
    lookup.external_server = ""
    router = Mock(spec=["classify"])
    router.classify.side_effect = AssertionError(
        "this follow-up requires no classifier"
    )
    agent = LangGraphAgent(
        cast(BaseChatModel, Model()),
        [cast(BaseTool, lookup)],
        "System",
        router=cast(QueryRouter, router),
        orchestrator_enabled=True,
        verbose=False,
    )
    agent.messages = prior.copy()
    agent._decompose_task = Mock(side_effect=AssertionError("unexpected planning call"))
    agent._request_budget = RequestBudget()

    def observe(model, messages, tools):
        counted.append(list(messages))
        return 100

    monkeypatch.setattr(agent._request_budget, "_native_count", observe)
    assert agent.invoke(QUESTION, request=QUESTION) == "The agreed number was 7642."
    assert len(sent) == 2
    assert len(counted) == 2 and counted == sent
    assert text not in str(sent[0])
    assert agent.messages[2].content == text
    lookup.invoke.assert_not_called()
    assert agent._task_context is None


@pytest.mark.parametrize("quiet", [False, True])
def test_worker_cannot_read_foreground_evidence(quiet):
    from mnemoai.client.agent.task_continuation import TaskContext

    prior = exchange("private evidence " * 430)
    retained = ResearchHistory()
    ref = reference(
        retained.project([*prior, HumanMessage(content=QUESTION)])[2].content
    )
    tool = Mock()
    tool.name = "read_tool_result"
    tool.external_server = ""
    model = Mock()
    agent = LangGraphAgent(model, [tool], verbose=False)
    agent._task_context = TaskContext("parent", research_history=retained)
    tool.invoke.return_value = '{"error":true,"message":"No active conversation."}'
    replies = []
    agent._run_tool_calls(
        [{"name": "read_tool_result", "args": {"reference": ref}, "id": "lookup"}],
        [tool],
        replies,
        quiet=quiet,
        strict_tools=True,
    )
    assert "private evidence" not in str(replies[-1].content)
    assert json.loads(replies[-1].content)["error"]


def test_classifier_sees_the_previous_exchange_without_raw_research():
    import mnemoai.client.agent.agent as agent_module

    prior = exchange("irrelevant routing noise " * 800)
    router = Mock(spec=["classify"])
    router.classify.return_value = "full"
    agent = LangGraphAgent.__new__(LangGraphAgent)
    agent.router = router
    state: agent_module.AgentState = {
        "messages": [*prior, HumanMessage(content="Now put it in results.txt")]
    }
    assert agent._classify(state) == {"route": "full"}
    assert router.classify.call_args.args == (
        "Now put it in results.txt",
        "User: Find the source.\nAssistant: I found a source.",
    )
    assert agent._route_after_classify({**state, "route": "full"}) == "agent"
    assert agent._effective_route({**state, "route": "parallel"}) == "full"


@pytest.mark.parametrize("advertises_tools,registered", [(True, False), (False, True)])
def test_unavailable_lookup_preserves_full_research_for_the_answer(
    advertises_tools, registered
):
    prior = exchange("Full evidence " * 900)
    received = []

    class Model:
        profile = {"tool_calling": advertises_tools}

        def bind_tools(self, tools, **kwargs):
            return self

        def stream(self, messages, config=None):
            received.append(messages)
            yield AIMessageChunk(content="Yes.")

    lookup = Mock()
    lookup.name, lookup.external_server = "read_tool_result", ""
    agent = LangGraphAgent(
        cast(BaseChatModel, Model()), [lookup] if registered else [], verbose=False
    )
    agent.messages = prior.copy()
    assert agent.invoke(QUESTION) == "Yes."
    assert received[0][2].content == prior[2].content


def test_execution_policy_can_refuse_foreground_recall():
    from mnemoai.client.agent.task_continuation import TaskContext

    source = exchange("sensitive fixture " * 500)
    history = ResearchHistory()
    ref = reference(
        history.project([*source, HumanMessage(content=QUESTION)])[2].content
    )
    tool = Mock()
    tool.name, tool.external_server = "read_tool_result", ""
    agent = LangGraphAgent(Mock(), [tool], verbose=False)
    agent._task_context = TaskContext("inspect", research_history=history)
    agent._execution_policy = lambda name, args: "restricted"
    replies = []
    agent._run_tool_calls(
        [{"name": "read_tool_result", "args": {"reference": ref}, "id": "lookup"}],
        [tool],
        replies,
    )
    assert "restricted" in str(replies[-1].content)
    assert "sensitive fixture" not in str(replies[-1].content)
    tool.invoke.assert_not_called()
