"""Routed prompt sizing, threshold decisions and measurement lifetime."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import HumanMessage

from mnemoai.client.context import context_report
from mnemoai.client.context.request_budget import RequestBudget
from mnemoai.client.managers.agent_conversation_manager import AgentConversationManager
from mnemoai.models.providers.ollama_tokens import OllamaTokenCounter
from mnemoai.utils.config import config


@pytest.fixture
def budget(monkeypatch):
    monkeypatch.setattr(
        config,
        "_config_data",
        {
            "MODEL_ID": {"TYPE": "ollama"},
            "MAX_CONVERSATION_TOKENS": 1000,
            "LLM": {"OUTPUT_RESERVE_TOKENS": 50},
        },
    )
    return RequestBudget()


def test_footer_uses_selected_binding_then_provider_measurement(budget):
    client = SimpleNamespace(
        agent=SimpleNamespace(
            _request_budget=budget,
            _task_turn_log=None,
            _last_input_tokens=None,
        ),
        tools=[SimpleNamespace(description="never selected " * 1000)],
    )
    assert context_report.request_readout(client) == (0, True)
    assert "awaiting a model request" in context_report.report(client)

    def count(messages, binding):
        assert messages[0].content == "prepared request"
        return 795

    client.agent._task_turn_log = []
    row = budget.measure(
        [HumanMessage(content="prepared request")],
        [],
        bound_model=SimpleNamespace(count_request_tokens=count),
    )
    assert row["tools"] == 0 and row["native"]
    assert context_report.request_readout(client) == (795, True)
    assert not budget.should_compact(row, budget.compaction_limit(row))
    client.agent._last_input_tokens = 797
    budget.observe(797)
    assert context_report.request_readout(client) == (797, False)
    budget.reset()
    client.agent._last_input_tokens = None
    assert context_report.request_readout(client) == (0, True)


@pytest.mark.parametrize(
    ("reported", "limit", "expected"),
    [(799, 800, False), (800, 800, False), (801, 800, True)],
)
def test_native_counter_decides_at_the_actual_boundary(
    budget, reported, limit, expected
):
    model = SimpleNamespace(count_request_tokens=lambda messages, binding: reported)
    row = budget.measure(
        [HumanMessage(content="long input " * 3000)], [], bound_model=model
    )
    assert budget.compaction_limit(row) == limit
    assert budget.should_compact(row, limit) is expected


def test_provider_usage_decides_uncertain_post_turn_compaction(budget, monkeypatch):
    manager = AgentConversationManager(max_tokens=1000)
    compact = AsyncMock(return_value=True)
    monkeypatch.setattr(manager, "_compact", compact)
    agent = SimpleNamespace(
        _request_budget=budget,
        messages=[HumanMessage(content="hello")],
        _last_input_tokens=799,
    )
    client = SimpleNamespace(
        _estimate_context_tokens=Mock(
            side_effect=AssertionError("global tool catalog counted")
        )
    )
    budget.measure(agent.messages, [])
    budget.observe(799)
    asyncio.run(manager.manage_messages(client, None, agent))
    compact.assert_not_awaited()
    agent._last_input_tokens = 801
    budget.observe(801)
    asyncio.run(manager.manage_messages(client, None, agent))
    compact.assert_awaited_once()


def test_uncounted_request_waits_for_normal_usage_even_if_estimate_is_large(budget):
    agent = SimpleNamespace(
        _request_budget=budget, _task_turn_log=[], _last_input_tokens=None
    )
    client = SimpleNamespace(agent=agent)
    messages = [HumanMessage(content="long input " * 3000)]
    row = budget.measure(messages, [])
    assert row["estimated_input"] > row["window"]
    assert not budget.should_compact(row, budget.compaction_limit(row))
    assert context_report.request_readout(client) == (0, True)
    agent._last_input_tokens = 799
    budget.observe(799)
    assert not budget.reported_over_limit()
    other = budget.measure(
        messages,
        [SimpleNamespace(name="lookup", description="a tool", args_schema=None)],
    )
    assert "reported_input" not in other
    assert context_report.request_readout(client) == (799, False)
    budget.observe(801)
    assert budget.reported_over_limit()
    budget.reset()
    assert not budget.reported_over_limit()


def test_older_or_remote_ollama_never_gets_a_render_only_chat_request(monkeypatch):
    counter = OllamaTokenCounter("https://model.example", "test")
    counter.executable = "llama-tokenize"
    factory = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", Mock(side_effect=AssertionError("remote HTTP"))
    )
    assert counter.count({"messages": []}) is None
    calls = []

    def serve(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={"version": "0.10.1"})

    with factory(
        base_url="http://localhost:11434", transport=httpx.MockTransport(serve)
    ) as http:
        assert counter._find_vocabulary(http) is None
    assert calls == ["/api/version"]


def test_uncounted_tool_loop_compacts_after_the_reported_request(budget, monkeypatch):
    from typing import cast

    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessageChunk, ToolMessage
    from langchain_core.tools import BaseTool, StructuredTool

    from mnemoai.client.agent.agent import LangGraphAgent

    requests, checkpoints = [], []

    def lookup(topic: str) -> str:
        """Look up a sample price."""
        return "12 EUR"

    class Provider:
        def bind_tools(self, tools, **kwargs):
            return self

        def stream(self, messages, config=None):
            requests.append(list(messages))
            if len(requests) == 1:
                yield AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": "lookup",
                            "id": "t1",
                            "args": '{"topic":"price"}',
                            "index": 0,
                        }
                    ],
                    usage_metadata={
                        "input_tokens": 810,
                        "output_tokens": 9,
                        "total_tokens": 819,
                    },
                )
            else:
                yield AIMessageChunk(
                    content="12 EUR",
                    usage_metadata={
                        "input_tokens": 650,
                        "output_tokens": 3,
                        "total_tokens": 653,
                    },
                )

    tools: list[BaseTool] = [StructuredTool.from_function(lookup)]
    agent = LangGraphAgent(
        cast(BaseChatModel, Provider()), tools, "SYSTEM", verbose=False
    )
    agent._request_budget = budget

    def compact(*, still_over_budget):
        checkpoints.append(len(requests))
        assert not still_over_budget()  # another reply is required after eviction
        return False

    agent._compact_provider = compact
    assert agent.invoke("Look up the sample price.") == "12 EUR"
    assert checkpoints == [1]
    assert len(requests) == 2
    assert sum(isinstance(m, ToolMessage) for m in requests[1]) == 1
    assert agent._last_input_tokens == 650


def test_reported_count_corrects_a_near_threshold_preflight(budget):
    counter = SimpleNamespace(count_request_tokens=lambda messages, binding: 798)
    row = budget.measure([HumanMessage(content="ready")], [], bound_model=counter)
    assert not budget.should_compact(row, 800)
    budget.observe(802)
    assert budget.reported_over_limit()
