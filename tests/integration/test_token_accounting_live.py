"""Live provider accounting and full-input estimates across save/load/resume."""

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from mnemoai.client.context import context_report, usage_tracker
from mnemoai.client.sessions.session_log import SessionLog, read_session

pytestmark = pytest.mark.integration


def test_live_auxiliary_memory_format_and_usage(live_client):
    before = live_client.agent.usage.totals()
    result = live_client._invoke_model_once(
        "This is a connectivity and JSON-format test. Reply with exactly [] and no other text. Do not use tools."
    )
    after = live_client.agent.usage.totals()
    assert result.strip() == "[]"
    assert after["calls"] == before["calls"] + 1
    assert after["total_tokens"] > before["total_tokens"]


def test_live_usage_and_restore_estimate_include_real_mcp_schemas(
    live_client,
    _neutral_root,
    monkeypatch,
    record_testsuite_property,
):
    agent = live_client.agent
    monkeypatch.setattr(live_client.reviewer, "enabled", False)
    monkeypatch.setattr(agent, "router", None)
    monkeypatch.setattr(agent, "orchestrator_enabled", False)
    monkeypatch.setattr(agent, "graph", agent._build_graph())
    monkeypatch.setattr(
        agent,
        "_invoke_tool",
        lambda *a, **kw: pytest.fail("No tool execution requested"),
    )
    original = agent._stream_once
    responses = []

    def observed(*args, **kwargs):
        response, reasoning = original(*args, **kwargs)
        responses.append(response)
        return response, reasoning

    monkeypatch.setattr(agent, "_stream_once", observed)
    before_usage = agent.usage.totals()
    assert live_client.query(
        "This is a token accounting check. Do not use tools. Reply only OK."
    ).strip()
    measured = agent._last_input_tokens
    assert measured and responses
    known = [
        response.usage_metadata
        for response in responses
        if response is not None and response.usage_metadata
    ]
    assert known
    after_usage = agent.usage.totals()
    assert after_usage["input_tokens"] - before_usage["input_tokens"] == sum(
        u["input_tokens"] for u in known
    )
    assert after_usage["output_tokens"] - before_usage["output_tokens"] == sum(
        u["output_tokens"] for u in known
    )
    path = _neutral_root / "token-accounting-save.json"
    live_client.save_conversation(path=str(path))
    assert live_client.load_conversation(str(path))
    assert agent._last_input_tokens is None
    parts = context_report.collect(live_client)
    tools = sum(part.tokens for part in parts if part.group == "tools")
    estimate = live_client._count_context_tokens()
    assert tools > 0 and estimate > tools
    assert estimate == sum(part.tokens for part in parts)
    assert (
        agent.usage.totals() == after_usage
    ), "restoring history must not count it as new spending"
    assert "estimated next input" in live_client.usage_report()
    record_testsuite_property(
        "live_restore_count",
        {
            "reported_last_input": measured,
            "restored_full_estimate": estimate,
            "tool_schema_estimate": tools,
            "stream_attempts": len(responses),
        },
    )


def test_live_compaction_usage_and_repeated_restores(
    live_client,
    _neutral_root,
    monkeypatch,
    record_testsuite_property,
):
    agent = live_client.agent
    monkeypatch.setattr(live_client.reviewer, "enabled", False)
    messages = [
        HumanMessage(
            content="Our fictional project exports CSV and must preserve UTF-8."
        ),
        AIMessage(content="I will preserve UTF-8 and quote embedded commas."),
        HumanMessage(content="Keep the latest export requirement."),
        AIMessage(content="The export requirement is retained."),
    ]
    source = SessionLog(cwd=str(_neutral_root))
    source.log_turn(messages)
    monkeypatch.setattr(agent, "session_log", source)
    agent.messages = messages
    model = live_client._summary_model()
    name = usage_tracker.model_name(model)
    responses = []

    async def observed(messages):
        response = await model.ainvoke(messages)
        responses.append(response)
        return response

    proxy = SimpleNamespace(model_name=name, ainvoke=observed)
    before = agent.usage.totals()
    assert asyncio.run(
        live_client.conversation_manager.compact(live_client, proxy, agent)
    )
    after = agent.usage.totals()
    assert responses and all(response.usage_metadata for response in responses)
    assert after["input_tokens"] - before["input_tokens"] == sum(
        r.usage_metadata["input_tokens"] for r in responses
    )
    assert after["output_tokens"] - before["output_tokens"] == sum(
        r.usage_metadata["output_tokens"] for r in responses
    )
    assert any(
        row["model"] == name and row["calls"] > 0 for row in agent.usage.snapshot()
    )
    summary = live_client.conversation_manager.summary_text
    assert summary and agent._last_input_tokens is None
    assert "CSV" in summary.upper()
    assert "UTF8" in summary.upper().replace("-", "").replace("‑", "")
    expected = live_client._count_context_tokens()
    sizes = []
    for i in range(3):
        destination = SessionLog(cwd=str(_neutral_root))
        agent.session_log = destination
        assert live_client.resume_session(str(source.path))
        sizes.append(live_client._count_context_tokens())
        assert live_client.conversation_manager.summary_text == summary
        assert read_session(destination.path)["checkpoint"]
        assert agent.usage.totals() == after
        source = destination
    assert sizes == [expected] * 3
    path = _neutral_root / "token-compacted-save.json"
    live_client.save_conversation(path=str(path))
    assert live_client.load_conversation(str(path))
    assert live_client._count_context_tokens() == expected
    assert agent.usage.totals() == after
    record_testsuite_property(
        "live_compaction_accounting",
        {
            "summary_model": name,
            "summary_calls": len(responses),
            "reported_tokens": after["total_tokens"] - before["total_tokens"],
            "restored_estimates": sizes,
        },
    )


def test_routed_compaction_uses_the_provider_count(live_client, monkeypatch):
    """Exercise both sides of a configured threshold against an actual response."""
    from unittest.mock import AsyncMock

    from langchain_core.messages import SystemMessage

    from mnemoai.client.context.request_budget import RequestBudget
    from mnemoai.utils.config import config

    agent = live_client.agent
    model = agent._get_route_model({"route": "research", "messages": []})
    tools = agent._get_route_tools({"route": "research", "messages": []})
    messages = [
        SystemMessage(content="This is a synthetic token-count test. Answer only OK."),
        HumanMessage(content="Item 42 costs 15 EUR. " * 150 + " Reply only OK."),
    ]
    budget = RequestBudget()
    monkeypatch.setattr(agent, "_request_budget", budget)
    monkeypatch.setattr(agent, "_task_turn_log", [], raising=False)
    prediction = budget.measure(messages, tools, bound_model=model)
    response = model.invoke(messages)
    actual = response.usage_metadata["input_tokens"]
    assert actual > 0
    if prediction["native"]:
        assert abs(prediction["estimated_input"] - actual) / actual <= 0.10
    else:
        assert context_report.request_readout(live_client) == (0, True)
    agent._capture_input_tokens(response)
    assert context_report.request_readout(live_client) == (actual, False)

    manager = live_client.conversation_manager
    compact = AsyncMock(return_value=True)
    monkeypatch.setattr(manager, "_compact", compact)
    for fraction, should_compact in ((1.11, False), (0.89, True)):
        threshold = int(actual * fraction)
        monkeypatch.setitem(
            config._config_data["LLM"], "COMPACT_HIGH_WATER_TOKENS", threshold
        )
        if prediction["native"]:
            assert (
                budget.should_compact(prediction, budget.compaction_limit(prediction))
                is should_compact
            )
        else:
            awaitable = manager.manage_messages(live_client, model, agent)
            asyncio.run(awaitable)
            assert bool(compact.await_count) is should_compact
