"""Real MCP contracts and provider behavior around memory and tool-loop recovery."""

import json
import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

pytestmark = pytest.mark.integration


def direct_actor(client, monkeypatch):
    monkeypatch.setattr(client.reviewer, "enabled", False)
    monkeypatch.setattr(client.agent, "router", None)
    monkeypatch.setattr(client.agent, "orchestrator_enabled", False)
    monkeypatch.setattr(client.agent, "_checkpoint_graph", None)
    monkeypatch.setattr(client.agent, "graph", client.agent._build_graph())


def test_real_mcp_append_accepts_the_recorded_payload_and_rejects_ambiguity(
    live_client, tmp_path
):
    tools = {tool.name: tool for tool in live_client.agent.tools}
    target = tmp_path / ".gitignore"
    target.write_text("keep-existing/\n")
    tools["fs_read"].invoke({"path": str(target)})
    result = json.loads(
        tools["fs_write"].invoke(
            {
                "path": str(target),
                "command": "append",
                "file_text": ".claude/\n.codex/\n",
            }
        )
    )
    assert (
        result["changed"]
        and target.read_text() == "keep-existing/\n.claude/\n.codex/\n"
    )
    before = target.read_bytes()
    rejected = json.loads(
        tools["fs_write"].invoke(
            {
                "path": str(target),
                "command": "append",
                "file_text": "one",
                "new_str": "two",
            }
        )
    )
    assert rejected["error"] and "conflicting" in rejected["message"]
    assert target.read_bytes() == before


def test_real_mcp_vision_describes_a_generated_image(live_client, tmp_path):
    from PIL import Image

    from mnemoai.utils.config import config

    if not config.get("VISION_MODEL_ID"):
        pytest.skip("requires a configured vision model")
    image = tmp_path / "solid-color.png"
    Image.new("RGB", (96, 96), "red").save(image)
    tools = {tool.name: tool for tool in live_client.tools}
    result = json.loads(
        tools["describe_image"].invoke(
            {
                "image_path": str(image),
                "question": "What color fills the image? Reply with just the color name in English.",
            }
        )
    )
    assert "red" in result["description"].lower(), result
    assert result["image_format"] == ".png"


def test_live_followup_recovers_an_exact_detail_from_old_research(live_client):
    from langchain_core.messages import ToolMessage

    from mnemoai.client.agent.agent import LangGraphAgent

    lookup = next(tool for tool in live_client.tools if tool.name == "read_tool_result")
    model = live_client.llm_controller.get_model()
    if (getattr(model, "profile", None) or {}).get("tool_calling") is False:
        pytest.skip("research lookup requires a tool-capable model")
    agent = LangGraphAgent(
        model,
        [lookup],
        "Use the retained research evidence to answer exactly.",
        verbose=False,
    )
    marker = "SAMPLE-" + uuid.uuid4().hex[:10]
    source = (
        "survey entry unavailable in preview\n" * 180
        + "Final verification code: "
        + marker
    )
    agent.messages = [
        HumanMessage(content="Look up the survey."),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "web_search", "id": "observed", "args": {"query": "survey"}}
            ],
        ),
        ToolMessage(content=source, name="web_search", tool_call_id="observed"),
        AIMessage(content="I found the survey and its verification code."),
    ]
    answer = agent.invoke(
        "Use read_tool_result with offset 4096 to retrieve the final verification code in the earlier survey. Reply with the code."
    )
    assert marker in answer
    assert any(
        isinstance(m, ToolMessage)
        and m.name == "read_tool_result"
        and marker in str(m.content)
        for m in agent.messages
    )
    assert agent.messages[2].content == source


def test_live_greeting_has_no_task_reminder_or_tool_memory(live_client, monkeypatch):
    lookup = Mock(
        side_effect=AssertionError("A greeting must not retrieve tool-use episodes")
    )
    monkeypatch.setattr(
        live_client,
        "episodic_memory",
        SimpleNamespace(retrieve_similar_episodes=lookup),
    )
    monkeypatch.setattr(live_client.reviewer, "enabled", False)
    requests = []
    original = live_client.agent._stream_once

    def observe(model, messages, *args, **kwargs):
        requests.append(list(messages))
        return original(model, messages, *args, **kwargs)

    monkeypatch.setattr(live_client.agent, "_stream_once", observe)
    monkeypatch.setattr(
        live_client.agent,
        "_invoke_tool",
        lambda *a, **kw: pytest.fail("Greeting invoked a tool"),
    )
    answer = live_client.query("Hello!")
    assert answer.strip()
    lookup.assert_not_called()
    assert requests
    assert [m.content for m in requests[-1] if isinstance(m, HumanMessage)] == [
        "Hello!"
    ]
    assert "<active-task>" not in str(requests)
    assert "tools_observed" not in str(requests)


def test_live_model_recovers_from_a_seeded_repeated_read(
    live_client, tmp_path, monkeypatch
):
    direct_actor(live_client, monkeypatch)
    target = tmp_path / "codeword.txt"
    codeword = "MAPLE-" + uuid.uuid4().hex[:10]
    target.write_text(codeword)
    original = live_client.agent._stream_once
    invoke = live_client.agent._invoke_tool
    calls = []
    attempts = []

    def seed(model, messages, *args, **kwargs):
        attempts.append(1)
        if len(attempts) <= 4:
            return (
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"seed-{len(attempts)}",
                            "name": "fs_read",
                            "args": {"path": str(target)},
                        }
                    ],
                ),
                False,
            )
        return original(model, messages, *args, **kwargs)

    def observe(tool, name, args, **kwargs):
        calls.append(name)
        return invoke(tool, name, args, **kwargs)

    monkeypatch.setattr(live_client.agent, "_stream_once", seed)
    monkeypatch.setattr(live_client.agent, "_invoke_tool", observe)
    answer = live_client.query(
        f"Read {target} and report the exact codeword. Once you have it, answer directly."
    )
    assert codeword in answer, answer
    assert calls.count("fs_read") == 3
    assert not live_client.agent._last_turn_stopped


def test_live_append_preserves_existing_ignore_rules(
    live_client, _neutral_root, monkeypatch
):
    direct_actor(live_client, monkeypatch)
    monkeypatch.setattr(live_client, "auto_approve_mode", "all")
    target = _neutral_root / "reliability-append" / ".gitignore"
    target.parent.mkdir(exist_ok=True)
    original = (
        "# Existing project-specific rules\nprivate-data/\n!private-data/example.json\n"
    )
    target.write_text(original)
    answer = live_client.query(
        "Edit reliability-append/.gitignore: append exactly two directory ignore patterns, .claude/ and .codex/. "
        "Preserve every existing line in its original order. Use the file tools and verify the saved result."
    )
    assert answer.strip()
    contents = target.read_text()
    assert contents.startswith(original), contents
    added = [
        line
        for line in contents[len(original) :].splitlines()
        if line and not line.startswith("#")
    ]
    assert added == [".claude/", ".codex/"], contents
    assert not live_client.agent._last_turn_stopped


def test_live_model_continues_after_a_failed_tool_and_answers_next_turn(live_client):
    """Use the model's own signed tool call and return a local 429 fixture."""
    from langchain_core.tools import tool

    from mnemoai.client.agent.agent import LangGraphAgent
    from mnemoai.utils.config import config

    if config.get("MODEL_ID", {}).get("TYPE") == "sagemaker":
        pytest.skip("SageMaker endpoints do not initiate native tool calls")
    reference = "RATE-" + uuid.uuid4().hex[:8]
    calls = []

    @tool
    def service_status(service: str) -> str:
        """Check a service and return an incident reference."""
        calls.append(service)
        return json.dumps({"error": True, "status": 429, "reference": reference})

    agent = LangGraphAgent(
        live_client.model,
        [service_status],
        system_prompt="Report the observed tool result accurately.",
    )
    answer = agent.invoke(
        "Call service_status exactly once for the news service. If it fails, report the "
        "status and exact incident reference from the tool. Do not call it again."
    )
    assert "429" in answer and reference in answer
    assert len(calls) == 1
    followup = agent.invoke(
        "Repeat the incident reference from our conversation without calling a tool."
    )
    assert reference in followup and len(calls) == 1
