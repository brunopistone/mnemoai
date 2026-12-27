"""Behavior across conversation turns, model switches, and concurrent sessions."""

import json
import threading

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from mnemoai.client.client import LangGraphClient
from mnemoai.client.memory.memory_store import MemoryStore
from mnemoai.utils.config import config


@pytest.fixture
def learning(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    monkeypatch.setattr(
        config,
        "_config_data",
        dict(
            config._config_data,
            PROFILE={"NAME": "learner", "USE_PROFILING": False},
            ENABLE_MEMORY=True,
            ENABLE_MEMORY_AUTO_EXTRACTION=True,
            ENABLE_PLAYBOOK=True,
            ENABLE_EPISODIC_MEMORY=False,
            ENABLE_SKILLS=False,
        ),
    )

    def open_model(provider="ollama", name="same"):
        monkeypatch.setitem(
            config._config_data, "MODEL_ID", {"TYPE": provider, "NAME": name}
        )
        return LangGraphClient()

    return open_model


def test_first_provider_keeps_legacy_history_and_new_model_starts_clean(
    learning, tmp_path
):
    legacy = tmp_path / "learner" / "models" / "org_model" / "playbook"
    legacy.mkdir(parents=True)
    old = [{"context": "test", "strategy": "original tool lesson", "source": "local"}]
    (legacy / "playbook.json").write_text(json.dumps(old))

    def lessons(provider, model):
        book = learning(provider, model).playbook
        assert book is not None
        return [entry["strategy"] for entry in book.snapshot()]

    assert lessons("ollama", "org/model") == ["original tool lesson"]
    assert lessons("litellm", "org/model") == []
    assert lessons("ollama", "org_model") == []
    assert lessons("ollama", "org/model") == ["original tool lesson"]


def test_overlapping_clients_apply_corrections_in_submission_order(
    learning, monkeypatch
):
    first, second = learning(), learning()
    started, release = threading.Event(), threading.Event()
    prompts = []

    def extract_first(prompt):
        started.set()
        assert release.wait(5)
        return json.dumps([{"action": "add", "text": "[feedback] Format: paragraphs"}])

    def extract_second(prompt):
        prompts.append(prompt)
        return json.dumps(
            [
                {
                    "action": "replace",
                    "old_text": "Format:",
                    "text": "[feedback] Format: tables",
                }
            ]
        )

    for client, extract in [(first, extract_first), (second, extract_second)]:
        monkeypatch.setattr(client, "model", object())
        monkeypatch.setattr(client, "_invoke_model_once", extract)
    first.auto_extract_memory("Usually use paragraphs.", "Understood.")
    try:
        assert started.wait(5)
        second.auto_extract_memory("Actually use tables.", "Understood.")
    finally:
        release.set()
        first.finish_memory_learning()
        second.finish_memory_learning()
    assert "Format: paragraphs" in prompts[0]
    assert MemoryStore().read().strip() == "[feedback] Format: tables"


def test_model_switch_keeps_only_profile_preferences_and_preserves_summary(
    learning, monkeypatch
):
    client = learning()
    monkeypatch.setattr(client, "model", object())
    monkeypatch.setattr(
        client,
        "_invoke_model_once",
        lambda _: json.dumps(
            [
                {"action": "add", "scope": "profile", "text": "[user] Use Italian"},
                {
                    "action": "add",
                    "scope": "model",
                    "text": "[feedback] Use the compact table workaround",
                },
            ]
        ),
    )
    client.auto_extract_memory(
        "Use Italian. For this model use the compact table.", "Okay."
    )
    client.finish_memory_learning()
    other = learning("litellm")
    assert "Use Italian" in other.system_prompt
    assert "compact table workaround" not in other.system_prompt
    restored = learning()
    assert "compact table workaround" in restored.system_prompt

    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from mnemoai.client.agent.agent import LangGraphAgent

    agent = LangGraphAgent(
        FakeListChatModel(responses=["OK"]), [], system_prompt=client.system_prompt
    )
    client.agent = agent
    summary = "<conversation_summary>Keep this old decision.</conversation_summary>"
    agent.system_prompt += "\n\n" + summary
    agent.messages = [
        SystemMessage(content=agent.system_prompt),
        HumanMessage(content="previous"),
    ]
    client.refresh_learned_context()
    assert agent.system_prompt.count("Use Italian") == 1
    assert agent.system_prompt.count("compact table workaround") == 1
    assert agent.system_prompt.endswith(summary)
    assert agent.messages[0].content == agent._system_message().content
    assert agent.messages[1].content == "previous"


def test_context_for_feedback_contains_visible_prior_answer_and_safe_tool_activity():
    from mnemoai.client.memory.learning import exchange_context

    previous = [
        HumanMessage(content="Compare formatting options."),
        AIMessage(content="<think>hidden</think>First: prose. Second: table."),
    ]
    tools = [
        ToolMessage(content="raw secret result", name="read_file", tool_call_id="abc")
    ]
    excerpt = exchange_context(previous, tools)
    assert "Second: table" in excerpt and "Compare formatting" in excerpt
    assert "read_file" in excerpt
    assert "hidden" not in excerpt and "raw secret result" not in excerpt


def test_two_open_clients_keep_profile_updates_and_isolate_tool_hints(
    learning, monkeypatch
):
    monkeypatch.setitem(config._config_data["PROFILE"], "USE_PROFILING", True)
    a = learning().profile_manager
    b = learning("litellm").profile_manager
    for manager in [a, b, a, b, a, b]:
        manager.analyze_conversation(
            [{"role": "user", "content": [{"text": "Keep it brief"}]}]
        )
    a.record_tool_outcome("debug", [{"name": "tool_failed"}], False)
    for _ in range(3):
        a.record_tool_outcome("debug", [{"name": "tool_worked_for_a"}], True)
    assert "tool_worked_for_a" in a.get_profile_summary()
    assert "tool_worked_for_a" not in b.get_profile_summary()
    assert a.profile["interaction_count"] == b.profile["interaction_count"] == 6
    assert "concise" in b.get_profile_summary()
    assert "tool_worked_for_a" in learning().system_prompt


def test_provider_identity_keeps_bedrock_routing_aliases_and_profiles_separate(
    learning, monkeypatch
):
    a = learning("bedrock", "us.anthropic.fixture")
    a.model_memory_store().add("[feedback] Fixture lesson")
    assert (
        "Fixture lesson"
        in learning("bedrock", "global.anthropic.fixture").system_prompt
    )
    assert (
        "Fixture lesson" not in learning("litellm", "anthropic.fixture").system_prompt
    )
    monkeypatch.setitem(config._config_data["PROFILE"], "NAME", "another")
    assert (
        "Fixture lesson" not in learning("bedrock", "anthropic.fixture").system_prompt
    )


def test_corrupt_legacy_owner_starts_an_isolated_store(learning, tmp_path):
    legacy = tmp_path / "learner" / "models" / "same"
    legacy.mkdir(parents=True)
    (legacy / ".learning-owner.json").write_text("{")
    old = legacy / "MEMORY.md"
    old.write_text("Earlier lesson")
    assert "Earlier lesson" not in learning().system_prompt
    assert old.read_text() == "Earlier lesson"


def test_memory_commands_show_and_clear_only_the_selected_store(
    learning, monkeypatch, capsys
):
    from mnemoai.client.ui.chat_interface import ChatInterface

    client = learning()
    client.model_memory_store().add("MODEL-LESSON")
    MemoryStore().add("PROFILE-PREFERENCE")
    ui = ChatInterface(client)
    ui._dispatch("/memory model")
    shown = capsys.readouterr().out
    assert "MODEL-LESSON" in shown and "PROFILE-PREFERENCE" not in shown
    monkeypatch.setattr(
        "mnemoai.client.ui.chat_interface.confirm_inline", lambda _: False
    )
    ui._dispatch("/memory model clear")
    assert "MODEL-LESSON" in client.model_memory_store().read()
    monkeypatch.setattr(
        "mnemoai.client.ui.chat_interface.confirm_inline", lambda _: True
    )
    ui._dispatch("/memory model clear")
    assert not client.model_memory_store().read()
    ui._dispatch("/memory")
    assert "PROFILE-PREFERENCE" in capsys.readouterr().out


def test_interactive_correction_reaches_the_next_actual_model_request(
    learning, monkeypatch, tmp_path
):
    from contextlib import nullcontext
    from unittest.mock import AsyncMock, Mock

    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    from mnemoai.client.agent.agent import LangGraphAgent
    from mnemoai.client.ui.chat_interface import ChatInterface

    monkeypatch.chdir(tmp_path)
    calls = []

    class Model(FakeListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            calls.append(messages)
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=(
                        "First: summaries in prose. Second: an amber table."
                        if len(calls) == 1
                        else "Understood."
                    )
                )
            )

    client = learning()
    model = Model(responses=["Understood."])
    client.model = model
    client.agent = LangGraphAgent(model, [], system_prompt=client.system_prompt)
    monkeypatch.setattr(client, "mcp_client", nullcontext())
    monkeypatch.setattr(client, "refresh_tools", Mock())
    monkeypatch.setattr(client, "_summary_model", lambda: model)
    monkeypatch.setattr(client.conversation_manager, "manage_messages", AsyncMock())
    prompts = []

    def extract(prompt):
        prompts.append(prompt)
        if (
            "User: For this model use the second option." in prompt
            and "Second: an amber table." in prompt
        ):
            return '[{"scope":"model","action":"add","text":"[feedback] AMBER-FORMAT for this model"}]'
        return "[]"

    monkeypatch.setattr(client, "_invoke_model_once", extract)
    ui = ChatInterface(client)
    ui._dispatch("Give me two options.")
    ui._dispatch("For this model use the second option.")
    # Synchronize only this test with the already-submitted background turns.
    client._memory_queue.executor.submit(lambda: None).result(timeout=5)
    ui._dispatch("Summarize an orchard visit.")
    client.finish_memory_learning()
    assert len(prompts) == len(calls) == 3
    assert "AMBER-FORMAT" in calls[2][0].content
    assert "AMBER-FORMAT" not in calls[1][0].content
    assert "AMBER-FORMAT" not in learning("litellm").system_prompt
    assert "AMBER-FORMAT" in learning().system_prompt


def test_manual_correction_during_extraction_survives_and_other_scope_still_learns(
    learning, monkeypatch
):
    client = learning()
    store = MemoryStore()
    store.add("Format: initial")

    def extract(prompt):
        assert "Format: initial" in prompt
        store.replace("Format:", "Format: user's newer edit")
        return json.dumps(
            [
                {"action": "replace", "old_text": "Format:", "text": "Format: stale"},
                {"action": "add", "scope": "model", "text": "Independent model lesson"},
                {"action": "add", "scope": "../elsewhere", "text": "invalid"},
            ]
        )

    monkeypatch.setattr(client, "_invoke_model_once", extract)
    client.model = object()
    client.auto_extract_memory("Use a table", "Okay")
    client.finish_memory_learning()
    assert store.read().strip() == "Format: user's newer edit"
    assert client.model_memory_store().read().strip() == "Independent model lesson"


def test_registered_memory_tool_preserves_default_scope_and_rejects_unknown_scopes(
    learning,
):
    import asyncio

    from mcp.server.fastmcp import FastMCP

    from mnemoai.server.tools.memory_tool import register_memory_tools

    client = learning()
    mcp = FastMCP("test")
    register_memory_tools(mcp)

    async def use_tool():
        await mcp.call_tool("memory", {"action": "add", "text": "Shared fact"})
        await mcp.call_tool(
            "memory", {"action": "add", "text": "Specific lesson", "scope": "model"}
        )
        await mcp.call_tool(
            "memory", {"action": "add", "text": "Invalid lesson", "scope": "../other"}
        )

    asyncio.run(use_tool())
    assert client.model_memory_store().read().strip() == "Specific lesson"
    assert MemoryStore().read().strip() == "Shared fact"


def test_abandoned_process_does_not_block_future_learning(tmp_path):
    import subprocess
    import sys

    from mnemoai.client.memory.learning import LearningQueue

    script = """
import os, sys, threading
from pathlib import Path
from mnemoai.client.memory.learning import LearningQueue
started = threading.Event()
def work():
    started.set()
    threading.Event().wait()
queue = LearningQueue()
queue.submit(Path(sys.argv[1]), work)
assert started.wait(5)
os._exit(0)
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], timeout=20, check=True
    )
    seen = threading.Event()
    queue = LearningQueue()
    queue.submit(tmp_path, seen.set)
    assert seen.wait(5)
    queue.finish()
    assert not list((tmp_path / ".pending-memory").glob("*.turn"))
