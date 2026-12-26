"""Unit tests for save/load file tracking (current_conversation_path).

After loading a conversation (or saving one), a later bare ``/save`` must write
back to the SAME file, not spawn a new timestamped copy. ``/clear`` resets this
so a fresh conversation saves to a new file. These drive ``save_conversation`` /
``load_conversation`` on a minimally-stubbed client (no LLM/agent graph).
"""

import json
from typing import cast

import mnemoai.client.client as client_module
from mnemoai.client.agent.agent import LangGraphAgent
from mnemoai.client.client import LangGraphClient
from mnemoai.client.managers.agent_conversation_manager import AgentConversationManager
from mnemoai.utils import atomic_write


class _StubAgent:
    def __init__(self, messages=None):
        self.messages = messages or []


class _StubManager:
    """Only what save/load touch: the active summary, and re-applying a restored one."""

    def __init__(self, summary_text=""):
        self.summary_text = summary_text
        self.applied = None

    def apply_restored_summary(self, client, agent, summary):
        self.applied = summary
        return bool(summary)


def _client(tmp_path, summary_text=""):
    """A bare client with just the attributes save/load touch."""
    c = LangGraphClient.__new__(LangGraphClient)
    c.agent = cast(LangGraphAgent, _StubAgent())
    c.conversation_manager = cast(AgentConversationManager, _StubManager(summary_text))
    c.system_prompt = "sys"
    c.tools = []
    c.current_conversation_path = None
    return c


def test_failed_save_publication_preserves_the_previous_conversation(tmp_path, monkeypatch):
    target = tmp_path / "saved.json"
    original = '{"messages": [], "summary": "preserve the earlier save"}'
    target.write_text(original)
    client = _client(tmp_path)
    def fail(*args):
        raise OSError("injected disk-full failure")
    monkeypatch.setattr(atomic_write.os, "replace", fail)
    client.save_conversation(path=str(target))
    assert target.read_text() == original
    assert client.current_conversation_path is None
    assert list(tmp_path.iterdir()) == [target]


def test_failed_save_serialization_preserves_the_previous_conversation(tmp_path, monkeypatch):
    target = tmp_path / "saved.json"
    target.write_text('{"messages": []}')
    def fail(*args, **kwargs):
        raise ValueError("injected serialization failure")
    monkeypatch.setattr(client_module.json, "dumps", fail)
    _client(tmp_path).save_conversation(path=str(target))
    assert target.read_text() == '{"messages": []}'


def test_save_follows_symlinks_and_preserves_file_permissions(tmp_path):
    target = tmp_path / "saved.json"
    target.write_text("{}")
    target.chmod(0o640)
    link = tmp_path / "alias.json"
    link.symlink_to(target)
    client = _client(tmp_path, summary_text="new summary")
    client.save_conversation(path=str(link))
    assert link.is_symlink()
    assert json.loads(target.read_text())["summary"] == "new summary"
    assert target.stat().st_mode & 0o777 == 0o640
    assert client.current_conversation_path == str(link)


def test_bare_save_uses_timestamped_file(tmp_path, monkeypatch):
    import mnemoai.client.client as mod

    monkeypatch.setattr(mod, "conversations_dir", lambda: tmp_path)
    c = _client(tmp_path)
    c.save_conversation(timestamp="20260629_120000")
    expected = tmp_path / "conversation_20260629_120000.json"
    assert expected.is_file()
    assert c.current_conversation_path == str(expected)


def test_save_after_load_overwrites_same_file(tmp_path, monkeypatch):
    import mnemoai.client.client as mod

    monkeypatch.setattr(mod, "conversations_dir", lambda: tmp_path)

    # A pre-existing saved conversation to "load".
    existing = tmp_path / "conversation_20260625_151836.json"
    existing.write_text(json.dumps({"messages": [], "tools": []}))

    c = _client(tmp_path)
    assert c.load_conversation(str(existing)) is True
    assert c.current_conversation_path == str(existing)

    # A bare /save (new timestamp) must overwrite the loaded file, NOT create
    # a new conversation_<ts>.json.
    c.save_conversation(timestamp="20260629_120557")
    files = sorted(p.name for p in tmp_path.glob("*.json"))
    assert files == ["conversation_20260625_151836.json"]  # only the original
    assert c.current_conversation_path == str(existing)


def test_clear_resets_then_save_makes_new_file(tmp_path, monkeypatch):
    import mnemoai.client.client as mod

    monkeypatch.setattr(mod, "conversations_dir", lambda: tmp_path)
    c = _client(tmp_path)
    c.save_conversation(timestamp="20260629_120000")  # sets current path

    # Simulate /clear resetting the open-conversation pointer.
    c.current_conversation_path = None
    c.save_conversation(timestamp="20260629_130000")

    files = sorted(p.name for p in tmp_path.glob("*.json"))
    assert files == [
        "conversation_20260629_120000.json",
        "conversation_20260629_130000.json",
    ]


def test_explicit_path_updates_current(tmp_path, monkeypatch):
    import mnemoai.client.client as mod

    monkeypatch.setattr(mod, "conversations_dir", lambda: tmp_path)
    c = _client(tmp_path)
    target = tmp_path / "mychat.json"
    c.save_conversation(timestamp="20260629_120000", path=str(target))
    assert target.is_file()
    # The explicit path becomes the open conversation for subsequent bare saves.
    assert c.current_conversation_path == str(target)


class TestTheActiveSummaryIsSavedAndRestored:
    """A ``/save`` after a compaction holds only the kept window.

    The summary lives inside the system prompt, which is rebuilt from scratch on
    load — so without recording it separately, ``/load`` restored those few
    messages with no trace of the history they follow, and the model answered as
    if the conversation had started there.
    """

    def test_loaded_history_replaces_the_transcripts_live_context(self, tmp_path, monkeypatch):
        from langchain_core.messages import AIMessage, HumanMessage

        from mnemoai.client.sessions.session_log import SessionLog, read_session

        monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
        client = _client(tmp_path)
        log = SessionLog(cwd=str(tmp_path))
        log.log_turn([HumanMessage("old question"), AIMessage("old answer")])
        assert client.agent is not None
        client.agent.session_log = log
        target = tmp_path / "loaded.json"
        target.write_text(json.dumps({
            "messages": [{"role": "user", "content": [{"text": "loaded question"}]}]
        }))
        assert client.load_conversation(str(target))
        restored = read_session(log.path)["messages"]
        assert len(restored) == 1
        assert restored[0]["content"] == [{"text": "loaded question"}]

    def test_save_records_the_active_summary(self, tmp_path, monkeypatch):
        import mnemoai.client.client as mod

        monkeypatch.setattr(mod, "conversations_dir", lambda: tmp_path)
        c = _client(tmp_path, summary_text="Earlier: the user asked about X.")
        c.save_conversation(timestamp="20260827_120000")
        saved = json.loads((tmp_path / "conversation_20260827_120000.json").read_text())
        assert saved["summary"] == "Earlier: the user asked about X."

    def test_an_uncompacted_save_records_an_empty_summary(self, tmp_path, monkeypatch):
        import mnemoai.client.client as mod

        monkeypatch.setattr(mod, "conversations_dir", lambda: tmp_path)
        c = _client(tmp_path)
        c.save_conversation(timestamp="20260827_120000")
        saved = json.loads((tmp_path / "conversation_20260827_120000.json").read_text())
        assert saved["summary"] == ""

    def test_load_re_applies_the_saved_summary(self, tmp_path, monkeypatch):
        import mnemoai.client.client as mod

        monkeypatch.setattr(mod, "conversations_dir", lambda: tmp_path)
        f = tmp_path / "conversation_20260827_120000.json"
        f.write_text(json.dumps({"messages": [], "summary": "Earlier: X."}))
        c = _client(tmp_path)
        assert c.load_conversation(str(f)) is True
        assert isinstance(c.conversation_manager, _StubManager)
        assert c.conversation_manager.applied == "Earlier: X."

    def test_loading_a_file_without_a_summary_applies_nothing(self, tmp_path, monkeypatch):
        # Every conversation saved before 1.12.6, and every uncompacted one.
        import mnemoai.client.client as mod

        monkeypatch.setattr(mod, "conversations_dir", lambda: tmp_path)
        f = tmp_path / "conversation_20260827_120000.json"
        f.write_text(json.dumps({"messages": []}))
        c = _client(tmp_path)
        assert c.load_conversation(str(f)) is True
        assert isinstance(c.conversation_manager, _StubManager)
        assert c.conversation_manager.applied == ""

    def test_a_bare_list_conversation_still_loads(self, tmp_path, monkeypatch):
        # The oldest on-disk shape is a plain message list, with nowhere to put a
        # summary — reading one must not raise.
        import mnemoai.client.client as mod

        monkeypatch.setattr(mod, "conversations_dir", lambda: tmp_path)
        f = tmp_path / "conversation_20260827_120000.json"
        f.write_text(json.dumps([{"role": "user", "content": [{"text": "hi"}]}]))
        c = _client(tmp_path)
        assert c.load_conversation(str(f)) is True
        assert isinstance(c.conversation_manager, _StubManager)
        assert c.conversation_manager.applied == ""


def _write_conv(path, messages):
    path.write_text(json.dumps({"messages": messages}))
    return path


class TestConversationTitle:
    """conversation_title derives a picker label from the first real user
    message, skipping injected context (episodic memory, plan-mode reminder)."""

    def test_first_user_text_becomes_title(self, tmp_path):
        f = _write_conv(tmp_path / "c.json", [
            {"role": "system", "content": [{"text": "sys"}]},
            {"role": "user", "content": [{"text": "Analyze this codebase"}]},
            {"role": "assistant", "content": [{"text": "sure"}]},
        ])
        assert LangGraphClient.conversation_title(f) == "Analyze this codebase"

    def test_long_title_truncated_with_ellipsis(self, tmp_path):
        long = "x" * 200
        f = _write_conv(tmp_path / "c.json", [
            {"role": "user", "content": [{"text": long}]},
        ])
        out = LangGraphClient.conversation_title(f, max_len=20)
        assert len(out) == 20 and out.endswith("…")

    def test_whitespace_and_newlines_collapsed(self, tmp_path):
        f = _write_conv(tmp_path / "c.json", [
            {"role": "user", "content": [{"text": "line one\n\n   line two"}]},
        ])
        assert LangGraphClient.conversation_title(f) == "line one line two"

    def test_episodic_block_is_skipped(self, tmp_path):
        injected = '[Episodic Memory - Similar Past Tasks]\n1. "foo" → web_search\n\nReal question here'
        f = _write_conv(tmp_path / "c.json", [
            {"role": "user", "content": [{"text": injected}]},
        ])
        assert LangGraphClient.conversation_title(f) == "Real question here"

    def test_string_content_supported(self, tmp_path):
        f = _write_conv(tmp_path / "c.json", [
            {"role": "user", "content": "plain string prompt"},
        ])
        assert LangGraphClient.conversation_title(f) == "plain string prompt"

    def test_empty_or_no_user_message_returns_blank(self, tmp_path):
        f = _write_conv(tmp_path / "c.json", [
            {"role": "system", "content": [{"text": "sys"}]},
        ])
        assert LangGraphClient.conversation_title(f) == ""

    def test_unreadable_file_returns_blank(self, tmp_path):
        assert LangGraphClient.conversation_title(tmp_path / "nope.json") == ""


def test_delete_conversation_removes_file(tmp_path, monkeypatch):
    import mnemoai.client.client as mod

    monkeypatch.setattr(mod, "conversations_dir", lambda: tmp_path)
    c = _client(tmp_path)
    f = tmp_path / "conversation_20260629_120000.json"
    f.write_text('{"messages": []}')
    assert c.delete_conversation(str(f)) is True
    assert not f.exists()


def test_delete_refuses_path_outside_conversations_dir(tmp_path, monkeypatch):
    import mnemoai.client.client as mod

    conv = tmp_path / "conversations"
    conv.mkdir()
    monkeypatch.setattr(mod, "conversations_dir", lambda: conv)
    c = _client(tmp_path)
    outside = tmp_path / "elsewhere.json"
    outside.write_text("secret")
    assert c.delete_conversation(str(outside)) is False
    assert outside.exists()  # untouched


def test_delete_refuses_non_json(tmp_path, monkeypatch):
    import mnemoai.client.client as mod

    monkeypatch.setattr(mod, "conversations_dir", lambda: tmp_path)
    c = _client(tmp_path)
    notes = tmp_path / "notes.txt"
    notes.write_text("x")
    assert c.delete_conversation(str(notes)) is False
    assert notes.exists()


def test_delete_open_conversation_clears_current_path(tmp_path, monkeypatch):
    import mnemoai.client.client as mod

    monkeypatch.setattr(mod, "conversations_dir", lambda: tmp_path)
    c = _client(tmp_path)
    f = tmp_path / "conversation_20260629_120000.json"
    f.write_text('{"messages": []}')
    c.current_conversation_path = str(f)
    c.delete_conversation(str(f))
    assert c.current_conversation_path is None  # forgotten so /save starts fresh
