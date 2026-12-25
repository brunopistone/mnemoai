"""Unit tests for the `--resume` CLI flow (`main._resume_session`).

The contract that matters: `--resume` is a request to RESUME. If the user
cancels the picker (Esc) or names a session that doesn't exist, the app must
**exit** rather than fall through into a fresh chat — silently starting a new
conversation is a surprise, and it leaves an unwanted empty session behind.
`_resume_session` signals that by returning "exit" (vs "resumed" / "fresh").

Pure logic — no client, no LLM; the client is a stub and the picker is patched.
"""

import asyncio
import os
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from mnemoai import main as main_mod
from mnemoai.client import session_log as slog
from mnemoai.client.ui import tui
from mnemoai.utils import paths
from tests.assertions import require_value


@pytest.mark.parametrize(
    "stage", ["exit", "resume-cancel", "resume-error", "startup-error"]
)
def test_main_closes_pending_servers_on_every_exit(monkeypatch, stage):
    from types import SimpleNamespace

    closed = []
    discarded = []

    class Client:
        def __init__(self, **kwargs):
            self.mcp_client = SimpleNamespace(shutdown=lambda: closed.append(True))
            self.agent = SimpleNamespace(
                session_log=SimpleNamespace(
                    discard_if_empty=lambda: discarded.append(True),
                )
            )

        def start(self, *args):
            if stage == "startup-error":
                raise KeyboardInterrupt

    class UI:
        def __init__(self, *args):
            pass

        def run_chat_loop(self, **kwargs):
            assert stage == "exit"

    def resume(*args):
        if stage == "resume-error":
            raise ValueError("restore failed")
        return "exit"

    monkeypatch.setattr("mnemoai.client.client.LangGraphClient", Client)
    monkeypatch.setattr("mnemoai.client.ui.chat_interface.ChatInterface", UI)
    monkeypatch.setattr(main_mod, "_resume_session", resume)
    if stage == "startup-error":
        with pytest.raises(KeyboardInterrupt):
            main_mod.main()
    elif stage == "resume-error":
        with pytest.raises(ValueError, match="restore failed"):
            main_mod.main(resume="pick")
    else:
        main_mod.main(resume="pick" if stage == "resume-cancel" else None)
    assert closed == [True]
    if stage != "startup-error":
        assert discarded == [True]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    monkeypatch.setattr(paths, "_profile_name", lambda: "tester")
    monkeypatch.chdir(tmp_path)  # sessions are scoped to cwd
    return tmp_path


class _Client:
    def __init__(self):
        self.resumed = None

    def resume_session(self, path):
        self.resumed = path
        return True


def _make_session(prompt="a question"):
    log = slog.SessionLog()
    log.log_turn([HumanMessage(content=prompt), AIMessage(content="an answer")])
    return log


def _continue_session(parent):
    messages = [HumanMessage(content="source"), AIMessage(content="answer")]
    child = slog.SessionLog()
    child.seed_history(messages, source=str(parent.path))
    child.log_turn([HumanMessage(content="follow-up"), AIMessage(content="answer")])
    return child


def _history(log):
    return next(
        row["delete_files"]
        for row in slog.list_sessions(include_delete_plan=True)
        if row["path"] == str(log.path)
    )


class TestDeleteFromResume:
    @pytest.mark.parametrize("archived", [False, True], ids=["active", "archived"])
    def test_arrows_reach_older_sessions_before_and_after_delete(
        self, home, monkeypatch, archived
    ):
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        for n in range(27):
            _make_session(f"Conversation {n}")
        if archived:
            for row in slog.list_sessions(limit=None, include_delete_plan=True):
                slog.archive_session(row["delete_files"], True)
        ordered = [
            row["path"] for row in slog.list_sessions(limit=None, archived=archived)
        ]
        down, up = "\x1b[B", "\x1b[A"
        # Delete row 23, then reopen the picker and resume its new row 23.
        keys = iter([down * 22 + "\x1b[3~", "\r", down * 24 + up * 2 + "\r"])
        with (
            create_pipe_input() as pipe,
            create_app_session(input=pipe, output=DummyOutput()),
        ):

            def drive(dialog):
                pipe.send_text(next(keys))
                return asyncio.run(asyncio.wait_for(dialog.run_async(), timeout=5))

            monkeypatch.setattr(tui, "_dialog_is_tty", lambda: True)
            monkeypatch.setattr(tui.Application, "run", drive)
            client = _Client()
            assert main_mod._resume_session(client, "pick") == "resumed"
        assert not Path(ordered[22]).exists()
        assert client.resumed == ordered[23]
        assert list(keys) == []

    @pytest.mark.parametrize(
        "delete_keys", ["\x1b[3~", "\t\t\r"], ids=["key", "button"]
    )
    def test_delete_highlighted_continuation_then_resume_other_row(
        self, home, monkeypatch, delete_keys
    ):
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        parent = _make_session("first")
        child = _continue_session(parent)
        other = _make_session("second")
        assert child.path is not None
        os.utime(child.path, (1_700_000_000, 1_700_000_000))
        assert [row["path"] for row in slog.list_sessions()] == [
            str(other.path),
            str(child.path),
        ]

        # Exercise actual keyboard focus and confirmation. First decline with
        # Esc, then confirm the same row, then open the one remaining session.
        inputs = iter(
            ["\x1b[B" + delete_keys, "\x1b", "\x1b[B" + delete_keys, "\r", "\r"]
        )
        with (
            create_pipe_input() as pipe,
            create_app_session(input=pipe, output=DummyOutput()),
        ):

            def drive(dialog):
                pipe.send_text(next(inputs))
                return asyncio.run(asyncio.wait_for(dialog.run_async(), timeout=5))

            monkeypatch.setattr(tui, "_dialog_is_tty", lambda: True)
            monkeypatch.setattr(tui.Application, "run", drive)
            client = _Client()
            assert main_mod._resume_session(client, "pick") == "resumed"
        assert client.resumed == str(other.path)
        assert (
            not require_value(child.path).exists()
            and not require_value(parent.path).exists()
        )
        assert list(inputs) == []

    def test_delete_last_row_confirms_full_chain_and_exits(self, home, monkeypatch):
        ancestor = _make_session()
        parent = _continue_session(ancestor)
        tip = _continue_session(parent)
        tip.set_label("My chat")
        monkeypatch.setattr(
            tui, "select_from_list", lambda *a, **kw: (tui._DELETE, str(tip.path))
        )
        confirmations = []
        monkeypatch.setattr(
            tui, "confirm_dialog", lambda text: confirmations.append(text) or True
        )
        client = _Client()
        assert main_mod._resume_session(client, "pick") == "exit"
        assert client.resumed is None and slog.list_sessions() == []
        assert len(confirmations) == 1
        assert all(
            s in confirmations[0]
            for s in ("My chat", tip.session_id, "3 session transcripts")
        )
        # A terminal that still has this log object can't recreate a partial file.
        tip.log_turn(
            [HumanMessage(content="another turn"), AIMessage(content="answer")]
        )
        assert not any(
            require_value(log.path).exists() for log in (ancestor, parent, tip)
        )

    def test_shared_ancestors_branch_and_saved_copy(self, home):
        original = _make_session("original")
        saved = home / "tester" / "conversations" / "saved.json"
        saved.parent.mkdir()
        saved.write_text("[]")
        original.seed_history([HumanMessage(content="saved")], source=str(saved))
        left = _continue_session(original)
        right = _continue_session(original)
        tip = _continue_session(left)
        fork = slog.branch_session(tip.path)
        slog.SessionLog.reopen(fork).log_turn([HumanMessage(content="fork-only turn")])
        assert fork is not None
        fork_bytes = fork.read_bytes()
        slog.delete_session(_history(tip))
        assert (
            not require_value(left.path).exists()
            and not require_value(tip.path).exists()
        )
        assert original.path is not None
        assert original.path.exists()
        assert {row["path"] for row in slog.list_sessions()} == {
            str(right.path),
            str(fork),
        }
        slog.delete_session(_history(right))
        assert not original.path.exists()
        assert (
            require_value(fork).read_bytes() == fork_bytes and saved.read_text() == "[]"
        )
        assert [row["path"] for row in slog.list_sessions()] == [str(fork)]

    @pytest.mark.parametrize(
        "change", ["write", "sibling", "new_tip", "replaced_by_symlink"]
    )
    def test_changed_files_or_lineage_require_fresh_confirmation(self, home, change):
        parent = _make_session()
        child = _continue_session(parent)
        other = _make_session("unrelated")
        assert other.path is not None
        before = other.path.read_bytes()
        history = _history(child)
        if change == "write":
            parent.set_label("New title")
        elif change == "sibling":
            _continue_session(parent)
        elif change == "new_tip":
            _continue_session(child)
        else:
            assert child.path is not None
            child.path.unlink()
            assert other.path is not None
            child.path.symlink_to(other.path)
        with pytest.raises(ValueError, match="changed"):
            slog.delete_session(history)
        assert (
            require_value(parent.path).exists()
            and require_value(child.path).exists()
            and require_value(other.path).read_bytes() == before
        )

    def test_only_inventory_of_current_directory_and_profile_can_be_deleted(self, home):
        parent = _make_session()
        tip = _continue_session(parent)
        history = _history(tip)
        for scope in ({"profile": "someone-else"}, {"cwd": str(home / "elsewhere")}):
            with pytest.raises(ValueError):
                slog.delete_session(history, **scope)
        assert require_value(parent.path).exists() and require_value(tip.path).exists()

    def test_concurrent_sibling_deletions_reconfirm_shared_history(self, home):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        parent = _make_session()
        siblings = [_continue_session(parent), _continue_session(parent)]
        plans = [_history(log) for log in siblings]
        start = Barrier(2)

        def delete(plan):
            start.wait(timeout=5)
            try:
                slog.delete_session(plan)
            except ValueError:
                return False  # the other deletion made the shared parent private
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(delete, plans))
        assert sorted(results) == [False, True]
        remaining = siblings[results.index(False)]
        assert (
            require_value(parent.path).exists()
            and require_value(remaining.path).exists()
        )
        slog.delete_session(_history(remaining))
        assert slog.list_sessions() == []

    def test_partial_failure_keeps_runnable_tip_and_allows_retry(
        self, home, monkeypatch
    ):
        parent = _make_session()
        middle = _continue_session(parent)
        tip = _continue_session(middle)
        history = _history(tip)
        with monkeypatch.context() as patch:
            unlink = Path.unlink

            def fail_on_middle(path):
                if path == middle.path:
                    raise PermissionError("file in use")
                unlink(path)

            patch.setattr(type(tip.path), "unlink", fail_on_middle)
            with pytest.raises(PermissionError):
                slog.delete_session(history)
        assert (
            not require_value(parent.path).exists()
            and require_value(middle.path).exists()
        )
        assert [row["path"] for row in slog.list_sessions()] == [str(tip.path)]
        slog.delete_session(_history(tip))
        assert slog.list_sessions() == []


class TestCancelAborts:
    def test_cancelling_the_picker_exits(self, home, monkeypatch):
        # THE reported bug: Esc used to fall through and start a fresh session.
        _make_session()
        _make_session("second")
        monkeypatch.setattr(main_mod, "print_error", lambda *_: None)
        monkeypatch.setattr(
            "mnemoai.client.ui.tui.select_from_list", lambda *a, **k: None
        )
        client = _Client()
        assert main_mod._resume_session(client, "pick") == "exit"
        assert client.resumed is None

    def test_unknown_session_id_exits(self, home, monkeypatch):
        _make_session()
        monkeypatch.setattr(main_mod, "print_error", lambda *_: None)
        client = _Client()
        assert main_mod._resume_session(client, "does-not-exist") == "exit"
        assert client.resumed is None

    def test_single_session_still_shows_the_picker(self, home, monkeypatch):
        # With one session it must still be cancellable — auto-resuming would
        # deny the user any chance to back out.
        _make_session()
        monkeypatch.setattr(main_mod, "print_error", lambda *_: None)
        seen = {}

        def _picker(title, options, **kw):
            seen["count"] = len(options)
            return None

        monkeypatch.setattr("mnemoai.client.ui.tui.select_from_list", _picker)
        client = _Client()
        assert main_mod._resume_session(client, "pick") == "exit"
        assert seen["count"] == 1


class TestProceeds:
    def test_no_sessions_proceeds_with_a_fresh_one(self, home, monkeypatch):
        # Nothing to resume isn't a failure — a fresh session is the right result.
        monkeypatch.setattr(main_mod, "print_error", lambda *_: None)
        client = _Client()
        assert main_mod._resume_session(client, "pick") == "fresh"
        assert client.resumed is None

    def test_latest_resumes_newest(self, home, monkeypatch):
        import os
        import time

        older = _make_session("older question")
        newer = _make_session("newer question")
        assert older.path is not None
        timestamp = time.time() - 500
        os.utime(older.path, (timestamp, timestamp))
        client = _Client()
        assert main_mod._resume_session(client, "latest") == "resumed"
        assert client.resumed == str(newer.path)

    def test_explicit_id_resumes_that_session(self, home):
        target = _make_session("pick me")
        _make_session("not me")
        client = _Client()
        assert main_mod._resume_session(client, target.session_id) == "resumed"
        assert client.resumed == str(target.path)

    def test_partial_id_suffix_resolves(self, home):
        target = _make_session("pick me")
        client = _Client()
        assert main_mod._resume_session(client, target.session_id[-6:]) == "resumed"
        assert client.resumed == str(target.path)

    def test_picker_choice_is_resumed(self, home, monkeypatch):
        a = _make_session("first")
        _make_session("second")
        monkeypatch.setattr(
            "mnemoai.client.ui.tui.select_from_list", lambda *args, **kw: str(a.path)
        )
        client = _Client()
        assert main_mod._resume_session(client, "pick") == "resumed"
        assert client.resumed == str(a.path)


class TestLabel:
    def test_label_has_age_turns_and_preview(self):
        import time

        label = main_mod._format_session_label(
            {"modified": time.time() - 120, "turns": 3, "preview": "do the thing"}
        )
        assert "2m ago" in label and "3 turns" in label and "do the thing" in label

    def test_singular_turn(self):
        import time

        label = main_mod._format_session_label(
            {"modified": time.time(), "turns": 1, "preview": "x"}
        )
        assert "1 turn " in label and "1 turns" not in label


class TestBannerOrdering:
    """The restored transcript must render BELOW the banner, next to the prompt.

    Reported bug: the replayed conversation appeared ABOVE the logo banner,
    because the banner was printed by run_chat_loop AFTER the resume. The banner
    is now shown from inside _resume_session, before the replay.
    """

    def test_banner_is_shown_before_the_transcript(self, home, monkeypatch):
        order = []

        class _UI:
            def show_welcome(self):
                order.append("banner")

        class _C:
            def resume_session(self, path):
                order.append("transcript")
                return True

        target = _make_session("q")
        assert main_mod._resume_session(_C(), target.session_id, _UI()) == "resumed"
        assert order == ["banner", "transcript"]

    def test_resume_line_is_styled_and_carries_the_full_id(self, home, capsys):
        target = _make_session("q")
        client = _Client()
        assert main_mod._resume_session(client, target.session_id) == "resumed"
        out = capsys.readouterr().out
        # The full id (─ `--resume <id>` matches by suffix, so it must be copyable)
        # in a styled marker line, not the old bracketed `[Resumed session …]`.
        assert target.session_id in out
        assert "⟲" in out
        assert "[Resumed session" not in out

    def test_no_banner_when_nothing_to_resume(self, home, monkeypatch):
        # "fresh" must let the CALLER print the banner, or it'd never appear.
        monkeypatch.setattr(main_mod, "print_error", lambda *_: None)
        shown = []

        class _UI:
            def show_welcome(self):
                shown.append(1)

        class _C:
            def resume_session(self, path):
                return True

        assert main_mod._resume_session(_C(), "pick", _UI()) == "fresh"
        assert shown == []
