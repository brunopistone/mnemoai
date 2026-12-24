"""Unit tests for the pinned-input REPL plumbing (PinnedPromptReader).

The pinned reader runs a real prompt_toolkit Application, which needs a TTY — so
these tests exercise the parts that DON'T need one: the queue→worker→exit control
flow (driven directly) and the accept-handler enqueue. The actual bottom-pinned
rendering (input at the bottom, output scrolling above via patch_stdout) can only
be verified on a real terminal. These protect FIFO order, one-at-a-time dispatch
(never concurrent), exit on _ExitRepl, and busy/pending bookkeeping.
"""

import asyncio
import io
import sys
import threading
from types import SimpleNamespace
from typing import cast

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.key_binding.key_processor import KeyPressEvent

from mnemoai.client.agent import mid_turn
from mnemoai.client.pending_input import PendingInput
from mnemoai.client.ui.spinner import Spinner, SpinnerStatus, spinner_toolbar_text
from mnemoai.client.ui.tui import PinnedPromptReader, _ExitRepl
from tests.assertions import require_value


@pytest.fixture(autouse=True)
def _stub_run_in_terminal(monkeypatch):
    """Stub run_in_terminal as a completed Future (no live app in these tests).

    The worker awaits run_in_terminal to echo each line above the pinned region;
    without a running Application the real one blocks forever. Return an
    already-done Future so it's awaitable (worker) AND safe to ignore un-awaited
    (the fire-and-forget call in _request_cancel), running the callable inline.
    """

    class _DoneAwaitable:
        """Awaitable that resolves immediately, with no event loop required —
        awaitable by the _worker coroutine AND safe to drop un-awaited by the
        fire-and-forget calls in the sync keybinding handlers."""

        def __await__(self):
            return iter(())

    def _fake(func, *a, **k):
        try:
            func()
        except Exception:
            pass
        return _DoneAwaitable()

    monkeypatch.setattr("mnemoai.client.ui.tui.run_in_terminal", _fake)


class _FakeApp:
    """Stand-in for the prompt_toolkit Application: records exit, no rendering."""

    def __init__(self):
        self.exited = False

    def invalidate(self):
        pass

    def exit(self):
        self.exited = True


def _reader(dispatch):
    r = PinnedPromptReader(
        prompt_text=lambda: "> ",
        commands=[],
        dispatch=dispatch,
        toolbar_text=lambda: "",
    )
    # Swap the real Application for a fake so the worker can call exit()/invalidate
    # without a TTY. The queue is created by _drive() below.
    r._app = cast(Application, _FakeApp())
    return r


def _key(reader, name):
    """Use the final active application binding, as prompt_toolkit does."""
    aliases = {"tab": "c-i", "enter": "c-m", "backspace": "c-h"}
    name = aliases.get(name, name)
    found = [
        b
        for b in reader._make_bindings().bindings
        if tuple(getattr(k, "value", k) for k in b.keys) == (name,) and b.filter()
    ]
    assert found, name
    found[-1].handler(SimpleNamespace(current_buffer=reader._buffer, app=reader._app))


def test_tall_live_turn_follows_last_line_and_leaves_native_scrollback(monkeypatch):
    from prompt_toolkit.application.current import set_app
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.layout.mouse_handlers import MouseHandlers
    from prompt_toolkit.layout.screen import Screen, WritePosition

    rows, columns = 12, 56
    transcript = "\n".join(f"row {i}" for i in range(30))
    transcript += "\n\x1b]8;;https://example.com\x1b\\last line\x1b]8;;\x1b\\"
    reader = PinnedPromptReader(
        prompt_text=lambda: "> ",
        commands=[],
        dispatch=lambda _: None,
        turn_preview=lambda: ("Thought for 2s…\nchecked the result", transcript),
        toolbar_text=lambda: "busy",
    )
    reader._busy = True
    app = reader._app
    monkeypatch.setattr(reader._buffer, "load_history_if_not_yet_loaded", lambda: None)
    assert app is not None
    monkeypatch.setattr(
        app.output, "get_size", lambda: Size(rows=rows, columns=columns)
    )
    with set_app(app):
        assert app is not None
        layout = app.layout.container
        height = layout.preferred_height(columns, rows).preferred
        assert 1 < height < rows
        screen = Screen()
        layout.write_to_screen(
            screen,
            MouseHandlers(),
            WritePosition(0, 0, columns, height),
            "",
            False,
            None,
        )
        text = "\n".join(
            "".join(line[x].char for x in sorted(line))
            for line in screen.data_buffer.values()
        )
        assert text.index("checked the result") < text.index("last line")
        assert "https://" not in text
        assert "busy" in text and "> " in text


def test_tab_queues_while_enter_steers_and_keeps_history_once():
    sent = []
    reader = PinnedPromptReader(
        prompt_text=lambda: "> ",
        commands=[],
        dispatch=lambda text: None,
        send_mid_turn=lambda text: sent.append(text) or True,
    )
    reader._queue = asyncio.Queue()
    reader._busy = True
    reader._buffer.text = "separate task"
    _key(reader, "tab")
    assert reader._buffer.text == ""
    assert reader._queued_lines == ["separate task"] and sent == []
    assert reader._history.get_strings() == ["separate task"]
    reader._buffer.text = "guidance for the active task"
    reader._buffer.validate_and_handle()
    assert sent == ["guidance for the active task"]
    assert reader._mid_turn_lines == sent
    assert reader._history.get_strings() == [
        "separate task",
        "guidance for the active task",
    ]
    assert reader.pending == 1


@pytest.mark.parametrize(
    "busy,text,completion,confirmation,expected",
    [
        (True, "next task", False, False, True),
        (False, "next task", False, False, False),
        (True, "", False, False, False),
        (True, " ", False, False, False),
        (True, "read @path", True, False, False),
        (True, "next task", False, True, False),
    ],
)
def test_tab_preserves_completion_idle_and_confirmation_behavior(
    busy, text, completion, confirmation, expected
):
    from prompt_toolkit.buffer import CompletionState
    from prompt_toolkit.completion import Completion
    from prompt_toolkit.document import Document

    reader = PinnedPromptReader(
        prompt_text=lambda: "> ", commands=[], dispatch=lambda text: None
    )
    reader._queue = asyncio.Queue()
    reader._busy, reader._confirm_pending = busy, confirmation
    reader._buffer.text = text
    if completion:
        reader._buffer.complete_state = CompletionState(
            Document(text), [Completion("path")]
        )
    binding = next(
        b for b in reader._make_bindings().bindings if tuple(b.keys) == ("c-i",)
    )
    assert binding.filter() is expected


def test_queue_controls_remove_one_duplicate_without_touching_draft_or_running_task(
    monkeypatch,
):
    reader = PinnedPromptReader(
        prompt_text=lambda: "> ", commands=[], dispatch=lambda text: None
    )
    reader._queue = asyncio.Queue()
    reader._busy = True
    notices = []
    monkeypatch.setattr(reader, "_notice", notices.append)
    monkeypatch.setattr(
        reader,
        "_request_cancel",
        lambda: pytest.fail("must not cancel the active task"),
    )
    reader._submit_input("same", queue_only=True)
    reader._submit_input("same", queue_only=True)
    first, second = reader._queued_lines
    reader._buffer.text = "unsent draft"
    _key(reader, "c-q")
    assert reader._app is not None
    assert reader._app.layout.has_focus(reader._queue_control)
    _key(reader, "down")
    assert reader._queue_selected == second.message_id
    _key(reader, "delete")
    assert reader._queued_lines == ["same"]
    assert reader._queued_lines[0].message_id == first.message_id
    assert second.cancelled and reader.pending == 1
    _key(reader, "escape")
    assert reader._app.layout.has_focus(reader._buffer)
    assert reader._buffer.text == "unsent draft" and reader._busy
    assert notices == ["Removed pending message."]


def test_removed_messages_are_not_dispatched_or_echoed_and_fifo_join_still_finishes(
    capsys,
):
    seen = []
    reader = _reader(
        lambda text: seen.append(text) or (_ExitRepl if text == "/quit" else None)
    )

    async def run():
        reader._queue = asyncio.Queue()
        for text in ["first", "discard this", "last", "/quit"]:
            reader._submit_input(text, queue_only=True)
        removed = reader._queued_lines[1]
        assert reader._remove_pending_input(removed.message_id)
        assert not reader._remove_pending_input(removed.message_id)
        await asyncio.wait_for(reader._worker(), timeout=5)
        await asyncio.wait_for(reader._queue.join(), timeout=1)
        assert (
            reader.pending == 0 and reader._queue.empty() and reader._queued_lines == []
        )

    asyncio.run(run())
    assert seen == ["first", "last", "/quit"]
    assert "discard this" not in capsys.readouterr().out


@pytest.mark.parametrize("count", [1, 3])
def test_removing_all_queued_input_still_delivers_a_waiting_background_report(
    count, monkeypatch
):
    seen = []
    reader = _reader(lambda text: seen.append(text) or _ExitRepl)
    reader._background_pending = lambda: True
    monkeypatch.setattr("mnemoai.client.ui.tui.notify.notify", lambda text: None)

    async def run():
        reader._queue = asyncio.Queue()
        for _ in range(count):
            reader._submit_input("remove me", queue_only=True)
        reader._background_delivery_needed = True
        reader._enqueue_background_delivery()  # user input currently takes priority
        for row in list(reader._queued_lines):
            assert reader._remove_pending_input(row.message_id)
        await asyncio.wait_for(reader._worker(), timeout=2)
        await asyncio.wait_for(reader._queue.join(), timeout=1)
        assert reader.pending == 0 and reader._queue.empty()

    asyncio.run(run())
    assert seen == [""]


def _identified_reader():
    agent = SimpleNamespace(
        _mid_turn_lock=threading.Lock(), _mid_turn_queue=[], _mid_turn_open=True
    )
    reader = PinnedPromptReader(
        prompt_text=lambda: "> ",
        commands=[],
        dispatch=lambda text: None,
        send_mid_turn=lambda text: mid_turn.accept(agent, text),
        reclaim_mid_turn=lambda: mid_turn.reclaim(agent),
        withdraw_mid_turn=lambda ident: mid_turn.withdraw(agent, ident),
    )
    reader._busy = True
    reader._queue = asyncio.Queue()
    agent._on_mid_turn_delivered = reader.notify_mid_turn_delivered
    return reader, agent


def test_delayed_delivery_cannot_remove_a_new_equal_message_after_withdrawal(capsys):
    reader, agent = _identified_reader()

    async def run():
        reader._loop = asyncio.get_running_loop()
        reader._submit_input("same")
        first = reader._mid_turn_lines[0]
        assert mid_turn.drain(agent)  # notification awaits the next UI iteration
        reader._submit_input("same")
        second = reader._mid_turn_lines[-1]
        assert reader._remove_pending_input(second.message_id)
        reader._submit_input("same")
        third = reader._mid_turn_lines[-1]
        assert not reader._remove_pending_input(first.message_id)  # already drained
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert [row.message_id for row in reader._mid_turn_lines] == [third.message_id]
        reader._requeue_undelivered()
        assert [row.message_id for row in reader._queued_lines] == [third.message_id]
        assert reader.pending == 1

    asyncio.run(run())
    assert capsys.readouterr().out.count("same") == 1


def test_reclaim_matches_paste_identity_even_before_delivery_callback_runs():
    reader, agent = _identified_reader()
    reader.restore_draft("first line\n" * 50)
    collapsed = reader._buffer.text

    async def run():
        reader._loop = asyncio.get_running_loop()
        reader._submit_input("already delivered")
        mid_turn.drain(agent)
        reader._submit_input(collapsed)
        waiting = reader._mid_turn_lines[-1]
        reader._requeue_undelivered()
        await asyncio.sleep(0)
        assert reader._queued_lines == [collapsed]
        assert reader._queued_lines[0].message_id == waiting.message_id
        assert reader._expand_pastes(reader._queued_lines[0]) == "first line\n" * 50
        assert reader._buffer.text == collapsed

    asyncio.run(run())


def test_removing_pending_guidance_keeps_the_active_turn_open():
    reader, agent = _identified_reader()
    reader._submit_input("withdraw this")
    pending = reader._mid_turn_lines[0]
    assert isinstance(pending, PendingInput)
    assert reader._remove_pending_input(pending.message_id)
    assert mid_turn.drain(agent) == []
    reader._requeue_undelivered()
    assert reader._queued_lines == [] and reader.pending == 0
    assert reader._busy  # withdrawing does not cancel the dispatch thread


def test_real_keyboard_routes_enter_tab_and_pending_removal_without_interrupting(
    monkeypatch,
):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    started, release = threading.Event(), threading.Event()
    seen, instructions, cancelled = [], [], []
    agent = SimpleNamespace(
        _mid_turn_lock=threading.Lock(), _mid_turn_queue=[], _mid_turn_open=False
    )

    def dispatch(text):
        seen.append(text)
        if text == "main task":
            mid_turn.open_window(agent)
            started.set()
            assert release.wait(5), "keyboard driver did not release the main task"
            instructions.extend(mid_turn.drain(agent))
        return _ExitRepl if text == "/quit" else None

    async def wait_for(predicate):
        async with asyncio.timeout(4):
            while not predicate():
                await asyncio.sleep(0.005)

    async def run():
        with (
            create_pipe_input() as keys,
            create_app_session(input=keys, output=DummyOutput()),
        ):
            reader = PinnedPromptReader(
                prompt_text=lambda: "> ",
                commands=[],
                dispatch=dispatch,
                send_mid_turn=lambda text: mid_turn.accept(agent, text),
                reclaim_mid_turn=lambda: mid_turn.reclaim(agent),
                withdraw_mid_turn=lambda ident: mid_turn.withdraw(agent, ident),
                on_cancel=lambda: cancelled.append(True),
            )
            # Escape must close the queue view, never reach the thread interrupt.
            monkeypatch.setattr(
                reader, "_request_cancel", lambda: pytest.fail("interrupted main task")
            )
            task = asyncio.create_task(reader._run_async())
            try:
                await wait_for(lambda: require_value(reader._app).is_running)
                keys.send_text("main task\r")
                await wait_for(started.is_set)
                keys.send_text("guidance to withdraw\r")
                await wait_for(lambda: len(reader._mid_turn_lines) == 1)
                keys.send_text("keep for later\t")
                await wait_for(lambda: reader.pending == 1)
                keys.send_text("discard for later\t")
                await wait_for(lambda: reader.pending == 2)
                keys.send_text("unsent draft\x11")  # Ctrl+Q
                await wait_for(lambda: reader._queue_nav)
                keys.send_text("\x1b[B\x1b[B\x1b[3~")  # Down, Down, Delete
                await wait_for(lambda: reader.pending == 1)
                keys.send_text("\x1b[A\x7f")  # Up, Backspace: withdraw guidance
                await wait_for(lambda: not reader._mid_turn_lines)
                keys.send_text("\x1b")
                await wait_for(lambda: not reader._queue_nav)
                assert seen == ["main task"] and reader._busy
                assert reader._buffer.text == "unsent draft"
                release.set()
                await wait_for(
                    lambda: seen == ["main task", "keep for later"] and not reader._busy
                )
                assert reader.pending == 0 and require_value(reader._queue).empty()
                assert not cancelled and instructions == []
                keys.send_text("\x15/quit\r")  # Ctrl+U clears the preserved draft
                await asyncio.wait_for(task, timeout=4)
            finally:
                release.set()
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    assert seen == ["main task", "keep for later", "/quit"]


def test_queue_escape_does_not_replace_normal_running_turn_cancellation(monkeypatch):
    reader = PinnedPromptReader(
        prompt_text=lambda: "> ", commands=[], dispatch=lambda text: None
    )
    reader._busy = True
    cancelled = []
    monkeypatch.setattr(reader, "_request_cancel", lambda: cancelled.append(True))
    _key(reader, "c-q")
    _key(reader, "escape")
    assert cancelled == []
    _key(reader, "escape")
    assert cancelled == [True]


def test_real_escape_interrupts_current_turn_then_dispatches_queued_turn():
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    started, stopped, cleanup = threading.Event(), threading.Event(), threading.Event()
    seen, cancelled = [], []

    def dispatch(text):
        seen.append(text)
        if text == "main task":
            started.set()
            try:
                while not cleanup.wait(0.02):
                    pass
            finally:
                stopped.set()
        else:
            assert text == "queued priority" and stopped.is_set()
            return _ExitRepl

    async def wait_for(predicate):
        async with asyncio.timeout(4):
            while not predicate():
                await asyncio.sleep(0.005)

    async def run():
        with (
            create_pipe_input() as keys,
            create_app_session(input=keys, output=DummyOutput()),
        ):
            reader = PinnedPromptReader(
                prompt_text=lambda: "> ",
                commands=[],
                dispatch=dispatch,
                on_cancel=lambda: cancelled.append(True),
                send_mid_turn=lambda text: pytest.fail("Tab must not send guidance"),
            )
            task = asyncio.create_task(reader._run_async())
            try:
                await wait_for(lambda: require_value(reader._app).is_running)
                keys.send_text("main task\r")
                await wait_for(started.is_set)
                keys.send_text("queued priority\t")
                await wait_for(lambda: reader.pending == 1)
                keys.send_text("unsent draft\x1b")
                await asyncio.wait_for(task, timeout=4)
                assert reader._buffer.text == "unsent draft"
                assert reader.pending == 0 and require_value(reader._queue).empty()
                assert not reader._busy
            finally:
                cleanup.set()
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    assert seen == ["main task", "queued priority"] and cancelled == [True]


def test_queue_shortcut_does_not_take_focus_from_a_confirmation():
    reader = PinnedPromptReader(
        prompt_text=lambda: "> ", commands=[], dispatch=lambda text: None
    )
    reader._confirm_pending = True
    _key(reader, "c-q")
    assert not reader._queue_nav
    assert reader._app is not None
    assert reader._app.layout.has_focus(reader._buffer)


def _drive(reader, lines):
    """Enqueue lines via the accept handler, then run the worker to drain them.

    Mirrors the real flow: _on_accept enqueues (event-loop thread), _worker drains
    one at a time on a thread. Runs until the worker exits on _ExitRepl.
    """

    async def main():
        reader._queue = asyncio.Queue()
        for line in lines:

            reader._on_accept(Buffer(document=Document(line)))
        await asyncio.wait_for(reader._worker(), timeout=5)

    asyncio.run(main())


@pytest.mark.parametrize("next_line", [None, "user follow-up", "/config", "/clear"])
def test_busy_completion_is_delivered_after_wrap_up_without_another_prompt(
    next_line, monkeypatch
):
    """Callbacks during dispatch must survive; queued user work comes first."""
    pending = []
    seen = []
    bells = []
    monkeypatch.setattr("mnemoai.client.ui.tui.notify.notify", bells.append)

    def dispatch(line):
        seen.append(line)
        if line == "first":
            # The current request has already passed its final model drain.
            pending.extend(["report one", "report two"])
            reader.notify_background_complete()
            reader.notify_background_complete()
        elif line == "/clear":
            pending.clear()
        elif line in ("", "user follow-up"):
            assert pending == ["report one", "report two"]
            pending.clear()
        if line == "" or line in ("user follow-up", "/clear"):
            assert reader._loop is not None
            assert reader._queue is not None
            reader._loop.call_soon_threadsafe(reader._queue.put_nowait, "/quit")
        return _ExitRepl if line == "/quit" else None

    reader = _reader(dispatch)
    reader._background_pending = lambda: bool(pending)
    reader._buffer.text = "unsent draft"

    async def main():
        reader._loop = asyncio.get_running_loop()
        reader._queue = asyncio.Queue()
        lines = ["first"] + ([next_line] if next_line else [])
        for line in lines:
            reader._queue.put_nowait(line)
        reader._pending = len(lines)
        await asyncio.wait_for(reader._worker(), timeout=5)
        await asyncio.sleep(0)
        assert reader._queue.empty()

    asyncio.run(main())
    expected = ["first"] + ([next_line] if next_line else [])
    if next_line in (None, "/config"):
        expected += [""]
        assert len(bells) == 1
    else:
        assert not bells
    assert seen == expected + ["/quit"]
    assert reader._buffer.text == "unsent draft"


def test_stale_background_wakeup_is_silent_and_idle_callbacks_are_coalesced(
    monkeypatch, capsys
):
    pending = [True]
    seen = []
    monkeypatch.setattr("mnemoai.client.ui.tui.notify.notify", lambda text: None)
    reader = _reader(lambda line: seen.append(line) or _ExitRepl)
    reader._background_pending = lambda: pending[0]

    async def main():
        reader._loop = asyncio.get_running_loop()
        reader._queue = asyncio.Queue()
        reader.notify_background_complete()
        reader.notify_background_complete()
        await asyncio.sleep(0)
        assert reader._queue.qsize() == 1
        pending[0] = False  # consumed by a turn or retired by conversation reset
        reader._queue.put_nowait("/quit")
        await asyncio.wait_for(reader._worker(), timeout=5)

    asyncio.run(main())
    assert seen == ["/quit"]
    assert "background sub-agent finished" not in capsys.readouterr().out


@pytest.mark.parametrize("last_failed", [False, True])
def test_last_of_three_agents_closes_automatically_once(
    monkeypatch, tmp_path, capsys, last_failed
):
    """Real graph + dispatcher + queue, with the last completion during wrap-up."""
    from types import SimpleNamespace

    from langchain_core.messages import AIMessageChunk

    from mnemoai.client.agent.agent import LangGraphAgent
    from mnemoai.client.ui.chat_interface import ChatInterface

    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    monkeypatch.setattr("mnemoai.client.ui.tui.notify.notify", lambda text: None)
    bells = []
    monkeypatch.setattr(
        "mnemoai.client.ui.chat_interface.notify.notify_turn_end", bells.append
    )
    requests = []

    def complete(index):
        agent._bg_agents.complete(
            jobs[index].agent_id, f"REPORT-{index}", failed=last_failed and index == 2
        )
        reader.notify_background_complete()

    class Model:
        def bind_tools(self, tools, **kwargs):
            return self

        def stream(self, messages, config=None):
            requests.append(list(messages))
            if len(requests) == 2:
                complete(1)  # second finishes while the first report is discussed
            ready_to_close = all(
                any(f"REPORT-{i}" in str(m.content) for m in messages) for i in range(3)
            )
            if ready_to_close:
                yield AIMessageChunk(
                    content="FINAL-CONSOLIDATED: all reports addressed."
                )
            else:
                yield AIMessageChunk(
                    content="PARTIAL: delegated checks remain outstanding."
                )

    agent = LangGraphAgent(cast(BaseChatModel, Model()), [], "Review the fixture.", verbose=False)
    jobs = [
        agent._bg_agents.register("explore", f"check {i}", f"task {i}")
        for i in range(3)
    ]
    ci = ChatInterface.__new__(ChatInterface)
    queries = []

    def query(text):
        queries.append(text)
        answer = agent.invoke(text)
        if len(queries) == 1:
            complete(0)  # first finishes during initial wrap-up
        elif len(queries) == 2:
            complete(2)  # last finishes during delivery-turn wrap-up
        return answer

    ci.client = SimpleNamespace(
        agent=agent,
        query=query,
        episodic_memory=None,
        reflector=None,
        session_id="fixture",
        plan_mode_active=False,
    )

    def dispatch(text):
        if text == "/quit":
            return _ExitRepl
        ci._dispatch(text)
        if len(queries) == 3:
            # Let all queued notification callbacks run before exiting. Any extra
            # automatic turn would alter queries and fail the assertions below.
            assert reader._loop is not None
            assert reader._queue is not None
            reader._loop.call_soon_threadsafe(reader._queue.put_nowait, "/quit")

    reader = _reader(dispatch)
    reader._background_pending = agent.has_undelivered_background
    reader._buffer.text = "draft left intact"

    async def main():
        reader._loop = asyncio.get_running_loop()
        reader._queue = asyncio.Queue()
        reader._queue.put_nowait("Review all three checks.")
        reader._pending = 1
        await asyncio.wait_for(reader._worker(), timeout=10)
        await asyncio.sleep(0)
        assert reader._queue.empty()

    asyncio.run(main())
    output = capsys.readouterr().out
    assert queries == ["Review all three checks.", "", ""]
    assert len(requests) == 4
    assert output.count("interim update in") == 2
    assert output.count("done in") == 1 and len(bells) == 1
    assert output.count("FINAL-CONSOLIDATED") == 1
    assert agent.background_status() == (0, 0)
    assert reader._buffer.text == "draft left intact"
    for i in range(3):
        assert sum(f"REPORT-{i}" in str(m.content) for m in agent.messages) == 1


def test_simultaneous_completions_are_coalesced_without_losing_reports(
    tmp_path, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from mnemoai.client.agent.background_agents import BackgroundAgentRegistry

    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    monkeypatch.setattr("mnemoai.client.ui.tui.notify.notify", lambda text: None)
    registry = BackgroundAgentRegistry()
    jobs = [registry.register("explore", str(i), "check") for i in range(20)]
    barrier = Barrier(len(jobs))
    delivered = []

    def finish(job):
        barrier.wait(timeout=5)
        registry.complete(job.agent_id, job.description)
        reader.notify_background_complete()

    def dispatch(text):
        if text == "/quit":
            return _ExitRepl
        assert text == ""
        delivered.extend(registry.drain_completed_unnotified())
        assert reader._loop is not None
        assert reader._queue is not None
        reader._loop.call_soon_threadsafe(reader._queue.put_nowait, "/quit")

    reader = _reader(dispatch)
    reader._background_pending = registry.any_undelivered

    async def main():
        reader._loop = asyncio.get_running_loop()
        reader._queue = asyncio.Queue()

        # No consumer yet: concurrent notifications must coalesce into one turn.
        def run_workers():
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                list(pool.map(finish, jobs))

        await asyncio.to_thread(run_workers)
        await asyncio.sleep(0)
        assert reader._queue.qsize() == 1
        await asyncio.wait_for(reader._worker(), timeout=5)
        assert reader._queue.empty()

    asyncio.run(main())
    assert {r.agent_id for r in delivered} == {r.agent_id for r in jobs}
    assert len(delivered) == len(jobs)


def test_failed_delivery_cannot_loop_or_kill_the_input_worker(monkeypatch, capsys):
    from types import SimpleNamespace

    from mnemoai.client.ui.chat_interface import ChatInterface

    monkeypatch.setattr("mnemoai.client.ui.tui.notify.notify", lambda text: None)
    attempts = []

    def fail_before_drain(text):
        attempts.append(text)
        raise RuntimeError("fixture preflight failure")

    ci = ChatInterface.__new__(ChatInterface)
    ci.client = SimpleNamespace(
        agent=SimpleNamespace(has_undelivered_background=lambda: True),
        query=fail_before_drain,
    )
    reader = _reader(lambda text: _ExitRepl if text == "/quit" else ci._dispatch(text))
    reader._background_pending = lambda: True

    async def main():
        reader._loop = asyncio.get_running_loop()
        reader._queue = asyncio.Queue()
        reader.notify_background_complete()
        await asyncio.sleep(0)
        worker = asyncio.create_task(reader._worker())
        try:
            await asyncio.wait_for(reader._queue.join(), timeout=2)
            await asyncio.sleep(0)
            assert not worker.done()  # still accepting input
            assert reader._queue.empty() and reader.pending == 0
            reader._queue.put_nowait("/quit")
            await asyncio.wait_for(worker, timeout=2)
        finally:
            worker.cancel()

    asyncio.run(main())
    assert attempts == [""]
    output = capsys.readouterr().out
    assert "send a message to retry" in output
    assert "done in" not in output


def test_dispatches_in_fifo_order_until_exit():
    seen = []

    def dispatch(line):
        seen.append(line)
        return _ExitRepl if line == "/quit" else None

    _drive(_reader(dispatch), ["a", "b", "/quit"])
    assert seen == ["a", "b", "/quit"]


def test_exits_on_sentinel_and_app_exit_called():
    seen = []

    def dispatch(line):
        seen.append(line)
        return _ExitRepl if line == "/quit" else None

    reader = _reader(dispatch)
    _drive(reader, ["/quit", "after"])
    # Worker stops at /quit; "after" is enqueued but never dispatched.
    assert seen == ["/quit"]
    assert isinstance(reader._app, _FakeApp)
    assert reader._app.exited is True


def test_dispatch_runs_one_at_a_time_never_concurrent():
    active = {"now": 0, "max": 0}

    def dispatch(line):
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        for _ in range(1000):
            pass
        active["now"] -= 1
        return _ExitRepl if line == "/quit" else None

    _drive(_reader(dispatch), ["a", "b", "c", "/quit"])
    assert active["max"] == 1


def test_busy_flag_reflects_in_flight_turn():
    states = []

    def dispatch(line):
        states.append(reader.busy)  # worker sets busy=True before dispatch
        return _ExitRepl if line == "/quit" else None

    reader = _reader(dispatch)
    _drive(reader, ["/quit"])
    assert states == [True]
    assert reader.busy is False


def test_accept_handler_enqueues_and_tracks_pending():
    reader = _reader(lambda line: None)

    async def main():
        reader._queue = asyncio.Queue()

        # Returns False (clears the input); enqueues; bumps pending; shows live.
        assert reader._on_accept(Buffer(document=Document("hello"))) is False
        assert reader.pending == 1
        assert reader._queued_lines == ["hello"]
        assert reader._queue.get_nowait() == "hello"

    asyncio.run(main())


def test_queued_line_shown_while_pending_then_cleared_on_dispatch():
    # A message submitted during a busy turn is listed in _queued_lines (shown
    # live in the pinned region) and removed once the worker starts it.
    seen_queue_at_dispatch = []

    def dispatch(line):
        # When each line runs, it must no longer be in the pending list.
        seen_queue_at_dispatch.append(list(reader._queued_lines))
        return _ExitRepl if line == "/quit" else None

    reader = _reader(dispatch)
    _drive(reader, ["first", "second", "/quit"])
    # At each dispatch, the just-started line is already removed from the list.
    assert "first" not in seen_queue_at_dispatch[0]
    # All drained → nothing left pending.
    assert reader._queued_lines == []

    # The renderer labels the group with what will happen to those lines, then
    # lists each one — a bare marker per line said only "something is pending".
    reader._queued_lines = ["a", "b"]
    rendered = "".join(t for _, t in reader._queued_text())
    assert "queued to run as their own turn" in rendered
    assert "↳ a" in rendered and "↳ b" in rendered


def test_accept_handler_ignores_blank_lines():
    reader = _reader(lambda line: None)

    async def main():
        reader._queue = asyncio.Queue()

        reader._on_accept(Buffer(document=Document("   ")))
        assert reader.pending == 0
        assert reader._queue.empty()

    asyncio.run(main())


def test_mid_turn_message_is_queued_when_no_running_turn_can_take_it():
    # With no hook (off-TTY, or a turn that has no drain point left) a submission
    # falls back to FIFO: it runs as its own turn after the current one.
    reader = _reader(lambda line: None)

    async def main():
        reader._queue = asyncio.Queue()
        reader._busy = True  # a turn is running

        assert reader._on_accept(Buffer(document=Document("look at file X too"))) is False
        assert reader._queued_lines == ["look at file X too"]
        assert reader._mid_turn_lines == []
        assert reader._queue.get_nowait() == "look at file X too"

    asyncio.run(main())


class _Turn:
    """Stand-in for the agent's mid-turn queue: accepts while its window is open."""

    def __init__(self, open_window=True):
        self.open = open_window
        self.pending = []

    def accept(self, text):
        if not self.open:
            return False
        self.pending.append(text)
        return True

    def reclaim(self):
        self.open = False
        texts, self.pending = self.pending, []
        return texts


def _steerable_reader(turn, dispatch=lambda line: None):
    """A reader wired to `turn`, already marked busy (a turn is running)."""
    r = PinnedPromptReader(
        prompt_text=lambda: "> ",
        commands=[],
        dispatch=dispatch,
        toolbar_text=lambda: "",
        send_mid_turn=turn.accept,
        reclaim_mid_turn=turn.reclaim,
    )
    r._app = cast(Application, _FakeApp())
    r._busy = True
    return r


class TestMidTurnDelivery:
    """A message typed mid-turn is offered to the RUNNING turn before the queue."""

    def test_running_turn_takes_it_instead_of_the_queue(self):
        turn = _Turn()
        reader = _steerable_reader(turn)

        async def main():
            reader._queue = asyncio.Queue()

            assert reader._on_accept(Buffer(document=Document("also check the other file"))) is False
            # The turn owns it: nothing queued, nothing pending, and it shows in
            # the mid-turn group of the pinned block.
            assert turn.pending == ["also check the other file"]
            assert reader._mid_turn_lines == ["also check the other file"]
            assert reader._queued_lines == []
            assert reader.pending == 0
            assert reader._queue.empty()

        asyncio.run(main())

    def test_a_slash_command_is_never_folded_into_a_turn(self):
        # A slash command is a UI command, not model input — handing "/copy" to
        # the model mid-turn would make it read as a request.
        turn = _Turn()
        reader = _steerable_reader(turn)

        async def main():
            reader._queue = asyncio.Queue()

            reader._on_accept(Buffer(document=Document("/copy")))
            assert turn.pending == []
            assert reader._queued_lines == ["/copy"]

        asyncio.run(main())

    def test_a_refused_offer_falls_back_to_the_queue(self):
        # The window closes at the turn's last drain point, so a late message has
        # nothing left to ride on and must run as its own turn.
        turn = _Turn(open_window=False)
        reader = _steerable_reader(turn)

        async def main():
            reader._queue = asyncio.Queue()

            reader._on_accept(Buffer(document=Document("too late")))
            assert reader._mid_turn_lines == []
            assert reader._queued_lines == ["too late"]
            assert reader._queue.get_nowait() == "too late"

        asyncio.run(main())

    def test_a_raising_hook_falls_back_to_the_queue(self):
        # Never lose the line to a broken hook: queuing is always available.
        turn = _Turn()
        turn.accept = lambda text: (_ for _ in ()).throw(RuntimeError("boom"))
        reader = _steerable_reader(turn)

        async def main():
            reader._queue = asyncio.Queue()

            reader._on_accept(Buffer(document=Document("still mine")))
            assert reader._queued_lines == ["still mine"]

        asyncio.run(main())

    def test_an_idle_prompt_is_never_offered_to_a_turn(self):
        # Nothing is running, so there is no turn to fold it into: this is an
        # ordinary prompt and must start its own turn.
        turn = _Turn()
        reader = _steerable_reader(turn)
        reader._busy = False

        async def main():
            reader._queue = asyncio.Queue()

            reader._on_accept(Buffer(document=Document("hello")))
            assert turn.pending == []
            assert reader._queued_lines == ["hello"]

        asyncio.run(main())

    def test_delivery_moves_the_row_out_and_echoes_it(self, capsys):
        # The `>` echo is printed at DELIVERY (not at submit) so it lands directly
        # above the part of the answer that addresses it.
        turn = _Turn()
        reader = _steerable_reader(turn)

        async def main():
            reader._queue = asyncio.Queue()
            reader._loop = asyncio.get_running_loop()

            reader._on_accept(Buffer(document=Document("in Italian please")))
            reader.notify_mid_turn_delivered(["in Italian please"])
            await asyncio.sleep(0)  # let the marshalled callback + echo task run
            await asyncio.sleep(0)
            assert reader._mid_turn_lines == []

        asyncio.run(main())
        assert "in Italian please" in capsys.readouterr().out

    def test_only_the_delivered_rows_leave_the_block(self):
        # A message accepted between the drain and this callback is still pending
        # and must stay visible.
        turn = _Turn()
        reader = _steerable_reader(turn)

        async def main():
            reader._queue = asyncio.Queue()
            reader._loop = asyncio.get_running_loop()
            reader._mid_turn_lines = ["first", "second"]
            reader.notify_mid_turn_delivered(["first"])
            await asyncio.sleep(0)
            assert reader._mid_turn_lines == ["second"]

        asyncio.run(main())

    def test_an_undelivered_message_is_requeued_not_lost(self):
        # A cancelled (or failed) turn hands its pending text back; the reader
        # re-queues it so it runs immediately as its own turn.
        turn = _Turn()
        reader = _steerable_reader(turn)

        async def main():
            reader._queue = asyncio.Queue()

            reader._on_accept(Buffer(document=Document("and in Italian")))
            reader._requeue_undelivered()
            assert reader._mid_turn_lines == []
            assert reader._queued_lines == ["and in Italian"]
            assert reader.pending == 1
            assert reader._queue.get_nowait() == "and in Italian"

        asyncio.run(main())

    def test_a_delivered_message_is_not_requeued(self):
        # It was answered inside the turn; re-queuing would ask it twice.
        turn = _Turn()
        reader = _steerable_reader(turn)

        async def main():
            reader._queue = asyncio.Queue()
            reader._loop = asyncio.get_running_loop()

            reader._on_accept(Buffer(document=Document("one more thing")))
            turn.pending.clear()  # the turn drained it
            reader.notify_mid_turn_delivered(["one more thing"])
            await asyncio.sleep(0)
            reader._requeue_undelivered()
            assert reader._queued_lines == []
            assert reader.pending == 0

        asyncio.run(main())

    def test_a_cancelled_turn_requeues_through_the_worker(self):
        # The reclaim runs in _worker's finally, so it covers every way a turn
        # can end — this drives the real path rather than calling it directly.
        turn = _Turn()
        seen = []

        def dispatch(line):
            seen.append(line)
            if line == "run":
                # Typed mid-turn, then the turn ends without draining (a cancel).
                reader._on_accept(Buffer(document=Document("wait, also this")))
            return _ExitRepl if line == "wait, also this" else None

        reader = _steerable_reader(turn, dispatch)
        reader._busy = False
        _drive(reader, ["run"])
        assert seen == ["run", "wait, also this"]

    def test_the_two_groups_are_labelled_by_what_happens_next(self):
        reader = _steerable_reader(_Turn())
        reader._mid_turn_lines = ["to the running turn"]
        reader._queued_lines = ["its own turn"]
        rendered = "".join(t for _, t in reader._queued_text())
        assert "after the current step" in rendered
        assert "run as its own turn" in rendered
        assert "↳ to the running turn" in rendered and "↳ its own turn" in rendered
        assert "Ctrl+Q: manage pending messages" in rendered
        assert "esc to interrupt and send now" not in rendered

    def test_the_esc_hint_is_dropped_once_no_turn_is_running(self):
        # Nothing to interrupt: the queued line is about to run on its own.
        reader = _steerable_reader(_Turn())
        reader._busy = False
        reader._queued_lines = ["next"]
        rendered = "".join(t for _, t in reader._queued_text())
        assert "esc to interrupt" not in rendered


def test_request_cancel_interrupts_blocking_dispatch(monkeypatch):
    # Esc must interrupt a dispatch that's blocked (e.g. waiting on the model).
    # _request_cancel injects KeyboardInterrupt into the worker's thread;
    # _dispatch_tracked swallows it and returns None so the REPL continues.
    # (run_in_terminal is stubbed by the autouse fixture.)
    import threading
    import time as _time

    started = threading.Event()
    interrupted = {"value": False}

    def dispatch(line):
        started.set()
        try:
            # Simulate a long blocking turn.
            for _ in range(100):
                _time.sleep(0.05)
        except KeyboardInterrupt:
            interrupted["value"] = True
            raise
        return None

    reader = _reader(dispatch)

    async def main():
        reader._queue = asyncio.Queue()

        reader._on_accept(Buffer(document=Document("long task")))

        async def _cancel_soon():
            # Wait until the dispatch is actually running, then cancel.
            await asyncio.get_event_loop().run_in_executor(None, started.wait)
            await asyncio.sleep(0.05)
            reader._request_cancel()

        # Worker runs one line; the cancel task interrupts it. Worker returns
        # (dispatch was not _ExitRepl) — drain a sentinel to end it.
        cancel_task = asyncio.ensure_future(_cancel_soon())
        reader._queue.put_nowait("/quit")  # so the worker exits after cancel
        await asyncio.wait_for(reader._worker(), timeout=5)
        await cancel_task

    # Give dispatch a quit sentinel that exits; the first (long) line is cancelled.
    def dispatch2(line):
        if line == "/quit":
            return _ExitRepl
        return dispatch(line)

    reader._dispatch = dispatch2
    asyncio.run(main())
    assert interrupted["value"] is True
    assert reader.busy is False


def test_dispatch_tracked_clears_the_thread_id_on_the_worker_thread():
    # A second Esc must have nothing left to inject into. The id used to be
    # cleared in _worker's finally, which runs on the app loop only AFTER the
    # future resolves — in that gap the injected KeyboardInterrupt landed in the
    # thread pool's own bookkeeping and printed "Exception in worker".
    seen = {}

    def dispatch(line):
        seen["during"] = reader._worker_tid
        return None

    reader = _reader(dispatch)
    reader._dispatch_tracked("hello")

    import threading

    assert seen["during"] == threading.get_ident()  # cancellable while running
    assert reader._worker_tid is None  # and not for one instruction longer


def test_dispatch_tracked_swallows_a_late_interrupt():
    # The injection can arrive after the work is done (Esc pressed as the turn
    # ends). It must not escape into the thread pool, whatever it interrupts.
    def dispatch(line):
        return None

    reader = _reader(dispatch)

    class _Late:
        """Fires KeyboardInterrupt on the CLEAR (``= None``), which is where an
        already-injected exception would land once the work has returned."""

        def __init__(self):
            self.value = None

        def __get__(self, obj, owner=None):
            return self.value

        def __set__(self, obj, value):
            if value is None:
                raise KeyboardInterrupt()
            self.value = value

    setattr(type(reader), "_worker_tid", _Late())
    try:
        assert reader._dispatch_tracked("hello") is None
    finally:
        delattr(type(reader), "_worker_tid")


class TestSinkSpinner:
    """In pinned mode the spinner is state-only — no thread, no stdout writes;
    the prompt's bottom_toolbar renders the frame from the shared status.
    """

    def test_sink_mode_writes_nothing_to_stdout(self):
        status = SpinnerStatus()
        sp = Spinner(sink=status)
        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            sp.start("Working")
            assert sp.thread is None  # no animation thread in sink mode
            sp.stop()
        finally:
            sys.stdout = old
        assert buf.getvalue() == ""

    def test_sink_reflects_active_and_label(self):
        status = SpinnerStatus()
        sp = Spinner(sink=status)
        sp.start("Running command")
        active, label = status.snapshot()
        assert active is True and label == "Running command"
        sp.stop()
        assert status.snapshot()[0] is False

    def test_toolbar_text_active_vs_idle(self):
        status = SpinnerStatus()
        assert spinner_toolbar_text(status) == ""  # idle → nothing
        status.set(True, "Thinking")
        text = spinner_toolbar_text(status)
        assert "Thinking" in text and "esc to cancel" in text

    def test_toolbar_dots_cycle_over_time(self, monkeypatch):
        # The trailing dots animate 0→1→2→3 (like the classic stdout spinner),
        # driven by wall-clock time so the toolbar's refresh advances them.
        status = SpinnerStatus()
        status.set(True, "Thinking")
        import mnemoai.client.ui.spinner as spinner_mod

        seen = set()
        for t in (0.0, 0.3, 0.6, 0.9):  # tick = t*10 → 0,3,6,9 → 0,1,2,3 dots
            monkeypatch.setattr(spinner_mod.time, "time", lambda t=t: t)
            text = spinner_toolbar_text(status)
            # Count the dots between the label and the trailing " (esc..."
            dots = text.split("Thinking", 1)[1].split(" (esc")[0]
            seen.add(dots)
        assert {"", ".", "..", "..."} <= seen

    def test_toolbar_shows_the_elapsed_turn_time(self, monkeypatch):
        # A moving glyph can't distinguish a turn that started five seconds ago
        # from one that has run for eight minutes — only the second is worth
        # interrupting, so the toolbar carries the elapsed time.
        import mnemoai.client.ui.spinner as spinner_mod

        status = SpinnerStatus()
        status.set(True, "Thinking")
        clock = {"t": 100.0}
        monkeypatch.setattr(spinner_mod.time, "monotonic", lambda: clock["t"])
        status.begin_turn()
        clock["t"] = 146.0
        assert "46s · esc to cancel" in spinner_toolbar_text(status)
        clock["t"] = 190.0
        assert "1m30s · esc to cancel" in spinner_toolbar_text(status)

    def test_the_clock_is_turn_scoped_not_spinner_scoped(self, monkeypatch):
        # The spinner stops and starts again around every tool call, so a stamp
        # taken from set(True) would restart the clock each round and time only
        # the current step.
        import mnemoai.client.ui.spinner as spinner_mod

        status = SpinnerStatus()
        clock = {"t": 0.0}
        monkeypatch.setattr(spinner_mod.time, "monotonic", lambda: clock["t"])
        status.begin_turn()
        clock["t"] = 70.0
        status.set(False)  # tool call starts
        status.set(True, "Thinking")  # and the model resumes
        assert "1m10s" in spinner_toolbar_text(status)
        # Only the end of the turn drops it.
        status.end_turn()
        assert "esc to cancel" in spinner_toolbar_text(status)
        assert "1m10s" not in spinner_toolbar_text(status)

    def test_snapshot_stays_active_and_label(self):
        # The timer is read separately: snapshot() is unpacked as a 2-tuple by
        # every renderer, and widening it would break them all at once.
        status = SpinnerStatus()
        status.begin_turn()
        status.set(True, "Running command")
        assert status.snapshot() == (True, "Running command")

    def test_default_spinner_unaffected(self):
        # Without a sink, the spinner keeps its stdout-animation API (thread-based).
        sp = Spinner()
        assert sp._sink is None


class _FakeBuffer:
    def __init__(self, text=""):
        self.text = text

    def reset(self):
        self.text = ""

    class _Doc:
        def __init__(self, text):
            self.text_before_cursor = text

    @property
    def document(self):
        # Cursor is treated as at end-of-text for these tests.
        return self._Doc(self.text)

    def delete_before_cursor(self, n):
        if n:
            self.text = self.text[:-n]
        return n


class _FakeEvent:
    def __init__(self, buffer, app=None):
        self.current_buffer = buffer
        self.app = app


def _ctrl_c_handler(reader):
    """Extract the c-c key handler from the reader's bindings."""
    for b in reader._make_bindings().bindings:
        keys = tuple(getattr(k, "value", k) for k in b.keys)
        if keys == ("c-c",):
            return b.handler
    raise AssertionError("no c-c binding found")


class TestCtrlC:
    def test_clears_non_empty_input_when_idle(self):
        r = _reader(lambda line: None)
        r._busy = False
        app = _FakeApp()
        buf = _FakeBuffer("sdadssad")
        _ctrl_c_handler(r)(cast(KeyPressEvent, _FakeEvent(buf, app)))
        assert buf.text == ""  # input cleared
        assert app.exited is False  # did NOT exit

    def test_empty_input_exits_when_idle(self):
        r = _reader(lambda line: None)
        r._busy = False

        class _ExitApp:
            exc = None

            def exit(self, exception=None):
                self.exc = exception

        app = _ExitApp()
        _ctrl_c_handler(r)(cast(KeyPressEvent, _FakeEvent(_FakeBuffer(""), app)))
        assert app.exc is KeyboardInterrupt  # empty line → exit path

    def test_first_ctrl_c_cancels_and_arms_no_quit(self, monkeypatch):
        r = _reader(lambda line: None)
        r._busy = True
        r._ctrl_c_while_busy = False
        r._worker_tid = 12345
        requested = {"n": 0}
        monkeypatch.setattr(r, "_request_cancel", lambda: requested.__setitem__("n", 1))
        monkeypatch.setattr(
            r, "_force_quit", lambda: pytest.fail("must not quit on 1st")
        )
        buf = _FakeBuffer("typed while running")
        _ctrl_c_handler(r)(cast(KeyPressEvent, _FakeEvent(buf, _FakeApp())))
        # First Ctrl+C requests cancel, arms force-quit, keeps the input intact.
        assert requested["n"] == 1
        assert r._ctrl_c_while_busy is True
        assert buf.text == "typed while running"

    def test_second_ctrl_c_while_busy_force_quits(self, monkeypatch):
        # A SECOND Ctrl+C while still busy (cancel not landing — worker wedged in a
        # blocking call) must force-quit. Independent of how cancel was triggered
        # (Esc or the first Ctrl+C), so gated on _ctrl_c_while_busy, not _cancelled.
        r = _reader(lambda line: None)
        r._busy = True
        r._ctrl_c_while_busy = True  # first Ctrl+C already armed it
        called = {"force": False}
        monkeypatch.setattr(r, "_force_quit", lambda: called.__setitem__("force", True))
        _ctrl_c_handler(r)(cast(KeyPressEvent, _FakeEvent(_FakeBuffer(""), _FakeApp())))
        assert called["force"] is True


class TestPlanApprovalUI:
    def test_no_app_auto_approves(self):
        # Without a running app (non-TTY), plan approval must not block: it
        # returns ("approve", plan) so scripted/piped runs proceed.
        r = _reader(lambda line: None)
        setattr(r, "_app", None)  # simulate an absent TTY application
        r._loop = None
        verdict, plan = r.plan_approval_ui("# Plan\n1. x")
        assert verdict == "approve"
        assert plan == "# Plan\n1. x"

    def test_edit_key_binding_present(self):
        # The e/E key is armed (only meaningful during the plan-approval prompt).
        r = _reader(lambda line: None)
        keysets = [
            tuple(getattr(k, "value", k) for k in b.keys)
            for b in r._make_bindings().bindings
        ]
        assert ("e",) in keysets and ("E",) in keysets


class TestConfirmPromptRendering:
    def test_question_and_keys_styled_separately(self):
        # The pinned confirm line splits into an accent question segment and a
        # dimmed keys segment (so the eye separates prompt from actionable keys).
        r = _reader(lambda line: None)
        r._confirm_prompt = "▶ Write to file?"
        r._confirm_keys = "[y = yes · n = no · a = allow all]"
        segments = r._status_text()
        styles = [fragment[0] for fragment in segments]
        texts = [fragment[1] for fragment in segments]
        assert "class:pinned-confirm" in styles
        assert "class:pinned-confirm-keys" in styles
        assert any("Write to file?" in t for t in texts)
        assert any("y = yes" in t for t in texts)
        # The keys are in their OWN (dimmed) segment, not the accent question one.
        q = next(fragment[1] for fragment in segments if fragment[0] == "class:pinned-confirm")
        assert "y = yes" not in q

    def test_no_keys_renders_single_segment(self):
        r = _reader(lambda line: None)
        r._confirm_prompt = "▶ Approve this plan?"
        r._confirm_keys = None
        segments = r._status_text()
        assert len(segments) == 1
        assert segments[0][0] == "class:pinned-confirm"


class TestFooterLine:
    """The persistent footer under the input: provided by the caller, sized by the
    app, and never able to take the UI down with it."""

    def test_no_provider_means_no_footer(self):
        assert _reader(lambda line: None)._footer_text() == []

    def test_provider_receives_a_width_and_its_segments_are_returned(self):
        seen = {}

        def _footer(width):
            seen["width"] = width
            return [("class:pinned-footer", "claude-opus-5")]

        r = PinnedPromptReader(
            prompt_text=lambda: "> ",
            commands=[],
            dispatch=lambda line: None,
            footer_text=_footer,
        )
        segments = r._footer_text()
        assert segments == [("class:pinned-footer", "claude-opus-5")]
        assert seen["width"] >= 1  # falls back to the terminal size off-TTY

    def test_a_raising_provider_hides_the_footer_instead_of_crashing(self):
        def _boom(width):
            raise RuntimeError("no")

        r = PinnedPromptReader(
            prompt_text=lambda: "> ",
            commands=[],
            dispatch=lambda line: None,
            footer_text=_boom,
        )
        assert r._footer_text() == []

    def test_footer_styles_are_registered(self):
        from mnemoai.client.ui.tui import _TUI_STYLE

        names = {rule[0] for rule in _TUI_STYLE.style_rules}
        for cls in (
            "pinned-footer",
            "pinned-footer-model",
            "pinned-footer-warn",
            "pinned-footer-crit",
        ):
            assert cls in names


def _escape_binding(reader):
    """The reader's own bare-Escape binding (its filter gates word-motion)."""
    for b in reader._make_bindings().bindings:
        keys = tuple(getattr(k, "value", k) for k in b.keys)
        if keys == ("escape",):
            return b
    raise AssertionError("no escape binding found")


class TestEscapeWordMotion:
    """Bare-Esc cancels only while busy, and is NOT eager — so macOS Option+←/→
    (ESC b / ESC f) reach backward/forward-word instead of the Esc firing on the
    prefix (which would cancel the turn / drop the sequence). Word-motion must
    work whether idle OR typing a queued message mid-turn."""

    def test_escape_not_eager(self):
        # The core fix: eager Esc would consume the ESC prefix of Option+arrow.
        assert _escape_binding(_reader(lambda line: None)).eager() is False

    def test_escape_inactive_when_idle(self):
        r = _reader(lambda line: None)
        r._busy = False
        assert _escape_binding(r).filter() is False

    def test_escape_active_when_busy(self):
        r = _reader(lambda line: None)
        r._busy = True
        assert _escape_binding(r).filter() is True


def _paste_binding(reader):
    """The reader's BracketedPaste key handler."""
    from mnemoai.client.ui.tui import Keys

    for b in reader._make_bindings().bindings:
        keys = tuple(getattr(k, "value", k) for k in b.keys)
        if keys == (Keys.BracketedPaste.value,):
            return b.handler
    raise AssertionError("no bracketed-paste binding found")


class _PasteBuf:
    """Minimal buffer capturing inserted text for the paste handler."""

    def __init__(self):
        self.text = ""

    def insert_text(self, t):
        self.text += t


class _PasteEvent:
    def __init__(self, data, buf):
        self.data = data
        self.current_buffer = buf


class TestPasteNormalization:
    """Pasted content is normalized (CRLF/CR → LF, ANSI stripped, tabs expanded,
    control chars dropped) at the paste boundary — so a paste with `\\r` line
    endings (e.g. a table copied from a UI) can't overwrite earlier text via
    carriage returns and garble the echo. This is the real fix for the reported
    'weight_decaylit_0.01oxc6...' single-line collapse."""

    def test_normalize_folds_cr_and_crlf_to_lf(self):
        from mnemoai.client.ui.tui import _normalize_paste

        assert _normalize_paste("a\r\nb\rc\nd") == "a\nb\nc\nd"
        assert "\r" not in _normalize_paste("x\r\ny\rz")

    def test_normalize_strips_ansi_and_expands_tabs(self):
        from mnemoai.client.ui.tui import _normalize_paste

        assert _normalize_paste("\033[31mred\033[0m") == "red"
        assert "\t" not in _normalize_paste("k\tv")
        assert _normalize_paste("k\tv").startswith("k")

    def test_normalize_drops_other_control_chars(self):
        from mnemoai.client.ui.tui import _normalize_paste

        # a stray NUL / bell must not survive, but newline is kept
        assert _normalize_paste("a\x00b\x07c\nd") == "abc\nd"

    def test_cr_table_paste_stores_clean_lf_text(self):
        # The reported case: a table copied with CR/CRLF line endings. After the
        # handler runs, the stored paste must be clean LF text (no \r), so its
        # echo can't collapse rows onto one line.
        rows = [
            "Key\tValue",
            "learning_rate\t0.0001",
            "model_name_or_path\tnvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
            "name\texample-name-xc6gd",
            "weight_decay\t0.01",
        ]
        r = _reader(lambda line: None)
        r._pasted = {}
        r._paste_counter = 0
        buf = _PasteBuf()
        _paste_binding(r)(cast(KeyPressEvent, _PasteEvent("\r".join(rows), buf)))  # CR-only paste
        # collapsed to a placeholder (it's multi-line)
        assert buf.text.startswith("[Pasted text #1")
        stored = r._pasted[1]
        assert "\r" not in stored  # normalized to LF
        assert stored.count("\n") == len(rows) - 1  # rows preserved as lines
        assert "example-name-xc6gd" in stored and "weight_decay" in stored

    def test_short_cr_paste_inserted_verbatim_but_normalized(self):
        # A short paste isn't collapsed, but its \r is still folded to \n.
        r = _reader(lambda line: None)
        r._pasted = {}
        r._paste_counter = 0
        buf = _PasteBuf()
        _paste_binding(r)(cast(KeyPressEvent, _PasteEvent("a\rb", buf)))  # short, 1 line-break
        assert buf.text == "a\nb"  # inserted inline, CR normalized


class TestPasteCollapse:
    """A long paste is collapsed to a compact `[Pasted text #N +M lines]`
    placeholder in the input (readable) and stored full; on submit the
    placeholder is EXPANDED back to the real text for BOTH the model and the
    scrollback echo (the placeholder was only the composing-time view). Short
    pastes insert verbatim."""

    def test_num_lines_counts_linebreaks(self):
        from mnemoai.client.ui.tui import _paste_num_lines

        assert _paste_num_lines("a\nb\nc") == 2  # breaks, not visual lines
        assert _paste_num_lines("none") == 0
        assert _paste_num_lines("x\r\ny\rz\n") == 3

    def test_format_ref(self):
        from mnemoai.client.ui.tui import _format_paste_ref

        assert _format_paste_ref(8, 524) == "[Pasted text #8 +524 lines]"
        assert _format_paste_ref(3, 0) == "[Pasted text #3]"  # no suffix when 0

    def test_expand_replaces_placeholder_with_full_text(self):
        r = _reader(lambda line: None)
        r._pasted = {1: "L1\nL2", 2: "SECOND"}
        out = r._expand_pastes("a [Pasted text #1 +1 lines] b [Pasted text #2] c")
        assert out == "a L1\nL2 b SECOND c"

    def test_expand_leaves_unknown_ids(self):
        r = _reader(lambda line: None)
        r._pasted = {}
        assert r._expand_pastes("hi [Pasted text #9]") == "hi [Pasted text #9]"

    def test_expand_does_not_reexpand_placeholder_inside_content(self):
        # A placeholder-looking string INSIDE one paste's content must not be
        # treated as a ref (reverse-offset splice guarantees this).
        r = _reader(lambda line: None)
        r._pasted = {1: "contains [Pasted text #2] literally"}
        assert (
            r._expand_pastes("[Pasted text #1]")
            == "contains [Pasted text #2] literally"
        )

    def test_submit_dispatches_expanded_text(self):
        # End-to-end: the collapsed placeholder is what's queued, but dispatch
        # (the model) receives the FULL expanded paste.
        seen = []

        def dispatch(line):
            seen.append(line)
            return _ExitRepl if line == "/quit" else None

        r = _reader(dispatch)
        r._pasted = {1: "line one\nline two\nline three"}
        _drive(r, ["Review this: [Pasted text #1 +2 lines]", "/quit"])
        assert seen[0] == "Review this: line one\nline two\nline three"

    def test_submit_echoes_expanded_text_to_scrollback(self, capsys):
        # A SMALL submitted paste is echoed to scrollback expanded + gray-dimmed
        # (per line), not as the placeholder. The run_in_terminal stub prints
        # inline, so capsys captures it (CRLF line endings under raw mode).
        def dispatch(line):
            return _ExitRepl if line == "/quit" else None

        r = _reader(dispatch)
        r._pasted = {1: "FULL PASTED BODY\nsecond line"}
        _drive(r, ["Look: [Pasted text #1 +1 lines]", "/quit"])
        out = capsys.readouterr().out
        assert "FULL PASTED BODY" in out and "second line" in out
        assert "[Pasted text #1" not in out  # placeholder is not what's echoed
        assert "\033[90mFULL PASTED BODY\033[0m" in out  # dimmed per line

    def test_echo_paste_body_expands_only_pasted_portion(self):
        # echo=True dims ONLY the pasted content (per line), not typed text; the
        # model path (echo=False) is plain, verbatim, no ANSI.
        r = _reader(lambda line: None)
        r._pasted = {1: "BODY"}
        assert r._expand_pastes("typed [Pasted text #1]", echo=True) == (
            "typed \033[90mBODY\033[0m"
        )
        assert r._expand_pastes("typed [Pasted text #1]") == "typed BODY"

    def test_large_paste_echo_is_capped_but_model_gets_full(self):
        # A large paste: the echo is capped to head+tail with a "… +N lines …"
        # marker (so it can't flood scrollback / garble the pinned repaint), while
        # the model still receives the FULL untruncated text.
        r = _reader(lambda line: None)
        body = "\n".join(f"line {i}" for i in range(100))
        r._pasted = {1: body}
        ref = "See: [Pasted text #1 +100 lines]"

        model = r._expand_pastes(ref)  # echo=False
        assert model == f"See: {body}"  # full, verbatim, no ANSI
        assert "… +" not in model and "\033[90m" not in model

        echo = r._expand_pastes(ref, echo=True)
        assert "… +82 lines …" in echo  # 100 - 12 head - 6 tail
        assert "line 0" in echo and "line 99" in echo  # head + tail shown
        assert "line 50" not in echo  # middle hidden


def _backspace_binding(reader):
    # prompt_toolkit normalizes "backspace" to Keys.ControlH (value "c-h").
    for b in reader._make_bindings().bindings:
        keys = tuple(getattr(k, "value", k) for k in b.keys)
        if keys in (("backspace",), ("c-h",)):
            return b
    raise AssertionError("no backspace binding found")


class TestPasteAtomicDelete:
    """Backspace deletes a `[Pasted text …]` placeholder as one token,
    and forgets its stored content."""

    def test_backspace_deletes_whole_placeholder(self):
        r = _reader(lambda line: None)
        r._pasted = {3: "big body"}
        buff = _FakeBuffer("Review: [Pasted text #3 +157 lines]")
        _backspace_binding(r).handler(cast(KeyPressEvent, _FakeEvent(buff)))
        assert buff.text == "Review: "  # whole token gone in one keystroke
        assert 3 not in r._pasted  # stored content forgotten

    def test_backspace_deletes_suffixless_placeholder(self):
        r = _reader(lambda line: None)
        r._pasted = {7: "x"}
        buff = _FakeBuffer("a [Pasted text #7]")
        _backspace_binding(r).handler(cast(KeyPressEvent, _FakeEvent(buff)))
        assert buff.text == "a "

    def test_backspace_normal_char_when_no_placeholder(self):
        r = _reader(lambda line: None)
        buff = _FakeBuffer("hello")
        _backspace_binding(r).handler(cast(KeyPressEvent, _FakeEvent(buff)))
        assert buff.text == "hell"  # ordinary single-char delete


class TestFileMentionCompleter:
    """The `@path` completer, driven with a real Document (no app, no TTY).

    All the matching lives in ``client.file_mentions`` and is tested there; what
    only exists here is the prompt_toolkit contract — the replacement span. Get
    ``start_position`` wrong and completing a mention eats the words in front of
    it, which is invisible in a unit test of the matcher.
    """

    @staticmethod
    def _complete(text, cwd=None):
        from prompt_toolkit.document import Document

        from mnemoai.client.ui.tui import FileMentionCompleter

        doc = Document(text, len(text))
        return list(FileMentionCompleter(cwd=cwd).get_completions(doc, CompleteEvent()))

    def test_it_replaces_only_the_typed_fragment(self, tmp_path):
        (tmp_path / "notes.md").write_text("x")
        (done,) = self._complete("summarize @not", cwd=tmp_path)
        assert done.text == "notes.md"
        assert done.start_position == -len("not")

    def test_a_bare_at_replaces_nothing(self, tmp_path):
        (tmp_path / "notes.md").write_text("x")
        got = self._complete("summarize @", cwd=tmp_path)
        assert [c.start_position for c in got] == [0] * len(got)
        assert "notes.md" in [c.text for c in got]

    def test_it_stays_silent_without_a_mention(self, tmp_path):
        (tmp_path / "notes.md").write_text("x")
        assert self._complete("summarize notes", cwd=tmp_path) == []

    def test_the_meta_names_the_parent_directory(self, tmp_path):
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "notes.md").write_text("x")
        (done,) = self._complete("@notes", cwd=tmp_path)
        assert done.text == "src/notes.md"
        assert done.display_meta_text == "src"
