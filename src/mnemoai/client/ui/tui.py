"""Pinned-input prompt_toolkit UI + dialogs for the chat loop.

``PinnedPromptReader`` is the interactive TTY UI: a non-full-screen ``Application`` 
keeps the ``>`` input pinned at the bottom while queries run on a worker thread and 
output streams above it via ``patch_stdout``. Also provides the full-screen dialogs 
(``select_from_list``, ``confirm_inline``) used by ``/load`` and the configurator. 
Non-TTY sessions degrade to plain ``input()`` and never use this.
"""

import re
import shutil
import sys
from functools import lru_cache
from typing import Any, Callable, Iterable, List, Optional

from prompt_toolkit.application import Application, run_in_terminal
from prompt_toolkit.application.current import get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import Completer, Completion, merge_completers
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import ANSI, to_formatted_text
from prompt_toolkit.formatted_text.base import StyleAndTextTuples
from prompt_toolkit.history import History, InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings, merge_key_bindings
from prompt_toolkit.key_binding.bindings.scroll import scroll_page_down, scroll_page_up
from prompt_toolkit.key_binding.defaults import load_key_bindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import (
    ConditionalContainer,
    Float,
    FloatContainer,
    HSplit,
    Window,
)
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.layout.processors import BeforeInput
from prompt_toolkit.mouse_events import MouseButton, MouseEventType
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.shortcuts import confirm
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import (
    Button,
    CheckboxList,
    Dialog,
    Label,
    RadioList,
    TextArea,
)

from mnemoai.client.agent import ask_user
from mnemoai.client.agent.agent_activity import glance_runs
from mnemoai.client.pending_input import PendingInput
from mnemoai.client.ui import notify, review_view, turn_view
from mnemoai.client.workspace import file_mentions
from mnemoai.utils.radio_select import commit_paging, highlighted_value, widget_bindings

# Override the default reverse-video bottom-toolbar so the pinned status/queue
# lines read as dim console text, not a highlighted bar.
_TUI_STYLE = Style(
    [
        ("bottom-toolbar", "noreverse bg:default fg:#888888"),
        ("bottom-toolbar.text", "noreverse bg:default fg:#888888"),
        ("pinned-status", "noreverse bg:default fg:#888888"),
        ("pinned-confirm", "noreverse bg:default fg:ansiyellow bold"),
        ("pinned-confirm-keys", "noreverse bg:default fg:#888888"),
        ("pinned-queued", "noreverse bg:default fg:#888888"),
        ("pinned-queued-label", "noreverse bg:default fg:#87afff"),
        ("pinned-panel", "noreverse bg:default fg:#888888"),
        ("pinned-panel-hint", "noreverse bg:default fg:#5f5fff"),
        ("pinned-panel-sel", "noreverse bg:default fg:#ffffff bold"),
        ("pinned-review", "noreverse bg:default fg:#888888"),
        ("pinned-footer", "noreverse bg:default fg:#6c6c6c"),
        ("pinned-footer-model", "noreverse bg:default fg:#87afff"),  # = turn_view._HEADER
        ("pinned-footer-warn", "noreverse bg:default fg:#d78700"),
        ("pinned-footer-crit", "noreverse bg:default fg:#d75f5f"),
    ]
)

# A paste is collapsed into a `[Pasted text #N +M lines]` placeholder (rather than
# inserted verbatim) when it's long by EITHER measure: > this many chars, OR 
# more than this many line breaks.
_PASTE_CHAR_THRESHOLD = 800
_PASTE_LINE_THRESHOLD = 2
# The scrollback ECHO of a submitted paste is expanded but capped to a head+tail
# preview (with a "… +N lines …" middle marker) when it's large — so a huge paste
# can't flood scrollback (or overrun the pinned-app repaint and garble). The MODEL
# always gets the full untruncated text; only the on-screen echo is capped.
_ECHO_PASTE_HEAD_LINES = 12
_ECHO_PASTE_TAIL_LINES = 6
# Matches a placeholder for expansion on submit; the `+M lines` suffix is optional
# (a paste with no newlines collapses to `[Pasted text #N]`).
_PASTE_REF_RE = re.compile(r"\[Pasted text #(\d+)(?: \+\d+ lines)?\]")
# Same placeholder anchored at the END of the text before the cursor — used to
# delete a placeholder as one token on backspace.
_PASTE_REF_AT_END_RE = re.compile(r"\[Pasted text #(\d+)(?: \+\d+ lines)?\]$")


# Matches ANSI escape sequences (CSI/SGR etc.) to strip from pasted text — a
# paste from a styled source (a terminal, a rendered UI) can carry color codes
# that would corrupt both the echo and the text sent to the model.
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _normalize_paste(text: str) -> str:
    """Normalize pasted text so it's safe to store, echo, and send to the model.

    Pasted content can carry line endings and control characters that wreck a
    raw-mode terminal echo — most importantly a carriage return (``\\r``), which
    moves the cursor to column 0 and makes later text OVERWRITE earlier text
    (e.g. a table copied from a UI collapses all rows onto one garbled line). We:

      * strip ANSI escape sequences,
      * fold ``\\r\\n`` and lone ``\\r`` to ``\\n`` (the ONLY newline we emit),
      * expand tabs to spaces (raw-mode tab handling is terminal-dependent),
      * drop other C0 control chars except ``\\n`` (keep the text printable).

    Everything downstream (line count, the collapsed placeholder, the model
    text, and the scrollback echo) then works on clean, ``\\n``-only text.
    """
    text = _ANSI_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.expandtabs(4)
    # Remove remaining control chars (0x00-0x1f) except newline, plus DEL.
    return "".join(ch for ch in text if ch == "\n" or ord(ch) >= 32)


def _paste_num_lines(text: str) -> int:
    """Number of line breaks in normalized ``text`` (``\\n`` only).

    This is line breaks, not visual lines — "a\\nb\\nc" → 2 — so the ``+M lines``
    suffix reads as "how many lines were added below the first". Callers normalize
    first (``_normalize_paste``), so only ``\\n`` remains; the regex still tolerates
    a stray ``\\r`` defensively."""
    return len(re.findall(r"\r\n|\r|\n", text))


def _format_paste_ref(paste_id: int, num_lines: int) -> str:
    """The compact input placeholder for a collapsed paste."""
    if num_lines == 0:
        return f"[Pasted text #{paste_id}]"
    return f"[Pasted text #{paste_id} +{num_lines} lines]"


class SlashCommandCompleter(Completer):
    """Suggest slash commands, only when the line is a single leading '/' token.

    ``commands`` may be a callable returning the ``(cmd, desc)`` pairs, re-read on
    every keystroke: user-defined commands are files, so one added mid-session has
    to appear in the menu without a restart (it already dispatches).
    """

    def __init__(self, commands: Iterable[tuple[str, str]] | Callable[[], Iterable[tuple[str, str]]]) -> None:
        self._commands = commands

    def get_completions(self, document, complete_event) -> Iterable[Completion]:
        text = document.text_before_cursor
        if text.startswith("/") and " " in text:
            command, _, argument = text.partition(" ")
            options = {
                "/config": ("search", "review", "playbook"), "/mcp": ("verbose", "task", "tasks", "login"),
                "/params": ("show",),
                "/task": ("list","start","resume","status","resolve","cancel"),
                "/checkpoints": ("list","preview","restore","on","off"),
                "/worktree": ("list","create"), "/models": ("browse", "list", "inspect"), "/diff": ("--side",),
                "/review": ("on","off","last"), "/auto": ("off","edits","writes","all"),
                "/export": ("md","txt"), "/budget": ("off",),
            }
            for arg in options.get(command, ()):
                if arg.startswith(argument):
                    yield Completion(arg, start_position=-len(argument))
            return
        if not text.startswith("/") or " " in text:
            return
        commands = self._commands() if callable(self._commands) else self._commands
        for cmd, desc in commands:
            if cmd.startswith(text):
                yield Completion(
                    cmd,
                    start_position=-len(text),
                    display=cmd,
                    display_meta=desc,
                )


class FileMentionCompleter(Completer):
    """Complete the path being typed after an ``@``, anywhere in the line.

    Unlike the slash completer this fires mid-sentence ("summarize @src/cl…"),
    because that is where a mention belongs. All the matching lives in
    :mod:`client.file_mentions` — the same module that expands the submitted
    line — so what the menu offers and what actually attaches can't disagree.
    """

    def __init__(self, cwd=None) -> None:
        self._cwd = cwd

    def get_completions(self, document, complete_event) -> Iterable[Completion]:
        fragment = file_mentions.fragment_at_cursor(document.text_before_cursor)
        if fragment is None:
            return
        for path, meta in file_mentions.completions(fragment, cwd=self._cwd):
            yield Completion(
                path,
                start_position=-len(fragment),
                display=path,
                display_meta=meta,
            )


# Sentinel returned by a dispatch callback to end the pinned REPL.
_ExitRepl = object()

# App-exit result meaning "a dialog command wants to run; relaunch me after".
_RESTART = object()


def _dialog_is_tty() -> bool:
    """True when a full-screen dialog can render (a real interactive terminal)."""
    return (
        hasattr(sys.stdin, "isatty") and sys.stdin.isatty()
        and hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
    )


class PinnedPromptReader:
    """Pinned-input REPL with the ``>`` input fixed at the BOTTOM of the screen.

    A non-full-screen prompt_toolkit ``Application`` keeps a status line + ``>``
    input pinned at the bottom while ``patch_stdout(raw=True)`` routes output
    above it into native scrollback. Submitting enqueues a line; a worker coroutine drains
    the queue one at a time via ``asyncio.to_thread`` — a worker thread is
    required because ``client.query()`` calls ``asyncio.run()``, which raises on a
    thread already owning a loop. A second Enter is offered to the RUNNING turn
    first (``send_mid_turn``) and queued FIFO only if it isn't taken — never
    running a concurrent query either way. Tab explicitly queues a separate
    turn; Ctrl+Q manages pending input without cancelling the dispatch thread.
    Default interactive UI on a TTY.
    """

    def __init__(
        self,
        *,
        prompt_text: Callable[[], Any],
        commands: Any,
        dispatch: Callable[[str], Any],
        history: Optional[History] = None,
        toolbar_text: Optional[Callable[[], Any]] = None,
        reasoning_text: Optional[Callable[[], str]] = None,
        turn_preview: Optional[Callable[[], tuple[str, str]]] = None,
        steps_text: Optional[Callable[[], str]] = None,
        footer_text: Optional[Callable[[int], Any]] = None,
        on_cancel: Optional[Callable[[], None]] = None,
        send_mid_turn: Optional[Callable[[str], bool]] = None,
        reclaim_mid_turn: Optional[Callable[[], list]] = None,
        withdraw_mid_turn: Optional[Callable[[str], bool]] = None,
        agents_provider: Optional[Callable[[], list]] = None,
        agents_get: Optional[Callable[[str], Any]] = None,
        agents_stop: Optional[Callable[[str], bool]] = None,
        agents_stop_all: Optional[Callable[[], int]] = None,
        agents_turn: Optional[Callable[[], int]] = None,
        review_provider: Optional[Callable[[], Any]] = None,
        background_pending: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Build the pinned app.

        Args:
            prompt_text: Returns the input prefix each render (re-evaluated so a
                plan-mode tag updates live).
            commands: Slash-command ``(cmd, desc)`` pairs for completion, or a
                callable returning them (re-read per keystroke, so a
                user-defined command added mid-session shows up).
            dispatch: Called on a worker thread; returns :data:`_ExitRepl` to end
                the REPL, else ``None``.
            history: Optional shared prompt history.
            toolbar_text: Returns the status-line content; empty hides the line.
            reasoning_text: Returns the live-reasoning ANSI block; empty hides it.
            turn_preview: Returns the live reasoning and answer from the same stream.
            steps_text: Returns the live multi-step checklist (ANSI); empty hides
                it. Pinned rather than printed so its rows tick in place.
            footer_text: ``f(width)`` -> styled segments for the persistent footer
                line under the input (model · provider, dir, context meter); empty
                hides it. Called on every repaint, so it must stay cheap.
            on_cancel: Called (UI thread) on Esc/Ctrl+C during a turn — fires the
                cooperative cancel so blocking stream/backoff waits wake at once
                (the async KeyboardInterrupt alone can't preempt them).
            send_mid_turn: ``send(text)`` -> True if the RUNNING turn took a
                message submitted while it works (it delivers it at its next
                drain point). False, or absent, queues the line FIFO instead.
            reclaim_mid_turn: ``reclaim()`` -> the texts the finished turn never
                delivered, taken back so they run as their own turns — what makes
                a cancelled turn's mid-turn message survive the cancel.
            withdraw_mid_turn: ``withdraw(message_id)`` -> True only if that
                submission was removed before the running turn drained it.
            agents_provider: Returns the current list of hidden sub-agent activity
                runs (ActivityRun snapshots) for the live bottom "agents" panel.
            agents_get: ``get(run_id)`` -> one run's frozen copy for the detail view.
            agents_stop: ``stop(run_id)`` -> ask that agent to stop (x); True if it
                was running. agents_stop_all: stop every running agent (ctrl+x ctrl+k).
            agents_turn: Returns the current conversation turn number, so the live
                panel shows this turn's agents instead of every earlier turn's
                (Ctrl+A still reaches all of them). Absent → 0, i.e. no scoping.
            review_provider: Cheap immutable review display snapshot; no file or
                model access. Click/Ctrl+O opens its grey scrollable detail pane.
            background_pending: Whether a completed agent report still needs a
                turn. Rechecked after dispatch to cover completions during wrap-up.
        """
        self._prompt_text = prompt_text
        self._dispatch = dispatch
        self._toolbar_text = toolbar_text or (lambda: "")
        self._turn_preview = turn_preview or (lambda: (reasoning_text() if reasoning_text else "", ""))
        self._steps_text = steps_text or (lambda: "")
        self._footer_provider = footer_text
        self._on_cancel = on_cancel
        # Mid-turn delivery: offer a submission to the running turn, and take back
        # whatever it didn't deliver. Absent (tests, a caller that doesn't wire
        # them) → every submission is queued FIFO, the pre-existing behavior.
        self._send_mid_turn = send_mid_turn
        self._reclaim_mid_turn = reclaim_mid_turn
        self._withdraw_mid_turn = withdraw_mid_turn
        self._queue_nav = False
        self._queue_selected = None
        # Live sub-agent activity: provider() -> list of ActivityRun snapshots for
        # the bottom "agents" panel; get(run_id) -> one run for the detail view;
        # stop(run_id)/stop_all() -> ask a running agent (or all) to stop.
        self._agents_provider = agents_provider or (lambda: [])
        self._agents_get = agents_get or (lambda rid: None)
        self._agents_stop = agents_stop or (lambda rid: False)
        self._agents_stop_all = agents_stop_all or (lambda: 0)
        # Current turn number, for scoping the live glance (see _glance_rows).
        self._agents_turn = agents_turn or (lambda: 0)
        self._review_provider = review_provider or (lambda: None)
        self._background_pending = background_pending or (lambda: False)
        self._background_delivery_needed = False
        self._review_expanded = False
        self._review_open_display = None
        self._nav_mode = False  # Ctrl+A: navigate the agents panel
        self._nav_index = 0     # highlighted row, in FULL-list coordinates
        self._panel_offset = 0  # first row the (scrolling) panel viewport shows
        self._busy = False
        self._pending = 0  # queued-but-not-started lines (for the status line)
        self._queued_lines = []  # queued text, shown live in the pinned region
        # Accepted INTO the running turn (not queued): shown in the same pinned
        # region under its own header, dropped as each is delivered.
        self._mid_turn_lines = []
        self._worker_tid = None  # OS thread id of the running dispatch, for Esc
        self._cancelled = False  # guards a double Esc for the same turn
        self._ctrl_c_while_busy = False  # first Ctrl+C armed force-quit this turn
        self._loop = None  # app event loop, set in _run_async (for UI bridging)
        # In-app confirmation state (worker requests, UI captures a keypress).
        self._confirm_pending = False
        self._confirm_answer = None
        self._confirm_prompt = None
        self._confirm_keys = None  # dimmed [y · n · a] segment of the pinned prompt
        # Large-paste collapse: a big paste is shown in the input as a compact
        # `[Pasted text #N +M lines]` placeholder and stored full here; on submit
        # the placeholder is expanded back to the real text for the model. Keeps
        # the input readable when pasting a long transcript/file.
        self._pasted: dict = {}       # id -> full pasted text
        self._paste_counter = 0       # per-session incrementing id
        # Set when a dialog command asks to exit-run-relaunch the app.
        self._pending_dialog = None
        # Keep constructor args so the app can be rebuilt after a dialog exit.
        self._history = history or InMemoryHistory()
        self._commands = commands
        self._queue = None  # asyncio.Queue, created in _run_async

        self._buffer = Buffer(
            multiline=False,
            history=self._history,
            # Two completers, one menu: `/` at the head of the line, `@` anywhere
            # in it. Only one of them can match a given cursor position, so they
            # never compete for the popup.
            completer=merge_completers(
                [SlashCommandCompleter(commands), FileMentionCompleter()]
            ),
            # NOT combined with enable_history_search — ptk warns they conflict
            # (both react to text changes), making the popup appear only sometimes.
            complete_while_typing=True,
            accept_handler=self._on_accept,
        )
        self._review_area = TextArea(
            read_only=True, scrollbar=True, wrap_lines=True,
            height=Dimension(min=3, preferred=8, max=10),
            style="class:pinned-review",
        )
        self._queue_control = FormattedTextControl(
            self._queued_text, focusable=True, show_cursor=False,
        )
        self._app = self._build_app()

    # --- layout / app construction -------------------------------------------

    def _status_text(self) -> StyleAndTextTuples:
        """Formatted text for the status line: confirm prompt, else the spinner."""
        if self._confirm_prompt:
            # Question in the accent color, the [y · n · a] options dimmed — so the
            # eye separates the prompt from the actionable keys.
            segments: StyleAndTextTuples = [("class:pinned-confirm", self._confirm_prompt)]
            if self._confirm_keys:
                segments.append(("class:pinned-confirm-keys", f"   {self._confirm_keys}"))
            return segments
        text = self._toolbar_text() or ""
        return [("class:pinned-status", text)] if text else []

    def _queued_text(self):
        """The pinned block of messages that are waiting, acknowledged live.

        Two groups with a header each, because what happens to them differs and
        that is the only thing the user can act on: a mid-turn message goes to the
        RUNNING turn at its next drain point, a queued line runs as a turn of its
        own once this one ends. Ctrl+Q opens removal controls; Esc in that view
        closes it without interrupting the running turn.

        Each message is one ``↳`` row (the window wraps, so a long one stays
        readable) and leaves the block as soon as it's been handed over.
        """
        lines = []
        if self._queue_nav:
            lines.append(("class:pinned-queued-label", "Pending messages · ↑/↓ select · Delete remove · Esc close"))
        elif self._queued_lines or self._mid_turn_lines:
            lines.append(("class:pinned-queued-label", "Ctrl+Q: manage pending messages"))

        def group(header: str, rows: list) -> None:
            if not rows:
                return
            if lines:
                lines.append(("class:pinned-queued", "\n"))
            lines.append(("class:pinned-queued-label", header))
            for row in rows:
                selected = self._queue_nav and getattr(row, "message_id", None) == self._queue_selected
                lines.append(("class:pinned-queued", "\n"))
                if selected:
                    lines.append(("[SetCursorPosition]", ""))
                style = "class:pinned-panel-sel" if selected else "class:pinned-queued"
                lines.append((style, f"  ↳ {row}"))

        plural = "s" if len(self._mid_turn_lines) > 1 else ""
        group(
            f"Message{plural} to be sent after the current step",
            self._mid_turn_lines,
        )
        plural = "s" if len(self._queued_lines) > 1 else ""
        group(
            f"Message{plural} queued to run as their own turn"
            if plural
            else "Message queued to run as its own turn",
            self._queued_lines,
        )
        if self._queue_nav and not (self._queued_lines or self._mid_turn_lines):
            lines.append(("class:pinned-queued", "\nNo pending messages."))
        return lines

    def _pending_inputs(self):
        return [*self._mid_turn_lines, *self._queued_lines]

    def _toggle_queue(self):
        if self._confirm_pending or self._pending_dialog is not None:
            return
        if self._queue_nav:
            self._close_queue()
            return
        self._close_review()
        self._nav_mode = False
        rows = self._pending_inputs()
        self._queue_selected = getattr(rows[0], "message_id", None) if rows else None
        self._queue_nav = True
        self._app.layout.focus(self._queue_control)

    def _close_queue(self):
        if getattr(self, "_queue_nav", False):
            self._queue_nav = False
            self._queue_selected = None
            self._app.layout.focus(self._buffer)

    def _move_queue_selection(self, delta):
        rows = self._pending_inputs()
        ids = [getattr(row, "message_id", None) for row in rows]
        if not ids:
            self._queue_selected = None
            return
        index = ids.index(self._queue_selected) if self._queue_selected in ids else -1
        self._queue_selected = ids[max(0, min(len(ids) - 1, index + delta))]

    def _remove_pending_input(self, message_id):
        """Event-loop only: cancel a pending submission, never the current task."""
        if not message_id:
            return False
        for index, row in enumerate(self._queued_lines):
            if getattr(row, "message_id", None) == message_id:
                # Leave a tombstone in asyncio.Queue. Its consumer balances
                # task_done without dispatch/echo, preserving FIFO and join().
                row.cancelled = True
                del self._queued_lines[index]
                self._pending = max(0, self._pending - 1)
                return True
        for index, row in enumerate(self._mid_turn_lines):
            if getattr(row, "message_id", None) == message_id:
                if self._withdraw_mid_turn is None or not self._withdraw_mid_turn(message_id):
                    return False  # the model drain won the race
                del self._mid_turn_lines[index]
                return True
        return False

    def _remove_selected_input(self):
        rows = self._pending_inputs()
        ids = [getattr(row, "message_id", None) for row in rows]
        index = ids.index(self._queue_selected) if self._queue_selected in ids else 0
        try:
            removed = self._remove_pending_input(self._queue_selected)
        except Exception:
            self._notice("Could not confirm removal of this message.")
            return
        if removed:
            rows = self._pending_inputs()
            self._queue_selected = getattr(rows[min(index, len(rows) - 1)], "message_id", None) if rows else None
            self._notice("Removed pending message.")
        else:
            self._notice("This message has already been sent or cannot be removed.")

    def _input_hint(self):
        tab = "complete" if self._buffer.complete_state is not None else "queue for later"
        return f"Enter: send after step · Tab: {tab} · Ctrl+Q: pending messages"

    def _footer_text(self):
        """Styled segments for the persistent footer, sized to the terminal.

        Width comes from the app's own output (not ``shutil``) so a resize is
        picked up on the next repaint. Tolerant: a provider that raises hides the
        footer instead of taking the whole UI down with it.
        """
        if self._footer_provider is None:
            return []
        try:
            width = get_app().output.get_size().columns
        except Exception:
            width = shutil.get_terminal_size((80, 24)).columns
        try:
            return self._footer_provider(max(1, width)) or []
        except Exception:
            return []

    # --- live agents panel ----------------------------------------------------

    _PANEL_MAX_ROWS = 6  # VIEWPORT height — not a cap on the list (see _agent_rows)

    def _panel_showable(self) -> bool:
        """When the agents panel should be visible.

        Shown while ANY agent is still running (finished ones stay listed with a
        ✓ so a multi-agent run reads as "2 done, 1 still going"), or while the
        user is actively navigating it. Hidden once ALL agents have finished —
        the whole panel (incl. the "Ctrl+A: agents" line) disappears, but the runs
        are still there: Ctrl+A re-opens the list (:meth:`_agents_navigable`).
        """
        if self._nav_mode:
            return True
        try:
            rows = self._agents_provider() or []
        except Exception:
            return False
        return any(getattr(r, "status", "") == "running" for r in rows)

    def request_repaint(self) -> None:
        """Force an immediate repaint from a writer thread (activity on_change).

        Tolerant: no-ops if the loop/app is gone or the loop is closed, so a
        sub-agent daemon thread can never crash on a late/shutdown repaint."""
        loop, app = self._loop, self._app
        if loop is None or app is None:
            return
        try:
            loop.call_soon_threadsafe(app.invalidate)
        except RuntimeError:
            pass  # loop closed / mid-teardown

    def _agents_any_running(self) -> bool:
        """True if any hidden agent is still running (gates the global stop-all
        chord so it only fires when there's something to stop)."""
        try:
            return any(
                getattr(r, "status", "") == "running"
                for r in (self._agents_provider() or [])
            )
        except Exception:
            return False

    def _agents_navigable(self) -> bool:
        """True while there is ANY run to navigate — running or long finished.

        Deliberately weaker than :meth:`_panel_showable`: the panel hides itself
        once everything is done (it must not eat rows forever), but every agent
        this session spawned stays in the store, so Ctrl+A brings the list back
        to read a finished agent's report instead of losing it on completion."""
        return bool(self._agent_rows())

    def _agent_rows(self) -> list:
        """ALL retained runs, newest last. Each is the ActivityRun snapshot; the
        UI reads only immutable copied fields.

        The full list is the model the nav cursor indexes — the panel only
        *displays* a `_PANEL_MAX_ROWS` viewport of it (`_panel_window`). Slicing
        here instead made everything older than the last 6 rows unreachable:
        it couldn't be selected, viewed, or stopped, so a still-running early
        agent was invisible with no way to get at it. The memory bound belongs to
        the store (``agent_activity.MAX_RUNS``, which never evicts a running run),
        not to the renderer."""
        try:
            return list(self._agents_provider() or [])
        except Exception:
            return []

    def _glance_rows(self, rows: list) -> list:
        """The rows a LIVE glance shows: this turn's runs plus anything still
        working (``agent_activity.glance_runs``).

        The store keeps the whole session so a finished agent's report stays
        readable, but that made the panel grow with every turn — three turns of
        ``✓`` rows pushed the agents of the turn actually running out of the
        viewport, which is the one thing a glance must show. Only the glance is
        narrowed: nav mode (:meth:`_agent_rows`) still walks every retained run.
        Non-raising — a panel must never take the pinned input down."""
        try:
            return glance_runs(rows, int(self._agents_turn() or 0))
        except Exception:
            return rows

    def _panel_window(self, rows: list) -> int:
        """Index of the first row the viewport shows, remembered in
        ``_panel_offset``.

        Nav mode follows the cursor, so ↑/↓ scrolls through every retained run.
        Otherwise it stays anchored to the newest rows — a viewport that jumped
        to an old row whenever one stayed running would hide exactly the fresh
        activity a glance is for. What the hint then owes the user is that the
        hidden rows EXIST and how many are still running (:meth:`_panel_hint`),
        and Ctrl+A lands the cursor straight on the oldest running one."""
        max_rows = self._PANEL_MAX_ROWS
        total = len(rows)
        if total <= max_rows:
            start = 0
        elif self._nav_mode:
            start = self._panel_offset
            if self._nav_index < start:
                start = self._nav_index
            elif self._nav_index > start + max_rows - 1:
                start = self._nav_index - max_rows + 1
        else:
            start = total - max_rows
        self._panel_offset = max(0, min(start, max(0, total - max_rows)))
        return self._panel_offset

    def _panel_hint(self, rows: list, start: int, shown: int, earlier: int = 0) -> str:
        """The panel's header line: the key hints plus what the panel is leaving
        out — ``+N more`` for what the viewport cuts off (with a running count,
        because an unlisted agent that is still working is the one the user needs
        to know about) and ``+N earlier`` for the previous turns' runs the glance
        scoped out, which is how the user knows Ctrl+A still reaches them."""
        if self._nav_mode:
            hint = "↑↓ select · Enter view · x stop · Ctrl+X Ctrl+K stop all · Esc exit"
        else:
            hint = "Ctrl+A: agents"
        hidden = rows[:start] + rows[start + shown:]
        if hidden:
            if self._nav_mode:  # the cursor position already implies the rest
                return f"{hint} · {self._nav_index + 1}/{len(rows)}"
            running = sum(1 for r in hidden if getattr(r, "status", "") == "running")
            hint += f" · +{len(hidden)} more" + (f" ({running} running)" if running else "")
        return hint + (f" · +{earlier} earlier" if earlier else "")

    def _agents_text(self) -> StyleAndTextTuples:
        """FormattedText for the bottom agents panel: a header hint + one row per
        hidden sub-agent (dot + type + description + tool-count + elapsed),
        highlighting the nav cursor. Painted at 10 Hz, so elapsed advances live.
        Only the `_PANEL_MAX_ROWS` viewport is drawn; ↑/↓ scrolls the rest.

        ONE snapshot feeds both modes: a live glance over this turn's runs
        (:meth:`_glance_rows`, the rest counted as ``+N earlier``), or — in nav
        mode — every retained run, since that is the list the cursor indexes."""
        import time

        all_rows = self._agent_rows()
        if not all_rows and not self._nav_mode:
            return []
        if self._nav_mode:
            # Nav mode browses everything; the cursor indexes THAT list, so it is
            # the only mode whose clamp is meaningful.
            rows, earlier = all_rows, 0
            if self._nav_index >= len(rows):
                self._nav_index = max(0, len(rows) - 1)
        else:
            rows = self._glance_rows(all_rows)
            earlier = max(0, len(all_rows) - len(rows))
            if not rows:  # only earlier turns left → nothing to glance at
                return []
        start = self._panel_window(rows)
        view = rows[start:start + self._PANEL_MAX_ROWS]
        now = time.monotonic()
        out: StyleAndTextTuples = [
            (
                "class:pinned-panel-hint",
                f"{self._panel_hint(rows, start, len(view), earlier)}\n",
            )
        ]
        dot = {"running": "●", "done": "✓", "failed": "✗", "stopped": "✗"}
        # Animated dots for a stop-in-progress row (matches the spinner cadence:
        # 10 Hz tick, dots cycle 0→3 every ~0.3s).
        cancel_dots = "." * ((int(time.time() * 10) // 3) % 4)
        for i, r in enumerate(view):
            status = getattr(r, "status", "?")
            cancelling = hasattr(r, "is_cancelling") and r.is_cancelling()
            glyph = dot.get(status, "○")
            elapsed = turn_view.format_duration(r.elapsed(now)) if hasattr(r, "elapsed") else "0s"
            calls = r.tool_call_count() if hasattr(r, "tool_call_count") else 0
            desc = (getattr(r, "description", "") or "")[:48]
            # A stop that's been requested but not yet completed shows a live
            # "cancelling…" suffix instead of the tool/elapsed counters.
            suffix = (
                f"cancelling{cancel_dots}"
                if cancelling
                else f"{calls} tool{'s' if calls != 1 else ''} · {elapsed}"
            )
            line = (
                f" {glyph} {getattr(r, 'agent_type', '?')}  {desc}"
                f"  ({suffix})"
            )
            # The cursor lives in FULL-list coordinates; the viewport is a slice.
            selected = self._nav_mode and (start + i) == self._nav_index
            cls = "class:pinned-panel-sel" if selected else "class:pinned-panel"
            cursor = "›" if selected else " "
            nl = "" if i == len(view) - 1 else "\n"
            out.append((cls, f"{cursor}{line}{nl}"))
        return out

    # Rows reserved below the input for the completion menu when it's expected.
    _MENU_RESERVE = 8

    def _review_display(self):
        try:
            value = self._review_provider()
            return value if isinstance(value, review_view.ReviewDisplay) else None
        except Exception:
            return None  # optional chrome cannot disable the prompt

    def _review_text(self) -> StyleAndTextTuples:
        display = self._review_open_display if self._review_expanded else self._review_display()
        if display is None:
            return []
        try:
            width = self._app.output.get_size().columns
        except Exception:
            width = shutil.get_terminal_size().columns
        hint = " · Ctrl+O: close" if self._review_expanded else " · Ctrl+O: details"
        if width < 45:
            hint = " · Ctrl+O"
        glyph = "▾" if self._review_expanded else "▸"
        label = review_view.clipped(f" {glyph} {display.label}", max(0, width - len(hint)))
        line = review_view.clipped(label + hint, width)
        return [("class:pinned-review", line, self._review_mouse)]

    def _review_mouse(self, event):
        if event.event_type == MouseEventType.MOUSE_UP and event.button == MouseButton.LEFT:
            self._toggle_review()
            return None
        return NotImplemented

    def _toggle_review(self):
        if self._confirm_pending or self._pending_dialog is not None:
            return
        if self._review_expanded:
            self._close_review()
        else:
            self._open_review()

    def _open_review(self, text=None):
        display = self._review_display()
        if display is None or self._confirm_pending or self._pending_dialog is not None:
            return
        self._close_queue()
        if text is not None:
            display = review_view.ReviewDisplay(
                display.key, "Peer review · details", "", review_view.plain(text),
            )
        self._nav_mode = False
        self._review_open_display = display
        body = "↑/↓ PgUp/PgDn scroll · Esc/Ctrl+O close\n\n" + display.details
        self._review_area.buffer.set_document(Document(body, 0), bypass_readonly=True)
        self._review_expanded = True
        self._app.layout.focus(self._review_area)

    def _close_review(self):
        if not getattr(self, "_review_expanded", False):
            return
        self._review_expanded = False
        self._review_open_display = None
        self._app.layout.focus(self._buffer)

    def _sync_review(self):
        # A context reset must close old details as well as clear the compact row.
        if self._review_expanded:
            current = self._review_display()
            if current is None or self._review_open_display is None or current.key != self._review_open_display.key:
                self._close_review()

    def show_review_details(self, text) -> bool:
        """Worker-thread slash-command entry; opening details never starts a query."""
        if (
            self._loop is None or self._app is None or self._review_display() is None
            or self._confirm_pending or self._pending_dialog is not None
        ):
            return False
        def show():
            self._open_review(text)
            self._app.invalidate()
        try:
            self._loop.call_soon_threadsafe(show)
        except RuntimeError:
            return False
        return True

    def _input_height(self) -> Dimension:
        """Input height: 1 line, growing to reserve ``_MENU_RESERVE`` rows when a
        completion menu is active so it has room even with the input at the
        terminal bottom. Collapses back when there are no completions."""
        if not get_app().is_done and self._buffer.complete_state is not None:
            return Dimension(min=self._MENU_RESERVE)
        return Dimension()

    def _build_app(self) -> Application:
        has_status = Condition(
            lambda: bool(
                self._toolbar_text() or self._pending or self._confirm_prompt
            )
        )

        input_window = Window(
            BufferControl(
                buffer=self._buffer,
                input_processors=[BeforeInput(self._prompt_text)],
            ),
            height=self._input_height,  # reserves menu space (see _input_height)
            wrap_lines=True,
        )
        status_window = ConditionalContainer(
            Window(
                FormattedTextControl(self._status_text),
                height=1,
                style="class:pinned-status",
            ),
            filter=has_status,
        )
        queued_window = ConditionalContainer(
            Window(
                self._queue_control,
                dont_extend_height=True,
                height=Dimension(max=8),
                # A submitted message is usually a sentence, not a fragment: with
                # wrapping off the row was silently cut at the terminal edge, so
                # the user couldn't read back what they had just sent.
                wrap_lines=True,
                style="class:pinned-queued",
            ),
            filter=Condition(
                lambda: self._queue_nav or bool(self._queued_lines or self._mid_turn_lines)
            ),
        )
        input_hint_window = ConditionalContainer(
            Window(FormattedTextControl(self._input_hint), dont_extend_height=True, wrap_lines=True,
                   style="class:pinned-queued"),
            filter=Condition(lambda: self._busy and not (
                self._confirm_pending or self._queue_nav or self._nav_mode or self._review_expanded
            )),
        )
        @lru_cache(maxsize=1)
        def live_blocks(frame):
            # prompt_toolkit queries visibility, sizes and text separately.
            return self._turn_preview()

        def live_text(index):
            thought, answer = live_blocks(get_app().render_counter)
            return thought if index == 0 else ("\n" if thought and answer else "") + answer

        def live_fragments(index):
            # ANSI() understands SGR colors but not OSC 8 hyperlinks. Preserve
            # their visible labels here; native scrollback receives the links.
            text = re.sub(r"\x1b\]8;;[^\x1b]*\x1b\\", "", live_text(index))
            fragments = to_formatted_text(ANSI(text))
            # Follow the latest wrapped line when a turn exceeds the screen.
            fragments.append(("[SetCursorPosition]", ""))
            return fragments

        def live_window(index):
            return ConditionalContainer(
                Window(
                    FormattedTextControl(lambda: live_fragments(index)),
                    dont_extend_height=True, wrap_lines=True,
                ),
                filter=Condition(lambda: bool(live_text(index))),
            )

        blocks = [live_window(0), live_window(1)]

        def live_height():
            # Keep one row of native scrollback above the prompt. Some terminals
            # save a whole-screen erase to history, including the live preview.
            if not any(live_blocks(get_app().render_counter)):
                return Dimension.zero()
            rows, columns = get_app().output.get_size()
            chrome = sum(
                window.preferred_height(columns, rows).preferred
                for window in turn_windows if window is not live_turn
            )
            available = max(1, rows - chrome - 1)
            wanted = sum(block.preferred_height(columns, available).preferred for block in blocks)
            return Dimension.exact(min(wanted, available))

        # When both blocks overflow, HSplit gives each a share of the rows.
        # A long answer can then scroll without displacing all of the reasoning.
        live_turn = HSplit(blocks, height=live_height)
        # Live multi-step checklist, directly above the spinner line: the same
        # rows tick from [ ] to [✓] as the plan runs, which a printed block can't
        # do. One closing block is committed to scrollback when the plan ends.
        steps_window = ConditionalContainer(
            Window(
                FormattedTextControl(lambda: ANSI(self._steps_text())),
                dont_extend_height=True,
                wrap_lines=True,
            ),
            filter=Condition(lambda: bool(self._steps_text())),
        )
        review_window = ConditionalContainer(
            Window(FormattedTextControl(self._review_text), height=1),
            filter=Condition(lambda: self._review_display() is not None),
        )
        review_details = ConditionalContainer(
            self._review_area,
            filter=Condition(lambda: self._review_expanded and self._review_display() is not None),
        )
        # Live "agents" panel pinned BELOW the input: one row per hidden sub-agent.
        # Height-capped (_PANEL_MAX_ROWS + hint) so it can't eat scrollback — with
        # more runs than that the panel SCROLLS (↑/↓ in nav mode) rather than
        # dropping them. Shown while any run is going or the user is navigating.
        agents_window = ConditionalContainer(
            Window(
                FormattedTextControl(self._agents_text),
                dont_extend_height=True,
                height=Dimension(max=self._PANEL_MAX_ROWS + 1),
                style="class:pinned-panel",
            ),
            filter=Condition(self._panel_showable),
        )
        # Persistent footer, always the bottom-most line: what the NEXT turn
        # costs (model, directory, context meter). Replaces the per-turn
        # `[Context: N tokens]` notice, which scrolled away with its own turn.
        footer_window = ConditionalContainer(
            Window(
                FormattedTextControl(self._footer_text),
                height=1,
                style="class:pinned-footer",
            ),
            filter=Condition(lambda: bool(self._footer_text())),
        )

        turn_windows = [
            queued_window, live_turn, steps_window, review_window, review_details, status_window,
            input_window, input_hint_window, agents_window, footer_window,
        ]
        root = FloatContainer(
            content=HSplit(turn_windows),
            floats=[
                Float(
                    xcursor=True,
                    ycursor=True,
                    content=CompletionsMenu(max_height=8, scroll_offset=1),
                ),
            ],
        )

        return Application(
            layout=Layout(root, focused_element=input_window),
            key_bindings=merge_key_bindings(
                [load_key_bindings(), self._make_bindings()]
            ),
            style=_TUI_STYLE,
            full_screen=False,  # pinned at bottom; prints scroll above via patch_stdout
            refresh_interval=0.1,  # ~10 Hz, animates the spinner
            erase_when_done=True,
            before_render=lambda app: self._sync_review(),
            mouse_support=Condition(lambda: self._review_display() is not None),
        )

    def _make_bindings(self) -> KeyBindings:
        kb = KeyBindings()

        queue_submit = Condition(lambda: (
            self._busy and bool(self._buffer.text.strip()) and self._queue is not None
            and not self._confirm_pending and self._pending_dialog is None
            and not self._queue_nav and not self._nav_mode
            and self._app.layout.has_focus(self._buffer)
            and self._buffer.complete_state is None
        ))

        @kb.add("tab", filter=queue_submit, eager=True)
        def _(event) -> None:
            buff = event.current_buffer
            buff.append_to_history()
            self._submit_input(buff.text, queue_only=True)
            buff.reset()

        @kb.add("c-j")
        def _(event) -> None:
            """Ctrl+J inserts a newline (Enter submits)."""
            event.current_buffer.insert_text("\n")

        @kb.add(Keys.BracketedPaste)
        def _(event) -> None:
            """Collapse a LONG paste into a compact placeholder in the input.

            A big paste (a transcript, a file) would otherwise flood the input
            box. If it's long by char or line count, we stash the full text and
            insert a `[Pasted text #N +M lines]` placeholder instead; on submit
            the placeholder is expanded back to the real text for the model
            (:meth:`_expand_pastes`). Short pastes insert verbatim as usual.

            The paste is NORMALIZED first (:func:`_normalize_paste`) — CRLF/CR →
            LF, ANSI/control chars stripped, tabs expanded — so a paste from a
            styled source or with `\\r` line endings (e.g. a table copied from a
            UI) can't corrupt the input, the echo, or the text sent to the model."""
            data = _normalize_paste(event.data or "")
            num_lines = _paste_num_lines(data)
            if len(data) > _PASTE_CHAR_THRESHOLD or num_lines > _PASTE_LINE_THRESHOLD:
                self._paste_counter += 1
                pid = self._paste_counter
                self._pasted[pid] = data
                event.current_buffer.insert_text(_format_paste_ref(pid, num_lines))
            else:
                event.current_buffer.insert_text(data)

        @kb.add("backspace")
        def _(event) -> None:
            """Backspace deletes a paste placeholder as ONE token, not char by char.

            When the text right before the cursor is a `[Pasted text #N …]`
            placeholder, remove the whole thing (and forget its stored content) in
            one keystroke. Otherwise fall back to the normal single-character backspace."""
            buff = event.current_buffer
            before = buff.document.text_before_cursor
            m = _PASTE_REF_AT_END_RE.search(before)
            if m:
                self._pasted.pop(int(m.group(1)), None)
                buff.delete_before_cursor(len(m.group(0)))
            else:
                buff.delete_before_cursor(1)

        # Bare-Esc cancels the in-flight turn — but NOT eager: an eager Esc fires
        # on the ``ESC`` prefix of macOS Option+←/→ (``ESC b`` / ``ESC f``), so
        # word-motion while typing (even a queued message mid-turn) would cancel
        # instead. Non-eager lets prompt_toolkit buffer the prefix, so ``ESC b`` /
        # ``ESC f`` reach the default backward/forward-word bindings and a lone
        # Esc still cancels.
        @kb.add("escape", filter=Condition(lambda: self._busy))
        def _(event) -> None:
            """Esc cancels the in-flight turn (interrupts the worker thread).

            ``_request_cancel`` also fires ``on_cancel`` (the cooperative signal),
            so both Esc and Ctrl+C wake blocking waits — no separate call here."""
            self._request_cancel()

        @kb.add("c-c")
        def _(event) -> None:
            """Ctrl+C: cancel an in-flight turn (first press), force-quit on a
            SECOND press while still busy — the worker may be wedged in a blocking
            tool call the injected KeyboardInterrupt can't reach, and a clean exit
            would hang joining that thread. Else clear a non-empty input; else
            (empty) exit."""
            if self._busy:
                if self._ctrl_c_while_busy:
                    self._force_quit()
                else:
                    # First Ctrl+C on this turn: request cancel and arm force-quit.
                    self._ctrl_c_while_busy = True
                    self._request_cancel()
                    self._notice("(press Ctrl+C again to force-quit)")
            elif event.current_buffer.text:
                event.current_buffer.reset()  # clear the line, don't exit
            else:
                event.app.exit(exception=KeyboardInterrupt)

        @kb.add("c-d")
        def _(event) -> None:
            """Ctrl+D on an empty line ends the session (EOF)."""
            if not event.current_buffer.text:
                event.app.exit(exception=EOFError)

        queue_ok = Condition(lambda: not self._confirm_pending and self._pending_dialog is None)
        queue_open = queue_ok & Condition(lambda: self._queue_nav)

        @kb.add("c-q", eager=True)
        def _(event) -> None:
            self._toggle_queue()

        @kb.add("up", filter=queue_open, eager=True)
        def _(event) -> None:
            self._move_queue_selection(-1)

        @kb.add("down", filter=queue_open, eager=True)
        def _(event) -> None:
            self._move_queue_selection(1)

        @kb.add("delete", filter=queue_open, eager=True)
        @kb.add("backspace", filter=queue_open, eager=True)
        def _(event) -> None:
            self._remove_selected_input()

        @kb.add("escape", filter=queue_open)
        @kb.add("c-c", filter=queue_open, eager=True)
        @kb.add("enter", filter=queue_open, eager=True)
        def _(event) -> None:
            self._close_queue()

        # While a Proceed? prompt is pending, y/n/a answer it (eager, so they win
        # over self-insert and never reach the input buffer).
        confirming = Condition(lambda: self._confirm_pending)

        @kb.add("y", filter=confirming, eager=True)
        @kb.add("Y", filter=confirming, eager=True)
        def _(event) -> None:
            if self._confirm_answer:
                self._confirm_answer("yes")

        @kb.add("n", filter=confirming, eager=True)
        @kb.add("N", filter=confirming, eager=True)
        @kb.add("enter", filter=confirming, eager=True)
        @kb.add("escape", filter=confirming, eager=True)
        def _(event) -> None:
            if self._confirm_answer:
                self._confirm_answer("no")

        @kb.add("e", filter=confirming, eager=True)
        @kb.add("E", filter=confirming, eager=True)
        def _(event) -> None:
            # Only the plan-approval prompt offers "edit"; the y/n/a confirm
            # ignores it (its handler maps unknown answers itself).
            if self._confirm_answer:
                self._confirm_answer("edit")

        @kb.add("a", filter=confirming, eager=True)
        @kb.add("A", filter=confirming, eager=True)
        def _(event) -> None:
            if self._confirm_answer:
                self._confirm_answer("all")

        review_visible = Condition(lambda: self._review_display() is not None)
        review_ok = review_visible & Condition(
            lambda: not self._confirm_pending and self._pending_dialog is None
        )
        review_open = Condition(
            lambda: self._review_expanded and self._app.layout.has_focus(self._review_area)
        ) & review_ok

        @kb.add("c-o", filter=review_visible, eager=True)
        def _(event) -> None:
            self._toggle_review()

        @kb.add("escape", filter=review_open)
        @kb.add("c-c", filter=review_open, eager=True)
        @kb.add("enter", filter=review_open, eager=True)
        def _(event) -> None:
            self._close_review()

        # Pinned (non-full-screen) apps do not enable page navigation by default.
        @kb.add("pagedown", filter=review_open, eager=True)
        @kb.add("space", filter=review_open, eager=True)
        def _(event) -> None:
            scroll_page_down(event)

        @kb.add("pageup", filter=review_open, eager=True)
        def _(event) -> None:
            scroll_page_up(event)

        # --- agents-panel navigation ---------------------------------------
        # Ctrl+A toggles nav-mode, but ONLY when the panel is showable and no
        # confirm/dialog is pending — otherwise it falls through to the default
        # emacs beginning-of-line. Nav keys are gated on _nav_mode + eager so they
        # win over history/menu/self-insert only while navigating.
        nav_toggle_ok = Condition(
            lambda: self._agents_navigable()
            and not self._confirm_pending
            and self._pending_dialog is None
        )
        navigating = Condition(lambda: self._nav_mode and not self._confirm_pending)

        @kb.add("c-a", filter=nav_toggle_ok)
        def _(event) -> None:
            self._close_review()
            self._close_queue()
            self._nav_mode = not self._nav_mode
            if self._nav_mode:
                # Land on the OLDEST still-running agent — the one the tail-
                # anchored viewport may have scrolled out of sight, and the only
                # row with a pending decision (view it / stop it). Else the newest.
                rows = self._agent_rows()
                self._nav_index = next(
                    (
                        i
                        for i, r in enumerate(rows)
                        if getattr(r, "status", "") == "running"
                    ),
                    max(0, len(rows) - 1),
                )

        @kb.add("up", filter=navigating, eager=True)
        def _(event) -> None:
            if self._nav_index > 0:
                self._nav_index -= 1

        @kb.add("down", filter=navigating, eager=True)
        def _(event) -> None:
            self._nav_index += 1  # clamped in _agents_text against the live rows

        @kb.add("escape", filter=navigating, eager=True)
        def _(event) -> None:
            self._nav_mode = False

        @kb.add("enter", filter=navigating, eager=True)
        def _(event) -> None:
            self._open_detail()

        @kb.add("x", filter=navigating, eager=True)
        @kb.add("X", filter=navigating, eager=True)
        def _(event) -> None:
            """Stop the selected agent (foreground or background)."""
            self._stop_selected_agent()

        # Ctrl+X Ctrl+K stops ALL running agents — GLOBAL (not nav-mode gated):
        # fire it from the normal prompt whenever any agent is running, matching
        # the documented chord. Gated only on "there's something to stop" so it
        # falls through to default emacs behavior otherwise.
        stop_all_ok = Condition(
            lambda: self._agents_any_running() and not self._confirm_pending
        )

        @kb.add("c-x", "c-k", filter=stop_all_ok, eager=True)
        def _(event) -> None:
            self._stop_all_agents()

        return kb

    # --- accept / run / worker -----------------------------------------------

    def notify_background_complete(self) -> None:
        """Called (from a background sub-agent's daemon thread) when one finishes.

        Marshals to the event-loop thread and enqueues a delivery-only turn (an
        empty line) so the finished report is auto-surfaced while the user is
        idle. Busy completions are rechecked when dispatch finishes, including
        those arriving after the graph's final drain point."""
        loop = self._loop
        if loop is None or self._queue is None:
            return

        def wake():
            self._background_delivery_needed = True
            self._enqueue_background_delivery()
        loop.call_soon_threadsafe(wake)

    def _enqueue_background_delivery(self) -> None:
        """Event-loop only: coalesce wakeups and give queued user input priority."""
        if not self._background_delivery_needed:
            return
        if self._busy or self._queued_lines or self._pending or self._queue is None:
            return
        # Consume the wakeup, not the report. If dispatch fails before it can
        # drain reports, do not schedule an endless series of empty retries.
        # A new completion can wake us again; a user request always drains them.
        self._background_delivery_needed = False
        if not self._background_pending():
            return
        self._pending += 1
        self._queue.put_nowait("")
        notify.notify("mnemoai · a background agent finished")

    def restore_draft(self, text: str) -> None:
        """Restore unsubmitted text, folding long drafts without losing content."""
        num_lines = _paste_num_lines(text)
        if len(text) > _PASTE_CHAR_THRESHOLD or num_lines > _PASTE_LINE_THRESHOLD:
            self._paste_counter += 1
            self._pasted[self._paste_counter] = text
            text = _format_paste_ref(self._paste_counter, num_lines)
        self._buffer.text = text
        self._buffer.cursor_position = len(text)

    def _expand_pastes(self, text: str, echo: bool = False) -> str:
        """Replace each `[Pasted text #N …]` placeholder with its stored text.

        Splices by match offset in REVERSE so a placeholder-looking string inside
        one paste's content can't be re-expanded, and later offsets stay valid.
        Unknown ids (e.g. a placeholder the user typed by hand) are left as-is.

        ``echo=False`` (the MODEL path) inserts the FULL text verbatim. ``echo=True``
        (the scrollback path) inserts a **capped, gray-dimmed** rendering of the
        paste (:meth:`_echo_paste_body`): a big paste is truncated to head+tail so
        it can't flood scrollback / overrun the pinned repaint — the model still
        receives the full text via the ``echo=False`` call."""
        if not self._pasted:
            return text
        matches = list(_PASTE_REF_RE.finditer(text))
        for m in reversed(matches):
            full = self._pasted.get(int(m.group(1)))
            if full is not None:
                repl = self._echo_paste_body(full) if echo else full
                text = text[: m.start()] + repl + text[m.end():]
        return text

    @staticmethod
    def _echo_paste_body(body: str) -> str:
        """Render a pasted body for the scrollback echo: capped to head+tail with a
        ``… +N lines …`` marker when large, and dimmed **per line** (so a torn
        write can't strand the gray SGR across the block)."""
        lines = body.split("\n")
        head, tail = _ECHO_PASTE_HEAD_LINES, _ECHO_PASTE_TAIL_LINES
        if len(lines) > head + tail + 1:
            hidden = len(lines) - head - tail
            shown = lines[:head] + [f"… +{hidden} lines …"] + lines[-tail:]
        else:
            shown = lines
        # Dim each line independently (reset at each newline) so an interleaved
        # repaint can't leave color state bleeding into later scrollback.
        return "\n".join(f"\033[90m{ln}\033[0m" for ln in shown)

    @staticmethod
    def _print_echo_block(text: str) -> None:
        """Print a (possibly multi-line) scrollback echo safely under the pinned
        UI. ``patch_stdout(raw=True)`` leaves the tty in raw mode (ONLCR off), so a
        bare ``\\n`` line-feeds without a carriage return — a multi-line block then
        staircases and desyncs the pinned renderer's row/column model. Emit CRLF
        line endings and a single trailing newline so each line starts at column 0
        and the block scrolls cleanly as one unit."""
        sys.stdout.write(text.replace("\n", "\r\n") + "\n")
        sys.stdout.flush()

    def _on_accept(self, buff: Buffer) -> bool:
        """Hand the submitted line to the running turn, else queue it (event-loop
        thread). Returns False so prompt_toolkit clears the input.

        A message submitted WHILE a turn runs is usually about that turn ("also
        check the other file", "in Italian"), so the turn gets first refusal: it
        delivers it at its next drain point and answers it without ending. What it
        won't take — because no turn is running, or this one is past its last drain
        point — is QUEUED FIFO and runs as its own turn, which is also where a
        slash command always goes (it is a UI command, not model input).

        Either way the line shows live in the pinned region (:meth:`_queued_text`)
        and is echoed to scrollback only when it is actually handed over, so each
        ``>`` sits above the answer that addresses it.
        """
        return self._submit_input(buff.text)

    def _submit_input(self, text: str, *, queue_only: bool = False) -> bool:
        """Submit once, preserving identity through pastes, delivery and removal."""
        if not text.strip() or self._queue is None:
            return False
        text = PendingInput(text)

        if not queue_only and self._busy and self._send_mid_turn is not None and not text.lstrip().startswith("/"):
            try:
                if self._send_mid_turn(text.with_text(self._expand_pastes(text))):
                    self._mid_turn_lines.append(text)
                    if self._app is not None:
                        self._app.invalidate()
                    return False
            except Exception:
                pass  # any hook failure falls through to FIFO queuing

        self._pending += 1
        self._queued_lines.append(text)
        self._queue.put_nowait(text)
        return False

    def _pop_pending_row(self, rows, text):
        """Match tracked submissions by ID, with a legacy string-hook fallback."""
        ident = getattr(text, "message_id", None)
        for index, row in enumerate(rows):
            if (getattr(row, "message_id", None) == ident if ident is not None
                    else self._expand_pastes(row).strip() == str(text).strip()):
                return rows.pop(index)
        return None

    def notify_mid_turn_delivered(self, texts: list) -> None:
        """The running turn took the pending mid-turn message(s) (worker thread).

        Drops them from the pinned block and echoes each to scrollback, where the
        ``>`` line lands above the model's response to it — the same placement a
        dequeued line gets, so a mid-turn message reads like the message it is
        rather than appearing out of nowhere in the answer.

        Marshalled onto the event loop: the pinned state and ``run_in_terminal``
        both belong to it (the :meth:`notify_background_complete` pattern).
        Submission IDs prevent a delayed callback from removing a newer message
        with identical text, or a row that moved after a withdrawal.
        """
        loop = self._loop
        if loop is None:
            return

        async def _echo(rows: list) -> None:
            for row in rows:
                echoed = self._expand_pastes(row, echo=True)
                try:
                    await run_in_terminal(
                        lambda t=echoed: self._print_echo_block(
                            f"\033[36m>\033[0m {t}"
                        )
                    )
                except Exception:
                    pass

        def _delivered() -> None:
            rows = []
            for text in texts or []:
                row = self._pop_pending_row(self._mid_turn_lines, text)
                rows.append(text if row is None else row)
            if rows:
                loop.create_task(_echo(rows))
            if self._app is not None:
                self._app.invalidate()

        loop.call_soon_threadsafe(_delivered)

    def _requeue_undelivered(self) -> None:
        """Take back what the finished turn never delivered (event-loop thread).

        The turn either folds a mid-turn message in or hands it back — a turn
        cancelled with Esc, or one that died, leaves its pending message here and
        the user's words must not vanish with it. Re-queued FIFO, so it runs as
        its own turn, keeping an undelivered message out of an unrelated later
        turn. Withdrawn submissions are absent from the agent's reclaimed list.
        """
        if self._reclaim_mid_turn is None:
            self._mid_turn_lines.clear()
            return
        try:
            texts = list(self._reclaim_mid_turn() or [])
        except Exception:
            texts = []
        shown = self._mid_turn_lines[:]
        self._mid_turn_lines.clear()
        for text in texts:
            # Prefer the row as typed (pastes still collapsed) — the reclaimed
            # text is the expanded form the turn was offered.
            row = self._pop_pending_row(shown, text)
            line = text if row is None else row
            if not isinstance(line, PendingInput):
                line = PendingInput(line)
            self._pending += 1
            self._queued_lines.append(line)
            if self._queue is not None:
                self._queue.put_nowait(line)

    def run(self) -> None:
        """Run the pinned REPL (sync entry) under ``patch_stdout`` until dispatch
        exits or Ctrl+C/Ctrl+D; re-raises KeyboardInterrupt/EOFError to the caller."""
        import asyncio

        with patch_stdout(raw=True):
            asyncio.run(self._run_async())

    async def _run_async(self) -> None:
        import asyncio

        self._queue = asyncio.Queue()
        # Needed to marshal worker-thread requests (confirmations, dialogs) back
        # onto the UI thread.
        self._loop = asyncio.get_event_loop()
        worker = asyncio.ensure_future(self._worker())
        self._background_delivery_needed = True
        self._enqueue_background_delivery()
        try:
            while True:
                result = await self._app.run_async()
                if result is _RESTART and self._pending_dialog is not None:
                    # App has fully stopped (terminal back to cooked mode): run the
                    # dialog, hand back its result, then rebuild + relaunch.
                    func, box, done = self._pending_dialog
                    self._pending_dialog = None
                    try:
                        box["value"] = await asyncio.to_thread(func)
                    except BaseException as exc:  # surfaced to the worker
                        box["error"] = exc
                    finally:
                        done.set()
                    self._app = self._build_app()
                    continue
                return
        finally:
            worker.cancel()

    def _await_confirm(self, prompt: str, keys: str, echo, default: str = "no") -> str:
        """Block the worker thread on a pinned confirm prompt until a key is set.

        Owns the whole order-sensitive lifecycle shared by :meth:`confirm_ui` and
        :meth:`plan_approval_ui`: build the Event/result, arm the pinned
        prompt+keys and the ``_answer`` callback, marshal the ``echo`` callable to
        scrollback (wrapped in ``run_in_terminal`` on the app loop) + invalidate,
        wait, then tear down the pending state. Returns the key that was pressed
        (or ``default`` if the app/loop is gone before arming).

        The scrollback echo is best-effort and must NEVER gate the prompt:
        ``run_in_terminal`` returns an awaitable that suspends the app and chains
        on any previous in-terminal write, so a stalled/never-awaited earlier one
        could otherwise keep this echo from completing and the pinned prompt from
        painting — leaving the worker blocked on a prompt the user never sees (a
        hard hang: a bare cursor, no ``Proceed?``, and cancel can't reach a thread
        parked in ``Event.wait()``). So the echo is awaited on the app loop with
        its own error trap, and the wait polls the cancel token instead of
        blocking forever: an un-paintable prompt now degrades to the safe default
        (deny) and an Esc/Ctrl+C is honored.
        """
        import threading

        loop = self._loop
        if loop is None:
            return "no"
        done = threading.Event()
        result = {"value": default}

        self._confirm_prompt = prompt
        self._confirm_keys = keys

        def _answer(value: str) -> None:
            result["value"] = value
            self._confirm_prompt = None
            self._confirm_keys = None
            done.set()
            self._app.invalidate()

        self._confirm_answer = _answer
        self._confirm_pending = True

        async def _echo_then_paint() -> None:
            # Await the terminal write (dropping the awaitable makes a failure
            # silent), but never let it stop the prompt from being painted.
            try:
                self._close_review()  # focus returns to the real approval channel
                self._close_queue()
                await run_in_terminal(echo)
            except Exception:
                pass
            finally:
                if self._app is not None:
                    self._app.invalidate()

        loop.call_soon_threadsafe(lambda: loop.create_task(_echo_then_paint()))

        # Ring the terminal: from here the work is stopped until someone answers,
        # and the user is as likely to be elsewhere as during the turn itself.
        notify.notify_waiting()

        # Poll so a cancel (Esc / Ctrl+C) can break out even if the prompt never
        # painted; without this the worker thread is unreachable forever. A
        # cancelled wait always DENIES — never `default`, which is "approve" for
        # plan approval and must not be granted for a prompt nobody answered.
        while not done.wait(0.25):
            if self._cancel_requested():
                result["value"] = "no"
                break
        self._confirm_pending = False
        self._confirm_prompt = None
        self._confirm_keys = None
        self._confirm_answer = None
        if self._app is not None:
            self._app.invalidate()
        return result["value"]

    def _cancel_requested(self) -> bool:
        """True once the user asked to cancel the running turn (Esc / Ctrl+C).

        Lets the blocking confirm wait bail out instead of parking forever when
        the pinned prompt could not be rendered.
        """
        return bool(getattr(self, "_cancelled", False))

    def _notice(self, text: str) -> None:
        """Write a one-line dim notice to scrollback from the UI thread.

        ``run_in_terminal`` returns an awaitable; DROPPING it makes a failed
        terminal write silent (the notice just never appears, and the exception
        surfaces only as an unretrieved-task warning). It also chains on
        ``app._running_in_terminal_f``, so an un-awaited call is the kind of thing
        that can stall a LATER in-terminal write. So await it in a task with its
        own error trap. Best-effort: a notice must never affect control flow.
        """
        async def _write() -> None:
            try:
                await run_in_terminal(lambda: print(f"\033[90m{text}\033[0m"))
            except Exception:
                pass

        loop = getattr(self, "_loop", None)
        if loop is None:
            return
        try:
            loop.create_task(_write())
        except RuntimeError:
            pass  # loop already closing — the notice is not worth raising over

    def confirm_ui(self, header: str, detail: str, category: str) -> str:
        """In-app y/N/a confirmation (from the worker thread).

        ``input()`` can't read while the app owns stdin in raw mode, so this
        shows the prompt in the status region, arms the y/n/a bindings, and blocks
        the worker on an ``Event`` until a key is pressed. Returns yes|no|all.
        """
        if self._app is None or self._loop is None:
            return "no"

        # Echo only the header + detail (the command/content) to scrollback; the
        # options hint lives in the pinned line, so don't duplicate it here.
        return self._await_confirm(
            header,
            "[y = yes · n = no · a = allow all]",
            lambda: print(f"\n\033[93m{header}\033[0m\n  \033[1m{detail}\033[0m"),
        )

    def plan_approval_ui(self, plan: str) -> tuple[str, str]:
        """Present a finished plan and capture the user's decision (worker thread).

        Renders the plan to scrollback, shows a pinned prompt, and blocks on an
        ``Event`` until the user presses y (approve & run) / e (edit in $EDITOR) /
        n (keep planning) — reusing the same confirm-key machinery as
        :meth:`confirm_ui`. On 'e' it drops the app, opens the plan in $EDITOR
        (via :meth:`run_dialog`), then re-prompts with the edited text. Returns
        ``(verdict, plan)`` where verdict is ``"approve"|"keep_planning"`` and
        plan is the (possibly edited) text to use."""
        if self._app is None or self._loop is None:
            return ("approve", plan)

        while True:
            try:
                cols = max(40, min(100, shutil.get_terminal_size().columns - 4))
            except Exception:
                cols = 80
            # Echo only the plan block to scrollback; the actionable prompt +
            # options live in the pinned line (no duplicate hint).
            block = turn_view.render_plan(plan, width=cols)
            verdict = self._await_confirm(
                "▶ Approve this plan?",
                "[y = approve & run · e = edit · n = keep planning]",
                lambda b=block: print(f"\n{b}\n"),
                default="approve",
            )

            if verdict == "edit":
                # Drop the app, edit the plan in $EDITOR, then re-prompt.
                edited = self.run_dialog(lambda p=plan: _edit_plan_in_editor(p))
                if edited is not None:
                    plan = edited
                continue
            # The shared "n"/Esc key maps to "no"; here that means keep planning.
            decision = "keep_planning" if verdict in ("keep_planning", "no") else "approve"
            return (decision, plan)

    def question_ui(
        self, question: str, options: List[str], multiple: bool = False
    ) -> Optional[tuple]:
        """Put a question to the user (worker thread) and return their answer.

        ``None`` is a dismissal; otherwise ``(choice, note)`` — with ``choice``
        None when the user took the "none of these" row, i.e. wants to settle it
        in conversation rather than by picking (see :func:`question_dialog`), and
        a LIST of every ticked row when ``multiple``.

        Runs through :meth:`run_dialog` because a full-screen picker can't be
        nested inside the running pinned app — the same exit → run → relaunch
        path the plan-approval "edit" branch already uses mid-turn.

        The answer is echoed to scrollback from INSIDE the dialog function, i.e.
        while the app is down and the terminal is cooked. That is the one window
        where a plain ``print`` is safe, and it's needed: the picker is
        full-screen, so without the echo the conversation would show a tool call
        whose question and answer left no trace.
        """
        if self._app is None or self._loop is None:
            return None

        # Before the app comes down for the picker: the turn is now waiting on a
        # decision, which is exactly the pause nobody is watching for.
        notify.notify_waiting("mnemoai · a question is waiting")

        def _pick() -> Optional[tuple]:
            reply = question_dialog(question, options, multiple)
            print(f"\n\033[93m? {question}\033[0m")
            if reply is None:
                print("  \033[90m(dismissed)\033[0m")
                return reply
            choice, note = reply
            if not choice:
                print("  \033[90m(none of these — talking it through)\033[0m")
            else:
                # A pick-any answer is several rows: one line each, or the
                # scrollback record would show a list literal for the one thing
                # the user is most likely to read back.
                for pick in [choice] if isinstance(choice, str) else choice:
                    print(f"  \033[1m{pick}\033[0m")
            if note:
                print(f"  \033[90m↳ {note}\033[0m")
            return reply

        return self.run_dialog(_pick)

    def run_dialog(self, func):
        """Run a blocking full-screen dialog command by EXITING the app first.

        A nested full-screen app can't run inside the running one. So (from the
        worker thread) exit the app, run ``func`` in the now-cooked terminal, then
        relaunch the pinned app. Blocks the worker for ``func``'s return value.
        """
        import threading

        if self._app is None or self._loop is None:
            return func()

        done = threading.Event()
        box = {}

        def _stop_app() -> None:
            self._close_review()
            self._pending_dialog = (func, box, done)
            self._app.exit(result=_RESTART)

        self._loop.call_soon_threadsafe(_stop_app)
        done.wait()
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def _stop_selected_agent(self) -> None:
        """Ask the highlighted agent to stop (x). Works for any origin — the
        worker polls its per-run cancel flag and returns cleanly."""
        rows = self._agent_rows()
        if not rows:
            return
        idx = min(self._nav_index, len(rows) - 1)
        run_id = getattr(rows[idx], "run_id", None)
        if run_id is not None:
            self._agents_stop(run_id)

    def _stop_all_agents(self) -> None:
        """Stop every running agent (ctrl+x ctrl+k) AND cancel the turn.

        Stopping *all* agents means stopping the work. For a FOREGROUND spawn
        batch (or orchestrator wave) the main turn is blocked waiting on those
        agents, so it must be cancelled too — otherwise the turn resumes with the
        agents' partial reports and keeps going (the model starts doing the work
        itself). ``_request_cancel`` is a no-op when idle, so for a BACKGROUND
        stop-all (turn already ended) this cleanly stops just the agents."""
        self._agents_stop_all()
        self._request_cancel()

    def _open_detail(self) -> None:
        """Open the selected agent's activity in a full-screen scrollable view.

        Runs ENTIRELY on the UI/event-loop thread (the nav-Enter handler), so it
        must NOT block on run_dialog's ``done.wait()`` (that would deadlock the
        loop that has to process the app exit). Instead it PRE-RENDERS the run to
        a string HERE (on the UI thread — safe for the global-stdout formatter
        since no live stream is concurrent with a key handler), stashes a
        _pending_dialog whose func only DISPLAYS that string, and exits the app
        with _RESTART; the existing _run_async branch runs it and relaunches.
        """
        if self._pending_dialog is not None or self._confirm_pending:
            return
        rows = self._agent_rows()
        if not rows:
            self._nav_mode = False
            return
        idx = min(self._nav_index, len(rows) - 1)
        run_id = getattr(rows[idx], "run_id", None)
        # Re-fetch a fresh frozen copy (the panel row may be a stale snapshot).
        run = self._agents_get(run_id) if run_id is not None else rows[idx]
        if run is None:
            run = rows[idx]
        try:
            from mnemoai.client.ui import turn_view
            body = turn_view.render_agent_detail(run)
        except Exception as e:  # never let a render error wedge the UI
            body = f"(could not render agent activity: {e})"
        self._nav_mode = False  # leave nav-mode; the detail view takes over
        done = __import__("threading").Event()
        self._pending_dialog = (lambda b=body: _run_detail_app(b), {}, done)
        self._app.exit(result=_RESTART)

    async def _worker(self) -> None:
        """Drain the input queue one line at a time, dispatching on a thread."""
        import asyncio

        if self._queue is None:
            raise RuntimeError("Input queue has not started")
        while True:
            line = await self._queue.get()
            if isinstance(line, PendingInput) and line.cancelled:
                self._queue.task_done()
                self._enqueue_background_delivery()
                continue
            self._pending = max(0, self._pending - 1)
            if not line.strip() and not self._background_pending():
                # A queued user turn or /clear may already have consumed/retired
                # the report. A stale wakeup is not an empty user submission.
                self._queue.task_done()
                continue
            # Remove from the live "queued" list — it's about to be committed to
            # scrollback for real, so it shouldn't also show as pending.
            self._pop_pending_row(self._queued_lines, line)
            self._busy = True
            self._cancelled = False
            self._ctrl_c_while_busy = False
            # The live queue kept the COLLAPSED line (compact `[Pasted text …]`).
            # The MODEL gets the FULL expanded paste (echo=False); the SCROLLBACK
            # echo gets a capped, gray, head+tail rendering (echo=True) so a huge
            # paste can't flood scrollback or overrun the pinned-app repaint.
            dispatched = str(self._expand_pastes(line))
            echoed = self._expand_pastes(line, echo=True)
            # Echo NOW (at dispatch, not submit) so a queued line's `>` prints
            # directly above its own answer. An empty line is a delivery-only
            # turn (a background sub-agent finished) — show a marker, not a bare `>`.
            if line.strip():
                await run_in_terminal(
                    lambda t=echoed: self._print_echo_block(f"\033[36m>\033[0m {t}")
                )
            else:
                await run_in_terminal(
                    lambda: print(
                        "\033[90m[↳ a background sub-agent finished]\033[0m"
                    )
                )
            if self._app is not None:
                self._app.invalidate()
            try:
                result = await asyncio.to_thread(self._dispatch_tracked, dispatched)
            finally:
                self._busy = False
                self._worker_tid = None
                # Whatever this turn accepted mid-turn and never delivered (it was
                # cancelled, it failed, or it had no drain point left) comes back
                # here and is re-queued as its own turn — nothing the user typed is
                # dropped, and nothing rides into an unrelated turn.
                self._requeue_undelivered()
                if self._app is not None:
                    self._app.invalidate()
            self._queue.task_done()
            if result is _ExitRepl and self._app is not None:
                self._app.exit()
                return
            self._enqueue_background_delivery()

    def _dispatch_tracked(self, line: str):
        """Run ``dispatch`` on the pool thread, recording its id so Esc can inject
        KeyboardInterrupt into it (client.query turns that into a clean cancel).

        The id is cleared HERE, on the pool thread, the instant the work returns —
        not only in :meth:`_worker`'s ``finally``, which runs on the app loop and
        so only after the future has resolved. In that gap a second Esc still had
        a live target, and the injected exception landed in
        ``concurrent.futures``' own bookkeeping as it published the result: not
        our frame to catch, so the pool logged it as ``Exception in worker``.
        """
        import threading

        self._worker_tid = threading.get_ident()
        try:
            try:
                return self._dispatch(line)
            finally:
                self._worker_tid = None
        except KeyboardInterrupt:
            # Cancellation landed between steps — or in the clear above, an already
            # fired injection arriving late. Swallow either way so the REPL
            # continues (turn abandoned) instead of the exception escaping into the
            # thread pool, which is what printed the traceback.
            return None

    def _request_cancel(self) -> None:
        """Inject KeyboardInterrupt into the busy worker thread (Esc handler).

        ``PyThreadState_SetAsyncExc`` is the only way to interrupt a blocking call
        on another thread. Best-effort, idempotent, no-op when idle.
        """
        import ctypes

        tid = self._worker_tid
        if not self._busy or tid is None or self._cancelled:
            return
        self._cancelled = True
        # Cooperative cancel FIRST: wake any blocking stream/backoff wait instantly
        # (the async KeyboardInterrupt below can't preempt those C-level waits, so
        # on its own a stalled-stream cancel stalls for the whole idle/backoff).
        # Covers both Esc and Ctrl+C, which both route through here.
        if self._on_cancel is not None:
            try:
                self._on_cancel()
            except Exception:
                pass
        self._notice("(cancelling…)")
        ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_long(tid), ctypes.py_object(KeyboardInterrupt)
        )

    def _force_quit(self) -> None:
        """Hard-exit when a cancel is stuck (worker wedged in a blocking call).

        A clean ``app.exit`` would hang: ``asyncio.run`` joins the
        ``asyncio.to_thread`` executor thread on shutdown, and that thread is
        blocked in native code the injected KeyboardInterrupt can't reach.
        ``os._exit`` skips the join and terminates immediately — but it also skips
        prompt_toolkit's terminal teardown, so we must restore the tty to cooked
        mode with echo ourselves, or the shell is left invisible/unresponsive."""
        import os

        self._restore_terminal()
        print("\n\033[90mForce-quit (worker was unresponsive).\033[0m", flush=True)
        os._exit(130)  # 128 + SIGINT

    @staticmethod
    def _restore_terminal() -> None:
        """Put the tty back into a sane cooked+echo state after a hard exit.

        prompt_toolkit's raw-mode teardown normally runs on a clean exit; ``os._exit``
        bypasses it, leaving the terminal in cbreak/no-echo so typed input is
        invisible. ``stty sane`` (or a termios ECHO|ICANON restore) fixes it."""
        try:
            import termios

            fd = sys.stdin.fileno()
            attrs = termios.tcgetattr(fd)
            attrs[3] |= termios.ECHO | termios.ICANON | termios.ISIG  # lflags
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
        except Exception:
            # Fallback: shell out to `stty sane` (covers non-termios edge cases).
            try:
                import subprocess

                subprocess.run(["stty", "sane"], check=False)
            except Exception:
                pass

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def pending(self) -> int:
        """Number of lines submitted but not yet started."""
        return self._pending


def _edit_plan_in_editor(plan: str) -> str:
    """Open ``plan`` in $EDITOR (fallback vi/nano) and return the edited text.

    Run in cooked mode (via ``run_dialog``), so it can drive a full-screen
    editor. On any failure the original plan is returned unchanged."""
    import os
    import subprocess
    import tempfile

    editor = os.environ.get("EDITOR") or os.environ.get("VISUAL") or "vi"
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".md", delete=False, encoding="utf-8"
        ) as f:
            f.write(plan)
            path = f.name
        try:
            subprocess.run([*editor.split(), path], check=False)
            with open(path, encoding="utf-8") as f:
                edited = f.read().strip()
            return edited or plan
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
    except Exception:
        return plan


def confirm_inline(message: str) -> bool:
    """Inline yes/no question, default No (ptk ``confirm`` on a TTY, else
    ``input()``); Ctrl+C/Ctrl+D/EOF are treated as No."""
    if _dialog_is_tty():
        try:
            return confirm(message)
        except (EOFError, KeyboardInterrupt):
            print()
            return False

    try:
        answer = input(f"{message} (y/N): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in ("y", "yes")


# Sentinels: user cancelled the pick dialog (distinct from a valid None value),
# and "the user pressed Delete on the highlighted row" (the caller then confirms
# + deletes + reopens the picker).
_CANCEL = object()
_DELETE = object()


def select_from_list(
    title: str,
    options: List[tuple],
    *,
    cancel_text: str = "Cancel",
    allow_delete: bool = False,
    actions: tuple = (),
) -> Optional[Any]:
    """Pick one value from ``options`` (``[(value, label), …]``) via a full-screen
    menu; returns the chosen value or None. TTY: ↑/↓ move, Enter confirms, Esc
    cancels. Non-TTY: a numbered ``input()`` prompt so pipes/tests never block.

    With ``allow_delete=True`` the dialog gains a **Delete** button; when pressed
    it returns ``(_DELETE, value)`` so the caller can confirm + delete that entry
    and reopen the picker. (Delete is TTY-only; the non-TTY fallback just picks.)
    """
    if not options:
        return None

    if _dialog_is_tty():
        result = _radio_pick(title, options, allow_delete=allow_delete, **({"actions": actions} if actions else {}))
        return None if result is _CANCEL else result

    # Non-TTY fallback: numbered list + input().
    print(f"\n{title}")
    for i, (_, label) in enumerate(options, 1):
        print(f"  {i}) {label}")
    try:
        answer = input("  Select [1, or Enter to cancel]: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    if not answer:
        return None
    try:
        idx = int(answer)
    except ValueError:
        return None
    if not (1 <= idx <= len(options)):
        return None
    return options[idx - 1][0]


def question_dialog(
    question: str, options: List[str], multiple: bool = False
) -> Optional[tuple]:
    """Ask the user a question: pick one of ``options``, add a free-text note, or
    decline every option and say so instead.

    Returns ``None`` for a dismissal, else ``(choice, note)`` with ``choice``
    None when the escape row was taken (see :func:`ask_user.picker_reply`).
    Deliberately NOT built on :func:`select_from_list`, which backs ``/load`` /
    ``--resume`` / the configurator — there the options ARE the whole answer, so
    a note and a "none of these" row would be meaningless. Here they aren't: the
    model guessed the alternatives, and forcing the closest wrong one is the
    failure mode this dialog exists to remove.

    With ``multiple`` the rows are checkboxes and ``choice`` comes back as a LIST
    of every ticked row (:func:`ask_user.picker_reply_many`) — the same three
    outcomes either way.

    Non-TTY it degrades to a numbered ``input()`` prompt (plus one optional note
    line, EOF-tolerant) so pipes and tests never block.
    """
    rows = ask_user.picker_rows(options)

    if _dialog_is_tty():
        if multiple:
            result = _multi_pick(f"? {question}", rows)
            if result is _CANCEL:
                return None
            return ask_user.picker_reply_many(result[0], result[1])
        result = _question_pick(f"? {question}", rows)
        if result is _CANCEL:
            return None
        return ask_user.picker_reply(result[0], result[1])

    print(f"\n? {question}")
    for i, (_, label) in enumerate(rows, 1):
        print(f"  {i}) {label}")
    prompt = (
        "  Select [1,2 · or Enter to dismiss]: " if multiple
        else "  Select [1, or Enter to dismiss]: "
    )
    try:
        answer = input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    # A pick-any question takes a comma-separated list here; an unparseable or
    # out-of-range entry is dropped rather than failing the whole answer, and an
    # answer left with nothing is a dismissal exactly as in the pick-one branch.
    picked = []
    for part in (answer.split(",") if multiple else [answer]):
        try:
            idx = int(part.strip())
        except ValueError:
            continue
        if 1 <= idx <= len(rows) and rows[idx - 1][0] not in picked:
            picked.append(rows[idx - 1][0])
    if not picked:
        return None
    try:
        note = input("  Note (optional, Enter to skip): ")
    except (EOFError, KeyboardInterrupt):
        print()
        note = ""
    if multiple:
        return ask_user.picker_reply_many(picked, note)
    return ask_user.picker_reply(picked[0], note)


def _run_detail_app(ansi_text: str) -> None:
    """Full-screen scrollable viewer for one sub-agent's activity transcript.

    Displays a PRE-RENDERED ANSI string (built on the UI thread by
    :meth:`PinnedPromptReader._open_detail`, so no rendering happens here). ↑/↓
    /PgUp/PgDn scroll; Esc/q/Ctrl+C close. Off-TTY it just prints and returns."""
    if not _dialog_is_tty():
        print(ansi_text)
        return

    from prompt_toolkit.data_structures import Point
    from prompt_toolkit.formatted_text import to_formatted_text
    from prompt_toolkit.layout.controls import UIContent
    from prompt_toolkit.layout.margins import ScrollbarMargin

    # A FormattedTextControl has no cursor, so scroll bindings alone don't move
    # the viewport. We drive the window's vertical_scroll DIRECTLY (via
    # get_vertical_scroll) and pin the reported cursor to the top-of-viewport so
    # prompt_toolkit's keep-cursor-visible pass can't fight it — a single ↓
    # scrolls immediately, no dead zone. A ScrollbarMargin gives a VISIBLE
    # position indicator (the missing feedback that made scroll look broken).
    fragment_lines = [
        to_formatted_text(ANSI(line)) for line in ansi_text.split("\n")
    ]
    total = len(fragment_lines)
    state = {"top": 0}  # index of the first visible line

    def _get_content(width, height):
        return UIContent(
            get_line=lambda i: fragment_lines[i],
            line_count=total,
            cursor_position=Point(x=0, y=state["top"]),  # pin cursor to viewport top
            show_cursor=False,
        )

    control = FormattedTextControl(focusable=True)
    control.create_content = _get_content  # supply our line-addressable content
    body = Window(
        control,
        wrap_lines=False,
        always_hide_cursor=True,
        get_vertical_scroll=lambda w: state["top"],  # WE own the scroll position
        right_margins=[ScrollbarMargin(display_arrows=True)],  # visible indicator
    )
    hint = Window(
        FormattedTextControl(
            ANSI("\033[90m ↑/↓ PgUp/PgDn scroll · g/G top/bottom · Esc/q close\033[0m")
        ),
        height=1,
    )
    kb = KeyBindings()

    def _win() -> int:
        info = body.render_info
        return max(1, info.window_height if info else 20)

    def _max_top() -> int:
        # Last position that still fills the window (don't scroll past the end).
        return max(0, total - _win())

    def _scroll(delta: int) -> None:
        state["top"] = max(0, min(_max_top(), state["top"] + delta))

    @kb.add("up")
    @kb.add("k")
    def _(event) -> None:
        _scroll(-1)

    @kb.add("down")
    @kb.add("j")
    def _(event) -> None:
        _scroll(1)

    @kb.add("pageup")
    @kb.add("c-u")
    def _(event) -> None:
        _scroll(-(_win() - 1))

    @kb.add("pagedown")
    @kb.add("c-d")
    @kb.add("space")
    def _(event) -> None:
        _scroll(_win() - 1)

    @kb.add("home")
    @kb.add("g")
    def _(event) -> None:
        state["top"] = 0

    @kb.add("end")
    @kb.add("G")
    def _(event) -> None:
        state["top"] = _max_top()

    @kb.add("escape")
    @kb.add("q")
    @kb.add("c-c")
    def _(event) -> None:
        get_app().exit()

    app = Application(
        layout=Layout(HSplit([body, hint]), focused_element=body),
        key_bindings=kb,
        mouse_support=True,
        full_screen=True,
    )
    app.run()


def _radio_pick(title: str, options: List[tuple], *, allow_delete: bool = False, actions=()):
    """Full-screen single-pick menu (↑/↓ move, Enter confirms, Esc cancels);
    returns the chosen value or ``_CANCEL``. Enter is bound on the RadioList so it
    confirms the highlighted row directly (no Tab-to-button step).

    With ``allow_delete``, a **Delete** button returns ``(_DELETE, value)`` for the
    highlighted row so the caller can delete it and reopen.

    ``select_on_focus`` is REQUIRED, not cosmetic: a ``RadioList`` tracks the
    highlighted row (``_selected_index``) separately from its committed
    ``current_value``, and only its own enter/space binding commits the two. We
    override enter to confirm the dialog directly (no Tab-to-OK step), so without
    this every arrow key moved the highlight while ``current_value`` stayed on the
    FIRST row — ↓↓Enter silently returned row 1. That made the ``--resume`` and
    ``/load`` pickers open the wrong conversation, and the Delete button delete
    the wrong one.

    It is not sufficient either: ``select_on_focus`` reconciles the two in the
    arrow/number bindings only, so PgDn (or type-to-find) still left
    ``current_value`` behind — the same wrong-conversation bug, reachable by one
    keypress in exactly the long picker paging exists for. Both confirms read
    :func:`highlighted_value` instead, and :func:`commit_paging` keeps the ``(*)``
    marker with the highlight so the screen agrees."""
    radio = RadioList(values=options, select_on_focus=True)

    def _ok() -> None:
        get_app().exit(result=highlighted_value(radio))

    def _cancel() -> None:
        get_app().exit(result=_CANCEL)

    def _delete() -> None:
        get_app().exit(result=(_DELETE, highlighted_value(radio)))

    widget_bindings(radio).add("enter")(lambda event: _ok())
    commit_paging(radio)

    hint = "↑/↓ to move · Enter to confirm · Esc to cancel"
    buttons = [Button(text="OK", handler=_ok)]
    if allow_delete:
        widget_bindings(radio).add("delete")(lambda event: _delete())
        hint += " · Delete to remove"
        buttons.append(Button(text="Delete", handler=_delete))
    buttons.append(Button(text="Cancel", handler=_cancel))
    for action in actions:
        def choose(label=action):
            get_app().exit(result=(label, highlighted_value(radio)))
        buttons.append(Button(text=action, handler=choose))

    dialog = Dialog(
        title=title,
        body=HSplit([Label(text=hint), radio], padding=1),
        buttons=buttons,
        with_background=True,
    )

    kb = KeyBindings()

    @kb.add("escape")
    @kb.add("c-c")
    def _(event) -> None:
        _cancel()

    app = Application(
        layout=Layout(dialog),
        key_bindings=kb,
        mouse_support=False,
        full_screen=True,
    )
    return app.run()


def _question_pick(title: str, rows: List[tuple]):
    """Full-screen pick-one-**plus-a-note** dialog; returns ``(value, note)`` or
    ``_CANCEL``.

    A one-line note field sits under the rows. Enter confirms from EITHER side —
    the row list or the note — so writing something down stays optional and
    nobody has to Tab out to submit. ``Dialog`` already binds Tab/Shift-Tab to
    move focus, and the highlighted row is read the same way as in
    :func:`_radio_pick` (``select_on_focus`` plus :func:`highlighted_value`, since
    the highlight and the committed value are not the same thing).
    """
    radio = RadioList(values=rows, select_on_focus=True)

    def _ok() -> None:
        get_app().exit(result=(highlighted_value(radio), note.text))

    def _cancel() -> None:
        get_app().exit(result=_CANCEL)

    note = TextArea(
        multiline=False,
        prompt="note ▸ ",
        accept_handler=lambda _buf: _ok() or True,
    )
    widget_bindings(radio).add("enter")(lambda event: _ok())
    commit_paging(radio)

    dialog = Dialog(
        title=title,
        body=HSplit(
            [
                Label(
                    text="↑/↓ to choose · Tab for a note · Enter to confirm · "
                    "Esc to dismiss"
                ),
                radio,
                note,
            ],
            padding=1,
        ),
        buttons=[Button(text="OK", handler=_ok), Button(text="Cancel", handler=_cancel)],
        with_background=True,
    )

    kb = KeyBindings()

    @kb.add("escape")
    @kb.add("c-c")
    def _(event) -> None:
        _cancel()

    app = Application(
        layout=Layout(dialog),
        key_bindings=kb,
        mouse_support=False,
        full_screen=True,
    )
    return app.run()


def _multi_pick(title: str, rows: List[tuple]):
    """Full-screen pick-**any**-plus-a-note dialog; returns ``(values, note)`` or
    ``_CANCEL``.

    The :func:`_question_pick` twin for a question with more than one answer, and
    deliberately NOT built on the same widget: a ``CheckboxList`` keeps its answer
    in ``current_values``, which its own Space binding maintains — so unlike the
    radio list there is no highlight/commit gap to reconcile, and the two helpers
    that close it are exactly wrong here. ``select_on_focus`` would tick every row
    the highlight passes over (the multi-select branch of ``_handle_enter``
    TOGGLES), and :func:`commit_paging` would move a committed value that doesn't
    exist. Our Enter override shadows only ``enter``, so the widget's own ``" "``
    binding still toggles the highlighted row.
    """
    check = CheckboxList(values=rows)

    def _ok() -> None:
        get_app().exit(result=(list(check.current_values), note.text))

    def _cancel() -> None:
        get_app().exit(result=_CANCEL)

    note = TextArea(
        multiline=False,
        prompt="note ▸ ",
        accept_handler=lambda _buf: _ok() or True,
    )
    widget_bindings(check).add("enter")(lambda event: _ok())

    dialog = Dialog(
        title=title,
        body=HSplit(
            [
                Label(
                    text="↑/↓ to move · Space to tick · Tab for a note · "
                    "Enter to confirm · Esc to dismiss"
                ),
                check,
                note,
            ],
            padding=1,
        ),
        buttons=[Button(text="OK", handler=_ok), Button(text="Cancel", handler=_cancel)],
        with_background=True,
    )

    kb = KeyBindings()

    @kb.add("escape")
    @kb.add("c-c")
    def _(event) -> None:
        _cancel()

    app = Application(
        layout=Layout(dialog),
        key_bindings=kb,
        mouse_support=False,
        full_screen=True,
    )
    return app.run()


def confirm_dialog(title: str, *, yes_text: str = "Yes", no_text: str = "No") -> bool:
    """Full-screen Yes/No confirmation dialog; returns True only on Yes.

    TTY-only styling to match :func:`select_from_list` (used e.g. by the ``/load``
    Delete flow). Esc / Ctrl+C / No all return False. Off-TTY, degrades to a
    ``y/N`` ``input()`` prompt so pipes/tests never block."""
    if not _dialog_is_tty():
        try:
            return input(f"  {title} [y/N]: ").strip().lower() in ("y", "yes")
        except (EOFError, KeyboardInterrupt):
            print()
            return False

    def _yes() -> None:
        get_app().exit(result=True)

    def _no() -> None:
        get_app().exit(result=False)

    dialog = Dialog(
        title="Confirm",
        body=Label(text=title),
        buttons=[Button(text=yes_text, handler=_yes), Button(text=no_text, handler=_no)],
        with_background=True,
    )
    kb = KeyBindings()

    @kb.add("escape")
    @kb.add("c-c")
    def _(event) -> None:
        _no()

    app = Application(
        layout=Layout(dialog), key_bindings=kb, mouse_support=False, full_screen=True
    )
    return bool(app.run())
