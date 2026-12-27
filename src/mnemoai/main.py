"""Main entry point for the LangGraph chat application."""

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

# Only LIGHTWEIGHT modules at top level. The heavy LLM/agent stack
# (LangGraphClient/ChatInterface → langchain-core → transformers, multi-second)
# is imported INSIDE main() so the startup spinner can animate during that cost
# instead of the terminal sitting frozen. configurator/console/paths/
# startup_loader are all dependency-free — and `client.ui.screen` is too (stdlib
# only; `client/__init__` resolves LangGraphClient lazily, so this costs nothing).
from mnemoai.client.sessions import restart_state
from mnemoai.client.ui import screen
from mnemoai.utils.configurator import config_exists, run_first_run_setup
from mnemoai.utils.console import print_error
from mnemoai.utils.logger import enable_file_logging
from mnemoai.utils.paths import seed_example_files
from mnemoai.utils.startup_loader import StartupLoader

# Global client reference for cleanup (typed loosely to avoid a heavy top import).
_client: Optional[Any] = None


def main(
    verbose: bool = False,
    resume: Optional[str] = None,
    auto: bool = False,
    restart_path: Optional[str] = None,
) -> None:
    """Initialize the application and start the chat loop.

    Args:
        verbose: Enable verbose mode to show thinking process
        resume: Resume a previous session from THIS directory — a session id (or
            file path) to restore directly, ``"latest"`` for the most recent, or
            ``"pick"`` to choose from a list.
        auto: Start with auto-approve at its widest tier, as ``/auto all`` does.

    Returns:
        None
    """
    global _client
    _client = None
    # Scroll the previous output away before startup or recovery diagnostics.
    # Unlike /clear, this keeps the previous output in terminal scrollback.
    screen.fresh()
    handoff = None
    if restart_path:
        try:
            handoff = restart_state.read(restart_path)
        except Exception as error:
            print_error(
                f"Could not read restart state: {error}. Choose a session to recover."
            )
            resume = "pick"

    loader = StartupLoader().start("Loading libraries")
    try:
        # Heavy imports (the multi-second cost) happen here, under the spinner.
        from mnemoai.client.client import LangGraphClient
        from mnemoai.client.ui.chat_interface import ChatInterface

        loader.set_phase("Initializing memory")
        _client = LangGraphClient(verbose=verbose)

        loader.set_phase("Connecting model and built-in tools")
        _client.start(verbose)

        if auto:
            # Through the same setter `/auto` uses (which also drops plan mode):
            # a launch flag must not become a second way into the tier, or the
            # two can disagree. Nothing else is needed for the badge — the input
            # line reads the mode off the client on every repaint.
            _client.set_auto_approve_mode("all")

        chat_interface = ChatInterface(_client)
    except BaseException:
        _shutdown_client(_client)
        if restart_path:
            print_error(
                f"Conversation handoff retained at {restart_path}. "
                f"Retry from this directory with: {restart_state.recovery_command(restart_path)}"
            )
        raise
    finally:
        # Clear the spinner line before the welcome banner prints (or on error).
        loader.stop()

    # Resume AFTER the spinner stops: the picker is interactive and replaying a
    # transcript prints to scrollback, neither of which can run under it.
    try:
        resumed = False
        if handoff is not None and restart_path is not None:
            chat_interface.show_welcome()
            try:
                continued = _client.restore_after_restart(handoff)
            except Exception as error:
                print_error(
                    f"Could not restore the conversation: {error}. "
                    f"The handoff is retained at {restart_path}."
                )
                outcome = _resume_session(_client, "pick", chat_interface)
                if outcome != "resumed":
                    return
            else:
                chat_interface._restart_draft = handoff["draft"]
                try:
                    Path(restart_path).unlink()
                except OSError:
                    pass  # restoration succeeded; do not undo it over cleanup
                if continued:
                    print(
                        "\n\033[90m• Conversation continued with the updated configuration.\033[0m"
                    )
            resumed = True
        elif resume:
            outcome = _resume_session(_client, resume, chat_interface)
            if outcome == "exit" or (restart_path and outcome != "resumed"):
                return
            resumed = outcome == "resumed"

        # On a resume the banner was already printed before the transcript, so the
        # restored conversation ends up directly above the prompt.
        chat_interface.run_chat_loop(welcome=not resumed)
    finally:
        # A launch nobody typed into leaves a turn-less transcript; drop it so
        # empty files don't accumulate until they age out.
        _discard_empty_session(_client)
        _shutdown_client(_client)


def _shutdown_client(client: Any) -> None:
    """Close pending and connected servers on exit, including the resume picker."""
    finish = getattr(client, "finish_memory_learning", None)
    if callable(finish):
        finish()
    agent = getattr(client, "agent", None)
    journal = getattr(agent, "__dict__", {}).get("_durable_task")
    if journal is not None and not journal.owner.closed:
        journal.stop("paused")
    lease = getattr(client, "__dict__", {}).get("_session_lease")
    if lease is not None:
        lease.close()
    shutdown = getattr(getattr(client, "mcp_client", None), "shutdown", None)
    if shutdown is not None:
        try:
            shutdown()
        except Exception:
            pass


def _discard_empty_session(client: Any) -> None:
    """Drop this run's session file if nothing was ever asked (best-effort)."""
    log = getattr(getattr(client, "agent", None), "session_log", None)
    if log is None:
        return
    try:
        log.discard_if_empty()
    except Exception:  # noqa: BLE001 — cleanup must never mask a real exit
        pass


def _format_session_label(entry: dict) -> str:
    """One picker row: how long ago, turn count, and the name or opening prompt.

    A ``/rename`` title wins over the prompt preview when there is one — that is
    the entire point of naming a session. A ``/branch`` fork is tagged, because it
    INHERITS its parent's opening prompt — so the preview alone renders a branch
    and the conversation it came from as two identical rows.
    """
    import time

    age = max(0, int(time.time() - entry.get("modified", 0)))
    if age < 3600:
        when = f"{age // 60}m ago"
    elif age < 86400:
        when = f"{age // 3600}h ago"
    else:
        when = f"{age // 86400}d ago"
    # Size the row by the whole RESTORABLE conversation, not just the turns typed
    # in this file: a resumed session inherits its history, so `turns` reported the
    # longest conversation in the list as "1 turn".
    count = entry.get("exchanges") or entry.get("turns", 0)
    forked = entry.get("branched_from") or {}
    if forked.get("through_turn"):
        tag = f" (branch @ turn {forked['through_turn']})"
    elif entry.get("resumed_from"):
        tag = " (continued)"
    else:
        tag = ""
    title = (entry.get("label") or "").strip() or entry.get("preview", "")
    return f"{when:>8}  {count:>3} turn{'s' if count != 1 else ''}  {title}{tag}"


def _pick_session(
    sessions: list[dict], *, current_path: Optional[Path] = None
) -> Optional[dict]:
    from prompt_toolkit.shortcuts import input_dialog

    from mnemoai.client.sessions.session_log import (
        archive_session,
        delete_session,
        list_sessions,
    )
    from mnemoai.client.ui.tui import _DELETE, confirm_dialog, select_from_list

    archived = bool(sessions and sessions[0].get("archived"))
    search = ""
    while sessions:
        rows = {s["path"]: s for s in sessions}
        choice = select_from_list(
            ("Archived sessions" if archived else "Resume a session in this directory")
            + (f" — {search}" if search else ""),
            [
                (
                    path,
                    _format_session_label(row)
                    + (" (current)" if Path(path) == current_path else ""),
                )
                for path, row in rows.items()
            ],
            allow_delete=True,
            actions=(
                "Search",
                "Restore" if archived else "Archive",
                "Active" if archived else "Archived",
            ),
        )
        if not isinstance(choice, tuple):
            return rows.get(choice)
        action, path = choice
        if path not in rows:
            return None
        row = rows[path]
        history = row["delete_files"]
        count = len(history)
        title = row["label"] or row["preview"]
        if action == "Search":
            value = input_dialog(
                title="Search session titles and opening prompts",
                text="Search (blank to show all)",
                default=search,
            ).run()
            if value is None:
                continue
            found = list_sessions(
                limit=None,
                include_delete_plan=True,
                archived=archived,
                search=value.strip(),
            )
            if found:
                search, sessions = value.strip(), found
            else:
                print("No matching sessions.")
            continue
        if action in ("Active", "Archived"):
            found = list_sessions(
                limit=None, include_delete_plan=True, archived=action == "Archived"
            )
            if found:
                archived, search, sessions = action == "Archived", "", found
            else:
                print(f"No {action.lower()} sessions.")
            continue
        if action in ("Archive", "Restore"):
            try:
                archive_session(history, action == "Archive")
            except (OSError, ValueError) as exc:
                print_error(str(exc))
        elif (
            action is _DELETE
            and current_path is not None
            and any(file.path == current_path for file in history)
        ):
            print(
                "This is the open conversation. Switch to another chat before deleting it."
            )
            continue
        elif action is _DELETE and confirm_dialog(
            f"Permanently delete this conversation?\n\n{title}\n"
            f"Session {row['session_id']}\n\n"
            f"This removes {count} session transcript{'s' if count != 1 else ''}."
        ):
            try:
                delete_session(history)
            except (OSError, ValueError) as exc:
                print_error(f"Could not finish deleting the conversation. {exc}")
        sessions = list_sessions(
            include_delete_plan=True,
            archived=archived,
            search=search,
            limit=None,
        )
        if not sessions:
            search = ""
            sessions = list_sessions(
                limit=None, include_delete_plan=True, archived=archived
            )
        if not sessions:
            archived = not archived
            sessions = list_sessions(
                limit=None, include_delete_plan=True, archived=archived
            )

    print("No sessions left to resume in this directory.")
    return None


def _resume_session(
    client: Any, resume: str, chat_interface: Any = None, *, in_chat: bool = False
) -> str:
    """Restore a previous session from this directory into the running client.

    ``resume`` is ``"pick"`` (choose from a list), ``"latest"`` (most recent), or
    a session id / file path.

    Return ``"resumed"`` after replay, ``"fresh"`` when the picker is dismissed
    or empty, and ``"exit"`` for a failed lookup or restore. A startup picker
    leaves a new chat ready. An in-chat picker leaves the current chat in place
    until the selected transcript has been read and decoded.
    """
    from mnemoai.client.sessions.session_log import list_sessions, session_lease
    from mnemoai.client.ui import turn_view

    sessions = (
        list_sessions(limit=None, include_delete_plan=True)
        if resume == "pick"
        else list_sessions()
    )
    if not sessions and resume == "pick":
        sessions = list_sessions(limit=None, include_delete_plan=True, archived=True)
    if not sessions and resume not in ("pick", "latest"):
        sessions = list_sessions(limit=1, archived=None)
    if not sessions:
        print_error("No previous sessions found for this directory.")
        if resume == "pick" and not in_chat:
            from mnemoai.client.tasks.durable_task import offer_recovery

            offer_recovery(client)
        return "fresh" if resume in ("pick", "latest") else "exit"

    target = None
    if resume == "latest":
        target = sessions[0]
    elif resume == "pick":
        current_log = (
            getattr(getattr(client, "agent", None), "session_log", None)
            if in_chat
            else None
        )
        current_path = getattr(current_log, "path", None)
        target = _pick_session(sessions, current_path=current_path)
        if target is None:
            return "fresh"
        if current_path == Path(target["path"]):
            print("This conversation is already open.")
            return "resumed"
    else:
        # An explicit id (or a path) — match the id, then fall back to a suffix
        # match so a partial/abbreviated id still resolves. Resolved against ALL
        # sessions, including links the menu collapses away: naming an id asks for
        # that exact point in a resume chain, so hiding a row from the picker must
        # not make it unreachable.
        candidates = list_sessions(limit=None, collapse_chains=False, archived=None)
        target = next(
            (s for s in candidates if resume in (s["session_id"], s["path"])), None
        ) or next((s for s in candidates if s["session_id"].endswith(resume)), None)
        if target is None:
            print_error(f"No session matching '{resume}' in this directory.")
            return "exit"

    # Banner FIRST, then the transcript: the restored conversation must end up
    # directly above the prompt (reading top-to-bottom: logo → your past
    # conversation → prompt), not scrolled off above the logo.
    if chat_interface is not None:
        chat_interface.show_welcome()

    if target and session_lease(target["path"], probe=True):
        print(
            "This conversation is open in another terminal. Resuming creates a separate continuation."
        )
    restored = (
        client.resume_session(target["path"], new_conversation=True)
        if in_chat
        else client.resume_session(target["path"])
    )
    if restored:
        # Full id, not a prefix: `--resume <id>` matches by suffix, so this line is
        # also how you copy the id of the session you're now in.
        print(turn_view.render_session_notice(f"resumed  {target['session_id']}"))
        from mnemoai.client.tasks.durable_task import offer_recovery

        offer_recovery(client, target["session_id"])
        return "resumed"
    print_error("Could not restore the selected session.")
    return "exit"


def cli() -> None:
    """Console-script entry point (used by the ``mnemoai`` command).

    Parses CLI args and starts the app. Kept zero-arg so it can be referenced
    as ``main:cli`` in pyproject's [project.scripts].
    """
    if sys.argv[1:2] in (["exec"], ["review"]):
        from mnemoai.client.batch import cli as batch_cli

        raise SystemExit(batch_cli(sys.argv[1], sys.argv[2:]))

    parser = argparse.ArgumentParser(
        prog="mnemoai",
        description="Mnemo AI — local agentic AI assistant",
        epilog="Subcommands: exec (scripts), review (Git branch), eval (provider checks), review-eval (labelled review comparison). Use COMMAND --help.",
    )
    parser.add_argument(
        "--no-verbose",
        action="store_true",
        help="Disable verbose mode (hide thinking process)",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Start with auto-approve on (same as /auto all): file writes, memory "
        "updates and shell commands run without asking, for this session only",
    )
    # `--resume` with no value opens the picker; `--resume <id>` restores that
    # session directly. Scoped to the current directory either way.
    parser.add_argument(
        "--resume",
        nargs="?",
        const="pick",
        metavar="SESSION_ID",
        help="Resume a previous session from this directory "
        "(no value: choose from a list, or press Esc to start a new chat)",
    )
    parser.add_argument(
        "--continue",
        dest="continue_latest",
        action="store_true",
        help="Resume the most recent session from this directory (no prompt)",
    )
    parser.add_argument(restart_state.FLAG, help=argparse.SUPPRESS)
    args = parser.parse_args()

    # Before anything can fail: from here on a traceback goes to
    # ~/.mnemoai/logs/mnemoai.log and the terminal gets one line.
    enable_file_logging()

    seed_example_files()

    if not config_exists() and sys.stdin.isatty():
        if run_first_run_setup() is not None:
            from mnemoai.utils.config import config

            config.reload()
        elif not config_exists():
            # Setup was declined/cancelled and there's still no config to run
            # with — exit cleanly rather than crashing deep in client init.
            print_error("No config available. Exiting.")
            return

    # Default is verbose=True, unless --no-verbose is specified
    verbose = not args.no_verbose
    # --continue is the non-interactive form of --resume (most recent session);
    # an explicit --resume value wins if both are given.
    resume = args.resume or ("latest" if args.continue_latest else None)
    if args.restart_state:
        main(
            verbose=verbose, resume=resume, auto=False, restart_path=args.restart_state
        )
    else:
        main(verbose=verbose, resume=resume, auto=args.auto)


if __name__ == "__main__":
    cli()
