"""User-invoked workspace navigation, inspection, and isolated Git worktrees."""

import os
import re
import subprocess
import sys
from pathlib import Path

from mnemoai.client.reviews import review_evidence


def source_view(location):
    match = re.fullmatch(r"(.+?)(?::([1-9][0-9]*))?", location.strip())
    if not match:
        raise ValueError("Usage: /open PATH[:LINE]")
    root = Path.cwd().resolve()
    path = (root / match[1]).absolute()
    if (
        path.resolve() != path
        or not path.is_relative_to(root)
        or review_evidence.private_path(path)
    ):
        raise ValueError("Choose a regular source file inside this project")
    if not path.is_file() or path.stat().st_size > 2_000_000:
        raise ValueError("Choose a text file under 2 MB")
    lines = path.read_text().splitlines()
    line = int(match[2] or 1)
    if line > max(1, len(lines)):
        raise ValueError("Line is past the end of the file")
    return "\n".join(
        f"{'>' if n == line else ' '} {n:5}  {text}"
        for n, text in enumerate(lines, 1)
        if line - 12 <= n <= line + 24
    )


def diff_pane(chat, diff):
    import shutil

    if not sys.stdin.isatty() or shutil.get_terminal_size().columns < 100:
        print(diff)
        return
    from prompt_toolkit.application import Application
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import Layout
    from prompt_toolkit.layout.containers import VSplit
    from prompt_toolkit.widgets import Frame, TextArea

    strip = re.compile(r"\x1b\[[0-9;]*m").sub
    left = TextArea(text=strip("", chat[-24000:]), read_only=True, scrollbar=True)
    right = TextArea(text=strip("", diff[:64000]), read_only=True, scrollbar=True)
    kb = KeyBindings()

    @kb.add("escape")
    @kb.add("c-c")
    def close(event):
        event.app.exit()

    @kb.add("tab")
    def focus(event):
        event.app.layout.focus_previous()

    Application(
        layout=Layout(
            VSplit([Frame(left, title="Conversation"), Frame(right, title="Changes")]),
            focused_element=right,
        ),
        key_bindings=kb,
        full_screen=True,
    ).run()


def worktree(arguments):
    root = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], text=True, timeout=10
        ).strip()
    ).resolve()
    git = ["git", "-c", "core.hooksPath=/dev/null", "-C", str(root)]
    if arguments in ("", "list"):
        return subprocess.check_output(
            [*git, "worktree", "list"], text=True, timeout=10
        )
    action, _, name = arguments.partition(" ")
    if action != "create" or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
        raise ValueError("Usage: /worktree list or /worktree create NAME")
    target = root.parent / (root.name + "-" + name)
    if os.path.lexists(target):
        raise ValueError("Destination already exists")
    subprocess.run(
        [*git, "worktree", "add", "-b", "mnemoai/" + name, str(target), "HEAD"],
        check=True,
        timeout=120,
        stdin=subprocess.DEVNULL,
    )
    return f"Created {target}. Launch MnemoAI there to edit this branch."
