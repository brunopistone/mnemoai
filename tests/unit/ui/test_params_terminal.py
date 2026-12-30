"""Exercise both chat limits through the real terminal picker and restart."""

import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import pytest
import yaml


@pytest.mark.skipif(shutil.which("tmux") is None, reason="requires tmux")
def test_reply_and_window_shortcuts_in_the_pinned_terminal(tmp_path):
    root = Path(__file__).resolve().parents[3]
    path = tmp_path / "config.yaml"
    settings = yaml.safe_load(
        (root / "src/mnemoai/utils/config.yaml.example").read_text()
    )
    settings.update({k: False for k in settings if k.startswith("ENABLE_")})
    settings["MODEL_ID"] = {"TYPE": "ollama", "NAME": "params-test"}
    settings.pop("VISION_MODEL_ID", None)
    settings.pop("RAG", None)
    path.write_text(yaml.safe_dump(settings))
    env = dict(
        os.environ,
        MNEMOAI_HOME=str(tmp_path / "app"),
        MNEMOAI_CONFIG=str(path),
        PYTHONPATH=str(root / "src"),
        TERM="xterm-256color",
        PROMPT_TOOLKIT_NO_CPR="1",
        AWS_EC2_METADATA_DISABLED="true",
    )
    tmux = ["tmux", "-L", "mnemo-params-" + uuid4().hex, "-f", os.devnull]

    def run(*args):
        return subprocess.check_output([*tmux, *args], env=env, text=True, timeout=8)

    def wait_for(label):
        deadline = time.monotonic() + 35
        while True:
            screen = run("capture-pane", "-t", "chat", "-p", "-J")
            if label in screen:
                return screen
            if time.monotonic() >= deadline:
                pytest.fail(f"Waiting for {label!r}. Last screen:\n{screen}")
            time.sleep(0.1)

    def open_params():
        run("send-keys", "-t", "chat", "-l", "/params")
        run("send-keys", "-t", "chat", "Enter")
        wait_for("Maximum output per reply")

    try:
        run(
            "new-session",
            "-d",
            "-s",
            "chat",
            "-c",
            str(tmp_path),
            "-x",
            "116",
            "-y",
            "36",
            shlex.join([sys.executable, "-m", "mnemoai.main"]),
        )
        wait_for("params-test")
        open_params()
        run("send-keys", "-t", "chat", "Down", "Enter")
        wait_for("MAX_TOKENS")
        run("send-keys", "-t", "chat", "-l", "2048")
        run("send-keys", "-t", "chat", "Enter")
        wait_for("New inference parameters applied")
        assert yaml.safe_load(path.read_text())["MODEL_ID"]["MAX_TOKENS"] == 2048
        open_params()
        run("send-keys", "-t", "chat", "Down", "Down", "Enter")
        wait_for("Max context window")
        run("send-keys", "-t", "chat", "C-a", "C-k", "32768", "Enter")
        wait_for("Restarting to apply")
        wait_for("params-test")
        # The new process must be interactive and read both settings.
        open_params()
        screen = wait_for("Conversation window (Chat) · 32768")
        assert "Maximum output per reply (Chat) · 2048" in screen
        run("send-keys", "-t", "chat", "Escape")
        assert yaml.safe_load(path.read_text())["MAX_CONVERSATION_TOKENS"] == 32768
    finally:
        subprocess.run([*tmux, "kill-server"], env=env, capture_output=True, timeout=8)
