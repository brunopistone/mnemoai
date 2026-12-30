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

pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="requires tmux")


@pytest.fixture
def terminal_chat(tmp_path):
    root = Path(__file__).resolve().parents[3]
    path = tmp_path / "config.yaml"
    settings = yaml.safe_load(
        (root / "src/mnemoai/utils/config.yaml.example").read_text()
    )
    settings.update({k: False for k in settings if k.startswith("ENABLE_")})
    settings["MODEL_ID"] = {
        "TYPE": "ollama",
        "NAME": "params-test",
        "HOST": "127.0.0.1",
        "PORT": 9,
    }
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

    def wait_for(label, *, absent=None):
        deadline = time.monotonic() + 35
        while True:
            screen = run("capture-pane", "-t", "chat", "-p", "-J")
            if label in screen and (absent is None or absent not in screen):
                return screen
            if time.monotonic() >= deadline:
                pytest.fail(f"Waiting for {label!r}. Last screen:\n{screen}")
            time.sleep(0.1)

    def keys(*keystrokes):
        run("send-keys", "-t", "chat", *keystrokes)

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
        yield path, keys, wait_for
    finally:
        subprocess.run([*tmux, "kill-server"], env=env, capture_output=True, timeout=8)


def test_reply_and_window_shortcuts_in_the_pinned_terminal(terminal_chat):
    path, keys, wait_for = terminal_chat
    keys("/params", "Enter")
    wait_for("Which model's parameters")
    keys("Down", "Enter")
    wait_for("MAX_TOKENS")
    keys("C-a", "C-k", "2048", "Enter")
    wait_for("New inference parameters applied")
    assert yaml.safe_load(path.read_text())["MODEL_ID"]["MAX_TOKENS"] == 2048
    keys("/params", "Enter")
    wait_for("Which model's parameters")
    keys("Down", "Down", "Enter")
    wait_for("Max context window")
    keys("C-a", "C-k", "32768", "Enter")
    wait_for("Restarting to apply")
    wait_for("params-test · ollama", absent="Restarting to apply")
    keys("/params", "Enter")
    screen = wait_for("Conversation window (Chat) · 32768")
    assert "Maximum output per reply (Chat) · 2048" in screen
    keys("Escape")
    assert yaml.safe_load(path.read_text())["MAX_CONVERSATION_TOKENS"] == 32768


def test_models_and_full_chat_params_edit_both_limits_in_the_terminal(terminal_chat):
    path, keys, wait_for = terminal_chat
    keys("/models", "Enter")
    wait_for("Which model to change?")
    keys("Enter")
    for title in ("Provider type", "Model name", "Ollama host", "Ollama port"):
        wait_for(title)
        keys("Enter")
    wait_for("MAX_TOKENS")
    keys("C-a", "C-k", "4096", "Enter")
    assert "65536" in wait_for("MAX_CONVERSATION_TOKENS")
    keys("C-a", "C-k", "131072", "Enter")
    wait_for("NUM_BATCH")
    keys("Enter")
    wait_for("Restarting to apply")
    wait_for("params-test · ollama", absent="Restarting to apply")
    saved = yaml.safe_load(path.read_text())
    assert (saved["MODEL_ID"]["MAX_TOKENS"], saved["MAX_CONVERSATION_TOKENS"]) == (
        4096,
        131072,
    )

    keys("/params", "Enter")
    wait_for("Which model's parameters")
    keys("Enter")
    assert "4096" in wait_for("MAX_TOKENS")
    keys("C-a", "C-k", "none", "Enter")
    assert "131072" in wait_for("MAX_CONVERSATION_TOKENS")
    keys("C-a", "C-k", "32768", "Enter")
    # Follow the same Ollama sampling and reasoning screens a user sees.
    for title in (
        "TEMPERATURE",
        "TOP_P",
        "TOP_K",
        "NUM_BATCH",
        "PRESENCE_PENALTY",
        "FREQUENCY_PENALTY",
        "REPETITION_PENALTY",
        "STOP",
        "REASONING_EFFORT",
    ):
        wait_for(title)
        keys("Enter")
    wait_for("Restarting to apply")
    wait_for("params-test · ollama", absent="Restarting to apply")
    keys("/params show", "Enter")
    screen = wait_for("MAX_CONVERSATION_TOKENS  32768")
    assert "MAX_TOKENS  (provider default)" in screen
    saved = yaml.safe_load(path.read_text())
    assert "MAX_TOKENS" not in saved["MODEL_ID"]
    assert saved["DOC_MAX_TOKENS"] == 8192


def test_clear_legacy_vision_effort_in_the_terminal(terminal_chat):
    path, keys, wait_for = terminal_chat
    settings = yaml.safe_load(path.read_text())
    chat = settings["MODEL_ID"]
    chat["REASONING_EFFORT"] = "high"
    settings["VISION_MODEL_ID"] = {**chat, "REASONING_EFFORT": "medium"}
    path.write_text(yaml.safe_dump(settings))

    keys("/params", "Enter")
    wait_for("Vision model")
    keys("Down", "Down", "Down", "Enter")
    for title in ("TEMPERATURE", "TOP_P", "TOP_K", "MAX_TOKENS", "NUM_BATCH", "STOP"):
        wait_for(title)
        keys("Enter")
    # The fixture has no live server. Old configs can still clear a copied
    # value offline, and the next image request will consult the actual server.
    wait_for("Automatic for vision (provider default)")
    keys("Up", "Up", "Enter")
    wait_for("Restart MnemoAI to apply them to the vision/embedding controllers")
    saved = yaml.safe_load(path.read_text())
    assert "REASONING_EFFORT" not in saved["VISION_MODEL_ID"]
    assert saved["MODEL_ID"]["REASONING_EFFORT"] == "high"
