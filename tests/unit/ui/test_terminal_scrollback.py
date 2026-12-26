"""Exercise native terminal scrollback using a paced local model stream."""

import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]


@pytest.mark.skipif(
    shutil.which("tmux") is None, reason="terminal scrollback test requires tmux"
)
def test_answer_survives_scroll_and_resize_before_and_after_completion(tmp_path):
    start_answer = threading.Event()
    finish_line = threading.Event()
    release_tail = threading.Event()
    labels = [f"SCROLL-{i:02d}" for i in range(45)]

    class Stream(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(delta, finish=None):
                event = {
                    "id": "fixture",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": body["model"],
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                self.wfile.flush()

            send({"role": "assistant", "reasoning_content": "EARLY-SUMMARY"})
            start_answer.wait(40)
            send({"content": "START-OF-ANSWER"})
            finish_line.wait(40)
            send({"content": "\n\n- Pro\n  - FAST-ITEM\n- Contro\n  - SLOW-ITEM\n\n"})
            for label in labels:
                send({"content": label + "\n"})
            release_tail.wait(40)
            send({"reasoning_content": "LATE-SUMMARY"})
            send({"content": "FINAL-LINE"})
            send({}, "stop")
            self.wfile.write(b"data: [DONE]\n\n")

    # The isolated tmux server keeps its socket in the system socket directory.
    # Long pytest tmp_path names can exceed the UNIX socket path limit on macOS.
    tmux = ["tmux", "-L", "mnemoai-test-" + uuid4().hex, "-f", os.devnull]
    env = dict(
        os.environ,
        TERM="xterm-256color",
        PROMPT_TOOLKIT_NO_CPR="1",
        MNEMOAI_HOME=str(tmp_path / "app"),
        MNEMOAI_CONFIG=str(tmp_path / "config.yaml"),
        MNEMOAI_PROMPTS=str(REPO / "src/mnemoai/utils/prompts.yaml"),
        PYTHONPATH=str(REPO / "src"),
        AWS_EC2_METADATA_DISABLED="true",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
    )

    def run(*args):
        return subprocess.check_output([*tmux, *args], env=env, text=True, timeout=8)

    def screen_when(ready):
        deadline = time.monotonic() + 35
        while True:
            screen = run("capture-pane", "-t", "chat", "-p", "-J", "-S", "-300")
            if ready(screen):
                return screen
            if time.monotonic() >= deadline:
                pytest.fail(
                    f"Timed out waiting for the terminal state. Last screen:\n{screen}"
                )
            time.sleep(0.1)

    with ThreadingHTTPServer(("127.0.0.1", 0), Stream) as server:
        model = {
            "TYPE": "litellm",
            "NAME": "openai/scroll-test",
            "API_KEY": "fixture",
            "API_BASE": f"http://127.0.0.1:{server.server_port}/v1",
            "STREAM": True,
        }
        settings = yaml.safe_load(
            (REPO / "src/mnemoai/utils/config.yaml.example").read_text()
        )
        settings.update({key: False for key in settings if key.startswith("ENABLE_")})
        settings["MODEL_ID"] = model
        (tmp_path / "config.yaml").write_text(yaml.safe_dump(settings))
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            run(
                "new-session",
                "-d",
                "-s",
                "chat",
                "-c",
                str(tmp_path),
                "-x",
                "105",
                "-y",
                "18",
                shlex.join([sys.executable, "-m", "mnemoai.main"]),
            )
            screen_when(lambda s: "scroll-test" in s and ">" in s)
            run("send-keys", "-t", "chat", "-l", "Show the test output.")
            run("send-keys", "-t", "chat", "Enter")
            screen_when(lambda s: "EARLY-SUMMARY" in s)
            start_answer.set()
            partial = screen_when(lambda s: "START-OF-ANSWER" in s)
            assert partial.index("EARLY-SUMMARY") < partial.index("START-OF-ANSWER")
            assert "Responding…" not in partial
            finish_line.set()
            before = screen_when(lambda s: labels[-2] in s)
            assert (
                before.index("EARLY-SUMMARY")
                < before.index("START-OF-ANSWER")
                < before.index(labels[-2])
            )
            assert "FINAL-LINE" not in before

            run("resize-window", "-t", "chat", "-x", "74", "-y", "16")
            release_tail.set()
            final = screen_when(lambda s: "FINAL-LINE" in s and "done in" in s)
            markers = [
                "EARLY-SUMMARY",
                "START-OF-ANSWER",
                "FAST-ITEM",
                "SLOW-ITEM",
                *labels,
                "FINAL-LINE",
            ]
            assert all(final.count(marker) == 1 for marker in markers)
            assert [final.index(marker) for marker in markers] == sorted(
                final.index(marker) for marker in markers
            )
            assert "LATE-SUMMARY" not in final
        finally:
            start_answer.set()
            finish_line.set()
            release_tail.set()
            subprocess.run(
                [*tmux, "kill-server"], env=env, capture_output=True, timeout=8
            )
            server.shutdown()
            worker.join(timeout=5)
