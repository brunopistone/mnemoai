"""Explicit batch workspace-write shell. Never fall back to an unsandboxed shell."""

import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run(root, command, *, timeout=30):
    root = Path(root).resolve()
    if root in (Path("/"), Path.home()) or not root.is_dir():
        raise PermissionError("Choose a project directory for workspace writes")
    env = {"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C"}
    with tempfile.TemporaryDirectory(prefix="mnemoai-shell-") as scratch:
        if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file():
            quote = lambda p: json.dumps(str(p), ensure_ascii=False)
            temp = Path(scratch).resolve()
            env.update(HOME=str(temp), TMPDIR=str(temp))
            system = ["/usr", "/bin", "/sbin", "/System", "/Library/Apple"]
            reads = " ".join(f"(subpath {quote(p)})" for p in [*system, root, temp])
            policy = (
                f'(version 1)(deny default)(import "system.sb")(deny network*)'
                f"(deny file-write*)(allow process-exec)(allow process-fork)"
                f"(allow sysctl-read)(allow file-read-metadata)(allow file-read* {reads})"
                f'(allow file-read* file-write* (literal "/dev/null"))'
                f"(allow file-write* (subpath {quote(root)}) (subpath {quote(temp)}))"
                '(deny file-write* (regex #"/[.]git(/|$)"))'
            )
            argv = ["/usr/bin/sandbox-exec", "-p", policy, "/bin/sh", "-c", command]
        elif sys.platform.startswith("linux") and (bwrap := shutil.which("bwrap")):
            env.update(HOME="/tmp", TMPDIR="/tmp")
            argv = [bwrap, "--unshare-all", "--die-with-parent", "--new-session"]
            for path in ("/usr", "/bin", "/sbin", "/lib", "/lib64"):
                if os.path.exists(path):
                    argv += ["--ro-bind", path, path]
            argv += [
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--bind",
                str(root),
                "/work",
                "--chdir",
                "/work",
            ]
            if (root / ".git").exists():
                argv += ["--ro-bind", str(root / ".git"), "/work/.git"]
            argv += ["--", "/bin/sh", "-c", command]
        else:
            raise PermissionError(
                "OS sandbox unavailable (requires macOS sandbox-exec or Linux bubblewrap)"
            )
        proc = subprocess.Popen(
            argv,
            env=env,
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        assert proc.stdout is not None  # created with stdout=PIPE
        output = bytearray()
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                deadline = time.monotonic() + max(1, min(int(timeout), 120))
                while len(output) <= 65536:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise TimeoutError("Sandboxed command timed out")
                    chunk = os.read(proc.stdout.fileno(), 4096)
                    if not chunk:
                        proc.wait(timeout=max(0.01, deadline - time.monotonic()))
                        break
                    output.extend(chunk)
            if len(output) > 65536:
                raise ValueError("Sandboxed command exceeded its output limit")
            return json.dumps(
                {
                    "exit_code": proc.returncode,
                    "output": output.decode(errors="replace"),
                }
            )
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.stdout.close()
            proc.wait()
