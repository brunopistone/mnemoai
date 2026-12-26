"""Run an explicitly configured stdin/stdout formatter before publishing an edit."""

import difflib
import os
import selectors
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from mnemoai.server import tool_state
from mnemoai.utils.config import config

from .file_encoding import decode_to_lf, encode_from_lf


def format_edit(target: str, data: bytes):
    mappings = config.get("FORMATTERS", {}) or {}
    if not isinstance(mappings, dict):
        raise ValueError("FORMATTERS must map file extensions to argument lists")
    argv = mappings.get(Path(target).suffix.lower())
    if argv is None:
        return data, None
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(arg, str) and arg for arg in argv)
    ):
        raise ValueError("A formatter must be a nonempty list of command arguments")
    text, shape = decode_to_lf(data)
    if "\0" in text:
        raise ValueError("Formatter input is not a text file")
    args = [arg.replace("{filename}", os.path.basename(target)) for arg in argv]
    with tempfile.TemporaryFile() as source, selectors.DefaultSelector() as selector:
        source.write(text.encode("utf-8"))
        source.seek(0)
        proc = subprocess.Popen(
            args,
            stdin=source,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=os.path.dirname(target),
            start_new_session=True,
        )
        assert proc.stdout is not None and proc.stderr is not None
        output, detail = bytearray(), bytearray()
        deadline = time.monotonic() + 30
        try:
            selector.register(proc.stdout, selectors.EVENT_READ)
            selector.register(proc.stderr, selectors.EVENT_READ)
            while selector.get_map() or proc.poll() is None:
                tool_state.check_cancelled()
                if time.monotonic() >= deadline:
                    raise ValueError("Formatter timed out")
                for key, _ in selector.select(0.05):
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(key.fd)
                    elif key.fileobj is proc.stdout:
                        output.extend(chunk)
                        if len(output) > max(16 * 1024 * 1024, len(data) * 4):
                            raise ValueError("Formatter output exceeds the size limit")
                    elif len(detail) < 2048:
                        detail.extend(chunk[: 2048 - len(detail)])
            if proc.wait():
                message = "".join(
                    c for c in detail.decode(errors="replace") if c.isprintable()
                )
                raise ValueError(
                    f"Formatter failed (exit {proc.returncode}): {message}"
                )
        finally:
            if proc.poll() is None or selector.get_map():
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.stdout.close()
            proc.stderr.close()
            proc.wait()
    final = output.decode("utf-8-sig").replace("\r\n", "\n")
    if "\0" in final:
        raise ValueError("Formatter returned binary output")
    return encode_from_lf(final, shape), args[0]


def formatted_result(target, before, after, formatter):
    if max(len(before or b""), len(after)) > 1024 * 1024:
        return {
            "formatter": formatter,
            "changed": before != after,
            "final_diff": "[File exceeds the inline diff limit. Use /diff.]",
        }
    try:
        before_text = decode_to_lf(before)[0] if before is not None else ""
    except UnicodeDecodeError:
        before_text = "[Original file was binary]"
    after_text = decode_to_lf(after)[0]
    diff = difflib.unified_diff(
        before_text.splitlines(),
        after_text.splitlines(),
        fromfile=target,
        tofile=target,
        lineterm="",
    )
    lines = []
    used = 0
    for line in diff:
        if len(line) + used > 4096:
            lines.append(line[: max(0, 4096 - used)] + "\n[diff truncated]")
            break
        lines.append(line)
        used += len(line) + 1
    return {
        "formatter": formatter,
        "changed": before != after,
        "final_diff": "\n".join(lines),
    }
