"""Bounded foreground output capture and byte-range reads for the active session."""

import atexit
import hashlib
import os
import re
import selectors
import shutil
import signal
import tempfile
import threading
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

from mnemoai.server import tool_state
from mnemoai.utils.config import config
from mnemoai.utils.file_lock import file_lock
from mnemoai.utils.paths import instance_id, profile_dir

_STREAM_LIMIT = 8 * 1024 * 1024
_STORE_LIMIT = 64 * 1024 * 1024
_RANGE_LIMIT = 32 * 1024
_AGE = 7 * 86400


_temp_root = None
_temp_lock = threading.Lock()


def _directory():
    state = tool_state.current()
    project = state.initial_cwd if state else os.getcwd()
    session = (state.output_session if state else None) or instance_id()
    identity = hashlib.sha256(
        os.fsencode(os.path.realpath(project)) + b"\0" + session.encode()
    ).hexdigest()
    try:
        persistent = int(config.get("SESSION_MAX_AGE_DAYS", 30)) > 0
    except (ValueError, TypeError):
        persistent = True
    if not persistent:
        global _temp_root
        with _temp_lock:
            if _temp_root is None:
                _temp_root = tempfile.mkdtemp(prefix="mnemoai-shell-")
                atexit.register(shutil.rmtree, _temp_root, ignore_errors=True)
            return Path(_temp_root) / identity
    return profile_dir() / "shell-output" / identity


def _retain(directory, streams):
    root = directory.parent
    ident = uuid.uuid4().hex
    with file_lock(root / ".lock"):
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        groups = {}
        for path in root.glob("*/*.log"):
            groups.setdefault((path.parent, path.name.partition(".")[0]), []).append(
                path
            )
        needed = sum(stream.tell() for stream in streams.values())
        entries = sorted(
            (
                min(p.stat().st_mtime for p in paths),
                sum(p.stat().st_size for p in paths),
                paths,
            )
            for paths in groups.values()
        )
        total = sum(size for _, size, _ in entries)
        for modified, size, paths in entries:
            if modified >= time.time() - _AGE and total + needed <= _STORE_LIMIT:
                break
            for path in paths:
                path.unlink()
            total -= size
        created = []
        try:
            for name, stream in streams.items():
                stream.seek(0)
                path = directory / f"{ident}.{name}.log"
                with os.fdopen(
                    os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
                ) as target:
                    created.append(path)
                    shutil.copyfileobj(stream, target)
        except BaseException:
            for path in created:
                path.unlink(missing_ok=True)
            raise
    return ident


def read_output(output_id: str, stream: str, offset: int, limit: int):
    if not re.fullmatch("[0-9a-f]{32}", output_id) or stream not in {
        "stdout",
        "stderr",
    }:
        raise ValueError("Choose a valid output ID and stdout or stderr")
    if offset < 0 or not 1 <= limit <= _RANGE_LIMIT:
        raise ValueError(
            f"Use a nonnegative byte offset and a limit of 1–{_RANGE_LIMIT} bytes"
        )
    path = _directory() / f"{output_id}.{stream}.log"
    try:
        with path.open("rb") as source:
            if os.fstat(source.fileno()).st_mtime < time.time() - _AGE:
                raise FileNotFoundError()
            source.seek(offset)
            data = source.read(limit)
            more = bool(source.read(1))
    except FileNotFoundError:
        raise ValueError("Output expired or unavailable in this session") from None
    return {
        "stream": stream,
        "offset": offset,
        "text": data.decode(errors="replace"),
        "next_offset": offset + len(data) if more else None,
    }


def capture(proc, timeout, preview_chars, truncate):
    """Drain both pipes even after the retention quota is reached."""
    directory = _directory()
    sizes = {"stdout": 0, "stderr": 0}
    tails = {name: bytearray() for name in sizes}
    expired = False
    deadline = time.monotonic() + timeout
    with ExitStack() as stack:
        files = {
            name: stack.enter_context(
                tempfile.SpooledTemporaryFile(max_size=128 * 1024)
            )
            for name in sizes
        }
        selector = stack.enter_context(selectors.DefaultSelector())
        for name in sizes:
            pipe = stack.enter_context(getattr(proc, name))
            selector.register(pipe, selectors.EVENT_READ, name)
        try:
            while selector.get_map() or proc.poll() is None:
                tool_state.check_cancelled()
                if time.monotonic() >= deadline:
                    if expired:
                        break
                    stop(proc)
                    expired = True
                    deadline = time.monotonic() + 1
                for key, _ in selector.select(0.05):
                    data = os.read(key.fd, 65536)
                    if not data:
                        selector.unregister(key.fd)
                        continue
                    name = key.data
                    room = max(0, _STREAM_LIMIT - sizes[name])
                    files[name].write(data[:room])
                    sizes[name] += len(data)
                    tails[name].extend(data)
                    del tails[name][: -4 * preview_chars]
            proc.wait()
        except BaseException:
            stop(proc)
            proc.wait()
            raise
        result = {}
        clipped = False
        for name, file in files.items():
            file.seek(0)
            head = file.read(4 * preview_chars + 1)
            text = head.decode(errors="replace")
            if sizes[name] > len(head):
                marker = (
                    f"\n\n... [output truncated: {sizes[name]} bytes total] ...\n\n"
                )
                keep = (preview_chars - len(marker)) // 2
                tail = tails[name].decode(errors="replace")
                excerpt = text[:keep] + marker + tail[-keep:]
                clipped = True
            else:
                excerpt = truncate(text.replace("\r\n", "\n").replace("\r", "\n"))
                clipped |= len(text.replace("\r\n", "\n")) > preview_chars
            result[name] = excerpt
            file.seek(0, 2)
        if clipped:
            if any(size > _STREAM_LIMIT for size in sizes.values()):
                result["retention_truncated"] = True
            result.update(
                bytes=sizes, retained_bytes={k: f.tell() for k, f in files.items()}
            )
            try:
                result["output_id"] = _retain(directory, files)
                result["read_with"] = (
                    "read_shell_output(output_id, stream, offset, limit)"
                )
            except OSError:
                result["retention_error"] = "Full output could not be saved"
        return result, expired


def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
