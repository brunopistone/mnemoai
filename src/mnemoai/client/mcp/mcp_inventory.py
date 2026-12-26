"""Local name hints for optional connectors. Only a live handshake supplies tools."""

import hashlib
import json
import re

from mnemoai.utils.atomic_write import atomic_write_json
from mnemoai.utils.file_lock import file_lock
from mnemoai.utils.paths import profile_dir


def descriptor_path(name, definition):
    digest = hashlib.sha256(
        json.dumps([name, definition], sort_keys=True).encode()
    ).hexdigest()
    return profile_dir() / "mcp-catalog" / (digest + ".json")


def read(path):
    if not path:
        return None
    try:
        if path.stat().st_size > 512_000:
            return None
        rows = json.loads(path.read_text())
        if isinstance(rows, list) and all(isinstance(v, str) for v in rows):
            return rows
    except (ValueError, OSError):
        pass
    return None


def publish(path, tools):
    if path:
        try:
            atomic_write_json(str(path), [tool.name for tool in tools][:4096])
        except OSError:
            pass


def task_handles(identity, *, update=None):
    """Keep accepted task IDs across restarts, scoped to this project and connector."""
    if identity is None:
        return {}
    from mnemoai.client.tasks.durable_task import directory

    path = directory() / "mcp" / identity.name
    with file_lock(path.with_suffix(".lock")):
        try:
            handles = json.loads(path.read_text())
        except FileNotFoundError:
            handles = {}
        if update:
            ident, status = update
            handles.pop(ident, None)
            handles[ident] = status
            handles = dict(list(handles.items())[-100:])
            atomic_write_json(str(path), handles)
        return handles


def qualified(server, tool):
    # Length-prefix the server to separate otherwise ambiguous pairs such as
    # ('a__b', 'c') and ('a', 'b__c'). Most connectors retain readable names.
    value = f"mcp_{len(server)}_{server}__{tool}"
    if len(value) <= 64 and re.fullmatch(r"[A-Za-z0-9_-]+", value):
        return value
    short = re.sub(r"[^A-Za-z0-9_-]", "_", value)
    return short[:53] + "_" + hashlib.sha256(value.encode()).hexdigest()[:10]
