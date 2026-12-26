"""Loader for external MCP servers declared in ``~/.mnemoai/mcp.json``.

mnemoai always runs its own built-in MCP server (the one under
``server/server.py``). On top of that, users can declare *additional* stdio MCP
servers in an ``mcp.json`` file using the same ``mcpServers`` schema as Claude
Code / Claude Desktop / kiro:

    {
      "mcpServers": {
        "brave-search": {
          "command": "npx",
          "args": ["-y", "@modelcontextprotocol/server-brave-search"],
          "env": {"BRAVE_API_KEY": "..."},
          "disabled": false
        }
      }
    }

This module reads that file and turns each enabled entry into a named
``StdioServerParameters``. It is intentionally tolerant: a missing file yields
no servers, and a malformed file or a bad individual entry is reported (red)
and skipped rather than crashing startup — one broken server must not block the
app.
"""

import json
import os
from pathlib import Path
from typing import List, NamedTuple, Optional

from mcp import StdioServerParameters

from mnemoai.client.mcp.remote_mcp import RemoteServer
from mnemoai.utils.console import print_error
from mnemoai.utils.logger import logger
from mnemoai.utils.paths import legacy_mcp_config_path, mcp_config_path


class ExternalServer(NamedTuple):
    """A named external MCP server to launch as a stdio subprocess."""

    name: str
    params: StdioServerParameters | RemoteServer
    permissions: tuple = ()
    descriptor: Path | None = None
    default_permission: str = "allow"
    file_transfers: tuple = ()


def _parse_entry(name: str, entry: dict) -> Optional[ExternalServer]:
    """Turn one ``mcpServers`` entry into an ExternalServer, or None if invalid.

    ``command`` is required; ``args`` (list) and ``env`` (dict) are optional.
    The entry's ``env`` is merged over the current process environment so the
    child inherits PATH etc. and overrides only the keys it specifies.
    """
    if not isinstance(entry, dict):
        print_error(f"MCP server '{name}': entry must be an object; skipping.")
        return None

    rules = entry.get("permissions", [])
    default = entry.get("default_permission", "ask" if "url" in entry else "allow")
    transfers = entry.get("file_transfers", [])
    if (
        default not in ("ask", "deny", "allow")
        or not isinstance(transfers, list)
        or not all(isinstance(pattern, str) and pattern for pattern in transfers)
    ):
        print_error(f"MCP server '{name}': invalid permission settings; skipping.")
        return None
    from mnemoai.client.mcp.mcp_inventory import descriptor_path

    descriptor = descriptor_path(name, entry)
    if not isinstance(rules, list) or any(
        not isinstance(rule, dict)
        or not isinstance(rule.get("tool"), str)
        or rule.get("decision") not in ("deny", "ask", "allow")
        or not isinstance(rule.get("arguments", {}), dict)
        or not all(isinstance(v, str) for v in rule.get("arguments", {}).values())
        for rule in rules
    ):
        print_error(f"MCP server '{name}': invalid tool permission rule; skipping.")
        return None
    if "url" in entry:
        try:
            if "command" in entry:
                raise ValueError("Specify url or command")
            return ExternalServer(
                name,
                RemoteServer.parse(entry),
                tuple(rules),
                descriptor,
                default,
                tuple(transfers),
            )
        except (TypeError, ValueError, KeyError):
            print_error(
                f"MCP server '{name}': invalid HTTP or OAuth configuration; skipping."
            )
            return None
    command = entry.get("command")
    if not command or not isinstance(command, str):
        print_error(f"MCP server '{name}': missing/invalid 'command'; skipping.")
        return None

    args = entry.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        print_error(f"MCP server '{name}': 'args' must be a list of strings; skipping.")
        return None

    env_overrides = entry.get("env", {})
    if not isinstance(env_overrides, dict):
        print_error(f"MCP server '{name}': 'env' must be an object; skipping.")
        return None

    env = os.environ.copy()
    # JSON values may be non-strings (e.g. numbers); StdioServerParameters env
    # must be str->str, so coerce.
    env.update({str(k): str(v) for k, v in env_overrides.items()})

    return ExternalServer(
        name=name,
        params=StdioServerParameters(command=command, args=args, env=env),
        permissions=tuple(rules),
        descriptor=descriptor,
        default_permission=default,
        file_transfers=tuple(transfers),
    )


def effective_path() -> Path:
    primary = mcp_config_path()
    legacy = legacy_mcp_config_path()
    return legacy if not primary.is_file() and legacy.is_file() else primary


def add_server(name: str, entry: dict) -> ExternalServer:
    import re

    from mnemoai.utils.atomic_write import atomic_write_json
    from mnemoai.utils.file_lock import file_lock

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name):
        raise ValueError(
            "Use 1–64 letters, digits, dots, underscores or hyphens for the server name"
        )
    server = _parse_entry(name, entry)
    if server is None:
        raise ValueError("Invalid MCP configuration")
    path = effective_path()
    with file_lock(path.with_suffix(".lock")):
        doc = json.loads(path.read_text()) if path.exists() else {}
        if not isinstance(doc, dict) or not isinstance(
            doc.setdefault("mcpServers", {}), dict
        ):
            raise ValueError("Invalid mcpServers object")
        if name in doc["mcpServers"]:
            raise ValueError("An entry with this name already exists")
        doc["mcpServers"][name] = entry
        atomic_write_json(str(path), doc)
    return server


def load_external_servers(path: Optional[Path] = None) -> List[ExternalServer]:
    """Load enabled external MCP servers from ``mcp.json``.

    Args:
        path: Override the config path (defaults to ``mcp/mcp.json`` in the app
            home, falling back to the legacy ``mcp.json`` at the home root).

    Returns:
        One ExternalServer per enabled, valid entry. Empty when the file is
        absent, empty, unreadable, or has no valid entries. Entries with
        ``"disabled": true`` are skipped silently.
    """
    if path is not None:
        cfg_path = path
    else:
        cfg_path = mcp_config_path()
        if not cfg_path.is_file():
            # Fall back to the pre-subfolder location for older installs.
            cfg_path = legacy_mcp_config_path()
    if not cfg_path.is_file():
        return []

    try:
        data = json.loads(cfg_path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        print_error(f"Could not read MCP config {cfg_path}: {e}")
        return []

    servers_obj = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(servers_obj, dict):
        if servers_obj is not None:
            print_error(f"MCP config {cfg_path}: 'mcpServers' must be an object.")
        return []

    servers: List[ExternalServer] = []
    for name, entry in servers_obj.items():
        if isinstance(entry, dict) and entry.get("disabled"):
            logger.debug(f"MCP server '{name}' is disabled; skipping.")
            continue
        server = _parse_entry(name, entry)
        if server:
            servers.append(server)

    if servers:
        logger.info(
            "Loaded %d external MCP server(s): %s",
            len(servers),
            ", ".join(s.name for s in servers),
        )
    return servers
