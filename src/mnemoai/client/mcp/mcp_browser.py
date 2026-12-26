"""User-invoked MCP setup, discovery and preview. Browsing never submits a turn."""

import base64
import json
import re
import shlex
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from mcp import McpError
from pydantic import AnyUrl

from mnemoai.client.mcp import mcp_config
from mnemoai.client.mcp.remote_mcp import RemoteServer
from mnemoai.utils.config import config
from mnemoai.utils.console import tone

_TEXT_LIMIT = 32_768
_BINARY_LIMIT = 1_048_576


def _display(text):
    return "".join(c for c in str(text) if c in "\n\t" or c.isprintable())


async def _pages(method, attribute, *, optional=False):
    items = []
    seen = set()
    cursor = None
    while True:
        try:
            page = await method(cursor=cursor) if cursor else await method()
        except McpError as exc:
            if optional and exc.error.code == -32601:
                return items
            raise
        items.extend(getattr(page, attribute))
        cursor = page.nextCursor
        if cursor is None:
            return items
        if not isinstance(cursor, str) or not cursor or cursor in seen:
            raise ValueError("Invalid MCP listing cursor")
        seen.add(cursor)


def _ask(label):
    return input(label + ": ")


def _choose(title, options):
    from prompt_toolkit.formatted_text import ANSI

    from mnemoai.client.ui.tui import select_from_list
    labels = [(k, ANSI(tone(label, "identifier"))) for k, label in options] if sys.stdout.isatty() else options
    return select_from_list(title, labels)


def _preview(header, parts, files=None):
    from mnemoai.client.ui.tui import confirm_inline

    text_parts, images = [], []
    supported = {
        "image/png": "png",
        "image/jpeg": "jpg",
        "image/gif": "gif",
        "image/webp": "webp",
        "image/bmp": "bmp",
    }
    vision = (config.get("VISION_MODEL_ID") or {}).get("NAME")
    remaining = _TEXT_LIMIT
    image_bytes = 0
    for part in parts:
        value = getattr(part, "resource", part)
        text = getattr(value, "text", None)
        if isinstance(text, str):
            display = _display(text[: remaining + 1])
            if remaining:
                text_parts.append(display[:remaining])
            if (
                len(text) > remaining
                and "[Text attachment truncated]" not in text_parts
            ):
                text_parts.append("[Text attachment truncated]")
            remaining = max(0, remaining - len(display) - 1)
            continue
        mime = getattr(value, "mimeType", None) or "binary"
        encoded = getattr(value, "blob", None) or getattr(value, "data", "")
        if len(encoded) > 4 * ((_BINARY_LIMIT - image_bytes + 2) // 3):
            print(_display(f"Skipped {mime} · binary attachment limit exceeded"))
            continue
        if mime not in supported or not vision or files is None:
            print(
                _display(
                    f"Skipped {mime} · no compatible attachment handler configured"
                )
            )
            continue
        raw = base64.b64decode(encoded, validate=True)
        if not raw or image_bytes + len(raw) > _BINARY_LIMIT or len(images) >= 4:
            print("Skipped image · binary attachment limit exceeded")
            continue
        images.append((raw, supported[mime]))
        image_bytes += len(raw)
        text_parts.append(
            f"[{mime} · {len(raw)} bytes · available for the configured vision model]"
        )
    if not text_parts:
        print(tone("No supported content available to attach.", "warning"))
        return None
    body = _display(header) + "\n\n" + "\n".join(text_parts)
    print(tone(_display(header), "identifier") + body.removeprefix(_display(header)))
    if not confirm_inline("Attach this preview and send it as a user message?"):
        return None
    if images and files is not None:
        root = Path(
            files.enter_context(tempfile.TemporaryDirectory(prefix="mnemoai-image-"))
        )
        for index, (raw, extension) in enumerate(images, 1):
            path = root / f"image-{index}.{extension}"
            path.write_bytes(raw)
            body += f"\nImage {index} for this turn: use describe_image on {path}."
    return body


def _permitted(wrapper, action, arguments):
    from types import SimpleNamespace

    from mnemoai.client.mcp.remote_mcp import permission
    from mnemoai.client.ui.tui import confirm_inline

    # Resources and prompts have no Tool descriptor. Use method names so a user
    # can apply the same server-specific permission and argument rules.
    decision = permission(SimpleNamespace(name=action, mcp_client=wrapper), arguments)
    if decision == "deny":
        raise ValueError(f"{action} is denied by this server's permission rules")
    return decision != "ask" or confirm_inline(
        f"Request {action} from {_display(wrapper.server_name)}?"
    )


def _add(client, name, definition):
    if definition:
        entry = json.loads(definition)
    else:
        transport = _choose(
            "MCP transport", [("stdio", "Local command"), ("http", "Remote HTTP")]
        )
        if not transport:
            return
        if transport == "stdio":
            argv = shlex.split(_ask("Server command and arguments"))
            if not argv:
                return
            entry = {"command": argv[0], "args": argv[1:]}
        else:
            entry = {"url": _ask("Server URL")}
            env_var = _ask("Bearer token environment variable (blank for none)")
            if env_var:
                entry["bearer_env"] = env_var
    if not isinstance(entry, dict):
        raise ValueError("Enter an MCP server JSON object")
    parsed = mcp_config.add_server(name, entry)
    print(f"Saved {name} in {mcp_config.effective_path()}")
    if entry.get("disabled"):
        print(tone("Server is disabled.", "warning"))
        return
    client.mcp_client.add_member(parsed)
    if config.get("MCP_TOOL_DISCOVERY", True):
        from mnemoai.client.mcp.tool_catalog import ExternalToolCatalog

        old = getattr(client, "_external_catalog", None)
        names = [name for name, _ in client.mcp_client._members[1:]]
        catalog = ExternalToolCatalog(
            client, old.builtins if old else client.tools, names
        )
        client.agent.rebind_tools(catalog.binding())
        client.tools = catalog.binding()
        client._external_catalog = catalog
    print(f"Run /mcp retry {name} to test this connection.")


def _inspect(client, name):
    path = mcp_config.effective_path()
    entry = (
        json.loads(path.read_text())["mcpServers"].get(name) if path.is_file() else None
    )
    if not isinstance(entry, dict):
        raise ValueError("Unknown MCP server")
    print(f"{tone(name, 'identifier')} · {path}")
    if entry.get("disabled"):
        print(tone("Disabled in configuration", "warning"))
        return
    wrapper = dict(client.mcp_client._members[1:]).get(name)
    if wrapper is None:
        print("Configured on disk. Restart to load this server.")
        return
    startup = client.mcp_client._startup
    index = next(i for i, pair in enumerate(startup.members) if pair[1] is wrapper)
    status = client.mcp_client.startup_status()[index]
    params = wrapper.server_params
    auth = "none"
    if isinstance(params, RemoteServer):
        auth = (
            "browser OAuth"
            if params.redirect_port
            else (
                "OAuth"
                if params.issuer
                else "bearer environment"
                if params.bearer_env
                else "none"
            )
        )
    state_tone = "ready" if status.state == "ready" else "error" if status.state == "failed" else "warning"
    print(
        f"{'HTTP' if isinstance(params, RemoteServer) else 'stdio'} · {tone(status.state, state_tone)} · auth: {auth} · {len(wrapper._tools)} live tools"
    )
    if wrapper.last_discovery:
        print(
            "Last discovery:",
            datetime.fromtimestamp(wrapper.last_discovery).isoformat(
                timespec="seconds"
            ),
        )
    future = startup.results[index]
    if future.done() and future.exception():
        print("Last connection error:", type(future.exception()).__name__)
    if wrapper.catalog_failed:
        print(tone("Catalog refresh failed.", "error"))
    print(
        f"/mcp retry {name}"
        + (f" · /mcp login {name}" if auth == "browser OAuth" else "")
    )


def browse(client, command, *, files=None):
    """Return only explicitly accepted attachment text for normal model dispatch."""
    parts = command.split(maxsplit=3)
    action = parts[1].lower()
    if action == "add" and len(parts) == 2:
        parts.append(_ask("Server name"))
    if len(parts) < 3:
        raise ValueError(f"Usage: /mcp {action} SERVER")
    name = parts[2]
    arg = parts[3] if len(parts) == 4 else ""
    if action == "add":
        _add(client, name, arg)
        return None
    if action == "inspect":
        _inspect(client, name)
        return None
    wrapper = client.mcp_client.connector(name, refresh=action == "retry")
    if action == "retry":
        print(f"{tone(name, 'identifier')} {tone('connected', 'ready')} · {len(wrapper._tools)} tools")
        return None

    session = wrapper._session
    if session is None:
        raise ValueError("MCP connection closed")
    run = wrapper._run_coroutine
    if action in {"prompts", "prompt"}:
        prompts = run(_pages(session.list_prompts, "prompts", optional=True))
        shortcuts = getattr(client, "_mcp_prompt_shortcuts", {}).copy()
        shortcuts[name] = [
            (f"/mcp:{name}:{p.name}", _display(p.description or p.name)[:100])
            for p in prompts
            if re.fullmatch(r"[\w.-]+", p.name)
        ]
        client._mcp_prompt_shortcuts = shortcuts
        ident, _, raw_args = arg.partition(" ")
        if not ident:
            if not prompts:
                print("No prompts advertised by this server.")
                return None
            ident = _choose(
                f"Prompts from {name}", [(p.name, _display(p.name)) for p in prompts]
            )
        if ident is None:
            return None
        prompt = next((p for p in prompts if p.name == ident), None)
        if prompt is None:
            raise ValueError("Prompt no longer listed by the selected server")
        values = json.loads(raw_args) if raw_args.strip() else {}
        declared = {a.name for a in prompt.arguments or []}
        if (
            not isinstance(values, dict)
            or set(values) - declared
            or not all(isinstance(v, str) for v in values.values())
        ):
            raise ValueError(
                "Supply declared prompt arguments as a JSON object of strings"
            )
        for a in prompt.arguments or []:
            if a.required and a.name not in values:
                values[a.name] = _ask(_display(a.name))
        if not _permitted(wrapper, "get_prompt", {**values, "name": ident}):
            return None
        fresh = run(_pages(session.list_prompts, "prompts", optional=True))
        if session is not wrapper._session or prompt not in fresh:
            raise ValueError("Prompt changed during selection. Browse this server again.")
        result = run(session.get_prompt(ident, arguments=values))
        return _preview(
            f"MCP prompt {name}:{ident}", (m.content for m in result.messages), files
        )

    resources = run(_pages(session.list_resources, "resources", optional=True))
    templates = run(
        _pages(session.list_resource_templates, "resourceTemplates", optional=True)
    )
    listed = {str(r.uri): _display(r.name or r.uri) for r in resources}
    patterns = {str(t.uriTemplate): _display(t.name) for t in templates}
    if not listed and not patterns:
        print("No resources advertised by this server.")
        return None
    uri = arg or _choose(
        f"Resources from {name}",
        [(k, f"{v} · {_display(k)}") for k, v in (listed | patterns).items()],
    )
    if not uri:
        return None
    selected = uri
    if uri in patterns:
        if re.search(r"\{(?![\w.-]+\})", uri):
            uri = _ask("Expanded resource URI for " + _display(uri))
        else:
            uri = re.sub(r"\{([\w.-]+)\}", lambda m: quote(_ask(m[1]), safe=""), uri)
    elif uri not in listed:
        raise ValueError("Choose a URI currently listed by this server")
    if not _permitted(wrapper, "read_resource", {"uri": uri}):
        return None
    if selected in patterns:
        current = run(_pages(session.list_resource_templates, "resourceTemplates", optional=True))
        initial = next(t for t in templates if str(t.uriTemplate) == selected)
    else:
        current = run(_pages(session.list_resources, "resources", optional=True))
        initial = next(r for r in resources if str(r.uri) == selected)
    if session is not wrapper._session or initial not in current:
        raise ValueError("Resource changed during selection. Browse this server again.")
    result = run(session.read_resource(AnyUrl(uri)))
    return _preview(f"MCP resource {name} · {uri}", result.contents, files)
