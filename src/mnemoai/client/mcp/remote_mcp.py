"""Streamable HTTP MCP transport and negotiated long-running tool requests."""

import asyncio
import fnmatch
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from urllib.parse import urlsplit


def permission(tool, args):
    """A deny wins over every ask. Match actual server tool names and string arguments."""
    rules = getattr(getattr(tool, "mcp_client", None), "permission_rules", ())
    if not isinstance(rules, (tuple, list)):
        return None
    original = getattr(getattr(tool, "mcp_tool", None), "name", tool.name)
    result = None
    for rule in rules:
        if fnmatch.fnmatchcase(original, rule["tool"]) and all(
            isinstance(args.get(k), str) and fnmatch.fnmatchcase(args[k], pattern)
            for k, pattern in rule.get("arguments", {}).items()
        ):
            if rule["decision"] == "deny":
                return "deny"
            if rule["decision"] == "ask" or result is None:
                result = rule["decision"]
    connector = getattr(tool, "mcp_client", None)
    effective = result or getattr(connector, "default_permission", "allow")
    if effective != "deny" and any(
        fnmatch.fnmatchcase(original, p)
        for p in getattr(connector, "file_transfers", ())
    ):
        return "ask"
    return effective


def endpoint(value):
    if not isinstance(value, str):
        raise ValueError("Invalid MCP endpoint")
    parts = urlsplit(value)
    local = parts.hostname in ("localhost", "127.0.0.1", "::1")
    if (
        not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or (parts.scheme != "https" and not (local and parts.scheme == "http"))
    ):
        raise ValueError(
            "Expected HTTPS endpoint (or loopback HTTP) without URL credentials or query"
        )
    return value


class _TokenStorage:
    tokens = None
    info = None

    async def get_tokens(self):
        return self.tokens

    async def set_tokens(self, tokens):
        self.tokens = tokens

    async def get_client_info(self):
        return self.info

    async def set_client_info(self, client_info):
        self.info = client_info


@dataclass(frozen=True)
class RemoteServer:
    url: str
    bearer_env: str = ""
    issuer: str = ""
    client_id_env: str = ""
    client_secret_env: str = ""
    scopes: str = ""
    redirect_port: int = 0

    @classmethod
    def parse(cls, entry):
        url = endpoint(entry["url"])
        oauth = entry.get("oauth")
        bearer = entry.get("bearer_env", "")
        if not isinstance(bearer, str) or (oauth is not None and bearer):
            raise ValueError("Choose one authentication method")
        if oauth is None:
            return cls(url, bearer)
        if isinstance(oauth, dict) and oauth.get("flow") == "authorization_code":
            port = oauth.get("redirect_port", 8765)
            if type(port) is not int or not 1024 <= port <= 65535:
                raise ValueError("Invalid OAuth loopback port")
            return cls(
                url,
                "",
                endpoint(oauth["issuer"]),
                oauth.get("client_id_env", ""),
                "",
                oauth.get("scope", ""),
                port,
            )
        if not isinstance(oauth, dict) or not all(
            isinstance(oauth.get(k), str) and oauth[k]
            for k in ("issuer", "client_id_env", "client_secret_env")
        ):
            raise ValueError(
                "OAuth requires issuer, client_id_env and client_secret_env"
            )
        return cls(
            url,
            "",
            endpoint(oauth["issuer"]),
            oauth["client_id_env"],
            oauth["client_secret_env"],
            oauth.get("scope", ""),
        )

    @asynccontextmanager
    async def connect(self, interactive=False, *, message_handler=None):
        from contextlib import AsyncExitStack

        import httpx
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        auth, headers = None, {}
        if self.bearer_env:
            headers["Authorization"] = "Bearer " + os.environ[self.bearer_env]
        elif self.issuer and not self.redirect_port:
            from mcp.client.auth.extensions.client_credentials import (
                ClientCredentialsOAuthProvider,
            )

            auth = ClientCredentialsOAuthProvider(
                self.url,
                _TokenStorage(),
                os.environ[self.client_id_env],
                os.environ[self.client_secret_env],
                scopes=self.scopes or None,
                issuer=self.issuer,
            )
        async with AsyncExitStack() as stack:
            if self.redirect_port:
                from mnemoai.client.mcp.mcp_login import browser_auth

                auth = await stack.enter_async_context(browser_auth(self, interactive))
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    auth=auth,
                    headers=headers,
                    follow_redirects=False,
                    timeout=httpx.Timeout(30, read=300),
                )
            )
            async with streamable_http_client(self.url, http_client=client) as (
                read,
                write,
                _,
            ):
                async with ClientSession(
                    read, write, message_handler=message_handler
                ) as session:
                    await session.initialize()
                    yield session


def task_caps(session, tool):
    if getattr(getattr(tool, "execution", None), "taskSupport", None) not in (
        "optional",
        "required",
    ):
        return None
    caps = session.get_server_capabilities()
    tasks = getattr(caps, "tasks", None)
    supported = getattr(getattr(tasks, "requests", None), "tools", None)
    return tasks if getattr(supported, "call", None) is not None else None


async def follow(session, ident, caps, progress, initial=None):
    from mcp.types import CallToolResult, TextContent

    api = session.experimental
    try:
        status = initial or await api.get_task(ident)
        while True:
            progress(ident, status.status, status.statusMessage or "")
            if status.status in ("completed", "failed"):
                return await api.get_task_result(ident, CallToolResult)
            if status.status in ("input_required", "cancelled"):
                return CallToolResult(
                    isError=True,
                    content=[
                        TextContent(
                            type="text",
                            text=f"MCP task {ident}: {status.status}. {status.statusMessage or ''}",
                        )
                    ],
                )
            interval = max(0.1, min(30, (status.pollInterval or 1000) / 1000))
            await asyncio.sleep(interval)
            status = await api.get_task(ident)
    except asyncio.CancelledError:
        if getattr(caps, "cancel", None) is not None:
            try:
                await asyncio.wait_for(api.cancel_task(ident), 2)
            except Exception:
                pass  # the task ID remains available for reconciliation
        raise
