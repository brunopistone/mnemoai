"""Run actual MCP HTTP and OAuth clients against a loopback-only fixture."""

import asyncio
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import urlopen

import pytest
from mcp.types import TextContent

from mnemoai.client.mcp.remote_mcp import RemoteServer


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    monkeypatch.setenv("FIXTURE_CLIENT", "fixture-client")
    monkeypatch.setenv("FIXTURE_SECRET", "fixture-secret")
    info: dict = {"grants": [], "calls": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def send(self, code, data=None, headers=None):
            self.send_response(code)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            body = json.dumps(data).encode() if data is not None else b""
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self):
            origin = info["origin"]
            if self.path.startswith("/.well-known/oauth-protected-resource"):
                self.send(
                    200,
                    {"resource": origin + "/mcp", "authorization_servers": [origin]},
                )
            elif self.path.startswith("/.well-known/oauth-authorization-server"):
                self.send(
                    200,
                    {
                        "issuer": origin,
                        "token_endpoint": origin + "/token",
                        "authorization_endpoint": origin + "/authorize",
                        "response_types_supported": ["code"],
                        "grant_types_supported": [
                            "authorization_code",
                            "client_credentials",
                            "refresh_token",
                        ],
                        "code_challenge_methods_supported": ["S256"],
                        "token_endpoint_auth_methods_supported": [
                            "none",
                            "client_secret_basic",
                        ],
                    },
                )
            else:
                self.send(405)

        def do_DELETE(self):
            self.send(405)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.path == "/token":
                form = parse_qs(body.decode())
                info["grants"].append(form.get("grant_type", []))
                self.send(
                    200,
                    {
                        "access_token": "fixture-token",
                        "token_type": "Bearer",
                        "expires_in": 3600,
                    },
                )
                return
            if self.headers.get("Authorization") != "Bearer fixture-token":
                self.send(
                    401,
                    {},
                    {
                        "WWW-Authenticate": 'Bearer resource_metadata="'
                        + info["origin"]
                        + '/.well-known/oauth-protected-resource"'
                    },
                )
                return
            req = json.loads(body)
            method = req["method"]
            info["calls"].append(method)
            if "id" not in req:
                self.send(202)
                return
            if method == "initialize":
                data = {
                    "protocolVersion": req["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "test", "version": "1"},
                }
            elif method == "tools/list":
                data = {"tools": [{"name": "ping", "inputSchema": {"type": "object"}}]}
            else:
                data = {"content": [{"type": "text", "text": "pong"}]}
            self.send(200, {"jsonrpc": "2.0", "id": req["id"], "result": data})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    info["origin"] = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield info
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


@pytest.mark.parametrize(
    "method", ["bearer", "client_credentials", "authorization_code"]
)
def test_remote_http_authenticated_tool(service, method, monkeypatch):
    origin = service["origin"]
    cfg = {"url": origin + "/mcp"}
    if method == "bearer":
        monkeypatch.setenv("FIXTURE_BEARER", "fixture-token")
        cfg["bearer_env"] = "FIXTURE_BEARER"
    elif method == "client_credentials":
        cfg["oauth"] = {
            "issuer": origin,
            "client_id_env": "FIXTURE_CLIENT",
            "client_secret_env": "FIXTURE_SECRET",
        }
    else:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cfg["oauth"] = {
            "flow": method,
            "issuer": origin,
            "client_id_env": "FIXTURE_CLIENT",
            "redirect_port": port,
        }

        def browser(url):
            query = parse_qs(urlsplit(url).query)
            assert query["state"] and query["code_challenge"]
            assert query["redirect_uri"] == [f"http://127.0.0.1:{port}/callback"]
            callback = (
                query["redirect_uri"][0]
                + "?"
                + urlencode({"state": query["state"][0], "code": "fixture"})
            )
            with urlopen(callback, timeout=3):
                return True

        monkeypatch.setattr("webbrowser.open", browser)
    remote = RemoteServer.parse(cfg)

    async def check(interactive):
        async with remote.connect(interactive=interactive) as session:
            assert [t.name for t in (await session.list_tools()).tools] == ["ping"]
            block = (await session.call_tool("ping", {})).content[0]
            assert isinstance(block, TextContent) and block.text == "pong"

    asyncio.run(asyncio.wait_for(check(method == "authorization_code"), 15))
    assert "tools/call" in service["calls"]
    if method == "authorization_code":
        monkeypatch.setattr(
            "webbrowser.open", lambda *a: pytest.fail("stored token should be reused")
        )
        asyncio.run(asyncio.wait_for(check(False), 10))
        assert service["grants"] == [["authorization_code"]]
    if method == "client_credentials":
        assert service["grants"] == [["client_credentials"]]
