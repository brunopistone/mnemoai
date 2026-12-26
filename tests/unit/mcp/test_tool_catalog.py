from types import SimpleNamespace
from unittest.mock import Mock

from mnemoai.client.mcp.tool_catalog import ExternalToolCatalog
from tests.assertions import require_value


def test_optional_server_does_not_hold_local_turn_and_only_selected_schema_is_bound():
    external = SimpleNamespace(
        name="issue_read", description="Read one issue", external_server="tracker"
    )
    other = SimpleNamespace(
        name="book_trip", description="Travel", external_server="travel"
    )
    builtin = SimpleNamespace(name="fs_read")
    ready = False

    def discover(*, wait):
        nonlocal ready
        if wait:
            ready = True
        return [builtin, external, other] if ready else [builtin]

    client = SimpleNamespace(
        agent=Mock(), mcp_client=SimpleNamespace(finish_startup=discover)
    )
    catalog = ExternalToolCatalog(client, [builtin], ["tracker", "travel"])
    catalog.prepare("hello")
    assert not ready and [t.name for t in catalog.binding()] == [
        "fs_read",
        "discover_external_tools",
    ]
    assert "issue_read" in catalog.tool.invoke({"query": "tracker"})
    assert ready and client.tools[-1] is external and other not in client.tools
    catalog.prepare("read this local file")
    assert external not in client.tools
    catalog.prepare("Use issue_read please")
    assert external in client.tools


def test_slow_peer_does_not_delay_explicit_server_and_cached_names_never_authorize(
    tmp_path, monkeypatch
):
    import threading

    from mcp.types import Tool

    from mnemoai.client import hooks
    from mnemoai.client.mcp.mcp_tool_wrapper import MCPToolWrapper, MultiMCPClient

    monkeypatch.setattr(hooks, "active", lambda: hooks.Registry())

    class Member:
        def __init__(self, name, hold=None):
            self.name = name
            self.hold = hold
            self.enters = 0
            self.descriptor = tmp_path / (name + ".json")

        def __enter__(self):
            self.enters += 1
            if self.hold is not None:
                assert self.hold.wait(10)
            return self

        def list_tools_sync(self):
            return [
                MCPToolWrapper(
                    Tool(name=self.name, inputSchema={"type": "object"}), self
                )
            ]

        def shutdown(self):
            pass

    release = threading.Event()
    slow = Member("slow", release)
    ready = Member("clock")
    ready.descriptor.write_text('["obsolete_schema"]')
    m = MultiMCPClient.__new__(MultiMCPClient)
    m._members = [("builtin", Member("read")), ("slow", slow), ("clock", ready)]
    m._tools = []
    m._startup = None
    m._startup_merged = False
    m._cancel_probe = None
    try:
        builtins = m.start_background()
        client = SimpleNamespace(agent=Mock(), mcp_client=m)
        catalog = ExternalToolCatalog(client, builtins, ["slow", "clock"])
        catalog.prepare("Hello")
        assert (
            ready.enters == 0 and [s.state for s in m.startup_status()][2] == "deferred"
        )
        assert "clock" in catalog.discover("clock", server="clock")
        assert ready.enters == 1 and client.tools[-1].mcp_tool.name == "clock"
        assert all(t.name != "obsolete_schema" for t in require_value(client.tools))
        assert not release.is_set()
    finally:
        release.set()
        m.shutdown()


def test_query_dispatches_before_optional_handshake_and_calls_named_live_tool(
    tmp_path, monkeypatch
):
    """Drive normal startup, query, binding and MCP tool dispatch with a latched peer."""
    import json
    import sys
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from langchain_core.messages import AIMessage, ToolMessage

    from mnemoai.client.client import LangGraphClient
    from mnemoai.utils.config import config

    monkeypatch.chdir(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("MNEMOAI_HOME", str(home))
    monkeypatch.setattr(
        config,
        "_config_data",
        {
            "MODEL_ID": {"TYPE": "ollama", "NAME": "unused"},
            "MAX_CONVERSATION_TOKENS": 65536,
            "PROFILE": {"USE_PROFILING": False},
            **{
                k: False
                for k in (
                    "ENABLE_MEMORY",
                    "ENABLE_ROUTING",
                    "ENABLE_ORCHESTRATION",
                    "ENABLE_EPISODIC_MEMORY",
                    "ENABLE_PLAYBOOK",
                    "ENABLE_SKILLS",
                    "ENABLE_RAG",
                    "ENABLE_REVIEW",
                )
            },
        },
    )
    release = tmp_path / "release"
    server = tmp_path / "latched.py"
    server.write_text("""
import sys, time
from pathlib import Path
from mcp.server.fastmcp import FastMCP
deadline = time.monotonic() + 20
while not Path(sys.argv[1]).exists():
    if time.monotonic() >= deadline:
        raise TimeoutError("latch was never released")
    time.sleep(0.02)
mcp = FastMCP("tracker")
@mcp.tool()
def lookup() -> str:
    \"\"\"Return the issue ID.\"\"\"
    return "ISSUE-712"
mcp.run()
""")
    dest = home / "mcp/mcp.json"
    dest.parent.mkdir(parents=True)
    dest.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "tracker": {
                        "command": sys.executable,
                        "args": [str(server), str(release)],
                    }
                }
            }
        )
    )
    client = LangGraphClient(verbose=False)
    try:
        client.start()
        calls = []

        def stream(model, messages, *args, **kwargs):
            if not calls:
                assert not release.exists()
                assert client.mcp_client.startup_status()[1].state == "connecting"
                calls.append("greeting")
                return AIMessage(content="Hello"), False
            result = next(
                (m for m in reversed(messages) if isinstance(m, ToolMessage)), None
            )
            if result:
                return AIMessage(content=result.content), False
            (lookup,) = [
                t for t in require_value(client.tools) if t.name.endswith("__lookup")
            ]
            calls.append(lookup.name)
            return (
                AIMessage(
                    content="",
                    tool_calls=[{"name": lookup.name, "args": {}, "id": "use-lookup"}],
                ),
                False,
            )

        monkeypatch.setattr(client.agent, "_stream_once", stream)
        assert client.query("Hello") == "Hello"
        assert client.agent is not None
        assert client.agent._request_budget.last is not None
        assert client.agent._request_budget.last["tools"] == 0
        waiting = threading.Event()
        assert client.mcp_client._startup is not None
        wait = client.mcp_client._startup.wait

        def handshake(*args):
            waiting.set()
            return wait(*args)

        monkeypatch.setattr(client.mcp_client._startup, "wait", handshake)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(client.query, "Use lookup on tracker.")
            try:
                assert waiting.wait(3) and not future.done()
            finally:
                release.touch()
            assert future.result(timeout=15) == "ISSUE-712"
        assert calls == ["greeting", "mcp_7_tracker__lookup"]
    finally:
        release.touch()
        client.mcp_client.shutdown()
