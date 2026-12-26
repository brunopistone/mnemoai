import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mcp import StdioServerParameters

from mnemoai.client.mcp import remote_mcp
from mnemoai.client.mcp.mcp_config import load_external_servers
from mnemoai.client.mcp.mcp_tool_wrapper import MCPClientWrapper
from mnemoai.client.mcp.remote_mcp import RemoteServer
from mnemoai.client.workspace import file_checkpoints
from mnemoai.server import tool_state
from mnemoai.server.tools.files.file_transaction import write_bytes


@pytest.fixture
def task_service(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path / "home"))
    server = tmp_path / "task_server.py"
    calls = tmp_path / "calls"
    server.write_text("""
import json, sys
from pathlib import Path
for line in sys.stdin:
    req=json.loads(line)
    if "id" not in req: continue
    method=req["method"];p=req.get("params",{})
    with open(sys.argv[1],"a") as f:f.write(method+"\\n")
    task=dict(taskId="test-job",status="working",createdAt="2026-01-01T00:00:00Z",
              lastUpdatedAt="2026-01-01T00:00:00Z",ttl=60000,pollInterval=1)
    if method=="initialize":result=dict(protocolVersion=p["protocolVersion"],
        capabilities={"tools":{},"tasks":{"requests":{"tools":{"call":{}}},"cancel":{}}},
        serverInfo={"name":"fixture","version":"1"})
    elif method=="tools/list":result={"tools":[{"name":"submit","inputSchema":{"type":"object"},
        "execution":{"taskSupport":"required"}}]}
    elif method=="tools/call":
        assert "task" in p
        result={"task":task}
    elif method=="tasks/get":result={**task,"status":"completed"}
    elif method=="tasks/result":result={"content":[{"type":"text","text":"finished fixture"}]}
    else:raise RuntimeError(method)
    print(json.dumps({"jsonrpc":"2.0","id":req["id"],"result":result}),flush=True)
""")
    return server, calls


def test_negotiated_task_over_real_stdio_is_submitted_once(task_service):
    server, calls = task_service
    client = MCPClientWrapper(
        StdioServerParameters(command=sys.executable, args=[str(server), str(calls)])
    )
    seen = []
    client.on_task_progress = lambda ident, status: seen.append((ident, status))
    try:
        client.__enter__()
        (tool,) = client.list_tools_sync()
        assert "finished fixture" in tool.invoke({})
        assert "finished fixture" in client.follow_task("test-job")
        assert calls.read_text().splitlines().count("tools/call") == 1
        assert ("test-job", "working") in seen and ("test-job", "completed") in seen
    finally:
        client.shutdown()


def test_cancel_task_once_and_propagate_cancellation():
    async def run():
        started = asyncio.Event()

        async def wait(_):
            started.set()
            await asyncio.sleep(60)

        api = SimpleNamespace(get_task=wait, cancel_task=AsyncMock())
        future = asyncio.create_task(
            remote_mcp.follow(
                SimpleNamespace(experimental=api),
                "id",
                SimpleNamespace(cancel={}),
                lambda *a: None,
            )
        )
        await asyncio.wait_for(started.wait(), 2)
        future.cancel()
        with pytest.raises(asyncio.CancelledError):
            await future
        api.cancel_task.assert_awaited_once_with("id")

    asyncio.run(run())


def test_http_config_and_scoped_tool_policy(tmp_path):
    p = tmp_path / "mcp.json"
    p.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "bad": {
                        "url": "http://public.example/server",
                        "bearer_env": "SECRET",
                    },
                    "good": {
                        "url": "https://test.example/mcp",
                        "oauth": {
                            "issuer": "https://auth.example",
                            "client_id_env": "CLIENT_ID",
                            "client_secret_env": "CLIENT_SECRET",
                        },
                        "permissions": [
                            {"tool": "upload", "decision": "ask"},
                            {
                                "tool": "upload",
                                "decision": "deny",
                                "arguments": {"repo": "private*"},
                            },
                        ],
                    },
                }
            }
        )
    )
    (server,) = load_external_servers(p)
    assert isinstance(server.params, RemoteServer)
    assert server.name == "good" and server.params.issuer == "https://auth.example"
    tool = SimpleNamespace(
        name="upload", mcp_client=SimpleNamespace(permission_rules=server.permissions)
    )
    assert remote_mcp.permission(tool, {"repo": "public"}) == "ask"
    assert remote_mcp.permission(tool, {"repo": "private-one"}) == "deny"


def test_checkpoint_capture_preview_refuse_conflict_and_restore(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path / "state"))
    root = tmp_path / "project"
    root.mkdir()
    store = file_checkpoints.Checkpoints(root)
    state = tool_state.ToolServerState()
    state.checkpoints = store
    p = root / "a.txt"
    p.write_text("before\n")
    with tool_state.use(state):
        write_bytes(p, b"after\n")
    (key,) = [k for k, _ in store.list()]
    assert "+before" in store.preview(key)
    p.write_text("human edit\n")
    with pytest.raises(ValueError, match="changed"):
        store.restore(key)
    assert p.read_text() == "human edit\n"
    p.write_text("after\n")
    store.restore(key)
    assert p.read_text() == "before\n" and not store.list()
    with tool_state.use(state):
        write_bytes(root / "new", b"created")
        write_bytes(root / ".env", b"private")
    ((key, name),) = store.list()
    assert name == "new"
    store.restore(key)
    assert not (root / "new").exists() and (root / ".env").read_text() == "private"


def test_task_handle_survives_fresh_wrapper_and_configuration_change(
    tmp_path, monkeypatch
):
    from mnemoai.client.mcp import mcp_inventory

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path / "state"))
    first = mcp_inventory.descriptor_path(
        "tracker", {"url": "https://first.example/mcp"}
    )
    second = mcp_inventory.descriptor_path(
        "tracker", {"url": "https://second.example/mcp"}
    )
    wrapper = MCPClientWrapper.__new__(MCPClientWrapper)
    wrapper.identity = first
    wrapper._task_progress("accepted", "working", "")
    assert mcp_inventory.task_handles(first) == {"accepted": "working"}
    assert not mcp_inventory.task_handles(second)


def test_workspace_shell_writes_project_and_protects_sibling(tmp_path):
    import shlex
    import shutil

    from mnemoai.client.workspace.workspace_shell import run

    root = tmp_path / "project"
    root.mkdir()
    sibling = tmp_path / "sibling"
    sibling.write_text("retained")
    if not (
        sys.platform == "darwin"
        or sys.platform.startswith("linux")
        and shutil.which("bwrap")
    ):
        with pytest.raises(PermissionError, match="OS sandbox unavailable"):
            run(root, "pwd")
        return

    result = json.loads(run(root, "printf saved > result"))
    assert result["exit_code"] == 0, result
    assert (root / "result").read_text() == "saved"
    assert (
        json.loads(run(root, "printf changed > " + shlex.quote(str(sibling))))[
            "exit_code"
        ]
        != 0
    )
    assert sibling.read_text() == "retained"


def test_remote_recovery_after_client_dies_at_acceptance(
    task_service, tmp_path, monkeypatch
):
    import os
    import subprocess
    from pathlib import Path

    import mnemoai
    from mnemoai.client.mcp import mcp_inventory
    from mnemoai.client.mcp.mcp_tool_wrapper import MultiMCPClient
    from mnemoai.client.tasks import durable_task

    server, calls = task_service
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "mcp.json"
    config.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "tracker": {
                        "command": sys.executable,
                        "args": [str(server), str(calls)],
                    }
                }
            }
        )
    )
    child = """
import os
from pathlib import Path
from mnemoai.client.tasks import durable_task
from mnemoai.client.mcp.mcp_config import load_external_servers
from mnemoai.client.mcp.mcp_tool_wrapper import MultiMCPClient
m = MultiMCPClient(external_servers=load_external_servers(Path("mcp.json")))
m.start_background()
tool, = m.catalog_tools(server="tracker",wait=True)
task = durable_task.Task.start("Track the original job")
step, _ = task.before(tool.name, {}, Path.cwd())
durable_task.effect.set((task, step))
tool.mcp_client.on_task_progress = lambda ident, status: os._exit(23)
tool.invoke({})
"""
    stopped = subprocess.run(
        [sys.executable, "-c", child],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(mnemoai.__file__).resolve().parents[1]),
        },
        timeout=30,
        capture_output=True,
        text=True,
    )
    assert stopped.returncode == 23, stopped.stderr
    (record,) = durable_task.records()
    (step,) = record["steps"]
    assert step["state"] == "started" and step["remote_task"][:2] == [
        "tracker",
        "test-job",
    ]
    peer = MultiMCPClient(external_servers=load_external_servers(config))
    try:
        peer.start_background()
        agent = SimpleNamespace(background_status=lambda: (0, 0))
        client = SimpleNamespace(mcp_client=peer, agent=agent)
        assert durable_task.command(client, "resume " + record["id"])
        recovered = agent._durable_task
        (receipt,) = recovered.data["steps"]
        assert receipt["state"] == "done" and receipt["result"] == "finished fixture"
        assert calls.read_text().splitlines().count("tools/call") == 1
        assert (
            mcp_inventory.task_handles(peer._members[1][1].identity)["test-job"]
            == "completed"
        )
        recovered.finish("Original job finished")
    finally:
        peer.shutdown()
