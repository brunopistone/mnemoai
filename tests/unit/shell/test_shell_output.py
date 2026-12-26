import json
import sys

import pytest

from mnemoai.server import tool_state
from mnemoai.server.tools.shell import shell_output
from mnemoai.server.tools.shell.execute_bash import register_execute_bash_tools
from tests.fixtures.tool_registry import ToolRegistry


def test_middle_of_log_is_recoverable_without_replaying_command(monkeypatch, tmp_path):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    registry = ToolRegistry()
    register_execute_bash_tools(registry.server)
    tools = registry.registered
    state = tool_state.ToolServerState(output_session="sample")
    cmd = f"""{sys.executable} -c 'import sys; print("a"*45000+"MIDDLE"+"z"*45000); print("error",file=sys.stderr); sys.exit(3)'"""
    with tool_state.use(state):
        result = json.loads(tools["execute_bash"](cmd))
        assert result["exit_status"] == 3 and "MIDDLE" not in result["stdout"]
        assert result["stderr"] == "error\n"
        ident = result["output_id"]
        page = json.loads(tools["read_shell_output"](ident, "stdout", 45000, 6))
        assert page["text"] == "MIDDLE" and page["next_offset"] == 45006
        assert shell_output.read_output(ident, "stderr", 0, 100)["text"] == "error\n"
    with tool_state.use(tool_state.ToolServerState(output_session="other")):
        with pytest.raises(ValueError, match="unavailable"):
            shell_output.read_output(ident, "stdout", 0, 6)


def test_retention_quota_and_preview_tail(monkeypatch, tmp_path):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    monkeypatch.setattr(shell_output, "_STREAM_LIMIT", 35000)
    registry = ToolRegistry()
    register_execute_bash_tools(registry.server)
    with tool_state.use(tool_state.ToolServerState()):
        result = json.loads(
            registry.registered["execute_bash"](
                f"""{sys.executable} -c 'print("a"*150000+"END")'"""
            )
        )
        assert result["bytes"]["stdout"] == 150004
        assert result["retained_bytes"]["stdout"] == 35000 and result["retention_truncated"]
        assert result["stdout"].endswith("END\n")
        with pytest.raises(ValueError):
            shell_output.read_output("../other", "stdout", 0, 5)


def test_repeated_resume_keeps_output_namespace(tmp_path, monkeypatch):
    from mnemoai.client.client import LangGraphClient
    from mnemoai.client.sessions.session_log import SessionLog, read_session

    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path))
    original = SessionLog()
    resumed = SessionLog()
    assert original.path and resumed.path
    client = object.__new__(LangGraphClient)
    from unittest.mock import Mock
    client.agent = Mock(session_log=resumed)
    client.mcp_client = Mock()
    client._continue_shell_output(read_session(original.path))
    client.mcp_client.set_output_session.assert_called_with(original.session_id)
    assert read_session(resumed.path)["meta"]["output_session"] == original.session_id
