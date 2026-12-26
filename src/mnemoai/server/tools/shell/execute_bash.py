"""Execute bash commands tool."""

import json
import os
import subprocess
import tempfile

from mcp.server.fastmcp import FastMCP

from mnemoai.server.error_handler import tool_error_handler
from mnemoai.server.tools.safety import classify_shell_command
from mnemoai.utils.logger import logger

from . import shell_output
from .shell_state import (
    bash_path,
    current_cwd,
    read_cwd_probe,
    set_cwd,
    wrap_with_cwd_probe,
)

# Bound the inline preview independently of the retained foreground log.
MAX_OUTPUT_CHARS = 30_000


def _truncate_output(text: str) -> str:
    """Middle-truncate ``text`` to ``MAX_OUTPUT_CHARS``, keeping head + tail.

    ``MAX_OUTPUT_CHARS`` is a true ceiling: the marker is counted against the
    budget so the returned string never grows past the cap.
    """
    if not text or len(text) <= MAX_OUTPUT_CHARS:
        return text
    total_lines = text.count("\n") + 1
    dropped = len(text) - MAX_OUTPUT_CHARS
    marker = (
        f"\n\n... [output truncated: ~{dropped} of {len(text)} chars omitted "
        f"from the middle; ~{total_lines} total lines] ...\n\n"
    )
    keep = max(0, (MAX_OUTPUT_CHARS - len(marker)) // 2)
    return text[:keep] + marker + text[-keep:]


def register_execute_bash_tools(mcp: FastMCP) -> None:
    """Register bash execution tool.

    Args:
        mcp: FastMCP server instance to register tools with
    """

    @mcp.tool()
    @tool_error_handler
    def execute_bash(command: str, timeout: int = 30) -> str:
        """Execute bash/shell commands and return the output.

        Use this tool when users ask to run commands, list directories recursively, check system info, or perform shell operations.

        Safety rules - Do not execute commands that:
        - Delete files: rm, rmdir, unlink
        - Format disks: mkfs, dd
        - Modify system: shutdown, reboot, halt
        - Change permissions dangerously: chmod 777, chown
        - Overwrite files destructively: > redirection without confirmation

        ONLY use safe read-only commands like: ls, find, cat, grep, df, ps, etc.

        Runs under bash, starting in the directory the previous command ended in —
        so a `cd` persists to your next call, like an interactive shell. The
        directory used is reported back as "cwd".

        Args:
            command: The bash command to execute (e.g., "ls -la", "find /path -print")
            timeout: Maximum execution time in seconds (default: 30)

        Returns:
            JSON string with stdout, stderr, exit_status, and cwd
        """
        logger.debug(f"Tool execute_bash called with command: {command}")

        # Server-side hard floor against catastrophic, irreversible commands
        # (rm -rf /, mkfs, dd to a device, shutdown, fork bomb, …). This enforces
        # the docstring's safety rules below the client layer, since the MCP
        # server can be driven directly. Ordinary destructive-but-scoped commands
        # are NOT blocked here — they stay gated by the client confirmation.
        verdict = classify_shell_command(command)
        if verdict.blocked:
            logger.warning(
                "execute_bash blocked command (rule=%s): %s", verdict.rule, command
            )
            return json.dumps(
                {
                    "error": True,
                    "blocked": True,
                    "message": verdict.reason,
                    "command": command,
                }
            )

        cwd = current_cwd()
        # Where the shell reports the directory it finished in, out of band so
        # stdout stays exactly what the command printed.
        probe_fd, probe_path = tempfile.mkstemp(prefix="mnemoai_cwd_", suffix=".txt")
        os.close(probe_fd)

        # start_new_session puts the shell (and its children) in their own
        # process group so a timeout can kill the whole tree, not just the shell.
        # stdin is DEVNULL, never inherited: the server's stdin IS the MCP
        # protocol pipe, so a command that reads stdin (`cat`, an interactive
        # prompt) would otherwise consume the client's JSON-RPC stream — and a
        # command waiting on input that can never arrive burns the full timeout
        # instead of seeing EOF.
        try:
            proc = subprocess.Popen(
                wrap_with_cwd_probe(command, probe_path),
                shell=True,
                executable=bash_path(),
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            try:
                result, timed_out = shell_output.capture(proc, timeout, MAX_OUTPUT_CHARS, _truncate_output)
            finally:
                # Setup errors can happen before capture takes ownership of the pipes.
                if proc.poll() is None:
                    shell_output.stop(proc)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
                proc.wait()
            if timed_out:
                result.update(
                    error=True, message=f"Command timed out after {timeout} seconds"
                )
            else:
                ended_in = read_cwd_probe(probe_path)
                if ended_in and ended_in != cwd:
                    set_cwd(ended_in)
                    cwd = ended_in
                result["exit_status"] = proc.returncode
            return json.dumps({**result, "cwd": cwd})
        finally:
            try:
                os.unlink(probe_path)
            except FileNotFoundError:
                pass

    @mcp.tool()
    @tool_error_handler
    def read_shell_output(
        output_id: str, stream: str = "stdout", offset: int = 0, limit: int = 8192
    ) -> str:
        """Read retained foreground shell output by byte offset, up to 32768 bytes per call."""
        return json.dumps(shell_output.read_output(output_id, stream, offset, limit))
