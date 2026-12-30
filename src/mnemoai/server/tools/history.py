"""MCP schema for reading research evidence retained by the active chat client."""

from mcp.server.fastmcp import FastMCP


def register_history_tools(mcp: FastMCP) -> None:
    @mcp.tool()
    def read_tool_result(reference: str, offset: int = 0) -> str:
        """Read the exact text behind an earlier research preview in this conversation.
        Copy its reference. Follow next_offset to read additional characters.
        """
        return '{"error":true,"message":"No active conversation holds that research result."}'
