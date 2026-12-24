"""Construct the same tool server for local and stdio transports."""

import os
from typing import Literal, cast


def create_server():
    from mcp.server.fastmcp import FastMCP

    from mnemoai.server.tools import ToolManager

    # FastMCP validates this environment value against its supported log levels.
    level = cast(
        Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        os.getenv("LOG_LEVEL", "WARNING").upper(),
    )
    server = FastMCP("MCP Server", log_level=level)
    ToolManager().register_tools(server)
    return server
