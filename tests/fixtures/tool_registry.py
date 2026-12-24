"""Capture tool functions registered through the FastMCP decorator."""

from unittest.mock import Mock

from mcp.server.fastmcp import FastMCP


class ToolRegistry:
    def __init__(self):
        self.registered = {}
        self.server = Mock(spec=FastMCP)
        self.server.tool.return_value = self._register

    def _register(self, function):
        self.registered[function.__name__] = function
        return function
