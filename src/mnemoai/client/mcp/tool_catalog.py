"""Bind optional MCP tool schemas on demand, without blocking unrelated turns."""

import re
import threading

from langchain_core.tools import StructuredTool

from mnemoai.utils.request_intent import obvious_conversation


class ExternalToolCatalog:
    def __init__(self, client, builtins, servers):
        self.client = client
        self.builtins = list(builtins)
        self.servers = tuple(servers)
        self._lock = threading.RLock()
        self._selected = {}
        self.tool = StructuredTool.from_function(
            self.discover,
            name="discover_external_tools",
            description=(
                "Find and enable external MCP tools by name, server or keyword. "
                "Use before calling an external integration. Empty query lists names. "
                "An exact name enables its full schema. Configured servers: "
                + ", ".join(servers)
            ),
        )

    def binding(self):
        return [*self.builtins, self.tool, *self._selected.values()]

    def _external(self, wait, query="", server=""):
        if hasattr(type(self.client.mcp_client), "catalog_tools"):
            return self.client.mcp_client.catalog_tools(
                query=query, server=server, wait=wait
            )
        tools = self.client.mcp_client.finish_startup(wait=wait)
        return [t for t in tools if getattr(t, "external_server", "")]

    def prepare(self, prompt):
        """A new turn only inherits schemas it explicitly names."""
        with self._lock:
            if obvious_conversation(prompt or ""):
                self._publish([])
                return
            words = {
                w.rstrip(".") for w in re.findall(r"[\w.-]+", (prompt or "").casefold())
            }
            ready = self._external(False)
            # Only an explicit connector or cached tool name may wait here.
            # Cached names select a handshake. Its live result supplies the schema.
            from mnemoai.client.mcp.mcp_inventory import qualified

            startup = getattr(self.client.mcp_client, "_startup", None)
            for i, server in enumerate(self.servers, 1):
                hints = (startup.hints.get(i) or ()) if startup is not None else ()
                if server.casefold() in words or any(
                    raw.casefold() in words
                    or qualified(server, raw).casefold() in words
                    for raw in hints
                ):
                    ready = [*ready, *self._external(True, server=server)]
            named = [
                t
                for t in ready
                if t.name.casefold() in words
                or getattr(getattr(t, "mcp_tool", None), "name", "").casefold() in words
            ]
            servers = [
                t
                for t in ready
                if getattr(t, "external_server", "").casefold() in words
            ]
            self._publish(named or list({t.name: t for t in servers}.values())[:6])

    def _publish(self, tools):
        selected = {t.name: t for t in tools}
        if selected == self._selected:
            return
        binding = [*self.builtins, self.tool, *selected.values()]
        self.client.agent.rebind_tools(binding)
        self.client.tools = binding
        self._selected = selected

    def discover(self, query: str = "", server: str = "", offset: int = 0) -> str:
        """Activate matching live schemas. The actual calls use the normal tool gates."""
        with self._lock:
            tools = self._external(True, query.strip(), server.strip())
            terms = set(re.findall(r"[\w.-]+", query.casefold()))
            offset = max(0, offset)
            names = ", ".join(t.name for t in tools[offset : offset + 40]) or "(none)"
            if offset + 40 < len(tools):
                names += f" (more available with offset={offset + 40})"
            if not terms:
                return "Available external tools: " + names

            def score(tool):
                name = f"{tool.external_server} {tool.name}".casefold()
                description = tool.description.casefold()
                return sum(
                    3 if term in name else int(term in description) for term in terms
                )

            exact = [
                t
                for t in tools
                if query.strip().casefold()
                in (
                    t.name.casefold(),
                    getattr(getattr(t, "mcp_tool", None), "name", "").casefold(),
                )
            ]
            ranked = sorted((t for t in tools if score(t)), key=score, reverse=True)
            matches = exact or ranked[:6]
            if not matches:
                return "No matching tool. Available names: " + names
            self._publish([*self._selected.values(), *matches])
            return "Enabled external tools: " + ", ".join(t.name for t in matches)
