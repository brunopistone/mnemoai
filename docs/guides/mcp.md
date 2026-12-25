# External MCP Servers

mnemoai always runs its own built-in MCP server (file ops, bash, git, web, RAG,
vision, planning). You can add **more** MCP servers by creating
`~/.mnemoai/mcp/mcp.json` with the standard `mcpServers` schema (an
`mcp.json.example` is seeded there on first run). Their tools are merged with the
built-in ones and made available to the agent.

```json
{
  "mcpServers": {
    "brave-search": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-brave-search"],
      "env": { "BRAVE_API_KEY": "your_brave_api_key" }
    },
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/dir"],
      "disabled": true
    }
  }
}
```

Local stdio servers specify `command`, `args` (optional list), `env`
(optional; merged over the process environment), and `disabled` (optional;
`true` skips the server). A template ships at
`~/.mnemoai/mcp/mcp.json.example` (seeded on first run from the bundled
`src/mnemoai/utils/mcp.json.example`).

Streamable HTTP servers specify a `url`. See the authentication, permission
and task options in the [automation guide](../features/automation.md#remote-mcp).

Behavior:

- **Additive** — the built-in server is always on; external servers run
  alongside it. Tools from all servers are merged into one list.
- **On-demand tools** — a local greeting or built-in file operation can start
  immediately. New connectors discover names in the background. On subsequent
  launches a matching configuration can start deferred. The model can call
  `discover_external_tools(query, server, offset)` to select live schemas.
  Naming a server limits the wait to that server in catalog mode. Supplying an
  empty query lists names in pages. Selection and cache lookup are local.
  A changed connector configuration gets a separate cache entry. Every tool
  execution uses a live MCP connection and the ordinary tool permission gates.
- **Resilient** — if an external server fails to start (bad command, missing
  binary, crash), it's logged in red and skipped; the app still runs with the
  built-in server and any others that connected.
- **Names and routing** — catalog tools carry a server-qualified name, while
  the server receives its original tool name. The selected schemas become
  available on the next model step. Workers receive the parent's selected
  tools. When user hooks are configured, discovery preserves legacy tool names
  and waits for the complete catalog to resolve collisions. Set
  `MCP_TOOL_DISCOVERY: false` to use eager discovery and binding for every turn.
- Run **`/mcp`** in the chat to see configured servers, status, and tool counts.
  Counts belong to each server, whether or not its tools needed renaming.
- Use **`/mcp verbose`** for the tool list, collision renames, config path, and
  setup format. Both views use already-loaded data; displaying status does not
  reconnect servers or run a tool.

The default view stays compact:

```text
MCP Tools

  • playwright: connected (25 tools)

  25 tools available.
  Use /mcp verbose for tools and setup details.
```

The example shows one server; the built-in server and any other connected
servers each get their own row.

## Manage a connector from the terminal

Use `/mcp add` for guided setup or supply the entry directly, for example `/mcp add docs {"command":"docs-server","args":["serve"]}`. Remote entries use the existing HTTP and OAuth fields. An existing name must be edited in the configuration file. Saving an enabled entry makes it available to the running conversation. Use `/mcp retry docs` to connect or refresh that server and `/mcp inspect docs` for its effective configuration path, discovery status, and login action. A tool-list notification refreshes that server’s schemas. A call bound to an obsolete schema must discover it again.

Use `/mcp resources docs` to browse resource URIs and templates. Use `/mcp prompts docs` to browse named prompts and fill in their declared arguments. You can also use `/mcp:docs:checklist {"topic":"packaging"}`. The preview identifies the server and URI or prompt name. Confirm it to send an ordinary user turn with the selected content. Text previews are capped at 32,768 characters. With a vision model configured, up to four supported images totaling 1 MiB can be staged for the usual `describe_image` tool during that turn. Other binary parts are identified and skipped. A server’s `read_resource` and `get_prompt` permission rules govern those requests.
