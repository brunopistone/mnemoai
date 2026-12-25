# Scripting, recovery and workspace tools

## Run a task from a script

```sh
mnemoai exec --read-only --json "Read README.md and summarize the installation steps"
mnemoai exec --read-only --workers 2 --json "Ask two workers to independently inspect the CLI and its tests"
mnemoai exec --output-schema schema.json "Return the package name and version"
mnemoai review --base main --json
```

`exec` accepts a positional prompt or stdin. Its default tools list workspace
files and read bounded text excerpts. Provider selection uses the same
`MNEMOAI_CONFIG` and model controller as the interactive CLI. JSON mode emits
one object per stdout line, ending with `turn.completed`, `turn.blocked`,
`turn.cancelled`, or `turn.failed`. Diagnostics go to stderr. Exit codes are 0
for success, 3 for blocked permission, 130 for interruption, and 1 for failure.
An optional JSON Schema validates the final result. Batch runs use a bounded
foreground loop, the interactive agent's tool dispatch and hooks, and a dedicated
workspace allowlist. When session history is enabled, the turn is available in
the project's resume picker. A read-only run can inspect a committed branch diff
or signal that it needs write access.

`--workers N` grants up to N read-only explore workers for that run (0 by
default, up to 8). A parent reply while workers are active produces a
`turn.interim` event. The parent receives the outstanding reports before
producing the terminal result.

For scripts that need shell writes, explicitly select
`mnemoai exec --sandbox workspace-write "…"`. The shell uses macOS
`sandbox-exec` or Linux `bwrap` with a writable project and scratch directory,
a limited system environment and disabled network access. A missing or failed
sandbox prevents the shell operation. Choose a project directory when enabling
writes. This option applies to the batch shell. Use installed system tools
available inside the sandbox.

## Review a branch

`mnemoai review --base main [--head COMMIT]` reviews the committed diff from
the merge base. It loads applicable root and ancestor-directory `REVIEW.md`
files from the trusted base commit. Findings have priority, path, line and
description. Cited lines are validated against the supplied hunks. The result
identifies omitted or truncated evidence. Use `--without-criteria` to inspect
the same change without repository criteria.

For a labelled comparison, supply a JSON array to `mnemoai review-eval cases.json`:

```json
[
  {
    "base": "main~1",
    "head": "main",
    "expected": [{ "path": "src/example.py", "line": 12 }]
  }
]
```

Each case runs the configured model twice. Counts measure file/line agreement
with the labels, including missed and unmatched locations. Human assessment
remains necessary to judge the substance of a finding.

## Recover an unfinished task

Use `/task start OBJECTIVE | COMPLETION CONDITION` to opt into local execution
records. The condition is optional. `/task list` shows IDs for the current
profile and project. `/task status ID` includes action receipts, worker results,
status and any completed answer. `/task resume ID` restores the objective,
follow-up guidance and bounded evidence. The startup resume picker can offer
tasks associated with the selected session. `/task cancel ID` marks a task
cancelled.

After interruption, a completed write or submission can return its recorded
receipt. Recovery verifies a built-in create against its requested file contents
and follows a recorded remote job handle. For a single explicit Git push, it
checks the destination ref against the saved commit. For an identifiable
`gh pr create`, it queries the original repository for the matching head,
base, owner, commit and supplied title. An ambiguous result remains pending.
A parent can resume an interrupted
worker by its saved ID and reuse the other workers' completed reports.
A started action whose outcome remains uncertain needs reconciliation.
Inspect the actual file, job or remote state, then use
`/task resolve TASK_ID STEP_ID done` or `/task resolve TASK_ID STEP_ID retry`.
MCP jobs that support status retrieval can be checked by their original handles.
Only one process can own a task at once. Completed and cancelled tasks have
terminal states. An open terminal can show interim output while workers finish.
Task evidence, including prompts and bounded tool results, lives under the
active profile's `work/` directory.

## Checkpoints and worktrees

`/checkpoints on` starts capturing edits made by the built-in write tools in
this project. Use `/checkpoints list`, `/checkpoints preview ID`, then
`/checkpoints restore ID` to confirm an individual restore. Creation checkpoints
can remove the created file. If its current contents differ from the recorded
post-edit contents, restore refuses. The store retains up to 100 eligible
UTF-8 regular-file edits of at most 1 MiB per file. External commands, Git
metadata, credential-like paths and files outside the project are excluded.
Capture is opt-in per session; `/checkpoints off` stops it. `/rewind` still
controls conversation history.

`/worktree create NAME` creates a sibling Git worktree with a new
`mnemoai/NAME` branch. Start MnemoAI in the printed directory for independent
editing. `/worktree list` lists existing checkouts. `/open PATH:LINE` displays
the surrounding source. `/diff --side` opens a split conversation/change view
in wide interactive terminals.

## Provider and evaluation controls

`/models list` queries the configured Ollama, MLX, OpenAI-compatible, or Nebius
endpoint, or lists text foundation models in the configured Bedrock region.
`/params show` lists the selected adapter's controls and `/params` edits them.
`/doctor` includes rate limits observed during this session.
`/context` reports the assembled input estimate, selected tools and output
reservation from the latest budget check. `LLM.OUTPUT_RESERVE_TOKENS` overrides
the reply reservation. Counts are estimates; provider-reported usage is shown
separately. `/budget N` stops accepting new top-level requests when reported
session use reaches N tokens. Calls already in progress and calls that return
no usage can exceed that threshold. `/budget off` removes it. `/usage` shows
recognized rate-limit fields when the provider returns them. OpenAI-compatible
chat requests can opt in to response headers with `LLM.REPORT_RATE_LIMITS: true`.

`mnemoai eval --json` runs greeting, external tool selection, ignore-rule edit,
and interrupted-job cases in temporary projects and conversation state. Use
`--case greeting|catalog|edit|recovery` for one case and `--eager` to compare
the previous eager discovery and routing behavior. Reports record the selected
schemas and connector readiness at actor dispatch, router and actor timings,
observed tool calls, provider usage, and fixture outcomes.
Each evaluation calls the configured model and hosted providers may charge.

## Remote MCP

An MCP server can specify a `url` for Streamable HTTP. HTTPS is required
except on loopback. Use `bearer_env` to read a bearer token from an environment
variable. For OAuth client credentials, configure
`oauth: {"issuer":"https://auth.example","client_id_env":"CLIENT_ID","client_secret_env":"CLIENT_SECRET"}`.
For user sign-in, specify `flow: "authorization_code"`, an issuer and optional
`client_id_env` and `redirect_port` in that object. Run `/mcp login SERVER` to
open the browser explicitly. The MCP SDK handles authorization and token
exchange. User tokens live in private files under the active profile.

Remote HTTP tools default to asking. A connector may set `default_permission`
and a `permissions` list with entries such as
`{"tool":"create_issue","arguments":{"repo":"sandbox-*"},"decision":"allow"}`.
Rules match original tool names and string argument globs. A matching deny
wins. `file_transfers` is a list of tool-name globs that require explicit
foreground consent even when a more general rule allows the tool.

For servers and tools advertising MCP task support, MnemoAI follows the
accepted ID, displays status and retrieves the result. Check `/mcp tasks` or
use `/mcp task SERVER TASK_ID` to retrieve an existing task after interruption.
Cancellation asks the server to cancel when it advertises that capability.

### Read a long foreground command result

When `execute_bash` returns a shortened preview, its result includes an output ID, byte counts and retained byte counts for stdout and stderr. Use `/output ID stdout 40000 2048` to read a section without executing the command again. The model can call `read_shell_output` with the same ID, stream, byte offset and byte limit. Each read returns up to 32 KiB. Capture retains the first 8 MiB per stream. Logs expire after seven days, and older captures are evicted when the profile reaches 64 MiB. A conversation and its resumed continuations share access within the project. A new conversation gets a separate namespace. Disabling session persistence keeps these logs temporary.
