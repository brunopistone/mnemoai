# Codex guide to MnemoAI

MnemoAI is a Python terminal assistant that can run local or hosted models, call Model Context Protocol (MCP) tools, queue work while a response streams, and resume conversations in the directory where they started. LangGraph runs the agent, LangChain connects model providers, and FastMCP exposes tools. Its persistent state lives in a user-controlled app home. Python package paths below are relative to `src/mnemoai/`. For a subsystem change, read its section in `CLAUDE.md` alongside the owning module and its regression tests. [Detailed file map](ARCHITECTURE.md#detailed-file-map) · [Subsystem conventions](CLAUDE.md#key-patterns)

## Where new files belong

- Extend the module that owns the behavior when the change fits. When a new file is warranted, place it alongside related code in the most specific existing domain package. For example, put session replay code in `src/mnemoai/client/sessions/` and its unit tests in `tests/unit/sessions/`.
- Reserve the repository root for project-wide files such as build metadata, the installer, and contributor guidance. Use a package root for package-wide responsibilities such as a public entry point or a facade. Apply the same rule to broad directories such as `client/`, `utils/`, and `tests/unit/`.
- Create a descriptively named subpackage when related modules form a distinct responsibility. Put feature documentation in the corresponding section of `docs/`. When moving files, update imports, fixtures, package-data references and documentation links together. [Package layout](ARCHITECTURE.md#package-layout)

## Follow a turn through the application

1. `mnemoai.entry:cli` dispatches interactive startup to `main.py`, batch `exec` and `review` to `client/batch.py`, and evaluations to their own entry points. Keep provider imports lazy. Batch JSON consumers depend on stdout containing machine-readable output and diagnostics going to stderr.
2. `client/ui/chat_interface.py` handles slash commands and submits prompts to `LangGraphClient.query()` in `client/client.py`. The client assembles steering, session context and relevant memory. Keep the original user request available separately for routing, transcript labels and task continuation.
3. `client/agent/agent.py` runs the graph. When routing is enabled, the classifier selects the tool set for the request. The main model can call tools, receive results and run again. Orchestration can hand subtasks to workers and aggregate their results. Use the existing graph nodes, tool loop, and cancellation handling for changes that affect these paths. [Routing and workers](docs/guides/orchestration.md)
4. Record usage as model calls complete. At turn completion, preserve the exchange in the session log, finish any enabled review, and run the configured learning steps. The UI checks for undelivered worker reports before showing `done`. A status update during a running task preserves the original request and accepted guidance.

## Model providers and context accounting

**Adding or changing a provider.** Start with the relevant chat, vision or embeddings controller in `models/controllers/`. Connect its declared `PROVIDERS` entry to the matching initialization or embedding method. Register the connection and inference fields for each supported role in `models/provider_params.py`. The controllers use this registry to build requests, and the configurator uses it to display and prune settings. Use `models/providers/` for provider-specific connections and counters and `models/chat_models/` for LangChain adapters.

Area overrides for routing, orchestration, review and summarization go through `models/area_models.py` and `LangChainLLMController.build_model_variant()`. Switching providers must drop the previous provider's credentials and endpoint. Exercise the same paths users take through `/config`, `/models`, `/params`, and model inspection. For a tool-capable provider, test a streamed tool call, its result, and a follow-up after a transcript round trip. Gemini's adapter and tests are a worked example. [Provider configuration](docs/configuration/models.md) · [Gemini controller tests](tests/unit/providers/test_gemini_provider.py)

**Measuring context.** `client/context/request_budget.py` measures the assembled main request after routing, including the system instructions, messages and bound tools. The footer percentage uses the configured conversation window as its denominator. A fresh or restored chat shows a dash until a count exists. Use a provider's count-only path when available. Otherwise, use input usage from the normal reply to decide whether to compact. Generating a separate reply just to count tokens would bill that input again.

Use `client/context/usage_tracker.py` for session-wide token totals, including router, reviewer and worker calls. Auxiliary calls contribute to `/usage`. The footer reads the main conversation's input count. On compaction, preserve the recent tool-call/result pairs and the summary needed to continue. Invalidate the old measurement whenever history is replaced. [Context accounting](docs/features/context.md) · [Live accounting tests](tests/integration/test_token_accounting_live.py)

## MCP tools, permissions and workspace edits

- Register built-in tools through `ToolManager.register_tools()`. The in-process client uses memory streams, and `python -m mnemoai.server.server` serves stdio through the same factory. Keep blocking tool bodies synchronous so registration can offload them. Keep mutable shell directories, read versions, and background jobs scoped to their tool-server connection. [Adding tools](docs/development/tools.md)
- Optional external servers are discovered through `client/mcp/`. An unrelated first request should proceed while a connector starts. Cached names help select a connector. Before using a tool, obtain its current schema from the live MCP connection and run the normal permission checks. [External MCP servers](docs/guides/mcp.md)
- Keep plan-mode enforcement, required pre-tool hooks, interactive approval and server-side file and shell policies in the execution path. Apply them to foreground and worker calls. Spawned or background workers have no interactive approval channel. An inline foreground worker can use the existing foreground channel. Test both contexts when changing a tool gate. [Hook semantics](docs/guides/hooks.md) · [Execution invariants](CLAUDE.md#current-integrity-and-permission-invariants)
- File editing shares read-version checks, write transactions and formatting in `server/tools/files/`. An identical create returns `changed: false` and leaves the original file intact. Use the final on-disk bytes for diffs and checkpoints. [Workspace changes](docs/features/changes.md)

## Long-running tasks and peer review

The agent can continue across graph execution segments. Preserve the original request, accepted guidance, completed tool results and the next graph node at each checkpoint. Each worker owns its cancellation and progress state. Keep an unexecuted tool call pending across compaction so that it runs once. For durable tasks, `client/tasks/durable_task.py` records receipts and remote job handles. After an interruption, reconcile an uncertain write or submission with its actual destination before retrying. [Task recovery](docs/features/automation.md#recover-an-unfinished-task) · [Continuation tests](tests/unit/test_task_continuation.py)

During artifact review, the reviewer can assess strategy, changes and the final result. `client/reviews/` gathers bounded evidence such as tool outcomes, file snapshots and diffs. Only the acting model executes corrections, using its existing permissions. Preserve the distinction between a suggested verification and a command that actually succeeded. If evidence is incomplete or review is unavailable, report that state to the user. [Peer review](docs/guides/peer-review.md)

## Sessions, restarts and the terminal

Session transcripts in `client/sessions/` are append-only and scoped to the launch directory. Resume displays prior history and records new turns in a separate continuation. Restore the live context from the compaction checkpoint when present. Keep message encoding and decoding idempotent across repeated restores, including tool-call IDs, results and provider signatures. In the shared picker, Esc at startup opens a fresh chat, while Esc from `/resume` returns to the open chat. [Session behavior](docs/features/sessions.md)

For a configuration change that restarts the process, create the handoff before shutting down MCP. Carry the summary, save target, session label, draft input and modes forward. Preserve the handoff if restoration fails. Restart and resume tests should cover a compacted conversation and an existing `/save` target. [Restart regression tests](tests/unit/sessions/test_restart_state.py)

The pinned terminal keeps input available while output streams. Append completed answer lines to native scrollback once. Keep the unfinished tail live and place earlier provider reasoning above the answer. Preserve late reasoning in the saved conversation if answer lines have already scrolled. During a turn, Enter offers guidance at a checkpoint and Tab queues a separate turn. A focused dialog handles Esc before the running turn does. Verify rendering in a real terminal with a long answer, a tool call, resize and cancellation. [Terminal behavior](docs/features/terminal.md) · [Mid-turn input](docs/features/queue.md)

When changing a built-in slash command, update dispatch, help, completion and the reserved command names in `client/user_commands.py` together. Check both the pinned terminal and the plain input loop. User-defined commands expand only when the user invokes them. [Command reference](docs/reference/commands.md)

## Configuration, memory and retrieval

Resolve runtime paths with `utils/paths.py`. `MNEMOAI_HOME` controls the app home (default `~/.mnemoai`), and `MNEMOAI_CONFIG` selects a config file. Operational settings live in `config.yaml` and prompt text in `prompts.yaml`. Use `seed_example_files()` to deliver new bundled items on upgrade. Refresh shipped examples and preserve user-edited prompts, skills and commands. For shared state on disk, follow the owning store’s locking and atomic-write pattern so another running session can observe only a complete update. Keep imports usable with no personal config or live credentials.

`client/memory/` owns curated memory, episodes and the evidence-based playbook. Keep user preferences shared within a profile. Scope model-specific corrections and observed tool behavior by provider and model, and preserve the sequence of corrections from concurrent sessions. Treat recalled material as historical context. The current user request and tool policy determine which actions can run. MnemoAI's own runtime steering loader recognizes `STEERING.md` and `CLAUDE.md`. This root `AGENTS.md` guides Codex contributors. [Memory and steering](docs/guides/memory.md)

Document RAG lives in `server/tools/rag/`. Both document and episodic retrieval use shared helpers in `utils/retrieval/`. Preserve embedding model and endpoint identity with stored vectors. Propagate embedding failures on ingestion. Where stored text permits fallback, label BM25 results as keyword-only. Test interrupted writes and reopen an existing store when changing persistence. [Embedding provenance](docs/guides/memory.md#embedding-provenance)

## Development and verification

Every implemented feature and bug fix must have automated tests for its observable behavior. For each change, also exercise the existing functionality its callers rely on, including supported inputs, failure paths, and saved data where relevant. Check the existing suite first. When coverage is missing, add or extend tests in the same change. For a bug, reproduce the reported failure through the affected entry point and verify that the regression test passes with the fix. Keep provider regressions reproducible in CI with synthetic responses, and use integration or terminal tests for behavior that needs those boundaries.

The checkout uses `uv.lock` to resolve the runtime and development dependencies declared in `pyproject.toml`.

```sh
uv sync --frozen --extra dev --extra docs
uv run mnemoai --help
uv run python -m pytest tests/unit
uv run ruff check --select I .
```

- Start with the matching domain under `tests/unit/`. Run the full unit tier for changes shared across features. CI exercises Python 3.11–3.13 and a 60% coverage floor. Before handing back any implementation or bug fix, run `pyright --pythonpath .venv/bin/python` from the repository root. Resolve every Pyright error and warning across `src/` and `tests/`, including diagnostics visible in VS Code through Pylance. Fix the types or the code and keep standard checking enabled. Suppressions and lower diagnostic severity do not satisfy this check.
- Run `uv run python -m pytest -m integration` with `MNEMOAI_CONFIG` pointing to a working profile. For manual or terminal checks, use a temporary directory and a disposable `MNEMOAI_HOME`. Keep credentials out of fixtures and logs. Report the provider tested, prerequisite skips and any failure that passed on retry. The application log under `logs/mnemoai.log` in the app home retains the traceback behind a short terminal error. [Testing guide](docs/development/testing.md)
- For a move-only change, preserve executable logic and limit source edits to imports and path references. Compare test collection and check the installed wheel from outside the source tree. Exercise the console entry point and MCP server. For documentation changes, run `uv run mkdocs build --strict`.
- For a release, follow the project's versioning rules for documented commands, configuration and schemas. Update the changelog and package version, validate the wheel and source distribution, and verify the published artifacts and installer checks on GitHub Releases. [Release checklist](docs/development/releases.md#release-checklist)
