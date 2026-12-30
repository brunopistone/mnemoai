# Orchestration & sub-agents

## Query Routing

When enabled, routing selects tools for the main model. Clear requests to elaborate on the preceding answer, such as “Can you give me a concrete example?”, go directly to that model with the previous tool selection when available. This reduces noise for the model and improves response quality.

**Categories:**

| Route       | Description                                 | Tools Available                                              |
| ----------- | ------------------------------------------- | ------------------------------------------------------------ |
| `simple_qa` | Greetings, explanations, general knowledge  | Meta tools and configured external MCP tools                 |
| `code`      | File ops, code editing, git, shell commands | fs_read, fs_write, file_edit, execute_bash, git, search, etc |
| `research`  | Web search, URL fetching                    | web_search, web_crawler                                      |
| `knowledge` | Document reading, indexing, RAG queries     | pdf/csv/docx/json readers, RAG tools, fs_read                |
| `full`      | Multi-category or ambiguous tasks           | All tools (fallback)                                         |

**How it works:**

1. A local match handles clear cases. Other requests use a short model call to classify the query.
2. The agent node binds only the tools for that category
3. A `full` classification gives the main agent all tools. A separate `parallel` classification indicates independent deliverables that can justify a planning call.
4. The classifier prompt is customizable via `ROUTING_PROMPT` in `prompts.yaml`
   (all prompts live there, separate from `config.yaml`)

**Configuration:**

```yaml
# config.yaml — toggle
ENABLE_ROUTING: true

# prompts.yaml — the classifier prompt
ROUTING_PROMPT: |
  # Custom classifier prompt (optional, has a sensible default)
  ...
```

**Classification can run on its own model.** It produces a one-word label, so a
large reasoning model spends real latency on it — on every turn. Point the
`ROUTER` area at something small:

```yaml
AREA_MODELS:
  ROUTER: qwen3.5:1.7b
```

On a local server the small model has to be **served** as well: Ollama loads it on
demand, but a single-process server (MLX, `llama-server`, vLLM) only answers for
the models it was launched with, and a name it doesn't serve falls back to the chat
model instead of failing.

`/models` sets it without editing YAML (it lists a **Router model** row, which
starts by asking whether to keep using the chat model). See
[per-area models](../configuration/area-models.md#per-area-models-area_models) for the full
shape (any partial `MODEL_ID`, including a different provider).

## Orchestrator-Workers

When enabled alongside routing, the orchestrator runs only for a `parallel`
classification. The main agent handles ordinary follow-ups, uncertain classifications
and dependent workflows directly. Word count does not trigger planning.
A customized classifier prompt can use the `parallel` label to opt in. Existing
tool categories retain their tool bindings.

Completed background reports return to the main agent for consolidation rather
than being automatically decomposed into another worker group.

**How it works:**

1. **Orchestrator**: For a parallel request, the planner receives the current request and a bounded text view of recent conversation and tool outcomes. Ordinary workflows return one `full` task for the main agent.
2. **Workers**: The graph only selects workers when the plan contains work that can run independently. A purely dependent plan returns to the main agent with the original request and context. For independent plans, each worker receives category tools and waits for its declared `depends_on` results; concurrency is bounded by `SUBAGENT_MAX_CONCURRENCY`.
3. **Aggregator**: If there were multiple subtasks, a final LLM call synthesizes all worker results into a single coherent response.

**Example flow for "Read this PDF and write a summary to a file":**

```
Main agent:
  Read the PDF → prepare the summary → save the file
  No worker or aggregation call needed.
```

**Example flow for "Investigate X and Y independently" (parallel):**

```
Orchestrator decomposes into (no dependencies between them):
  [Running 2 steps in parallel]
  [Step 1/2: Investigate X]   → worker  ┐ run
  [Step 2/2: Investigate Y]   → worker  ┘ together
  [Synthesizing results...]                               → aggregator
```

**Configuration:**

```yaml
# config.yaml — toggles
ENABLE_ROUTING: true # Required
ENABLE_ORCHESTRATION: true # Enables planning for the parallel route

# prompts.yaml — customize the prompts (optional; sensible defaults bundled)
# ORCHESTRATOR_PROMPT: |      # decomposition prompt (teaches the depends_on field)
# AGGREGATOR_PROMPT: |        # synthesis prompt

# LLM — bounds how many independent subtasks run at once (shared with sub-agents)
LLM:
  SUBAGENT_MAX_CONCURRENCY: 4 # 1 = force sequential
```

**Decomposition can run on its own model too** — with the opposite trade-off to
the router. A bad split wastes the whole task, so this is the one internal call
that may deserve a _bigger_ model than the one answering:

```yaml
AREA_MODELS:
  ROUTER: qwen3.5:1.7b # small: it only picks a label
  ORCHESTRATOR: qwen3.5:32b # large: the split decides everything downstream
```

The workers and the aggregator keep using `MODEL_ID` — the aggregator writes the
answer you read, so it stays on the main model by design. Both areas are offered
by the first-run configurator (once the toggle above is on) and by `/models`
afterwards. Details in
[per-area models](../configuration/area-models.md#per-area-models-area_models).

**When orchestration is disabled**, `full` routes use all tools in a single agent loop (the previous behavior). No regression. Distinct from model-initiated **sub-agents** (`spawn_agent`): the orchestrator is framework-driven (it decomposes complex `full` queries for you), while sub-agents are the model's own on-demand delegation — both now share the same bounded concurrency engine.

## Interrupted model responses

A dropped response, including Bedrock's
`Incomplete Bedrock response stream: missing messageStop event`, is retried
inside the same worker. The retry reissues the interrupted model request with
its existing context; it does not restart the whole sub-agent or replay tools
that already completed. Tool calls from an unfinished response are not executed.
The agent stays running while retrying and can finish normally after recovery.

`LLM.MAX_RETRIES` controls additional attempts: the templates set 5, allowing up
to 6 attempts for one interrupted model request. `0` disables those retries.
The existing delay/backoff and jitter apply. Restart the app after changing the
retry count. Authentication/validation errors are not blindly retried.

For chat calls through OpenAI, Anthropic, MLX and Mantle, automatic SDK retries
are disabled so they do not multiply the application's attempts. An explicit
supported SDK retry override remains an intentional configuration choice.

Retries remain finite. If recovery is exhausted, the run is marked failed and
its parent is notified; completed filesystem work is not rolled back. Cancelling
during backoff stops further requests, and a stopped background run is finalized
rather than left running. No background approval prompt is introduced.

Stop is checked before each new tool dispatch and after hook/approval waits.
Already completed results survive interruption. `/clear` requests stop for old
workers and suppresses their automatic delivery into the new conversation;
their retained records can still be resumed explicitly.

Each worker owns its execution directory. A shell `cd` affects that worker's
subsequent shell, Git and relative file calls, not a sibling or the parent.
The directory travels as private metadata to the built-in MCP server; external
servers do not receive it. Absolute paths retain their usual meaning, and file
confirmation/plan checks see the resolved target before execution.

## Sub-agents (`spawn_agent`)

Distinct from the orchestrator (which the framework drives), sub-agents are
**model-initiated**: the assistant can call the `spawn_agent` tool to hand a
self-contained task to a fresh sub-agent that runs in its **own isolated
context** and returns **only its final report**. The sub-agent's intermediate
tool calls never enter the main conversation, so the assistant's context stays
clean during search-heavy or multi-step work.

The assistant works directly by default. It delegates when you or applicable
project/skill instructions request it, or when a clear benefit outweighs the
extra calls, latency and coordination: substantial independent work, a bounded
investigation with large intermediate output, or an independent review.
Small edits, a few file reads, targeted searches and routine checks stay in the
main loop. Parallel tool calls can often do the work without additional agents.
Delegated tasks should have distinct deliverables and avoid overlapping edits.

**How it works:**

1. The assistant calls `spawn_agent(agent_type, prompt, description)` with a
   complete, self-contained brief (the sub-agent doesn't see the conversation).
2. The sub-agent runs its own model↔tool loop with its type's tool allowlist and
   system prompt, then returns a concise report.
3. The assistant summarizes that report for you (the raw result isn't shown
   directly).

The sub-agent runs **quietly**: its internal steps (searches, file reads,
reasoning) don't stream to your terminal — you see a compact status line
(`… N sub-agents running`) while it works, and only its final report comes back.
For **independent** investigations the assistant can spawn several sub-agents in
one turn and they run **in parallel** (bounded by `LLM.SUBAGENT_MAX_CONCURRENCY`,
default 4; set it to 1 to force sequential). Spawned sub-agents and
parallel/background orchestrator workers never open approval prompts:
unapproved destructive calls are refused. Inline foreground orchestrator steps
can ask for approval; inherited headless/spawn restrictions are preserved.
Read-only actions and actions already authorized by session trust, confirmation
toggles, an approved plan, the current `/auto` tier, or a hook can run. Tool
scopes, plan mode, hook denials, and server-side safety checks remain enforced.
Setting `run_in_background=false` changes only when the report returns; it does
not give a sub-agent a way to ask for permission.

**Background sub-agents.** For a long task you don't want to wait on, the
assistant can run a sub-agent **in the background**: the call returns right away
and you keep working. `LLM.SUBAGENT_MAX_CONCURRENCY` also limits active background
agents; additional jobs wait for a slot and remain visible/cancellable in the
agents panel. When one finishes, its report **surfaces automatically** —
if you're idle, the assistant speaks up on its own to deliver it; during a turn,
it's collected after tool results or before the turn closes. Reports arriving
during wrap-up trigger a follow-up automatically, without requiring another message.
Partial responses are labelled **interim updates** while agents are running or
reports await delivery; the assistant consolidates the reports before presenting
a final conclusion. You can keep typing, and queued messages take priority over
automatic delivery. Off-TTY, reports are collected during a running turn or on
your next request; idle automatic delivery requires the pinned interactive UI.
Because a background sub-agent
has no terminal to prompt on, it **refuses unapproved mutations without
prompting**. `/auto off` does not authorize delegated writes or shell commands.
A flagged git override without prior trust is refused immediately. The
assistant can also **resume** a finished sub-agent with a follow-up ("now also
check the tests"), which continues it with its prior work as context — this
works even after restarting the app or loading a saved conversation, because
each run's brief and report are saved to disk.

**Built-in agent types:**

| Type              | Tools                   | Use for                                                   |
| ----------------- | ----------------------- | --------------------------------------------------------- |
| `general-purpose` | All tools               | Multi-step tasks that may research **and** make changes   |
| `explore`         | Read-only (search/read) | Locating code, tracing how things work, gathering context |
| `plan`            | Read-only (search/read) | Investigating, then returning a step-by-step plan         |

`explore` and `plan` cannot edit files or run commands. Nested spawning is
blocked (a sub-agent can't spawn its own sub-agents). Each type's system prompt
lives in `prompts.yaml` (`SUBAGENT_GENERAL_PROMPT`, `SUBAGENT_EXPLORE_PROMPT`,
`SUBAGENT_PLAN_PROMPT`) and can be customized.

**Custom agent types.** Define your own by dropping a markdown file in
`~/.mnemoai/agents/` (one file per agent, e.g. `reviewer.md`):

```markdown
---
name: reviewer # optional; defaults to the filename (reviewer)
description: Reviews a diff for bugs and style issues. Read-only.
tools: fs_read, grep_search, glob_search # optional allowlist; omit or "*" = all tools
---

You are a meticulous code reviewer. Given a diff or set of files, identify
bugs, edge cases, and style issues, then return a concise prioritized report.
```

- `description` is required (it's what the assistant reads to decide when to
  spawn the type); `name` and `tools` are optional.
- `tools` may be a YAML list or a comma-separated string; omit it (or use `*`)
  for the full toolset. `fs_read`/`describe_image` are always available;
  `spawn_agent` (no nested spawning) and `ask_user_question` (a sub-agent has no
  direct user — see [Questions the Assistant Asks
  You](productivity-tools.md#questions-the-assistant-asks-you)) are always
  removed, regardless of the list.
- The markdown body is the sub-agent's system prompt.
- A custom type **overrides** a built-in of the same name.
- Bad or incomplete files are skipped (reported, never fatal).

There's no `/agents` command: agents are authored as files and discovered
automatically. All available types (built-in + custom) are listed to the
assistant, which decides when to spawn one — you don't invoke them directly.
