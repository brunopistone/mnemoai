"""The shared model↔tool execution loop (agent-arg helper).

One tool call, start to finish: normalize args, enforce worker tool scope, answer
client-side stubs, resolve the tool, then the gates in their required order — plan mode blocks
BEFORE anything else (a blocked tool must never even ask), then the user's
``PreToolUse`` hooks, then the confirmation prompt — and finally ``_invoke_tool``,
where the post-call gate lives. A hook's ``deny`` ends the call; its ``allow``
satisfies only the confirmation prompt, never the block above it. Every branch
emits exactly one ``ToolMessage`` per ``tool_call_id``: an unanswered id is a
provider-level error, so there is no path out of here that skips the reply. A call
that SUCCEEDS is also noted in the session's file ledger (the source of
``/files``) — here rather than in either caller, for the same reason as the gates.

This existed as two near-identical copies, in ``_execute_tools`` (main loop) and
``_run_worker_loop`` (sub-agents + orchestrator waves) — ~70 lines each, ~39 of
them byte-identical. Both carry the plan-mode hard block and the destructive-tool
confirmation gate, which is exactly the logic that must not drift between the
paths: the ``str(e) or repr(e)`` fix for a bare ``TimeoutError``'s empty ``str()``
was applied to the foreground copy only, so for a release the worker logged a
blank error, and the worker never logged the tool-not-found warning at all.

The remaining differences between the two paths are real parameters, not
branches: ``quiet`` (a sub-agent suppresses display), ``activity`` (the TUI panel
sink; None makes those calls dead), ``spawn_results`` (the main loop batches
parallel ``spawn_agent`` calls, a worker runs its one spawn inline) and
``log_label``, which only keeps the two paths distinguishable in a log file when
sub-agents run concurrently.

``messages`` is appended to IN PLACE rather than returned. The worker's list is
the same one the next iteration re-streams and that ``saveable`` slices at every
exit, and a ``KeyboardInterrupt`` (the UI's cancel — a ``BaseException``, so
deliberately not caught below) must leave the calls already answered in place;
returning a list would discard the aborted round.

Takes the agent as the first arg and dispatches back through its own methods, so
an override on a bare ``__new__`` test stub still intercepts — the
``plan_policy``/``confirmation_gate`` collaborator pattern.
"""

import json
import sys
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.messages import BaseMessage, ToolMessage

from mnemoai.client import hooks
from mnemoai.client.agent import ask_user, confirmation_gate, supervised_turn
from mnemoai.client.agent.agent_activity import ActivitySink
from mnemoai.utils import execution_context
from mnemoai.utils.console import colored_diff, tone
from mnemoai.utils.logger import logger
from mnemoai.utils.review_protocol import ReviewStopped
from mnemoai.utils.tool_results import is_error_result, is_unchanged_result


def run_tool_calls(
    agent,
    tool_calls: Sequence[Dict[str, Any]],
    tools: Sequence[Any],
    messages: List[BaseMessage],
    quiet: bool = False,
    activity: Optional[ActivitySink] = None,
    spawn_results: Optional[Dict[str, str]] = None,
    log_label: str = "Tool execution",
    strict_tools: bool = False,
    guard=None,
) -> None:
    """Run ``tool_calls``, appending one ToolMessage each to ``messages``."""
    capture = getattr(agent, "_review_capture", None)
    if getattr(getattr(agent, "_review_excluded", None), "value", False):
        capture = None
    for call in tool_calls:
        name = call["name"]
        tool_id = call["id"]
        args = agent._normalize_tool_args(call["args"])
        workspace = execution_context.for_agent(agent)
        if workspace is not None and name in {
            "fs_read",
            "fs_write",
            "file_edit",
            "glob_search",
            "grep_search",
        }:
            key = "file_path" if name == "file_edit" else "path"
            if isinstance(args.get(key), str):
                args = {**args, key: workspace.resolve(args[key])}

        def reply(content, status="blocked", evidence=None):
            if guard is not None:
                notice = guard.observe(name, args, content, status)
                if notice:
                    content = _with_progress(content, notice)
            _reply(messages, tool_id, name, content, status)
            if capture is not None:
                capture.record(
                    name, args, content if evidence is None else evidence, status
                )

        def stopped():
            return getattr(agent, "_cancelled", lambda: False)() or (
                activity is not None and activity.is_cancelled()
            )

        if stopped():
            reply("Cancelled: this tool was not started.", "cancelled")
            continue
        policy = vars(agent).get("_execution_policy")
        if getattr(type(agent), "_greeting_only", None) and agent._greeting_only():
            reply("A greeting needs no tools. Reply directly.", "blocked")
            continue
        if policy and (reason := policy(name, args)):
            reply("Blocked: " + reason, "blocked")
            continue
        if strict_tools and name == "discover_external_tools":
            reply(
                "External tools must be selected by the parent before delegation.",
                "blocked",
            )
            continue

        budget = supervised_turn.budget_for(agent)
        if budget is not None:
            try:
                budget.check()
            except ReviewStopped as exc:
                reply(f"Blocked: {exc}. No new tool was started.")
                continue
            if name == "start_background_task" or (
                name in {"spawn_agent", "resume_agent"}
                and args.get("run_in_background", True)
            ):
                reply(
                    "Blocked: automatic review corrections cannot launch detached work. "
                    "Use foreground tools or a foreground sub-agent within the same budget."
                )
                continue

        # Batched workers may already have completed before an earlier call in
        # this reply loop exhausts the guard. Preserve their results without
        # executing anything again or claiming that they were never started.
        precomputed = (
            name == "spawn_agent"
            and spawn_results is not None
            and tool_id in spawn_results
        )
        if (
            not precomputed
            and guard is not None
            and (guard.exhausted or guard.repeated(name, args))
        ):
            reply(guard.refuse(name), "stalled")
            continue

        if strict_tools and not any(t.name == name for t in tools):
            # Give interactive tools their precise refusal without dispatching
            # ANY executable handler ahead of the worker's allowlist.
            if name == "exit_plan_mode" and confirmation_gate.is_unattended(agent):
                notice = confirmation_gate.PLAN_APPROVAL_UNAVAILABLE
            elif name == "ask_user_question" and confirmation_gate.is_unattended(agent):
                notice = ask_user.format_unavailable(ask_user.WORKER_UNAVAILABLE_REASON)
            elif any(t.name == name for t in agent.tools):
                notice = f"Blocked: tool '{name}' is not allowed for this worker."
            else:
                notice = f"Tool not found: {name}"
            logger.warning(notice)
            reply(notice)
            continue

        # exit_plan_mode / spawn_agent / resume_agent / ask_user_question are
        # handled client-side, not via MCP, so they're never looked up below.
        client_side = name in {
            "exit_plan_mode",
            "spawn_agent",
            "resume_agent",
            "ask_user_question",
        }
        if (
            client_side
            and not precomputed
            and hooks.matching(hooks.active(), hooks.PRE_TOOL_USE, name)
        ):
            pre = agent._run_hooks(hooks.PRE_TOOL_USE, name, args, quiet=quiet)
            if pre.denied:
                reply(agent._hook_deny_message(name, pre.reason))
                continue
            if stopped():
                reply("Cancelled: this tool was not started.", "cancelled")
                continue
        client_msg = agent._client_side_tool_message(name, args, tool_id, spawn_results)
        if client_msg is not None:
            if guard is not None:
                notice = guard.observe(
                    name,
                    args,
                    client_msg.content,
                    "failed" if client_msg.status == "error" else "client_result",
                )
                if notice:
                    client_msg = client_msg.model_copy(
                        update={"content": _with_progress(client_msg.content, notice)}
                    )
            messages.append(client_msg)
            if capture is not None:
                capture.record(name, args, client_msg.content, "client_result")
            continue

        if activity is not None:
            activity.tool_call(name, args)

        # The caller's subset first, then every tool (a worker's subset is narrow).
        tool = next((t for t in tools if t.name == name), None)
        if not tool and not strict_tools:
            tool = next((t for t in agent.tools if t.name == name), None)

        if not tool:
            logger.warning(f"Tool not found: {name}")
            reply(f"Tool not found: {name}")
            continue

        # Plan mode: hard-block mutating/exec tools, ABOVE the confirm gate.
        if agent._is_blocked_by_plan_mode(name, args):
            reply(agent._plan_mode_block_message(name))
            continue

        from mnemoai.client.mcp.remote_mcp import permission

        rule = permission(tool, args)
        if rule == "deny" or (
            rule == "ask"
            and (
                confirmation_gate.is_unattended(agent)
                or not sys.stdin.isatty()
                or not agent._prompt_confirm(
                    "Allow external tool?", f"{name}: {str(args)[:400]}", "external"
                )
            )
        ):
            reply("Blocked by the configured external tool permission.", "blocked")
            continue
        # User hooks, BELOW plan mode and ABOVE the prompt: a deny is final, but an
        # allow only satisfies the confirmation gate — it can't reach past the
        # block above it or the server-side floors.
        pre = agent._run_hooks(hooks.PRE_TOOL_USE, name, args, quiet=quiet)
        if stopped():
            reply("Cancelled: this tool was not started.", "cancelled")
            continue
        if pre.denied:
            reply(agent._hook_deny_message(name, pre.reason))
            continue

        # Hard gate: confirm destructive tools before running.
        if not (pre.allowed or agent._confirm_tool(name, args)):
            unattended = (
                getattr(agent, "_spawn_depth", 0) > 0
                or getattr(agent, "_is_headless", lambda: False)()
            )
            notice = (
                "Blocked: this unattended action was not pre-approved. No human "
                "confirmation was requested. Use an approved plan, session trust, "
                "or an applicable /auto tier."
                if unattended
                else "User declined to run this command."
            )
            reply(notice)
            continue

        try:
            if stopped():
                reply("Cancelled: this tool was not started.", "cancelled")
                continue
            if budget is not None:
                budget.check()  # approval/hook waits do not extend the shared deadline
            logger.debug(f"{log_label}: {name} with args: {args}")
            from mnemoai.client.tasks.durable_task import effect, worker_task

            journal = worker_task.get() or vars(agent).get("_durable_task")
            with execution_context.use(workspace):
                token, retained = (
                    journal.before(name, args, getattr(workspace, "cwd", None))
                    if journal
                    else (None, None)
                )
                if retained is not None:
                    reply(retained, "completed")
                    continue

                scope = effect.set((journal, token) if token else None)
                try:
                    # Only the foreground conversation issued these references.
                    # Keep its lookup under the same policy, hooks and approvals
                    # as an ordinary read, even for a foreground worker.
                    history = None
                    if (
                        name == "read_tool_result"
                        and not strict_tools
                        and not getattr(tool, "external_server", "")
                    ):
                        history = getattr(
                            getattr(agent, "_task_context", None),
                            "research_history",
                            None,
                        )
                    if history is not None:
                        result = history.read(
                            args.get("reference", ""), args.get("offset", 0)
                        )
                    else:
                        result = agent._invoke_tool(tool, name, args, quiet=quiet)
                except BaseException:
                    if journal and not journal.owner.closed:
                        journal.after(token, "No confirmed outcome", uncertain=True)
                    raise
                finally:
                    effect.reset(scope)
                if journal and not journal.owner.closed:
                    journal.after(token, result, uncertain=is_error_result(result))
            if workspace is not None and name == "execute_bash":
                workspace.observe(result)
            # Note the file this call touched, for /files and /diff. AFTER the
            # call, so a refused or failed one leaves no trace.
            failed_result = is_error_result(result)
            if not failed_result and not is_unchanged_result(result):
                agent._record_file_activity(name, args)
            if (
                not quiet
                and getattr(agent, "verbose", False)
                and name in {"fs_write", "file_edit", "execute_bash"}
            ):
                try:
                    details = json.loads(result) if isinstance(result, str) else result
                except ValueError:
                    details = None
                if isinstance(details, dict):
                    if details.get("formatter") and details.get("final_diff"):
                        printable = "".join(
                            c
                            for c in details["final_diff"]
                            if c in "\n\t" or c.isprintable()
                        )
                        print(
                            tone("Formatted changes:", "heading")
                            + "\n"
                            + colored_diff(printable),
                            flush=True,
                        )
                    if details.get("output_id"):
                        label = "Full command output: "
                        if details.get("retention_truncated"):
                            label = tone(
                                "Saved output (retention limit reached): ", "warning"
                            )
                        print(
                            label
                            + tone("/output " + details["output_id"], "identifier"),
                            flush=True,
                        )
            content = agent._truncate_tool_result(str(result))
            event = (
                hooks.POST_TOOL_USE_FAILURE if failed_result else hooks.POST_TOOL_USE
            )
            post = agent._run_hooks(event, name, args, str(result), quiet=quiet)
            reply(
                _with_context(content, post),
                "failed" if failed_result else "completed",
                result,
            )
            if activity is not None:
                if failed_result:
                    activity.tool_error(name, str(result))
                else:
                    activity.tool_result(name, str(result))
        except ReviewStopped as e:
            reply(f"Blocked: {e}. No new tool was started.")
        except Exception as e:
            # `str(e) or repr(e)` — a bare TimeoutError has an empty str(), so this
            # logged the label and nothing else. (`e or …` would NOT work: an
            # exception is truthy.)
            logger.error(f"{log_label} error: {str(e) or repr(e)}")
            if activity is not None:
                activity.tool_error(name, str(e))
            failed = agent._run_hooks(
                hooks.POST_TOOL_USE_FAILURE, name, args, str(e) or repr(e), quiet=quiet
            )
            reply(_with_context(agent._tool_error_message(name, e), failed), "failed")


def _with_progress(content, notice):
    """Keep structured success/error fields intact when adding recovery advice."""
    try:
        data = json.loads(content) if isinstance(content, str) else content
    except (ValueError, TypeError):
        data = None
    if isinstance(data, dict):
        return json.dumps({**data, "progress_notice": notice}, ensure_ascii=False)
    return f"{content}\n\n[Tool progress] {notice}"


def _with_context(content: str, outcome) -> str:
    """Append a hook's ``additionalContext`` to a tool result, if it added any."""
    return f"{content}\n\n[Hook] {outcome.context}" if outcome.context else content


def _reply(
    messages: List[BaseMessage],
    tool_id: str,
    name: str,
    content: str,
    outcome: str = "completed",
) -> None:
    """Answer one tool call. Every branch above goes through here — an
    unanswered tool_call_id makes the provider reject the next turn."""
    messages.append(
        ToolMessage(
            content=content,
            tool_call_id=tool_id,
            name=name,
            status="success" if outcome == "completed" else "error",
            additional_kwargs={"execution_outcome": outcome},
        )
    )
