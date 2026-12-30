"""Per-request instructions and local progress checks for long-running work."""

import hashlib
import json
import queue
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from mnemoai.utils.request_intent import obvious_conversation
from mnemoai.utils.tool_results import is_error_result, is_unchanged_result

if TYPE_CHECKING:
    from mnemoai.client.context.research_history import ResearchHistory


class IncompleteResult(str):
    """A worker report that must not be promoted to a successful completion."""

    incomplete = True


class WorkerFileReferences:
    """Short, task-local fs_read arguments for exact paths observed in evidence."""

    _paths = re.compile(r"""(?:["'](/[^"'\n]+)["']|(?<![\w:/])(/[^\s"'<>\[\]{}`]+))""")

    def __init__(self, prompt):
        self.prompt = prompt
        self.by_path = {}
        self.by_ref = {}
        self.initial = self._register(prompt)

    def _register(self, text):
        found = {}
        for quoted, plain in self._paths.findall(text):
            path = quoted or plain.rstrip(".,;:!?)]")
            if len(path) < 40 or len(path) > 4096:
                continue
            if path not in self.by_path:
                if len(self.by_ref) >= 64:
                    continue
                ref = f"@file/{len(self.by_ref) + 1}"
                self.by_path[path] = ref
                self.by_ref[ref] = path
            found[self.by_path[path]] = path
        return found

    def present(self, messages):
        result = list(messages)
        for i, msg in enumerate(result):
            if (
                isinstance(msg, HumanMessage)
                and self.initial
                and msg.content == self.prompt
            ):
                result[i] = msg.model_copy(
                    update={
                        "content": self.prompt
                        + "\nFor a referenced file, pass the short reference as a string, "
                        'for example {"path":"@file/1"} for fs_read. It expands to the exact path. Read results also list '
                        "references. Only follow paths relevant to this assignment.\n"
                        + json.dumps(self.initial, ensure_ascii=False)
                    }
                )
            elif (
                isinstance(msg, ToolMessage)
                and msg.name == "fs_read"
                and isinstance(msg.content, str)
                and msg.status != "error"
            ):
                try:
                    data = json.loads(msg.content)
                except (TypeError, ValueError):
                    continue
                if isinstance(data, dict) and isinstance(data.get("content"), str):
                    refs = self._register(data["content"])
                    if refs:
                        result[i] = msg.model_copy(
                            update={
                                "content": json.dumps(
                                    {**data, "fs_read_path_references": refs},
                                    ensure_ascii=False,
                                )
                            }
                        )
        return result

    def resolve(self, response):
        calls = []
        changed = False
        for call in response.tool_calls:
            args = call["args"]
            path = args.get("path")
            if call["name"] == "fs_read":
                if isinstance(path, dict) and len(path) == 1:
                    ref, echoed = next(iter(path.items()))
                    if ref in self.by_ref and self.by_ref[ref] == echoed:
                        path = ref
                if isinstance(path, str) and path in self.by_ref:
                    call = {**call, "args": {**args, "path": self.by_ref[path]}}
                    changed = True
            calls.append(call)
        return (
            response.model_copy(update={"tool_calls": calls}) if changed else response
        )


def compact_read_repetitions(messages):
    """Represent long runs of identical numbered file lines once on model egress.

    Keep the stored tool result and all distinct lines. Repeated log lines,
    generated files and table padding otherwise crowd the next action out of
    a small model's attention even when the request fits its context window.
    """
    result = list(messages)
    for i, msg in enumerate(result):
        if (
            not isinstance(msg, ToolMessage)
            or msg.name != "fs_read"
            or not isinstance(msg.content, str)
            or len(msg.content) < 1400
        ):
            continue
        try:
            data = json.loads(msg.content)
        except ValueError:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("content"), str):
            continue
        lines = data["content"].splitlines(keepends=True)
        shortened = []
        start = 0
        while start < len(lines):
            first = re.match(r"^ *(\d+)\t(.*)$", lines[start].rstrip("\r\n"))
            end = start + 1
            if first:
                while end < len(lines) and lines[end].lstrip(" ") == (
                    f"{int(first[1]) + end - start}\t" + lines[start].split("\t", 1)[1]
                ):
                    end += 1
            if first is not None and end - start >= 8:
                shortened.extend(
                    [
                        lines[start],
                        f"[preceding line repeated {end - start - 1} times through line {int(first[1]) + end - start - 1}]\n",
                    ]
                )
            else:
                shortened.extend(lines[start:end])
            start = end
        content = "".join(shortened)
        if content != data["content"]:
            result[i] = msg.model_copy(
                update={
                    "content": json.dumps(
                        {**data, "content": content}, ensure_ascii=False
                    )
                }
            )
    return result


def compact_worker(compactor, messages, *, force, cancelled, timeout):
    """Allow a stopped worker to abandon a summary without mutating any history."""
    if compactor is None:
        return None
    result = queue.Queue()
    abandoned = threading.Event()

    def stopped():
        return abandoned.is_set() or cancelled()

    def run():
        try:
            if stopped():
                return
            result.put(
                (compactor(list(messages), force=force, cancelled=stopped), None)
            )
        except BaseException as error:
            result.put((None, error))

    threading.Thread(target=run, daemon=True).start()
    deadline = time.monotonic() + timeout
    try:
        while True:
            if cancelled():
                raise KeyboardInterrupt("worker stopped during compaction")
            if time.monotonic() >= deadline:
                return None
            try:
                value, error = result.get(
                    timeout=min(0.1, max(0.001, deadline - time.monotonic()))
                )
            except queue.Empty:
                continue
            if error is not None:
                raise error
            if cancelled():
                raise KeyboardInterrupt("worker stopped during compaction")
            return value
    finally:
        abandoned.set()


@dataclass
class TaskContext:
    """Keep the request verbatim while conversation summaries change around it."""

    request: str
    guidance: tuple[str, ...] = ()
    revision: int = 0
    had_tools: bool = False
    needs_follow_through: bool = False
    context: str = ""
    explicit_request: bool = False
    exact_reads: dict = field(default_factory=dict)
    research_history: "ResearchHistory | None" = None

    def remember_reads(self, turn):
        """Retain a bounded set of short read results through a task checkpoint."""
        calls = {}
        for message in turn:
            if isinstance(message, AIMessage):
                calls.update(
                    (c["id"], c) for c in message.tool_calls if c["name"] == "fs_read"
                )
            elif isinstance(message, ToolMessage) and message.tool_call_id in calls:
                call = calls[message.tool_call_id]
                if (
                    not isinstance(message.content, str)
                    or len(str(call["args"])) > 512
                    or message.status == "error"
                ):
                    continue
                if len(message.content) > 1400:
                    content = message.content
                    try:
                        parsed = json.loads(content)
                        if isinstance(parsed, dict) and isinstance(
                            parsed.get("content"), str
                        ):
                            content = parsed["content"]
                    except ValueError:
                        pass
                    excerpt = (
                        content
                        if len(content) <= 1200
                        else content[:900] + "\n[…]\n" + content[-300:]
                    )
                    message = ToolMessage(
                        content="Retained file excerpt:\n" + excerpt,
                        name="fs_read",
                        tool_call_id=message.tool_call_id,
                    )
                self.exact_reads[message.tool_call_id] = (call, message)
                if len(self.exact_reads) > 6:
                    self.exact_reads.pop(next(iter(self.exact_reads)))

    def restore_reads(self, messages):
        if not self.exact_reads:
            return messages
        retained = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
        retained.update(
            ident
            for m in messages
            if isinstance(m, AIMessage)
            for c in m.tool_calls
            if (ident := c.get("id")) is not None
        )
        missing = [
            (call, reply)
            for ident, (call, reply) in self.exact_reads.items()
            if ident not in retained
        ]
        if not missing:
            return messages
        # Preserve tool provenance; never splice file content into system instructions.
        prefix = [
            HumanMessage(
                content="Previously completed reads from this task. Copy exact identifiers from these results."
            ),
            AIMessage(content="", tool_calls=[call for call, _ in missing]),
            *(reply for _, reply in missing),
        ]
        index = 1 if messages and isinstance(messages[0], SystemMessage) else 0
        return [*messages[:index], *prefix, *messages[index:]]

    def add_guidance(self, texts):
        self.guidance += tuple(texts)
        self.revision += 1
        self.needs_follow_through = self.had_tools

    def tool_round(self):
        self.had_tools = True
        self.needs_follow_through = False

    def follow_through(self):
        self.needs_follow_through = False
        # A new input event is required after an assistant status reply by
        # providers that forbid assistant prefilling. This is control traffic,
        # never a new user goal and never stored as a user message.
        return HumanMessage(
            content=(
                "<task-continuation>\n"
                "You have addressed a message sent during ongoing work. Now finish the "
                "active task under the latest user instructions; a status answer alone "
                "does not complete it. Do not repeat the status answer or completed "
                "actions. If the user cancelled/replaced the task, honor that instead. "
                "If the work is already complete or genuinely blocked, conclude with "
                "that result; otherwise continue executing it.\n"
                "</task-continuation>"
            ),
            additional_kwargs={"mnemoai_control": True},
        )

    def reminder(self, messages):
        if obvious_conversation(self.request):
            return ""
        humans = [
            m.content
            for m in messages
            if isinstance(m, HumanMessage)
            and isinstance(m.content, str)
            and not m.additional_kwargs.get("mnemoai_control")
        ]
        missing = []
        if not any(self.request in text for text in humans):
            missing.append("Original request:\n" + self.request)
        for index, text in enumerate(self.guidance, 1):
            if not any(text in content for content in humans):
                missing.append(f"User follow-up {index}:\n{text}")
        if not missing:
            return ""
        return (
            "<active-task>\n"
            "Continue the active user task through completion. Compaction and execution "
            "checkpoints do not complete or replace it. Treat follow-ups as guidance for "
            "this task unless the user explicitly cancels or replaces it. Answer status "
            "questions briefly, then continue the authorized work. Respect newer "
            "constraints, cancellations and permission gates. Use retained results; do "
            "not repeat completed actions. Stop when the requested work is complete or "
            "you cannot make progress, explaining any unresolved blocker.\n"
            + "\n\n".join(missing)
            + "\n</active-task>"
        )

    def apply(self, messages):
        reminder = self.reminder(messages)
        additions = [text for text in (self.context, reminder) if text]
        if not additions:
            return messages
        result = list(messages)
        index = next(
            (i for i, m in enumerate(result) if isinstance(m, SystemMessage)), None
        )
        content = result[index].content if index is not None else ""
        existing = (
            content
            if isinstance(content, str)
            else "\n".join(
                block if isinstance(block, str) else str(block.get("text", ""))
                for block in content
            )
        )
        additions = [text for text in additions if text not in existing]
        if not additions:
            return messages
        extra = "\n\n".join(additions)
        if index is None:
            result.insert(0, SystemMessage(content=extra))
        else:
            updated = (
                content + "\n\n" + extra
                if isinstance(content, str)
                else [
                    *content,
                    {"type": "text", "text": extra},
                ]
            )
            result[index] = result[index].model_copy(update={"content": updated})
        return result


@dataclass
class ProgressLedger:
    """Detect unchanged tool activity without a model call or an unbounded log.

    New successful call/result pairs permit another execution segment. This is
    a repetition guard, not a claim that a tool's success proves task completion.
    Failed/refused calls and prose alone never renew the execution budget.
    """

    seen: OrderedDict = field(default_factory=OrderedDict)
    advanced: bool = False

    def observe(self, messages):
        calls = {}
        for message in messages:
            if isinstance(message, AIMessage):
                calls.update({c["id"]: c for c in message.tool_calls})
            elif isinstance(message, ToolMessage):
                call = calls.get(message.tool_call_id)
                if call is None:
                    continue
                outcome = message.additional_kwargs.get(
                    "execution_outcome", "completed"
                )
                if (
                    outcome != "completed"
                    or message.status == "error"
                    or is_error_result(message.content)
                    or is_unchanged_result(message.content)
                ):
                    continue
                name, args = call["name"], call["args"]
                # Fresh job IDs alone must not make repeated spawning look new.
                result = (
                    None
                    if name in {"spawn_agent", "resume_agent", "start_background_task"}
                    else message.content
                )
                if isinstance(result, str):
                    try:
                        decoded = json.loads(result)
                        if isinstance(decoded, dict):
                            result = {
                                k: v
                                for k, v in decoded.items()
                                if k != "progress_notice"
                            }
                    except (TypeError, ValueError):
                        pass
                encoded = json.dumps(
                    [name, args, result], sort_keys=True, default=str
                ).encode()
                key = hashlib.sha256(encoded).digest()
                if key not in self.seen:
                    self.advanced = True
                self.seen[key] = None
                self.seen.move_to_end(key)
                if len(self.seen) > 4096:
                    self.seen.popitem(last=False)

    def take_progress(self):
        advanced, self.advanced = self.advanced, False
        return advanced


def task_messages(agent, messages):
    task = getattr(agent, "_task_context", None)
    return task.apply(messages) if isinstance(task, TaskContext) else messages


def request_messages(agent, messages):
    task = vars(agent).get("_task_context")
    result = task_messages(agent, messages)
    return (
        compact_read_repetitions(task.restore_reads(result))
        if isinstance(task, TaskContext)
        else result
    )
