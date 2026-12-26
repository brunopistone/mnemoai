"""Local, opt-in task journal. An interrupted side effect is never assumed successful."""

import hashlib
import json
import os
import re
import stat
import threading
import uuid
from contextvars import ContextVar
from pathlib import Path

from mnemoai.utils.atomic_write import atomic_write_json
from mnemoai.utils.paths import profile_dir

effect: "ContextVar[tuple[Task, str] | None]" = ContextVar(
    "mnemoai_durable_effect", default=None
)
worker_task: "ContextVar[Task | None]" = ContextVar("mnemoai_worker_task", default=None)
resuming_worker: ContextVar[str | None] = ContextVar(
    "mnemoai_resuming_worker", default=None
)


def directory():
    scope = hashlib.sha256(os.fsencode(Path.cwd().resolve())).hexdigest()
    return profile_dir() / "work" / scope


def records():
    items = []
    for path in directory().glob("*.json"):
        try:
            data = json.loads(path.read_text())
            if data["id"] == path.stem:
                items.append(data)
        except (ValueError, KeyError, OSError):
            continue
    return items


def offer_recovery(client, session=None):
    from mnemoai.client.ui.tui import confirm_dialog, select_from_list

    rows = [
        r
        for r in records()
        if r["status"] in ("running", "paused")
        and (session is None or r["session"] == session)
    ]
    if not rows:
        return
    selected = (
        rows[0]["id"]
        if len(rows) == 1
        else select_from_list(
            "Unfinished tasks", [(r["id"], r["objective"][:90]) for r in rows]
        )
    )
    row = next((r for r in rows if r["id"] == selected), None)
    if (
        selected is not None
        and row
        and confirm_dialog("Resume unfinished task?\n\n" + row["objective"][:180])
    ):
        try:
            prompt = command(client, "resume " + selected)
            if prompt:
                client.query(prompt)
        except (OSError, ValueError) as exc:
            print(f"Could not resume task: {exc}")


class Task:
    def __init__(
        self, ident, *, objective=None, session="", condition="", reconcile=False
    ):
        if not re.fullmatch("[0-9a-f]{16}", ident):
            raise ValueError("Invalid task ID")
        self.lock = threading.RLock()
        dest = directory()
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = dest / (ident + ".json")
        self.owner = (dest / (ident + ".lock")).open("a+b")
        try:
            import fcntl

            fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if objective is not None:
                if self.path.exists():
                    raise ValueError("Task already exists")
                self.data = {
                    "id": ident,
                    "objective": objective,
                    "condition": condition,
                    "session": session,
                    "status": "running",
                    "steps": [],
                    "workers": {},
                    "guidance": [],
                    "answer": "",
                    "answer_delivered": False,
                    "epoch": 0,
                }
            else:
                self.data = json.loads(self.path.read_text())
                if self.data["status"] in ("cancelled", "completed"):
                    raise ValueError("This task is " + self.data["status"])
                self.data.setdefault("answer_delivered", False)
                for step in self.data["steps"]:
                    if step["state"] == "started":
                        step["state"] = "uncertain"
                for worker in self.data["workers"].values():
                    if worker["state"] == "running":
                        worker["state"] = "interrupted"
                self.data["epoch"] += 1
                self.data["status"] = "paused" if reconcile else "running"
            self.save()
        except BaseException:
            self.owner.close()
            raise

    @classmethod
    def start(cls, objective, session="", condition=""):
        if not objective.strip():
            raise ValueError("Provide a task objective")
        return cls(
            uuid.uuid4().hex[:16],
            objective=objective.strip(),
            session=session,
            condition=condition,
        )

    def save(self):
        if self.owner.closed:
            raise ValueError("Task ownership has ended")
        atomic_write_json(str(self.path), self.data)

    def close(self):
        with self.lock:
            self.owner.close()

    def stop(self, status):
        with self.lock:
            self.data["status"] = status
            self.save()
            self.close()

    def before(self, name, args, cwd):
        """Return a token, or retained evidence if this completed before recovery."""
        from mnemoai.client.agent.plan_policy import is_readonly_bash

        if self.owner.closed or self.data["status"] != "running":
            raise ValueError("Task ownership has ended")

        if name in {
            "fs_read",
            "glob_search",
            "grep_search",
            "git_status_safe",
            "get_task_status",
            "get_task_output",
            "read_shell_output",
            "list_background_tasks",
            "search_in_documents",
            "list_documents",
            "discover_external_tools",
        } or (
            name == "execute_bash" and is_readonly_bash(str(args.get("command", "")))
        ):
            return None, None
        key = hashlib.sha256(
            json.dumps([str(cwd), name, args], sort_keys=True, default=str).encode()
        ).hexdigest()
        with self.lock:
            if self.owner.closed or self.data["status"] != "running":
                raise ValueError("Task is no longer running")
            for s in reversed(self.data["steps"]):
                if (
                    s["key"] == key
                    and s["epoch"] < self.data["epoch"]
                    and s["state"] == "done"
                ):
                    return None, "Already completed before restart: " + s["result"]
            if any(s["state"] == "uncertain" for s in self.data["steps"]):
                raise ValueError(
                    "Reconcile the uncertain action before another side effect. Use /task status."
                )
            entry = {
                "id": str(len(self.data["steps"]) + 1),
                "key": key,
                "tool": name,
                "summary": str(args)[:512],
                "state": "started",
                "epoch": self.data["epoch"],
            }
            from mnemoai.client.tasks import task_git

            remote = task_git.intent(name, args, cwd)
            if remote is not None:
                entry["git_action"] = remote
            if name == "fs_write" and args.get("command") == "create":
                body = args.get("file_text")
                if isinstance(body, str) and isinstance(args.get("path"), str):
                    path = Path(cwd or Path.cwd()) / args["path"]
                    content = body.encode()
                    entry["expected_file"] = {
                        "path": str(path.absolute()),
                        "size": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                    }
            self.data["steps"].append(entry)
            self.save()  # must succeed BEFORE dispatch
            return entry["id"], None

    def after(self, token, result, *, uncertain=False):
        if not token:
            return
        with self.lock:
            step = self.data["steps"][int(token) - 1]
            step.update(
                state="uncertain" if uncertain else "done", result=str(result)[:1600]
            )
            self.save()

    def accept_remote(self, token, server, ident, identity):
        with self.lock:
            self.data["steps"][int(token) - 1]["remote_task"] = [
                server,
                ident,
                identity,
            ]
            self.save()

    def reconcile_remote(self, client):
        from mnemoai.client.tasks import task_git

        members = dict(getattr(client.mcp_client, "_members", [])[1:])
        for s in self.data["steps"]:
            if s["state"] == "uncertain" and s.get("git_action"):
                receipt = task_git.verify(s["git_action"])
                if receipt:
                    self.after(s["id"], receipt)
                continue
            if s["state"] != "uncertain" or not s.get("remote_task"):
                continue
            server, ident, identity = s["remote_task"]
            if (
                server in members
                and getattr(members[server], "identity", None) is not None
                and str(members[server].identity) == identity
            ):
                try:
                    client.mcp_client.catalog_tools(server=server, wait=True)
                    result = members[server].follow_task(ident)
                except Exception:
                    continue  # keep unknown outcome for explicit reconciliation
                self.after(s["id"], result)

    def reconcile_files(self):
        """Confirm the requested post-image without repeating an interrupted write."""
        for step in self.data["steps"]:
            expected = step.get("expected_file")
            if step["state"] != "uncertain" or not expected:
                continue
            path = Path(expected["path"])
            if not path.is_relative_to(Path.cwd()) or path.resolve() != path:
                continue
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                with os.fdopen(fd, "rb") as stream:
                    before = os.fstat(fd)
                    if (
                        not stat.S_ISREG(before.st_mode)
                        or before.st_size != expected["size"]
                    ):
                        continue
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    after = path.stat()
                    if (
                        digest == expected["sha256"]
                        and os.path.samestat(before, after)
                        and before.st_ctime_ns == after.st_ctime_ns
                    ):
                        self.after(
                            step["id"],
                            "Verified the requested file contents after restart.",
                        )
            except OSError:
                continue

    def resolve(self, token, decision):
        with self.lock:
            step = next((s for s in self.data["steps"] if s["id"] == token), None)
            if (
                not step
                or step["state"] != "uncertain"
                or decision not in ("done", "retry")
            ):
                raise ValueError("Choose an uncertain step and specify done or retry")
            step.update(
                state=decision,
                result="Reconciled by the user",
                epoch=self.data["epoch"] - 1,
            )
            self.save()

    def worker(self, ident, status, detail):
        with self.lock:
            if not self.owner.closed:
                row = self.data["workers"].setdefault(ident, {})
                row.update(state=status, detail=str(detail)[:2000])
                if status == "running":
                    row["request"] = str(detail)
                    row["epoch"] = self.data["epoch"]
                    for old_id, old in self.data["workers"].items():
                        if (
                            old_id == resuming_worker.get()
                            or old.get("request") == row["request"]
                        ) and old.get("state") in ("interrupted", "failed"):
                            old["state"] = "replaced"
                self.save()

    def previous_worker(self, request):
        with self.lock:
            return next(
                (
                    w["detail"]
                    for w in self.data["workers"].values()
                    if w["state"] == "done"
                    and w.get("request") == request
                    and w.get("epoch", 0) < self.data["epoch"]
                ),
                None,
            )

    def guidance(self, messages):
        with self.lock:
            if not self.owner.closed:
                self.data["guidance"].extend(str(m)[:4000] for m in messages)
                self.save()

    def context(self):
        with self.lock:
            data = self.data
            view = {k: data[k] for k in ("id", "objective", "condition", "status")}
            view["guidance"] = data["guidance"][-8:]
            view["steps"] = data["steps"][-20:]
            view["workers"] = list(data["workers"].items())[-12:]
            if any(w["state"] == "interrupted" for w in data["workers"].values()):
                view["recovery"] = (
                    "Use resume_agent with the interrupted worker ID to finish its original assignment. Reuse completed reports."
                )
            return json.dumps(view, ensure_ascii=False)

    def finish(self, answer, pending=False):
        with self.lock:
            if pending or any(
                w["state"] == "running" for w in self.data["workers"].values()
            ):
                return
            uncertain = any(
                s["state"] in ("started", "uncertain") for s in self.data["steps"]
            )
            uncertain |= any(
                w["state"] in ("failed", "interrupted")
                for w in self.data["workers"].values()
            )
            self.data["answer"] = str(answer)
            self.data["answer_delivered"] = not uncertain
            self.stop("paused" if uncertain else "completed")


def command(client, arguments):
    """Return a prompt to execute, or None after a task-management command."""
    agent = client.agent
    current = getattr(agent, "_durable_task", None)
    if current and current.owner.closed:
        current = None
    op, _, arg = arguments.strip().partition(" ")
    if not op or op == "list":
        for row in records():
            print(f"{row['id']}  {row['status']}  {row['objective'][:90]}")
        print(
            "Use /task start OBJECTIVE | DONE WHEN, /task resume ID, or /task status ID."
        )
        return None
    if op == "status":
        row = (
            next((r for r in records() if r["id"] == arg), None)
            if arg
            else getattr(current, "data", None)
        )
        print(
            json.dumps(row, indent=2, ensure_ascii=False) if row else "Task not found."
        )
        return None
    if op == "resolve":
        parts = arg.split()
        if len(parts) != 3:
            raise ValueError("Usage: /task resolve TASK_ID STEP_ID done|retry")
        task = Task(parts[0], reconcile=True)
        try:
            task.resolve(parts[1], parts[2])
        finally:
            task.close()
        return None
    if op == "cancel":
        task = current or Task(arg, reconcile=True)
        if arg and arg != task.data["id"]:
            raise ValueError("A different task is active")
        for rec in agent._bg_agents.list_all():
            if rec.journal is task:
                rec.cancel.set()
        task.stop("cancelled")
        agent._durable_task = None
        return None
    if current and not current.owner.closed:
        raise ValueError("A task is already active")
    if any(agent.background_status()):
        raise ValueError(
            "Finish or stop the current workers before starting a durable task."
        )
    if op == "start":
        goal, _, condition = arg.partition(" | ")
        task = Task.start(
            goal,
            getattr(getattr(agent, "session_log", None), "session_id", ""),
            condition,
        )
    elif op == "resume":
        task = Task(arg.strip())
        try:
            task.reconcile_files()
            task.reconcile_remote(client)
            if any(s["state"] == "uncertain" for s in task.data["steps"]):
                print(task.context())
                raise ValueError(
                    "Verify the actual outcome, then /task resolve TASK_ID STEP_ID done|retry."
                )
            session = getattr(getattr(agent, "session_log", None), "session_id", "")
            if session:
                task.data["session"] = session
                task.save()
        except BaseException:
            task.stop("paused")
            raise
    else:
        raise ValueError("Use /task start, list, resume, status, resolve or cancel")
    agent._durable_task = task
    print("Task " + task.data["id"])
    return (
        task.data["objective"]
        + "\nCompletion condition: "
        + (task.data["condition"] or "Fulfil the objective.")
    )
