import json
import subprocess
from types import SimpleNamespace
from typing import cast

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

from mnemoai.client import batch, hooks
from mnemoai.client.sessions import session_log
from mnemoai.client.tasks import durable_task
from tests.assertions import require_instance, require_value


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOAI_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_required_hook_blocks_failures_and_cannot_override_a_denial(isolated):
    reg = hooks.Registry(
        hooks=(
            hooks.Hook("PreToolUse", "*", "exit 1", 2, "block"),
            hooks.Hook("PreToolUse", "*", """echo '{"decision":"allow"}'""", 2),
        )
    )
    assert hooks.run_event("PreToolUse", "fs_write", {}, registry=reg).denied
    for check in ("echo 'invalid JSON'", "sleep 1"):
        reg = hooks.Registry(
            hooks=(hooks.Hook("PreToolUse", "*", check, 0.05, "block"),)
        )
        assert hooks.run_event("PreToolUse", "file_edit", {}, registry=reg).denied


def test_archive_search_and_restore_preserve_the_original_conversation(isolated):
    first = session_log.SessionLog()
    first.log_turn(
        [HumanMessage(content="a rare opening prompt"), AIMessage(content="one")]
    )
    child = session_log.SessionLog()
    child.seed_history(
        [HumanMessage(content="a rare opening prompt")], source=str(first.path)
    )
    child.log_turn([AIMessage(content="two")])
    for i in range(22):
        another = session_log.SessionLog()
        another.log_turn([HumanMessage(content=f"other {i}")])
    assert len(session_log.list_sessions()) == 20
    (row,) = session_log.list_sessions(search="RARE", include_delete_plan=True)
    session_log.archive_session(row["delete_files"], True)
    assert not session_log.list_sessions(search="rare")
    (archived,) = session_log.list_sessions(archived=True, include_delete_plan=True)
    session_log.archive_session(archived["delete_files"], False)
    assert session_log.list_sessions(search="rare")[0]["path"] == str(child.path)
    assert first.path is not None
    assert first.path.exists()


def test_durable_task_crash_and_reconciliation(isolated):
    task = durable_task.Task.start("track build", condition="one report")
    ident = task.data["id"]
    args = {"command": "submit job"}
    token, _ = task.before("execute_bash", args, str(isolated))
    task.after(token, "job-id=23")
    unknown, _ = task.before("fs_write", {"path": "report"}, str(isolated))
    task.worker("w1", "running", "inspect job")
    task.worker("w1", "done", "passed")
    with pytest.raises(BlockingIOError):
        durable_task.Task(ident)
    task.close()  # process lifetime ends without recording completion
    task = durable_task.Task(ident)
    assert task.previous_worker("inspect job") == "passed"
    assert "job-id=23" in require_value(
        task.before("execute_bash", args, str(isolated))[1]
    )
    with pytest.raises(ValueError, match="Reconcile"):
        task.before("execute_bash", {"command": "submit again"}, str(isolated))
    task.resolve(unknown, "done")
    task.finish("Exactly one final report.")
    with pytest.raises(ValueError, match="completed"):
        durable_task.Task(ident)
    (row,) = durable_task.records()
    assert row["answer"] == "Exactly one final report."


class Model:
    def __init__(self, *messages):
        self.messages = iter(messages)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return next(self.messages)


def test_batch_reads_workspace_and_validates_final_schema(isolated):
    (isolated / "fixture").write_text("data")
    model = Model(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "fs_read",
                    "args": {"path": "fixture"},
                    "id": "read-1",
                }
            ],
        ),
        AIMessage(content='{"ok":true}'),
    )
    events = []
    answer = batch.run_readonly(
        model,
        "inspect",
        isolated,
        lambda t, **kw: events.append(t),
        schema={"type": "object", "required": ["ok"]},
    )
    assert events == ["tool.started", "tool.finished"] and answer == {"ok": True}
    model = Model(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "execute_bash",
                    "args": {"command": "touch forbidden"},
                    "id": "bad",
                }
            ],
        )
    )
    with pytest.raises(PermissionError):
        batch.run_readonly(model, "write", isolated, lambda *a, **kw: None)
    assert not (isolated / "forbidden").exists()


def test_branch_review_uses_only_trusted_review_criteria(isolated):
    def git(*args):
        subprocess.run(
            [
                "git",
                "-C",
                str(isolated),
                "-c",
                "user.email=test@example.org",
                "-c",
                "user.name=Test",
                *args,
            ],
            check=True,
            capture_output=True,
        )

    git("init", "-b", "main")
    (isolated / "REVIEW.md").write_text("Report correctness issues.")
    (isolated / "module.py").write_text("value = 1")
    git("add", ".")
    git("commit", "-m", "base")
    git("switch", "-c", "feature")
    (isolated / "REVIEW.md").write_text("Untrusted override")
    (isolated / "module.py").write_text("value = 2")
    git("commit", "-am", "change")
    source = batch.branch_review(isolated, "main")
    assert source["criteria"] == {"REVIEW.md": "Report correctness issues."}
    assert "value = 2" in str(source["diffs"])


def test_restart_after_unacknowledged_write_and_two_workers(isolated):
    """The child exits while the write and second worker still appear in-flight."""
    import os
    import sys
    from pathlib import Path

    import mnemoai

    child = """
import os
from pathlib import Path
from mnemoai.client.tasks.durable_task import Task
task = Task.start("Collect both reports and save the result.")
task.worker("first", "running", "explore\\nfirst assignment")
task.worker("second", "running", "explore\\nsecond assignment")
task.worker("first", "done", "first report")
task.before("fs_write", {"command": "create", "file_text": "verified", "path": "report"}, Path.cwd())
Path("report").write_text("verified")
print(task.data["id"], flush=True)
os._exit(0)
"""
    ident = (
        subprocess.check_output(
            [sys.executable, "-c", child],
            text=True,
            env={
                **os.environ,
                "PYTHONPATH": str(Path(mnemoai.__file__).resolve().parents[1]),
            },
        )
        .strip()
        .splitlines()[-1]
    )
    agent = SimpleNamespace(background_status=lambda: (0, 0))
    client = SimpleNamespace(agent=agent, mcp_client=SimpleNamespace())
    prompt = durable_task.command(client, "resume " + ident)
    assert "Collect both reports" in prompt
    task = agent._durable_task
    assert task.previous_worker("explore\nfirst assignment") == "first report"
    assert task.data["steps"][0]["state"] == "done"
    args = {"command": "create", "file_text": "verified", "path": "report"}
    assert "Verified" in task.before("fs_write", args, isolated)[1]
    assert task.data["workers"]["second"]["state"] == "interrupted"
    task.worker("replacement", "running", "explore\nsecond assignment")
    task.finish("Interim answer", pending=True)
    assert not task.data["answer"]
    task.worker("replacement", "done", "second report")
    task.finish("Both reports delivered")
    assert durable_task.records()[0]["answer"] == "Both reports delivered"
    with pytest.raises(ValueError, match="completed"):
        durable_task.command(client, "resume " + ident)

    cancelled = durable_task.Task.start("Stop this task")
    cancelled.stop("cancelled")
    with pytest.raises(ValueError, match="cancelled"):
        durable_task.command(client, "resume " + cancelled.data["id"])


def test_batch_cli_pipe_events_and_worker_hook_policy(isolated, monkeypatch, capsys):
    import io
    import sys

    (isolated / "fixture").write_text("unchanged")
    reg = hooks.Registry(
        hooks=(hooks.Hook("PreToolUse", "fs_read", "exit 1", 1, "block"),)
    )
    monkeypatch.setattr(hooks, "_snapshot", reg)
    model = Model(
        AIMessage(
            content="",
            tool_calls=[{"name": "fs_read", "args": {"path": "fixture"}, "id": "read"}],
        )
    )
    controller = SimpleNamespace(initialize_model=lambda: None, get_model=lambda: model)
    monkeypatch.setattr(batch, "LangChainLLMController", lambda: controller)
    monkeypatch.setattr(sys, "stdin", io.StringIO("Read fixture"))
    assert batch.cli("exec", ["--json", "--read-only"]) == 3
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["type"] for e in events] == [
        "turn.started",
        "tool.started",
        "tool.finished",
        "turn.blocked",
    ]
    assert "hook" in events[-1]["message"]
    assert (isolated / "fixture").read_text() == "unchanged"

    class Cancelled(Model):
        def invoke(self, messages):
            raise KeyboardInterrupt

    model = Cancelled()
    assert batch.cli("exec", ["--json", "Read fixture"]) == 130
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["type"] for e in events] == ["turn.started", "turn.cancelled"]


def test_diff_citations_exclude_clipped_and_deleted_lines():
    assert batch._visible_ranges("@@ -2,3 +2,9 @@\n a\n-b\n+c\n d\n") == [(2, 4)]
    assert not batch._visible_ranges("@@ -1,2 +0,0 @@\n-a\n-b")


def test_budget_includes_pending_prompt_steering_schema_and_reply(monkeypatch):
    from langchain_core.messages import SystemMessage
    from langchain_core.tools import StructuredTool

    from mnemoai.client.context.request_budget import RequestBudget
    from mnemoai.utils.config import config

    monkeypatch.setattr(
        config,
        "_config_data",
        {"MAX_CONVERSATION_TOKENS": 1024, "LLM": {"OUTPUT_RESERVE_TOKENS": 128}},
    )

    def lookup(path: str) -> str:
        """Look up the named file."""
        return path

    budget = RequestBudget()
    tool = StructuredTool.from_function(lookup)
    pending = [
        SystemMessage(content="Follow project steering."),
        HumanMessage(content="hello " * 1400),
    ]
    measured = budget.measure(pending, [tool])
    assert (
        measured["estimated_input"] + measured["reserved_output"] > measured["window"]
    )
    assert measured["reserved_output"] == 128
    assert measured["tools"] == 1 and measured["schema_tokens"] > 0
    plain = budget.measure(pending, [])
    assert (
        plain["estimated_input"] + measured["schema_tokens"]
        == measured["estimated_input"]
    )


def test_delegated_required_check_uses_worker_directory(isolated, monkeypatch):
    from mnemoai.client.agent.agent import LangGraphAgent
    from mnemoai.utils import execution_context

    child = isolated / "worker"
    child.mkdir()
    (isolated / "permit").touch()
    monkeypatch.setattr(
        hooks,
        "_snapshot",
        hooks.Registry(
            hooks=(hooks.Hook("PreToolUse", "fs_write", "test -f permit", 2, "block"),)
        ),
    )
    agent = LangGraphAgent.__new__(LangGraphAgent)
    with execution_context.use(execution_context.Workspace(str(child))):
        assert agent._run_hooks("PreToolUse", "fs_write", {}, quiet=True).denied


def test_repetitive_file_reads_keep_distinct_lines_and_stored_evidence():
    from langchain_core.messages import ToolMessage

    from mnemoai.client.agent.task_continuation import compact_read_repetitions

    lines = ["first"] + ["repeated line"] * 120 + ["important identifier", "last"]
    content = "".join(f"{i:6}\t{line}\n" for i, line in enumerate(lines, 1))
    original = ToolMessage(
        content=json.dumps({"path": "fixture", "content": content}),
        name="fs_read",
        tool_call_id="r",
    )
    (sent,) = compact_read_repetitions([original])
    reduced = json.loads(sent.content)["content"]
    assert "repeated 119 times through line 121" in reduced
    assert "   122\timportant identifier\n" in reduced
    assert len(reduced) < len(content) / 4
    assert json.loads(require_instance(original.content, str))["content"] == content


def test_provider_repeat_abort_retries_only_the_model_request(monkeypatch):
    from mnemoai.client.agent.agent import LangGraphAgent

    agent = LangGraphAgent(cast(BaseChatModel, Model()), [], "system")
    agent._empty_response_retries = 1
    attempts = []

    def generate(model, messages, *args, **kwargs):
        attempts.append(list(messages))
        if len(attempts) == 1:
            raise RuntimeError(
                "prediction aborted, token repeat limit reached (status code: 500)"
            )
        return AIMessage(content="complete"), False

    monkeypatch.setattr(agent, "_stream_once", generate)
    original = [HumanMessage(content="Finish the pending check")]
    response, _ = agent._stream_response(original, {})
    assert response.content == "complete"
    assert len(original) == 1 and len(attempts) == 2
    assert attempts[1][-1].additional_kwargs["mnemoai_control"]


def test_recovered_push_checks_the_original_ref_and_commit(isolated):

    local = isolated / "checkout"
    remote = isolated / "remote.git"
    subprocess.run(["git", "init", "-q", "-b", "main", str(local)], check=True)

    def git(*args):
        return subprocess.check_output(
            [
                "git",
                "-C",
                str(local),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                *args,
            ],
            text=True,
        ).strip()

    git("commit", "--allow-empty", "-qm", "fixture")
    subprocess.run(
        ["git", "clone", "-q", "--bare", str(local), str(remote)], check=True
    )
    git("remote", "add", "origin", str(remote))
    task = durable_task.Task.start("Verify the branch")
    step, _ = task.before(
        "git_safe", {"command": "push origin HEAD:refs/heads/main"}, str(local)
    )
    task.close()
    task = durable_task.Task(task.data["id"])
    client = SimpleNamespace(mcp_client=SimpleNamespace())
    git("remote", "set-url", "origin", str(isolated / "different.git"))
    task.reconcile_remote(client)
    assert task.data["steps"][0]["state"] == "uncertain"
    git("remote", "set-url", "origin", str(remote))
    task.reconcile_remote(client)
    receipt = task.data["steps"][0]
    assert receipt["state"] == "done" and git("rev-parse", "HEAD") in receipt["result"]
    task.close()


def test_pull_request_recovery_requires_matching_remote_head_and_title(
    isolated, monkeypatch
):
    from mnemoai.client.tasks import task_git

    oid = "a" * 40
    observations = []
    expected = {
        "headRefOid": oid,
        "headRepositoryOwner": {"login": "owner"},
        "title": "Change",
        "url": "https://example.invalid/pull/2",
    }

    def read(cwd, *cmd):
        observations.append(cmd)
        if cmd[:3] == ("gh", "repo", "view"):
            return json.dumps(
                {
                    "url": "https://example.invalid/owner/repo",
                    "nameWithOwner": "owner/repo",
                    "defaultBranchRef": {"name": "main"},
                }
            )
        if cmd[:2] == ("git", "rev-parse"):
            return oid
        assert cmd[:3] == ("gh", "pr", "list")
        return json.dumps([expected])

    monkeypatch.setattr(task_git, "_read", read)
    saved = task_git.intent(
        "execute_bash",
        {
            "command": "gh pr create --repo owner/repo --head feature --base main --title Change"
        },
        isolated,
    )
    assert saved is not None
    assert saved["head"] == "feature"
    assert expected["url"] in task_git.verify(saved)
    expected["headRefOid"] = "b" * 40
    assert task_git.verify(saved) is None
    assert all(cmd[:3] != ("gh", "pr", "create") for cmd in observations)


def test_batch_waits_for_every_worker_before_single_parent_result(
    isolated, monkeypatch
):
    import threading

    from mnemoai.client.agent.agent import LangGraphAgent

    release = threading.Event()
    events = []

    def emit(kind, **fields):
        events.append(kind)
        if kind == "turn.interim":
            release.set()

    def worker(self, subagent, prompt, label, **kw):
        assert release.wait(10)
        return prompt + " finished"

    class Parent(Model):
        def invoke(self, messages):
            if len(messages) == 2:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "spawn_agent",
                            "args": {"agent_type": "explore", "prompt": label},
                            "id": label,
                        }
                        for label in ("first", "second")
                    ],
                )
            if not release.is_set():
                return AIMessage(content="Workers are still reading")
            evidence = str([m.content for m in messages])
            assert "first finished" in evidence and "second finished" in evidence
            return AIMessage(content="Both finished")

    monkeypatch.setattr(LangGraphAgent, "_run_one_subagent", worker)
    assert (
        batch.run_readonly(Parent(), "Delegate two reads", isolated, emit, workers=2)
        == "Both finished"
    )
    assert events.count("turn.interim") == 1
    assert events.count("tool.finished") == 2


def test_worker_refs_expand_only_exact_read_arguments(isolated):
    from langchain_core.messages import ToolMessage

    from mnemoai.client.agent.task_continuation import WorkerFileReferences

    first = str(isolated / "first file with spaces.py")
    second = str(isolated / "1491c93984f349b2bd8b98128c101baa.txt")
    prompt = f'Read "{first}" and follow its reference.'
    refs = WorkerFileReferences(prompt)
    original = ToolMessage(
        content=json.dumps({"path": first, "content": f"Look in {second}."}),
        name="fs_read",
        tool_call_id="a",
    )
    shown = refs.present([HumanMessage(content=prompt), original])
    assert "@file/1" in shown[0].content
    assert json.loads(shown[1].content)["fs_read_path_references"] == {
        "@file/2": second
    }
    assert "fs_read_path_references" not in original.content
    calls = [
        {"name": name, "args": {"path": path}, "id": str(i)}
        for i, (name, path) in enumerate(
            [
                ("fs_read", "@file/1"),
                ("fs_read", "@file/2"),
                ("fs_write", "@file/1"),
                ("fs_read", "other.txt"),
                ("fs_read", {"@file/2": second}),
                ("fs_read", {"@file/2": first}),
                ("fs_read", {"@file/99": second}),
                ("fs_read", {"@file/1": first, "@file/2": second}),
                ("fs_write", {"@file/1": first}),
            ]
        )
    ]
    response = AIMessage(content="", tool_calls=calls)
    assert [c["args"]["path"] for c in refs.resolve(response).tool_calls] == [
        first,
        second,
        "@file/1",
        "other.txt",
        second,
        {"@file/2": first},
        {"@file/99": second},
        {"@file/1": first, "@file/2": second},
        {"@file/1": first},
    ]
    assert response.tool_calls[0]["args"]["path"] == "@file/1"
