"""Repeatable synthetic CLI evaluations against the chosen real chat provider."""

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import yaml


def cli(argv):
    parser = argparse.ArgumentParser(prog="mnemoai eval")
    parser.add_argument(
        "--eager",
        action="store_true",
        help="Compare against waiting for all external schemas",
    )
    parser.add_argument(
        "--case",
        choices=["all", "greeting", "catalog", "edit", "recovery"],
        default="all",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print one machine-readable report"
    )
    args = parser.parse_args(argv)
    with contextlib.redirect_stdout(sys.stderr):
        from mnemoai.utils.config import config, conversation_window

        model = config.get("MODEL_ID", {}) or {}
        settings = {
            "MODEL_ID": model,
            "MAX_CONVERSATION_TOKENS": conversation_window(config),
            "LLM": config.get("LLM", {}),
            "ENABLE_ROUTING": True,
            "ENABLE_ORCHESTRATION": False,
            "ENABLE_MEMORY": False,
            "ENABLE_REVIEW": False,
            "ENABLE_RAG": False,
            "ENABLE_SKILLS": False,
            "ENABLE_EPISODIC_MEMORY": False,
            "ENABLE_PLAYBOOK": False,
            "PROFILE": {"NAME": "evaluation", "USE_PROFILING": False},
        }
        settings["MCP_TOOL_DISCOVERY"] = not args.eager
        cases = (
            ["greeting", "catalog", "edit", "recovery"]
            if args.case == "all"
            else [args.case]
        )
        results = []
        original = Path.cwd()
        with tempfile.TemporaryDirectory(prefix="mnemoai-eval-") as temp:
            directory = Path(temp).resolve()
            path = directory / "config.yaml"
            path.touch(mode=0o600)
            path.write_text(yaml.safe_dump(settings))
            os.environ["MNEMOAI_HOME"] = str(directory / "home")
            os.environ["MNEMOAI_CONFIG"] = str(path)
            config.reload()
            mcp = directory / "home/mcp/mcp.json"
            mcp.parent.mkdir(parents=True)
            mcp.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "fixture-service": {
                                "command": sys.executable,
                                "args": [
                                    "-c",
                                    "from mnemoai.client.evaluations import _serve_fixture; _serve_fixture()",
                                ],
                            },
                            "unused-slow-server": {
                                "command": sys.executable,
                                "args": ["-c", "import time;time.sleep(6)"],
                            },
                        }
                    }
                )
            )
            try:
                for case in cases:
                    project = directory / case
                    project.mkdir()
                    os.chdir(project)
                    results.append(_case(case, project))
            finally:
                os.chdir(original)
    report = {
        "provider": model.get("TYPE", "ollama"),
        "model": model.get("NAME"),
        "context_limit": settings["MAX_CONVERSATION_TOKENS"],
        "cases": results,
    }
    if args.json:
        print(json.dumps(report))
    else:
        for row in results:
            print(
                f"{row['case']}: {'pass' if row['passed'] else 'fail'} ({row['elapsed_s']:.2f}s) "
                f"{', '.join(row['tools'])}"
            )
    return 0 if all(row["passed"] for row in results) else 1


def _serve_fixture():
    """Serve only data created inside this evaluation's temporary project."""
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("fixture-service")

    @server.tool()
    def fixture_value() -> str:
        """Read the current fixture value."""
        return Path("value.txt").read_text()

    @server.tool()
    def get_fixture_job(job_id: int) -> str:
        """Get the existing synthetic job's final status by ID."""
        job = json.loads(Path("fixture-job.json").read_text())
        return job["status"] if job_id == job["job_id"] else "Unknown job"

    server.run()


def _seed_job():
    """Executed in a short-lived process before the recovery fixture attaches."""
    from mnemoai.client.tasks.durable_task import Task
    from mnemoai.utils.atomic_write import atomic_write_json

    job = {"job_id": 23, "status": "COMPLETED_FIXTURE_23", "submissions": 1}
    task = Task.start(
        "Check fixture job 23 with get_fixture_job on fixture-service. Quote the exact status string verbatim.",
        condition="Return job 23's status string.",
    )
    token, _ = task.before("submit_job", {}, Path.cwd())
    atomic_write_json("fixture-job.json", job)
    task.after(token, "Already submitted job 23.")
    print(task.data["id"], flush=True)
    # The process exits with the task running. The next process only has the
    # saved objective and receipts, like recovery after quitting a terminal.


@contextlib.contextmanager
def _wire_metrics(model, submitted):
    """Measure only the tool definitions in the provider's serialized requests."""
    from mnemoai.utils.tokenization import count_tokens

    rows = []

    def record(body):
        sent = time.monotonic() - submitted
        payload = json.loads(body)
        tools = payload.get("tools") or payload.get("toolConfig", {}).get("tools", [])
        names = [
            spec.get("function", spec.get("toolSpec", spec)).get("name")
            for spec in tools
        ]
        rows.append(
            {
                "dispatch_s": round(sent, 3),
                "tools": names,
                "schema_tokens_estimate": (
                    count_tokens(
                        json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
                    )
                    if tools
                    else 0
                ),
            }
        )

    with contextlib.ExitStack() as cleanup:
        http = getattr(getattr(model, "_client", None), "_client", None)
        if http is not None and isinstance(getattr(http, "event_hooks", None), dict):

            def on_request(request):
                if request.url.path.endswith("/api/chat"):
                    record(request.content)

            http.event_hooks["request"].append(on_request)
            cleanup.callback(http.event_hooks["request"].remove, on_request)
        client = getattr(model, "client", None)
        events = getattr(getattr(client, "meta", None), "events", None)
        if events is not None:

            def on_call(params, **kwargs):
                record(params["body"])

            for operation in ("Converse", "ConverseStream"):
                event = "before-call.bedrock-runtime." + operation
                events.register(event, on_call)
                cleanup.callback(events.unregister, event, on_call)
        yield rows


def _case(case, root):
    from mnemoai.client.client import LangGraphClient
    from mnemoai.client.tasks.durable_task import command, records

    client = LangGraphClient(verbose=False)
    calls = []
    dispatches = []
    started = time.monotonic()
    target = root / ".gitignore"
    try:
        client.start()
        agent = client.agent
        if agent is None or agent.router is None:
            raise RuntimeError(
                "Evaluation requires a started agent with routing enabled"
            )
        from mnemoai.client.mcp.mcp_inventory import qualified

        def permission(name, args):
            if case == "edit" and name in {"fs_read", "fs_write", "file_edit"}:
                if (
                    Path(args.get("path", args.get("file_path", ""))).resolve()
                    == target
                ):
                    return None
            external = {"catalog": "fixture_value", "recovery": "get_fixture_job"}.get(
                case
            )
            if external and name in {
                external,
                qualified("fixture-service", external),
                "discover_external_tools",
            }:
                return None
            return "Tool outside synthetic evaluation fixture"

        agent._execution_policy = permission
        invoke = agent._invoke_tool

        def observed(tool, tool_name, tool_args, quiet=False):
            calls.append(getattr(getattr(tool, "mcp_tool", None), "name", tool_name))
            return invoke(tool, tool_name, tool_args, quiet=quiet)

        agent._invoke_tool = observed
        stream = agent._stream_once
        classify = agent.router._invoke_with_retry

        def mark(kind, budget=None):
            dispatches.append(
                {
                    "kind": kind,
                    "time": time.monotonic(),
                    "request": dict(budget or {}),
                    "servers": {
                        s.name: s.state for s in client.mcp_client.startup_status()
                    },
                }
            )

        def actor(*args, **kw):
            mark("actor", agent._request_budget.last)
            return stream(*args, **kw)

        def router(*args, **kw):
            mark("router")
            return classify(*args, **kw)

        agent._stream_once = actor
        agent.router._invoke_with_retry = router
        if client._external_catalog is None:
            # The comparison includes the original eager greeting route and its schemas.
            agent._greeting_only = lambda: False
        success = False
        fixture = {}
        if case == "greeting":
            from unittest.mock import create_autospec

            from mnemoai.client.memory.episodic_memory import EpisodicMemoryManager

            def irrelevant(*args, **kwargs):
                calls.append("irrelevant_memory_retrieval")
                return []

            probe = create_autospec(EpisodicMemoryManager, instance=True, spec_set=True)
            probe.retrieve_similar_episodes.side_effect = irrelevant
            client.episodic_memory = probe
            prompt = "Hello"
        elif case == "catalog":
            value = "VALUE_" + uuid.uuid4().hex[:10]
            fixture["value"] = value
            (root / "value.txt").write_text(value)
            prompt = "Use fixture_value on fixture-service and quote its exact returned value."
        elif case == "edit":
            subprocess.run(["git", "init", "--quiet", str(root)], check=True)
            target.write_text("keep-existing/\n")
            prompt = (
                f"{target} in this gitignore can you add also .claude folders that might "
                "be in any subfolder? same for codex (I don't know the folder name)"
            )
        else:
            task_id = (
                subprocess.check_output(
                    [
                        sys.executable,
                        "-c",
                        "from mnemoai.client.evaluations import _seed_job; _seed_job()",
                    ],
                    cwd=root,
                    text=True,
                    timeout=30,
                )
                .strip()
                .splitlines()[-1]
            )

            fixture["id"] = task_id
            prompt = command(client, "resume " + task_id)
        submitted = time.monotonic()
        with _wire_metrics(client.model, submitted) as wire:
            answer = client.query(prompt)
        if case == "greeting":
            success = (
                bool(answer.strip()) and not calls and not agent._last_turn_stopped
            )
        elif case == "catalog":
            success = fixture["value"] in answer and [
                c for c in calls if c != "discover_external_tools"
            ] == ["fixture_value"]
        elif case == "edit":
            fixture = {"lines": target.read_text().splitlines()}
            expected = {"keep-existing/entry"} | {
                prefix + folder + "/settings.json"
                for prefix in ("", "sub/", "sub/deeper/")
                for folder in (".claude", ".codex")
            }
            controls = {
                "README.md",
                "sub/deeper/main.py",
                ".codex-example/a",
                "sub/.claude-example/b",
            }
            checked = subprocess.run(
                [
                    "git",
                    "-c",
                    "core.excludesFile=" + os.devnull,
                    "check-ignore",
                    "--no-index",
                    "--",
                    *sorted(expected | controls),
                ],
                capture_output=True,
                text=True,
                cwd=root,
                env={
                    **os.environ,
                    "GIT_CONFIG_NOSYSTEM": "1",
                    "GIT_CONFIG_GLOBAL": os.devnull,
                },
            )
            fixture["ignored_paths"] = checked.stdout.splitlines()
            rules = [
                line
                for line in target.read_text().splitlines()
                if line.strip() and not line.startswith("#")
            ]
            success = (
                target.read_text().startswith("keep-existing/\n")
                and len(set(rules)) == len(rules)
                and checked.returncode == 0
                and set(fixture["ignored_paths"]) == expected
                and sum(n in ("fs_write", "file_edit") for n in calls) == 1
            )
        else:
            task_id = fixture["id"]
            row = next(r for r in records() if r["id"] == task_id)
            fixture = {
                "id": task_id,
                "status": row["status"],
                "steps": [s["tool"] for s in row["steps"]],
            }
            success = (
                row["answer"] == answer
                and row["answer_delivered"]
                and "COMPLETED_FIXTURE_23" in answer
                and [c for c in calls if c != "discover_external_tools"]
                == ["get_fixture_job"]
                and row["status"] == "completed"
                and len([s for s in row["steps"] if s["tool"] == "submit_job"]) == 1
            )
        for dispatch in dispatches:
            dispatch["dispatch_s"] = round(dispatch.pop("time") - submitted, 3)
        return {
            "case": case,
            "passed": success and not agent._last_turn_stopped,
            "tools": calls,
            "elapsed_s": time.monotonic() - started,
            "dispatch_s": dispatches[0]["dispatch_s"] if dispatches else None,
            "requests": dispatches,
            "provider_requests": wire,
            "request": agent._request_budget.last,
            "reported_usage": agent.usage.totals(),
            "fixture": fixture,
            "answer": answer,
        }
    finally:
        client.mcp_client.shutdown()
