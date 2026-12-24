"""Exercise the workflow's GitHub API decisions without dispatching any jobs."""

import json
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/retry-macos-installer.yml"
ALLOCATION = {
    "annotation_level": "failure",
    "message": "The job was not acquired by Runner of type hosted even after multiple attempts",
}
NOTICE = {
    "annotation_level": "notice",
    "message": "Due to capacity constraints, jobs targeting macOS arm64 runners may experience longer queue times.",
}
CANCEL = {"annotation_level": "failure", "message": "The run was canceled by @maintainer."}


@pytest.fixture
def simulate(monkeypatch):
    step = yaml.safe_load(WORKFLOW.read_text())["jobs"]["retry"]["steps"][0]
    script = compile(step["run"], str(WORKFLOW), "exec")
    repo = "repos/owner/project"
    run = f"{repo}/actions/runs/42"
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/project")
    monkeypatch.setenv("GH_TOKEN", "test")
    monkeypatch.setenv("RUN_ID", "42")

    def replay(
        *, attempt=1, job=None, siblings=(), annotations=(ALLOCATION, NOTICE),
        latest=None, reject_post=False, after_rejection=None,
    ):
        monkeypatch.setenv("ATTEMPT", str(attempt))
        installer = {
            "id": 7, "name": "Installer (macos-latest)", "conclusion": "cancelled",
            "runner_id": 0, "runner_name": "", "steps": [],
            "check_run_url": f"https://api.github.com/{repo}/check-runs/8",
            **(job or {}),
        }
        reads = {
            f"{run}/attempts/{attempt}/jobs?per_page=100": [
                {"jobs": [{"conclusion": "success"}, *siblings]}, {"jobs": [installer]},
            ],
            f"{repo}/check-runs/8/annotations?per_page=100": [[item] for item in annotations],
            run: latest or {"run_attempt": attempt, "status": "completed"},
        }
        writes = []

        def get(args):
            assert args[:2] == ["gh", "api"]
            assert args[3:] == ([] if args[2] == run else ["--paginate", "--slurp"])
            return json.dumps(reads[args[2]]).encode()

        def post(args, *, check):
            assert check and args[:4] == ["gh", "api", "--method", "POST"]
            writes.append(args[4])
            if reject_post:
                if after_rejection is not None:
                    reads[run] = after_rejection
                raise subprocess.CalledProcessError(1, args)

        monkeypatch.setattr(subprocess, "check_output", get)
        monkeypatch.setattr(subprocess, "run", post)
        exec(script, {})
        return writes

    return replay


@pytest.mark.parametrize("attempt", [1, 2])
def test_reruns_only_the_unassigned_macos_job(simulate, attempt):
    assert simulate(attempt=attempt) == ["repos/owner/project/actions/jobs/7/rerun"]


@pytest.mark.parametrize("case", [
    {"annotations": [CANCEL, NOTICE]},
    {"annotations": [NOTICE]},
    {"annotations": [ALLOCATION, CANCEL]},
    {"job": {"runner_id": 13, "runner_name": "GitHub Actions", "steps": [{"conclusion": "failure"}]}},
    {"job": {"name": "Installer (ubuntu-latest)"}},
    {"job": {"conclusion": "success"}},
    {"siblings": [{"conclusion": "failure"}]},
    {"attempt": 3},
    {"latest": {"run_attempt": 2, "status": "completed"}},
    {"latest": {"run_attempt": 1, "status": "queued"}},
])
def test_other_outcomes_do_not_trigger_recovery(simulate, case):
    assert simulate(**case) == []


def test_concurrent_manual_retry_is_left_running(simulate):
    assert simulate(reject_post=True, after_rejection={"run_attempt": 2, "status": "in_progress"}) == [
        "repos/owner/project/actions/jobs/7/rerun"
    ]


def test_unexpected_github_errors_are_reported(simulate):
    with pytest.raises(subprocess.CalledProcessError):
        simulate(reject_post=True)
