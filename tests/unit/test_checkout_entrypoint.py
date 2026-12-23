"""Verify the documented module entry point from a separate working directory."""

import os
import subprocess
import sys
from pathlib import Path


def test_checkout_module_forwards_subcommand_and_arguments(tmp_path):
    workspace = tmp_path / "project with spaces"
    workspace.mkdir()
    src = Path(__file__).resolve().parents[2] / "src"
    result = subprocess.run(
        [sys.executable, "-m", "mnemoai", "exec", "--help"],
        cwd=workspace,
        env={**os.environ, "PYTHONPATH": str(src), "MNEMOAI_HOME": str(tmp_path / "state")},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage: mnemoai exec" in result.stdout
    assert "--read-only" in result.stdout
