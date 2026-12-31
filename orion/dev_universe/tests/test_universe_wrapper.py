"""scripts/universe: the CLI's name (not du, the disk-usage command), runnable from any folder."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
WRAPPER = REPO / "scripts" / "universe"


def test_wrapper_runs_this_checkouts_cli_from_another_folder(tmp_path):
    # A folder with its own orion/ package: the wrapper must still load this checkout's code.
    (tmp_path / "orion").mkdir()
    (tmp_path / "orion" / "__init__.py").write_text("raise SystemExit('loaded the wrong orion package')\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run([str(WRAPPER), "--help"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("usage: universe ")
    assert os.access(WRAPPER, os.X_OK)


def test_wrapper_keeps_the_callers_folder(tmp_path):
    """handoff new writes the caller's folder into the page as the successor's worktree,
    so the wrapper must not cd. A missing session id fails before any network call."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "ORION_DEV_UNIVERSE_SEAT")}
    env["ORION_DEV_UNIVERSE_STATE"] = str(tmp_path / "state")
    proc = subprocess.run([str(WRAPPER), "--session", "s-wrap", "handoff", "new"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    page = Path(proc.stdout.strip())
    assert page.is_file() and f"worktree: {tmp_path}" in page.read_text()
