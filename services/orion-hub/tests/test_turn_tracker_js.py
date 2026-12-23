"""Runs turn-tracker.test.js (which of her messages are still running, and which turn each one is) from
the Python suite, because nothing else runs the Hub's `*.test.js` files. Skips loudly without node."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
TEST_JS = REPO_ROOT / "services" / "orion-hub" / "static" / "js" / "turn-tracker.test.js"


def test_turn_tracker_cases_pass_under_node() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not on PATH -- turn-tracker.test.js was NOT executed")
    assert TEST_JS.is_file(), TEST_JS

    result = subprocess.run(
        [node, "--test", "--test-reporter=tap", str(TEST_JS)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # A node --test run over a file with no tests also exits 0, so pin that the
    # cases actually ran.
    assert "# fail 0" in result.stdout, result.stdout
    assert "# pass 11" in result.stdout, result.stdout
