"""Gate: mirror snapshot join keys (living-world A9; Orion PR #4562 r3).

Runs overlay/convex/sim/mirror_keys.ts under Node >= 22.6. Catches the digest
bug where inject looked up item_id against the snapshotId index.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_SERVICE = Path(__file__).resolve().parents[1]
_SIM = _SERVICE / "overlay" / "convex" / "sim"
_DRIVER = _SERVICE / "tests" / "fixtures" / "sim_mirror_driver.ts"


def _node() -> str | None:
    node = os.environ.get("AITOWN_TEST_NODE") or shutil.which("node")
    if not node:
        return None
    out = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip()
    m = re.match(r"v(\d+)\.(\d+)", out)
    if not m or (int(m[1]), int(m[2])) < (22, 6):
        return None
    return node


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    node = _node()
    if not node:
        if os.environ.get("AITOWN_REQUIRE_TOOLS") == "1":
            pytest.fail("needs node >= 22.6 (set AITOWN_TEST_NODE)")
        pytest.skip("needs node >= 22.6 (set AITOWN_TEST_NODE)")
    work = tmp_path_factory.mktemp("sim_mirror")
    shutil.copy2(_SIM / "mirror_keys.ts", work / "mirror_keys.ts")
    shutil.copy2(_DRIVER, work / "driver.ts")
    run = subprocess.run(
        [node, "--experimental-strip-types", "--no-warnings", "driver.ts"],
        cwd=work,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(run.stdout)


def test_digest_lookup_uses_snapshot_id_not_item_id(report):
    d = report["digest_join"]
    assert d["uses_snapshot_not_item"]
    assert d["old_prefer_source_ref"] is True  # documents the bug shape
    assert d["key"].startswith("087c12e1")


def test_weather_lookup_matches_source_ref(report):
    assert report["weather_join"]["key"] == "weather-hash-abc"


def test_prefers_correlation_id(report):
    assert report["prefers_correlation"] is True
    assert report["empty_key"] is True


def test_kind_guard(report):
    assert report["kind_ok"] is True
    assert "kind mismatch" in report["kind_mismatch"]
    assert report["kind_missing_expected"] is True
    assert "missing kind" in report["kind_missing_snap"]


def test_overlay_ships_mirror_keys_module():
    assert (_SIM / "mirror_keys.ts").is_file()
    assert (_SIM / "events.ts").read_text().count("mirrorSnapshotLookupKey") >= 1
