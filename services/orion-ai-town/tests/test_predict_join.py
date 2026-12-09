"""Gate: prediction open/score share one target id (Orion PR #4560 r3 / issue #4609)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_SERVICE = Path(__file__).resolve().parents[1]
_SIM = _SERVICE / "overlay" / "convex" / "sim"


def _node() -> str | None:
    node = os.environ.get("AITOWN_TEST_NODE") or shutil.which("node")
    if not node:
        return None
    out = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip()
    m = re.match(r"v(\d+)\.(\d+)", out)
    if not m or (int(m[1]), int(m[2])) < (22, 6):
        return None
    return node


def test_quest_resolution_id_matches_open_event_id(tmp_path):
    """tick.questResolutions.id === applyEvent quest event.id (bridge open target)."""
    node = _node()
    if not node:
        if os.environ.get("AITOWN_REQUIRE_TOOLS") == "1":
            pytest.fail("needs node >= 22.6")
        pytest.skip("needs node >= 22.6")
    for name in ("core.ts", "seed.ts"):
        shutil.copy2(_SIM / name, tmp_path / name)
    shutil.copy2(_SERVICE / "tests" / "fixtures" / "sim_core_driver.ts", tmp_path / "driver.ts")
    run = subprocess.run(
        [node, "--experimental-strip-types", "--no-warnings", "driver.ts"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    import json
    report = json.loads(run.stdout)
    join = report["predict_join"]
    assert join["joined"] is True
    assert join["event_id"] in join["resolution_ids"]
    assert "failed" in join["outcomes"]


def test_scenes_begin_opens_prediction_on_conversation_id():
    text = (_SIM / "scenes.ts").read_text(encoding="utf-8")
    assert "openPredictionRow" in text
    assert "targetId: args.conversationId" in text
    assert "kind: 'scene'" in text
    # Regression for PR #4688: forecast open must use freezeSceneIntent fields,
    # not undeclared legal/choice (TS2304 / runtime ReferenceError).
    assert "intent.legal" in text
    assert "intent.purpose" in text
    assert "remappedToBreeze: intent.remappedToBreeze" in text
    assert "const legalIds = legal.map" not in text
    assert "purpose: choice.purpose" not in text


def test_tick_scores_quest_resolutions_on_same_id():
    text = (_SIM / "tick.ts").read_text(encoding="utf-8")
    assert "scoreSubmittedPrediction" in text
    assert "targetId: resolution.id" in text
    assert "questResolutions" in text


def test_commit_scene_scores_conversation_id():
    text = (_SIM / "scenes.ts").read_text(encoding="utf-8")
    assert "targetId: row.conversationId" in text
    assert "scoreSubmittedPrediction" in text
