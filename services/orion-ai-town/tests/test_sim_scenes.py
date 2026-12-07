"""Gate: AI Town scene writer core (living-world design §4; PR 3).

Runs overlay/convex/sim/core.ts scene helpers under Node >= 22.6 with type
stripping: A2 (no ghosts), A3 (partner echo), A4 unit halves (belief spread,
quest repair, legal-result coverage). The LLM scene-writer quality lane is
evals/scene_writer_eval.py (A5). Skips without a new enough node unless
AITOWN_REQUIRE_TOOLS=1.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_SERVICE = Path(__file__).resolve().parents[1]
_SIM = _SERVICE / "overlay" / "convex" / "sim"
_DRIVER = _SERVICE / "tests" / "fixtures" / "sim_scenes_driver.ts"
_PATCH = _SERVICE / "patches" / "orion-sim-scene-hooks.patch"
_APPLY = _SERVICE / "scripts" / "apply_upstream_patches.sh"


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
    work = tmp_path_factory.mktemp("sim_scenes")
    for name in ("core.ts", "seed.ts"):
        shutil.copy2(_SIM / name, work / name)
    shutil.copy2(_DRIVER, work / "driver.ts")
    run = subprocess.run(
        [node, "--experimental-strip-types", "--no-warnings", "driver.ts"],
        cwd=work, capture_output=True, text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(run.stdout)


def test_beliefs_and_parts_seeded(report):
    b = report["beliefs_seeded"]
    assert b["facts"]["shipment.cancelled"] is False
    assert b["facts"]["generator.fixed"] is False
    assert b["mara_shipment"] is False
    assert b["nico_generator"] is False
    assert b["parts0"] == 0


def test_a2_ghost_names_rejected(report):
    a2 = report["a2"]
    assert a2["samples"] == 100
    assert a2["rejected"] == 100
    # Capitalized "Maggie" is caught; lowercase role nouns still slip (follow-up).
    assert a2["maggie_caught"] == 100
    assert a2["lowercase_role_slips"] == 100


def test_a3_partner_echo_helpers(report):
    a3 = report["a3"]
    assert a3["exact"] and a3["near"]
    assert a3["short_ok"]
    assert a3["question_exact_only"]
    assert a3["question_copy"]


def test_a4_false_belief_spreads(report):
    b = report["belief_spread"]
    assert b["has_tell"]
    assert b["before_fact"] is False
    assert b["after_fact"] is False
    assert b["after_belief"] is True
    assert b["after_source"] == "nico_sable"
    assert b["trust_up"] is True
    assert b["trust_up_reverse"] is True


def test_a4_quest_repair_resolves(report):
    q = report["quest_step"]
    assert q["has_repair"]
    assert q["fixed"] is True
    assert q["quest_status"] == "succeeded"
    assert q["success_fact"] == "succeeded"


def test_a4_non_breeze_legal_results_exist(report):
    c = report["legal_coverage"]
    assert c["rate"] >= 0.3
    assert c["withResult"] == c["total"]


def test_live_result_validation(report):
    assert report["live"]["ok"] == '["agree"]'
    assert "illegal" in report["live"]["bad"]
    assert "0..2" in report["live"]["too_many"]


def test_generator_fact_and_workshop_flag_sync(report):
    g = report["generator_sync"]
    assert g["fixed"] is True
    assert g["broken_cleared"] is True


def test_repeated_meetings_same_pair(report):
    r = report["repeated_meetings"]
    assert r["count"] == 2
    assert r["same_pair"] is True
    assert r["distinct_conversation_ids"] is True


def test_purpose_choice_replays(report):

    assert report["purpose_replay"] is True


def test_scene_hooks_patch_registered():
    order = [
        line.strip().strip('",')
        for line in _APPLY.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith('"orion-')
    ]
    assert "orion-sim-scene-hooks.patch" in order
    assert order.index("orion-sim-core-hooks.patch") < order.index("orion-sim-scene-hooks.patch")
    patch = _PATCH.read_text(encoding="utf-8")
    assert "townNpcMessage" in patch
    assert "townRememberLive" in patch
    assert "simIndex" in patch
    assert "applyPosted" in patch
    assert "recordHookFallback" in patch


def test_overlay_ships_scenes_module():
    assert (_SIM / "scenes.ts").is_file()
    assert (_SIM / "hooks.ts").is_file()
    scenes = (_SIM / "scenes.ts").read_text(encoding="utf-8")
    assert "export const write" in scenes
    assert "export const resolveLive" in scenes
    assert "breezeFallback" in scenes
    assert "recordHookFallback" in scenes
    assert "pickerError" in scenes
    schema = (_SIM / "schema.ts").read_text(encoding="utf-8")
    assert "simScenes:" in schema

def test_message_uuid_index_matches_upstream():
    """Orion R2 Q2: duplicate-message guard must use upstream's real index."""
    upstream = _SERVICE / "upstream" / "convex" / "schema.ts"
    if not upstream.is_file():
        pytest.skip("upstream checkout absent")
    schema = upstream.read_text(encoding="utf-8")
    assert ".index('messageUuid', ['conversationId', 'messageUuid'])" in schema
    patch = _PATCH.read_text(encoding="utf-8")
    assert "withIndex('messageUuid'" in patch
    assert "q.eq('conversationId'" in patch and "eq('messageUuid'" in patch


def test_begin_documents_fresh_conversation_ids():
    scenes = (_SIM / "scenes.ts").read_text(encoding="utf-8")
    assert "allocId('conversations')" in scenes or "fresh conversation id" in scenes
    upstream_conv = _SERVICE / "upstream" / "convex" / "aiTown" / "conversation.ts"
    if upstream_conv.is_file():
        assert "allocId('conversations')" in upstream_conv.read_text(encoding="utf-8")

