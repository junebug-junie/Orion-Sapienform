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
    shutil.copy2(_DRIVER.parent / "sim_state_pre_pr3.json", work / "sim_state_pre_pr3.json")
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


def test_legacy_state_without_beliefs_is_upgraded(report):
    """Live world saved before PR 3: no beliefs, facts or parts made every scene canned."""
    g = report["legacy_state"]
    assert "not affordable" in (g["legacy_scene_err"] or "")
    assert g["upgraded_scene_err"] is None
    assert g["facts"] == {"generator.fixed": False, "shipment.cancelled": False}
    assert g["mara_parts"] == 0
    assert g["cash_kept"] is True
    assert g["beliefs_match_new_world"] is True
    assert g["input_untouched"] is True
    assert g["idempotent"] is True
    assert g["current_untouched"] is True
    assert g["keeps_learned_belief"] is True
    assert g["fills_missing_belief"] is True
    # The upgrade leaves an audit row, saved with the next save.
    (rec,) = g["upgrades"]
    assert rec["facts"] == ["generator.fixed", "shipment.cancelled"]
    assert rec["parts"] > 0 and rec["beliefs"] > 0
    legacy = g["legacy_purposes"]
    assert set(legacy) <= {"breeze", "remapped", "throw"}
    up = g["upgraded_purposes"]
    assert up.get("throw", 0) == 0
    assert sum(v for k, v in up.items() if k not in ("breeze", "remapped")) >= 80
    assert "buy_part" not in g["legacy_favor_ids"]
    assert "buy_part" in g["upgraded_favor_ids"]
    assert any(i.startswith("tell_") for i in g["upgraded_news_ids"])


def test_scene_census_counts_canned_by_why(report):
    c = report["census"]
    assert c["canned"] == 2 and c["model"] == 2 and c["live"] == 1 and c["noScene"] == 1
    assert c["total"] == 6
    # A remapped-to-breeze scene can be model-written; it still shows as remapped.
    assert c["remapped"] == 1
    # Rows begun before the field existed are unknown, not "not remapped".
    assert c["remappedUnknown"] == 3
    assert c["oldest"] == 1000 and c["newest"] == 3000


def test_scene_census_reads_this_world_by_index():
    state_ts = (_SIM / "state.ts").read_text(encoding="utf-8")
    assert "withIndex('world'" in state_ts
    assert "scenesSince: v.optional(v.number())" in state_ts
    assert "args.census || args.scenesSince !== undefined" in state_ts
    assert "q.gt(q.field('_creationTime'), since ?? 0)" in state_ts
    schema = (_SIM / "schema.ts").read_text(encoding="utf-8")
    assert ".index('world', ['worldId'])" in schema and "remapped: v.optional(v.boolean())" in schema
    scenes = (_SIM / "scenes.ts").read_text(encoding="utf-8")
    assert "remapped: intent.remappedToBreeze" in scenes


def test_sentence_start_words_are_not_ghost_names(report):
    s = report["starters"]
    assert s["live_openers"] is None
    assert "Maggie" in (s["mid_ghost"] or "")
    assert s["surnames_known"] == []
    assert s["split"] == ["Mara", "Lin"]
    # A title or an initial does not end a sentence, so the name after it is checked.
    assert s["abbrev"] == [["Maggie"], ["Maggie"], ["Maggie"]]


def test_visitor_chats_are_live(report):
    c = report["live_chat"]
    assert c == {"orion_npc": True, "juniper_npc": True, "npc_npc": False, "human_flag": True}


def test_patch_routes_visitor_chats_live():
    patch = _PATCH.read_text(encoding="utf-8")
    assert "townIsLiveChat([data.player.name, data.otherPlayer.name]" in patch
    hooks = (_SIM / "hooks.ts").read_text(encoding="utf-8")
    assert "townIsLiveChat([args.playerName, args.otherPlayerName]" in hooks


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

def _upstream_pin_source() -> str | None:
    """Same resolve order as test_pre_rebuild._upstream_source."""
    if os.environ.get("AITOWN_UPSTREAM_GIT"):
        return os.environ["AITOWN_UPSTREAM_GIT"]
    if (_SERVICE / "upstream" / ".git").exists():
        return str(_SERVICE / "upstream")
    return "https://github.com/a16z-infra/ai-town.git" if os.environ.get("CI") else None


_REF = re.search(
    r"^AITOWN_UPSTREAM_REF=([0-9a-f]{40})$",
    (_SERVICE / ".env_example").read_text(encoding="utf-8"),
    re.M,
).group(1)


@pytest.fixture(scope="module")
def upstream_pin(tmp_path_factory):
    """Pinned upstream tree for schema/conversation proofs (Orion R3 Q1)."""
    local_schema = _SERVICE / "upstream" / "convex" / "schema.ts"
    local_conv = _SERVICE / "upstream" / "convex" / "aiTown" / "conversation.ts"
    if local_schema.is_file() and local_conv.is_file():
        return _SERVICE / "upstream"
    src = _upstream_pin_source()
    if not src:
        if os.environ.get("AITOWN_REQUIRE_TOOLS") == "1":
            pytest.fail("no upstream clone available (set AITOWN_UPSTREAM_GIT)")
        pytest.skip("no upstream clone available (set AITOWN_UPSTREAM_GIT)")
    root = tmp_path_factory.mktemp("aitown_upstream_pin")
    dest = root / "upstream"
    subprocess.run(["git", "clone", "-q", src, str(dest)], check=True)
    subprocess.run(
        ["git", "-C", str(dest), "checkout", "-q", "--detach", _REF],
        check=True,
    )
    return dest


def test_message_uuid_index_matches_upstream(upstream_pin):
    """Orion R3 Q1: duplicate-message guard must use upstream's real index."""
    schema = (upstream_pin / "convex" / "schema.ts").read_text(encoding="utf-8")
    assert ".index('messageUuid', ['conversationId', 'messageUuid'])" in schema
    patch = _PATCH.read_text(encoding="utf-8")
    assert "withIndex('messageUuid'" in patch
    assert "q.eq('conversationId'" in patch and "eq('messageUuid'" in patch
    assert "live_picker:" in patch
    assert "recordHookFallback" in patch


def test_begin_documents_fresh_conversation_ids(upstream_pin):
    """Orion R3 Q1: upstream allocates a fresh conversation id per meeting."""
    scenes = (_SIM / "scenes.ts").read_text(encoding="utf-8")
    assert "allocId('conversations')" in scenes or "fresh conversation id" in scenes
    conv = (upstream_pin / "convex" / "aiTown" / "conversation.ts").read_text(encoding="utf-8")
    assert "allocId('conversations')" in conv


def test_visitor_skips_news_purposes_and_remaps_empty(report):
    v = report["visitor_remap"]
    assert v["news_or_deceive_rolls"] == 0
    assert v["tell_ids"] == []
    assert v["empty_non_breeze"] == 0
    assert v["vv_remapped"] >= 1


def test_repair_generator_gated_on_unfixed_fact(report):
    g = report["repair_gate"]
    assert g["t0_fact_fixed"] is False
    assert g["t0_broken_flag"] is False
    assert g["t0_offers_repair"] is True
    assert g["after_fixed_offers_repair"] is False


def test_abandon_and_fallback_census_contract():
    scenes = (_SIM / "scenes.ts").read_text(encoding="utf-8")
    assert "orphan: left" in scenes
    assert "withPriorPickerError" in scenes or "picker:" in scenes
    assert 'hook_fallback:' in scenes
    assert "live_picker:" in _PATCH.read_text(encoding="utf-8")
    hooks = (_SIM / "hooks.ts").read_text(encoding="utf-8")
    assert "abandonIncomplete" in hooks

