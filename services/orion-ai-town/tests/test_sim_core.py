"""Gate: the AI Town simulation core (living-world design §1-3, §8; PR 2).

Runs the shipped overlay/convex/sim/core.ts + seed.ts under Node >= 22.6 with
type stripping (no Convex, no LLM): acceptance A1 (a seeded 24 game-hour run
moves stock, needs and trust; replay is exact) and A7 core sources (caps in embodiment).
Skips without a new enough node unless AITOWN_REQUIRE_TOOLS=1 (CI:
aitown-patch-chain.yml). The other tests are plain Python.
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
import yaml

_SERVICE = Path(__file__).resolve().parents[1]
_SIM = _SERVICE / "overlay" / "convex" / "sim"
_DRIVER = _SERVICE / "tests" / "fixtures" / "sim_core_driver.ts"
sys.path.insert(0, str(_SERVICE / "scripts"))
import generate_descriptions as gen  # noqa: E402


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
    work = tmp_path_factory.mktemp("sim")
    for name in ("core.ts", "seed.ts"):
        shutil.copy2(_SIM / name, work / name)
    shutil.copy2(_DRIVER, work / "driver.ts")
    run = subprocess.run(
        [node, "--experimental-strip-types", "--no-warnings", "driver.ts"],
        cwd=work, capture_output=True, text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(run.stdout)


def test_a1_seeded_day_moves_stock_needs_and_trust(report):
    a1 = report["a1"]
    assert a1["minute"] == 24 * 60
    assert a1["stock_changed"], "no stock moved in 24 game-hours"
    assert a1["trust_changed"], "no trust moved in 24 game-hours"
    residents = {"mara_vale", "nico_sable", "sofia_bell", "cam_lin"}
    assert residents <= set(a1["needs_changed"])
    assert {"meal", "gossip", "coffee_delivery"} <= set(a1["kinds"])
    assert a1["sources"] == ["sim"]


def test_a1_replay_is_exact(report):
    a1 = report["a1"]
    assert a1["replay_identical"]
    # 288 five-minute ticks with a Convex-style save (sorted keys) in between
    # give the same world and the same events as one 24-hour tick.
    assert a1["stepped_identical"]
    assert a1["other_seed_differs"]
    assert a1["input_untouched"]


def test_effects_clamp(report):
    assert report["clamp"] == {"rest": 1, "social": 0, "trust_up": 1, "trust_down": -1, "coffee": 0}


def test_invalid_effects_are_rejected_whole(report):
    r = report["rejects"]
    assert r["unknown_op"].startswith("SimError: unknown effect op teleport")
    assert "unknown resident ghost" in r["half_valid"]
    assert "money follows cash" in r["money_need"]
    assert "unknown resident orion" in r["visitor_need"]
    assert "unknown item" in r["unknown_item"]
    assert "unknown place bakery" in r["unknown_place"]
    assert "integer" in r["fractional_stock"]
    assert "number, string or boolean" in r["object_value"]
    # New stock keys only for items that owner kind already holds.
    assert "unknown item in diner.cash" in r["new_key_wrong_kind"]
    assert r["resident_parts_ok"] == 1
    assert "unknown item in cam_lin.unicorns" in r["resident_unknown_item"]
    assert r["place_item_ok"] == 2
    assert "is reserved" in r["reserved_fact"]
    assert "unknown pair constructor" in r["proto_trust"]
    assert "unknown resident __proto__" in r["proto_need"]
    assert "effects must be a list" in r["effects_not_list"]
    assert r["untouched"]


def test_malformed_quest_input_is_a_sim_error(report):
    m = report["malformed"]
    for name, msg in m.items():
        assert msg and msg.startswith("SimError: "), (name, msg)
    assert "condition target must be a string" in m["target_not_string"]
    assert "quest reward must be a list" in m["reward_not_list"]
    assert "quest penalty must be a list" in m["penalty_object"]
    assert "<owner>.<item>" in m["stock_no_item"]
    assert "unknown target constructor" in m["proto_trust_goal"]
    assert "unknown target cam_lin.toString" in m["proto_need_goal"]


def test_a_goal_that_can_never_hold_is_refused_when_posted(report):
    refused = report["impossible"]
    for name, msg in refused.items():
        assert msg and msg.startswith("SimError: quest goal can never hold: "), (name, msg)
    # The reason names the goal and the limit, so whoever posted it can fix it.
    assert refused["trust_over"].endswith("trust cam_lin|sofia_bell >= 1.5 (trust stays between -1 and 1)")
    assert "need cam_lin.rest > 1 (need stays between 0 and 1)" in refused["one_of_two"]
    assert "orion can never hold that item" in refused["stock_visitor"]
    assert len(refused["long_text"]) < 300  # the whole reason is stored on the event row


def test_a_hard_goal_still_opens(report):
    assert {name: msg for name, msg in report["possible"].items() if msg} == {}


def test_a_resident_can_be_asked_to_hold_a_part(report):
    # Cards give residents cash only; createState gives each of them a parts count of 0.
    assert report["parts_goal"] == {"before": 0, "after": 1, "quest": "succeeded"}


def test_the_same_goal_gets_the_same_answer_on_any_day(report):
    first = {"impossible": report["impossible"], "possible": report["possible"]}
    assert report["same_verdict_any_day"] == [first, first]


def test_a_saved_impossible_quest_still_runs_to_its_deadline(report):
    assert report["impossible_saved"] == ["open", "failed"]


def test_stored_shapes_match_the_simevents_validator(report):
    # schema.ts: simEffect allows optional source (belief_set only).
    schema = (_SIM / "schema.ts").read_text(encoding="utf-8")
    block = re.search(r"simEffect = v\.object\(\{(.*?)\}\);", schema, re.S).group(1)
    assert "op:" in block and "target:" in block and "value:" in block
    assert "source:" in block and "v.optional" in block
    sh = report["shapes"]
    # Non-belief effects still serialize as exactly {op, target, value}.
    assert sh["event_effect"] == ["op", "target", "value"] and sh["reward"] == ["op", "target", "value"]
    assert sh["goal"] == ["cmp", "kind", "target", "value"]
    assert sh["resolved_effects"] == ["op,target,value"] * 2


def test_biggest_quest_resolves_both_ways(report):
    m = report["max_quest"]
    assert (m["won"], m["lost"]) == ("succeeded", "failed")
    assert m["won_effects"] == 16  # 15 reward effects + the quest.<id> fact: exactly MAX_EFFECTS
    assert "at most 15" in m["too_many"]


def test_a_corrupted_quest_does_not_stop_the_tick(report):
    c = report["corrupted"]
    assert c["minute"] == 60
    assert (c["status"], c["error"]) == ("abandoned", "unknown effect op teleport")
    assert c["null_quest_gone"]
    assert c["rejected"] == [["quest_resolved", "sim", "unknown effect op teleport"], ["quest_resolved", "sim", "malformed quest"]]
    assert c["good_quest"] == "succeeded" and c["good_reward"] == pytest.approx(0.1)
    assert c["later_steps_ran"] == 60 + 1440


def test_growth_stays_bounded(report):
    g = report["growth"]
    lim = g["limits"]
    assert g["quests_opened"] == 300  # 30 days x 10 (12 tried, open quest limit refuses 2)
    assert g["quests_kept"] <= lim["MAX_RESOLVED_QUESTS"] + lim["MAX_OPEN_QUESTS"]
    assert g["plain_facts"] == lim["MAX_FACTS"]
    assert g["rumor_facts"] == lim["MAX_RUMORS"]
    assert g["quest_facts"] <= lim["MAX_RESOLVED_QUESTS"] and g["quest_facts_match"]
    assert g["fact_err"].startswith("fact limit")
    assert g["open_err"].startswith("open quest limit")
    assert g["state_bytes"] < 50_000


def test_inject_allows_orion_and_mirror_refuses_sim(report):
    i = report["inject"]
    assert i["juniper"] is None
    assert i["orion"] is None
    assert i["mirror"] is None
    assert "source sim cannot be injected" in i["sim"]


def test_schedules_are_hours_0_to_23_and_every_wage_pays(report):
    assert "bad schedule" in report["schedule_24"]
    assert report["wages"] == ["Cam", "Mara", "Nico"]  # Sofia earns from coffee sales (wage 0)


def test_free_text_event_is_a_rumor_and_moves_no_numbers(report):
    f = report["free_text"]
    assert f["status"] == "rumor"
    assert f["fact"] == "Someone saw lights over the square."
    assert f["numbers_same"] and f["rng_same"]
    assert f["rumors_kept"] == 20 and f["oldest_kept"] == 6


def test_a7_sources_accept_orion_and_mirror(report):
    s = report["sources"]
    assert (s["juniper_status"], s["juniper_source"], s["juniper_fact"]) == ("applied", "juniper", True)
    assert (s["orion_status"], s["orion_source"]) == ("applied", "orion")
    assert (s["mirror_status"], s["mirror_source"]) == ("applied", "mirror")
    assert s["missing"].startswith("SimError: unknown source")


def test_quest_succeeds_and_fails(report):
    q = report["quests"]
    assert q["opened_status"] == "quest_opened"
    assert q["open_after_hour"] == "open"
    assert q["cam_purpose_rose"]
    assert (q["succeeded"], q["success_fact"]) == ("succeeded", "succeeded")
    assert q["reward_trust"] == pytest.approx(0.2)
    assert q["reward_cash"] == 5
    assert q["resolved_event"] == ["sim"]
    assert (q["failed"], q["failed_at"]) == ("failed", 30)
    assert q["penalty_trust"]
    assert "unknown quest participants" in q["bad_participant"]
    assert "unknown comparison" in q["bad_cmp"]


def test_entity_rule(report):
    assert report["entities"] == ["Maggie", "blacksmith", "Tom"]


def test_tick_takes_whole_steps_up_to_a_day(report):
    assert "multiple of 5" in report["tick_bad_minutes"]
    assert "at most 1440" in report["tick_too_long"]


def test_clock_runs_fast_when_idle_and_real_time_on_the_gpu(report):
    c = report["clock"]
    assert c["idle_hour"] == c["x"] * 60  # 45 game hours per idle real hour
    busy = c["busy_hour"]
    assert busy["total"] == 60  # real time: 1 game minute per real minute
    # Whole 5-minute steps only: real time runs one step every 5 ticks, carry kept.
    assert set(busy["steps"]) == {0, 5} and busy["clock"]["pending"] == 0
    assert busy["clock"]["busy_ticks"] == 60 and busy["clock"]["fast_ticks"] == 0
    # A 2-hour daily budget at the measured ~75% chat load is about one game day.
    assert 20 * 60 <= c["two_hours_75"] <= 28 * 60
    assert c["gpu"] == {"none": False, "empty": False, "chat": True, "op": True}


def test_cron_runs_the_clock_every_tick_seconds():
    patch = (_SERVICE / "patches" / "orion-sim-core-hooks.patch").read_text()
    assert "+crons.interval('sim tick', { seconds: 60 }, internal.sim.tick.run, {});" in patch
    assert "export const CLOCK_TICK_SECONDS = 60;" in (_SIM / "core.ts").read_text()
    tick = (_SIM / "tick.ts").read_text()
    assert "townNeedsGpu(await ctx.db.get(worldId))" in tick
    assert "clock: next.clock" in tick


# ---- plain Python: the core stays importable by node, the seed tracks the cards ----

def test_core_imports_nothing():
    core = (_SIM / "core.ts").read_text(encoding="utf-8")
    assert not re.search(r"^\s*import\b", core, re.M)
    assert not re.search(r"\b(enum|namespace)\s+\w+", core)


def test_committed_seed_matches_example_cards():
    cards = yaml.safe_load(gen.CARDS_EXAMPLE.read_text(encoding="utf-8"))
    assert (_SIM / "seed.ts").read_text(encoding="utf-8") == gen.render_sim_seed(cards)


def test_seed_carries_only_fields_the_core_reads():
    # Keyword-cathedral gate: every sim field on the cards has a reader in core.ts.
    cards = yaml.safe_load(gen.CARDS_EXAMPLE.read_text(encoding="utf-8"))
    core = (_SIM / "core.ts").read_text(encoding="utf-8")
    for card in cards["characters"]:
        sim = card.get("sim")
        if not sim:
            continue
        assert set(sim) == set(gen.SIM_KEYS), card["id"]
        for key in ("work", "schedule", "cash", "wage", "purpose_weights", "lying_rate"):
            assert re.search(rf"\.{key}\b|`\$\{{c\.id\}}\.{key}`", core) or key == "cash", key
        for weight in sim["purpose_weights"]:
            assert re.search(rf"\.{weight}\b", core), weight
    items = {i for stock in cards["sim_world"]["place_stock"].values() for i in stock}
    assert items == {"coffee", "parts"}  # the items a template or routine moves


def test_seed_has_residents_and_visitors():
    cards = yaml.safe_load(gen.CARDS_EXAMPLE.read_text(encoding="utf-8"))
    seed = gen.render_sim_seed(cards)
    cast = json.loads(seed.split("export const SIM_CAST: Cast = ", 1)[1].rstrip().rstrip(";"))
    sims = {c["id"]: c["sim"] for c in cast["characters"]}
    assert all(sims[i] for i in gen.NPC_ORDER)
    assert sims["juniper_feld"] is None and sims["orion"] is None
    assert {sims[i]["work"] for i in gen.NPC_ORDER} <= set(cast["places"])


def test_local_cards_without_sim_blocks_borrow_the_example():
    cards = yaml.safe_load(gen.CARDS_EXAMPLE.read_text(encoding="utf-8"))
    stale = {**cards, "characters": [{k: v for k, v in c.items() if k != "sim"} for c in cards["characters"]]}
    del stale["sim_world"]
    assert gen.render_sim_seed(stale) == gen.render_sim_seed(cards)


def test_sim_block_missing_a_key_fails():
    cards = yaml.safe_load(gen.CARDS_EXAMPLE.read_text(encoding="utf-8"))
    del cards["characters"][0]["sim"]["wage"]
    with pytest.raises(SystemExit, match="missing wage"):
        gen.render_sim_seed(cards)
