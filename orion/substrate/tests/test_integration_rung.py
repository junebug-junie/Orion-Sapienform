"""The integration test over Orion's organs: rules, held-out scoring, null, passes, wording and controls.

Spec: docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md (rev 7), "Acceptance checks".
Simulated data only. Nothing here reads the database.
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from orion.substrate import demon
from orion.substrate import integration_rung as ir
from orion.substrate import integration_rung_controls as ic

REPO = Path(__file__).resolve().parents[3]
NAMES = ir.part_names()


def script(name: str):
    sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location(f"{name}_t", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def world() -> ic.World:
    rng = np.random.default_rng(1)
    grid = ir.window_grid(1.0)
    days = rng.normal(size=grid.n // 6 + 1).repeat(6)[:grid.n]
    turns = np.sort(np.flatnonzero(days > 0.9) + rng.random(int((days > 0.9).sum())))
    slow = rng.normal(size=grid.n // 9 + 1).repeat(9)[:grid.n]
    k = rng.poisson(np.exp(slow))
    waits = np.repeat(np.arange(grid.n), k) + rng.random(k.sum())
    ms = rng.exponential(60_000, len(waits))
    owner = np.where(rng.random(len(waits)) < 0.4, "inquiry", "everything else")
    others = owner == "everything else"
    flat = np.ones(24)
    models = tuple(ic.PartModel(profile=flat * m, spread=s, stay=st)
                   for m, s, st in ((0.9, 0.7, 0.5), (2.8, 0.4, 0.8), (0.9, 0.3, 0.3), (11.0, 0.5, 0.8)))
    causes = ir.Causes(juniper=ir.juniper_causes(turns, np.array([]), grid), queue_others=ir.queue_causes(waits[others], ms[others], grid),
                       queue_all=ir.queue_causes(waits, ms, grid), slow=ir.slow_causes(grid))
    return ic.World(NAMES, grid, models, causes, turns, waits, ms, owner)


_RUNS: dict = {}


def rate(world, spec, which, runs=12, n_null=60) -> float:
    key = (spec, runs, n_null)
    if key not in _RUNS:
        _RUNS[key] = [ic.one_run(world, spec, s, n_null) for s in range(runs)]
    return float(np.mean([r[which][0] for r in _RUNS[key]]))


# --- Parts (acceptance 13, 15, 17, 10) ----------------------------------------------------------


def test_parts_are_frozen():
    """Changing a part, a left-out kind or the window needs a dated revision of the spec, named here with the new hash."""
    assert (ir.SPEC_REVISION, ir.parts_hash()) == ("2026-12-22-integration-over-now-organs-design rev 7", "af1e21cb88478157")


def test_parts_and_left_out_do_not_overlap_and_cover_the_window():
    kinds = [k for ks in ir.PARTS.values() for k in ks]
    assert len(kinds) == len(set(kinds)) == 12
    assert not set(kinds) & set(ir.LEFT_OUT)
    assert len(set(ir.LEFT_OUT) - {ir.MEASURE_KIND}) == 35


def test_every_listed_kind_is_a_real_kind():
    from typing import get_args

    from orion.schemas.temporal_self import TemporalSourceKind

    listed = {k for ks in ir.PARTS.values() for k in ks} | (set(ir.LEFT_OUT) - {ir.MEASURE_KIND})
    assert listed <= set(get_args(TemporalSourceKind))


def test_census_refuses_a_kind_nobody_decided_about():
    assert ir.census({"prime_thought": 3, "gpu_wait": 9})["prime_thought"]["part"] == "prime"
    with pytest.raises(ir.UnlistedKind, match="brand_new_kind"):
        ir.census({"prime_thought": 3, "brand_new_kind": 1})


def test_outreach_version_takes_orions_own_messages_only():
    turn = ir.Row(kind="chat_turn", at=1.0)
    rows = [replace(turn, speaker="juniper"), replace(turn, speaker="orion"), replace(turn, speaker="orion_outreach"),
            replace(turn, speaker="orion_outreach", source="curiosity_outreach"), ir.Row(kind="prime_thought", at=2.0)]
    main, _ = ir.assign(rows)
    both, dropped = ir.assign(rows, outreach=True)
    assert [r.part for r in main] == ["prime"]
    assert [r.part for r in both] == ["outreach", "prime"]
    assert dropped == {"outreach_written_inside_a_curiosity_run": 1}


def test_the_test_never_measures_itself():
    rows = [ir.Row(kind="prime_thought", at=1.0)]
    fake = [ir.Row(kind=ir.MEASURE_KIND, at=1.5, ref="m1"), ir.Row(kind="prime_thought", at=2.0, names=(f"{ir.MEASURE_KIND}:m1",))]
    kept, dropped = ir.assign(rows + fake)
    assert [r.at for r in kept] == [1.0]
    assert dropped == {"names_an_integration_measure": 1}


def test_a_rare_part_and_a_clock_are_dropped_and_named():
    g = ir.window_grid(1.0)
    rng = np.random.default_rng(0)
    counts = np.stack([rng.poisson(1, g.n), np.full(g.n, 10), (np.arange(g.n) % 10 == 0) * 1], axis=1)
    c = ir.check_parts(counts, ("fine", "clock", "rare"), g)
    assert c["fine"].dropped is None
    assert "clock" in c["clock"].dropped and "active in 10" in c["rare"].dropped
    assert c["rare"].longest_silence_h == 9


# --- Pass 2 (acceptance 14) ---------------------------------------------------------------------


def test_pass_2_keeps_the_earliest_row_of_a_shared_job_and_counts_it():
    rows = [ir.Row("curiosity_run", 5.0, cid="a", part="inquiry"), ir.Row("visual_run", 4.0, cid="a", part="imagining"),
            ir.Row("reading_turn", 1.0, cid="b", part="inquiry"), ir.Row("reading_turn", 2.0, cid="b", part="inquiry"),
            ir.Row("prime_thought", 3.0, part="prime")]
    kept, info = ir.drop_copies(rows)
    assert [r.at for r in kept] == [4.0, 1.0, 2.0, 3.0]
    assert info == {"shared_job_ids": 1, "rows_removed": 1, "ids_by_pair": {"imagining+inquiry": 1}}


def test_pass_2_follows_ids_one_step_only_and_keeps_a_prompted_row():
    a = ir.Row("reverie_question", 1.0, ref="r1", cid="x", part="imagining")
    prompted = ir.Row("prime_thought", 2.0, ref="p1", cid="y", names=("reverie_question:r1", "x"), part="prime")
    then = ir.Row("curiosity_run", 3.0, ref="c1", cid="z", names=("y",), part="inquiry")
    kept, info = ir.drop_copies([a, prompted, then])
    assert kept == [a, prompted, then] and info["rows_removed"] == 0
    assert ir.handed_on([a, prompted, then]) == {1}  # the side check does see the hand-off


def test_presence_rows_leave_seeing_in_pass_3_only():
    g = ir.window_grid(1.0)
    rows = [ir.Row("vision_percept", 1.5, part="seeing"), ir.Row("vision_percept", 1.6, person=True, part="seeing"),
            ir.Row("office_session", 1.7, part="seeing"), ir.Row("presence_transition", 1.8, part="seeing")]
    seen = {p: ir.counts_for(p, rows, NAMES, g)[1, 3] for p in ir.PASSES}
    assert seen == {"1_raw": 4, "2_copies": 4, "3a_others_waits": 1, "3b_all_waits": 1, "juniper_only": 1, "queue_only": 4, "3a_and_slow_changes": 1}


# --- Shared causes ------------------------------------------------------------------------------


def test_only_junipers_turns_are_taken_out_as_hers():
    rp = script("integration_rung_replay")
    hers = [ir.Row("chat_turn", 3.0, speaker="juniper"), ir.Row("office_session", 9.0)]
    noise = [ir.Row("chat_turn", 4.0, speaker="orion_outreach"), ir.Row("chat_turn", 5.0, speaker="orion")]
    for a, b in zip(rp.her_times(hers), rp.her_times(hers + noise)):
        assert np.array_equal(a, b)
    assert rp.her_times(hers)[0].tolist() == [3.0] and rp.her_times(hers)[1].tolist() == [9.0]


def test_causes_look_back_the_hours_the_spec_names_and_never_forward():
    g = ir.window_grid(1.0)
    c = ir.juniper_causes(np.array([-0.5, 100.5]), np.array([100.2]), g)
    one = np.log(2)
    assert c[100, :5] == pytest.approx([one, 0, 0, 0, 0])
    assert c[101, :5] == pytest.approx([0, one, 0, 0, one])
    assert c[103, :5] == pytest.approx([0, 0, 0, one, one])
    assert c[112, :5] == pytest.approx([0, 0, 0, 0, one]) and c[113, 4] == 0
    assert c[99, :5] == pytest.approx([0] * 5)
    assert c[0, 1] == pytest.approx(one)  # a turn before the window still counts as "the hour before"
    assert c[:, -1].sum() == 1 and c[100, -1] == 1


def test_every_wait_lands_in_a_part_or_in_everything_else():
    rp = script("integration_rung_replay")
    assert rp.wait_part("durable-runs:abc", "reading.turn") == ("inquiry", True)
    assert rp.wait_part("durable-runs:abc", "pr.field_note") == (rp.ELSE, True)
    assert rp.wait_part("durable-runs:curiosity-compaction:weekly:2026-11-23:r0", "") == ("inquiry", True)
    assert rp.wait_part("orion-thought", "") == ("imagining", True)
    assert rp.wait_part("cortex-exec", "") == (rp.ELSE, True)
    assert rp.wait_part("someone-new:1", "") == (rp.ELSE, False)  # printed as not placed


# --- Held out (acceptance 2, 3) -----------------------------------------------------------------


def test_no_pair_crosses_a_hole_or_a_held_out_edge():
    fold = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    ok = np.ones(9, dtype=bool)
    ok[7] = False
    train, test = ir.pair_masks(ok, fold, 1)
    assert np.flatnonzero(test).tolist() == [3, 4]  # 2->3 and 5->6 cross the edge
    assert np.flatnonzero(train).tolist() == [0, 1]  # 6->7 and 7->8 touch the hole


def test_held_out_days_change_nothing_that_was_fitted():
    """Profile and causes: turn one held-out block upside down, and the rest of that fold is untouched."""
    g = ir.window_grid(1.0)
    rng = np.random.default_rng(0)
    counts = rng.poisson(3, (g.n, 4)).astype(float)
    causes = rng.normal(size=(g.n, 3))
    a = ir.prepare(counts, g, causes=causes)
    block = np.flatnonzero(a.fold == 2)
    spoiled = counts.copy()
    spoiled[block] = 500 - 3 * np.arange(len(block))[:, None]
    b = ir.prepare(spoiled, g, causes=causes)
    rest = a.fold != 2
    assert np.allclose(a.resid[:, 0, 2][:, rest], b.resid[:, 0, 2][:, rest])
    assert not np.allclose(a.resid[:, 0, 1][:, rest], b.resid[:, 0, 1][:, rest])  # other folds did train on it


def test_cut_cost_is_held_out_not_in_sample():
    """Noise only: an in-sample cost can never be negative. A held-out one is, because the whole model overfits."""
    g = ir.window_grid(1.0)
    x = np.random.default_rng(3).normal(size=(g.n, 4))
    prep = ir.prepare(x, g, values=True)
    parts = demon.set_partitions(4)
    costs, _ = ir.cut_costs(prep, np.zeros((1, 4), dtype=int), parts)
    assert costs[0, 0] == 0  # the whole system is not a cut
    assert costs[0, 1:].mean() < 0
    assert all(demon.linear_cut_bits(x, p, 1) >= 0 for p in parts)


def test_cut_cost_matches_the_known_answer():
    """Part 0 is driven by part 1's last step: x0 = b x1 + e. The bits lost are half log2(1 + b^2)."""
    g = ir.Grid(1.0, 24 * 120)
    rng = np.random.default_rng(4)
    x = rng.normal(size=(g.n, 2))
    x[1:, 0] += 0.8 * x[:-1, 1]
    costs, _ = ir.cut_costs(ir.prepare(x, g, values=True), np.zeros((1, 2), dtype=int), [[[0], [1]]])
    assert costs[0, 0] == pytest.approx(0.5 * np.log2(1.64), abs=0.03)


def test_step_costs_add_up_to_the_cut_cost():
    g = ir.window_grid(1.0)
    rng = np.random.default_rng(5)
    counts = rng.poisson(4, (g.n, 4)).astype(float)
    counts[100:104] = np.nan
    prep = ir.prepare(counts, g)
    cut = [[0, 2], [1, 3]]
    costs, pairs = ir.cut_costs(prep, np.zeros((1, 4), dtype=int), [cut])
    each = ir.step_costs(prep, cut)
    assert np.isfinite(each).sum() == pairs[0] == 504 - 7 - 5
    assert np.nanmean(each) == pytest.approx(costs[0, 0], abs=1e-6)


def test_weakest_cut_agrees_with_demon():
    rng = np.random.default_rng(6)
    norm = np.array([demon.partition_normalization(p) for p in demon.set_partitions(4)])
    costs = rng.normal(0.01, 0.05, (50, len(norm)))
    idx, size = ir.weakest(costs, norm)
    for c, i, s in zip(costs, idx, size):
        assert (i, pytest.approx(s)) == demon.mip_index(c[:, None], norm, 0)


# --- Null (acceptance 11) -----------------------------------------------------------------------


@pytest.mark.parametrize("n", [4, 5])
@pytest.mark.parametrize("hours,frame", [(1.0, 504), (0.5, 1008), (3.0, 168)])
def test_null_shifts_are_different_whole_days_on_the_same_hours(n, hours, frame):
    g = ir.window_grid(hours)
    shifts = ir.draw_shifts(n, 200, np.random.default_rng(0))
    assert shifts.min() == 0 and shifts.max() == 6
    assert all(len(set(s)) == n for s in shifts)
    x = np.arange(g.n, dtype=float)[:, None].repeat(n, 1)
    prep = ir.prepare(x + np.random.default_rng(1).normal(size=x.shape), g, values=True)
    assert prep.resid.shape[1:] == (7, 7, frame)
    s = ir.score(prep, [str(i) for i in range(n)], n_null=20, rng=np.random.default_rng(2))
    assert s.frame == frame and s.pairs == frame - 7  # one pair is lost at the end of each held-out block
    _, pairs = ir.cut_costs(prep, np.concatenate([np.zeros((1, n), dtype=int), shifts]), demon.set_partitions(n))
    assert set(pairs) == {frame - 7}  # real and shifted alike
    shifted = demon.time_shift_null(x, rng=np.random.default_rng(3), day_steps=g.per_day)
    assert len(shifted) == frame
    days = (shifted[0] - 0) / g.per_day
    assert np.all(days == days.round()) and len(set(days)) == n and days.max() <= 6


def test_too_many_parts_for_the_span_is_refused():
    with pytest.raises(ValueError):
        ir.draw_shifts(8, 1, np.random.default_rng(0))
    with pytest.raises(ValueError):
        demon.time_shift_null(np.zeros((648, 8)), day_steps=24)


# --- Controls (acceptance 1): each one fails when its pass is switched off -----------------------


def test_control_1_independent_parts_read_near_the_null(world):
    assert rate(world, ("independent", None, ("1_raw",)), "1_raw") <= 0.1


def test_control_2_one_system_reads_above_and_not_without_a_link(world):
    assert rate(world, ("one_system", 0.8, (ir.HEADLINE,)), ir.HEADLINE) >= 0.8
    assert rate(world, ("one_system", 0.0, (ir.HEADLINE,)), ir.HEADLINE) <= 0.1


def test_control_3_copies_need_pass_2(world):
    spec = ("copies", None, ("1_raw", "2_copies"))
    assert rate(world, spec, "1_raw", 8) >= 0.8
    assert rate(world, spec, "2_copies", 8) <= 0.13
    assert rate(world, ("copies_no_ids", None, ("2_copies",)), "2_copies", 8) >= 0.8  # the damage without ids


@pytest.mark.parametrize("how", ["over_twelve_hours", "one_after_another"])
def test_control_4_her_turns_need_pass_3(world, how):
    spec = ("juniper", (how, 1.0), ("2_copies", ir.HEADLINE, "queue_only"))
    assert rate(world, spec, "2_copies") >= 0.8
    assert rate(world, spec, "queue_only") >= 0.8  # taking out only the queue does not help
    assert rate(world, spec, ir.HEADLINE) <= 0.1


def test_control_5_an_outage_must_be_marked(world):
    assert rate(world, ("outage", None, ("1_raw",)), "1_raw") <= 0.1
    assert rate(world, ("outage_unmarked", None, ("1_raw",)), "1_raw") >= 0.3


def test_short_outages_only_hit_parts_that_ever_fall_silent(world, monkeypatch):
    seen = {}
    monkeypatch.setattr(ic.ir, "run_passes", lambda rows, *a, **k: seen.update(c=rows) or {})
    monkeypatch.setattr(ic, "simulate", lambda models, g, rng: np.ones((g.n, len(models))))
    ic.one_run(replace(world, can_fall_silent=(True, True, True, False)), ("outage_short", None, ()), 0)
    zero = seen["c"] == 0
    assert 10 <= zero[:, 0].sum() <= 2 * ic.SHORT_OUTAGES and not zero[:, 3].any()
    assert (zero[:, 0] == zero[:, 1]).all() and (zero[:, 0] == zero[:, 2]).all()


def test_an_hour_is_missing_when_a_needed_service_was_down_not_when_it_was_idle(monkeypatch):
    rp = script("integration_rung_replay")
    every = " ".join(f"{s}=30" for s in rp.NEEDED)
    odd = {(500, 3): every.replace("orion-mind=30", ""), (600, 0): every.replace("cortex-exec=30", "cortex-exec=20 cortex-exec=1")}
    signed = [[str(h), f"b{h}.{b}", odd.get((h, b), every)] for h in range(400, 648) for b in range(12) if (h, b) != (450, 7)]
    asked = []

    def read(q):
        asked.append(q)
        return signed if "publishes" in q else [[str(h), "1"] for h in range(648) if h != 9]

    monkeypatch.setattr(rp, "read", read)
    down, rec = rp.missing_hours()
    assert np.flatnonzero(down).tolist() == [9, 500]  # the first 400 hours cannot be checked, and are kept
    assert rec["hours_down_by_service"]["orion-mind"] == 1 and sum(rec["hours_down_by_service"].values()) == 1
    assert rec["hours_that_cannot_be_checked"] == 400 and rec["hours_without_a_record"] == 1
    assert rec["hours_checked_for_health"] == 247 and rec["hours_checked_in_part"] == 1  # hour 450 has no bucket 7
    assert rec["fewest_health_messages_as_share_of_usual"]["cortex-exec"] == 0.7  # fewer, but not gone: shown, not marked
    assert not any("hops" in q for q in asked)  # no job traffic only means idle
    monkeypatch.setattr(rp, "read", lambda q: [[r[0], r[1], ""] for r in signed] if "publishes" in q else [[str(h), "1"] for h in range(648)])
    with pytest.raises(SystemExit):
        rp.missing_hours()


def test_every_part_has_a_writer_whose_health_is_checked():
    rp = script("integration_rung_replay")
    assert {p for v in rp.NEEDED.values() for p in v.split(", ")} == {*NAMES, "every part"}
    assert not rp.NEEDED.keys() & rp.NO_HEALTH_RECORD.keys()
    services = {p.name.removeprefix("orion-") for p in (REPO / "services").iterdir()}
    assert all(s.removeprefix("orion-") in services for s in (*rp.NEEDED, *rp.NO_HEALTH_RECORD))


def test_one_part_or_two_can_fall_silent_alone(world, monkeypatch):
    seen = {}
    monkeypatch.setattr(ic.ir, "run_passes", lambda rows, *a, **k: seen.update(c=rows) or {})
    monkeypatch.setattr(ic, "simulate", lambda models, g, rng: np.ones((g.n, len(models))))
    for who in (("inquiry",), ic.SILENT_TOGETHER):
        ic.one_run(world, ("outage_some", who, ()), 0)
        assert [bool((seen["c"][:, i] == 0).any()) for i in range(4)] == [n in who for n in NAMES]


def test_control_8_drives_two_parts_and_no_other(world, monkeypatch):
    seen = {}
    monkeypatch.setattr(ic.ir, "run_passes", lambda rows, *a, **k: {"1_raw": fake(1.0)})
    monkeypatch.setattr(ic, "simulate", lambda models, g, rng, drive: seen.update(d=drive) or np.ones(drive.shape))
    for cause in ("juniper", "queue_others"):
        ic.one_run(world, ("pair", ("prime", "seeing", cause, "one_after_another", 0.5), ()), 0)
        assert (seen["d"].std(0) > 0.2).tolist() == [True, False, False, True]


def test_the_full_list_has_every_pair_and_every_part_that_can_fall_silent(world):
    asked = []

    def run(jobs):
        asked.extend(spec for spec, _ in jobs)
        return [{p: (p == "1_raw", 0.0) for p in (*spec[2], *(["the_two_alone"] if spec[0] == "pair" else []))} for spec, _ in jobs]

    out = ic.run_controls(replace(world, can_fall_silent=(True, True, True, False)), run, runs=1)
    five = replace(world, names=(*NAMES, ir.OUTREACH), models=(*world.models, replace(world.models[0], spread=1.3)))
    quick = lambda jobs: [{p: (True, 0.0) for p in (*spec[2], "the_two_alone")} for spec, _ in jobs]  # noqa: E731
    with_outreach = ic.run_controls(five, quick, runs=1)
    assert with_outreach["strongest_driver_the_parts_leave_room_for"] == 0.75 and with_outreach["a_pass_must_see_a_link_of"] == 0.5
    assert {s[1] for s in asked if s[0] == "outage_some"} == {("prime",), ("inquiry",), ("imagining",), ("prime", "imagining")}
    assert len({frozenset(s[1][:2]) for s in asked if s[0] == "pair"}) == 6 and len(out["8_pairs"]) == 36 == len(out["pairs_whose_cause_never_shows"])
    assert {s[1][:2] for s in asked if s[0] == "pair" and s[1][3] == "one_after_another"} >= {("prime", "seeing"), ("seeing", "prime")}
    assert {s[1][4] for s in asked if s[0] == "pair"} == {ic.drive_limit(world.models)}


def test_the_real_score_uses_every_arrangement_once():
    s = ir.draw_shifts(4, ir.EVERY_SHIFT, np.random.default_rng(0))
    assert len(s) == 840 == len({tuple(r) for r in s}) and all(len(set(r)) == 4 for r in s.tolist())
    assert len(ir.draw_shifts(5, ir.EVERY_SHIFT, np.random.default_rng(0))) == 2520


def test_control_6_the_queue_needs_pass_3(world):
    spec = ("queue_others", ("over_twelve_hours", 0.75), ("2_copies", ir.HEADLINE, ir.STRICT, "juniper_only"))
    assert rate(world, spec, "2_copies") >= 0.8
    assert rate(world, spec, "juniper_only") >= 0.8
    assert max(rate(world, spec, ir.HEADLINE), rate(world, spec, ir.STRICT)) <= 0.1


def judged(*, leak=None, blind=False, hidden=(), outage=0.0, limit=0.5, sight=None, weak=(), pair=0.0, pair_shows=("juniper", "queue_others")) -> dict:
    """judge() on made-up rates. ``leak`` is (kind, drive, pass) that stays above."""
    rate_ = lambda x: {"above": x, "median_bits": 0.0}  # noqa: E731
    res = {(k, None): {p: rate_(0.0) for p in ic.LINKED} for k in ("independent", "outage", "outage_unmarked", "outage_short")}
    res["outage", None]["1_raw"] = rate_(outage)
    res |= {(k, s): {p: rate_(0.0 if blind else 1.0) for p in ic.LINKED} for k in ("one_system", "one_system_own_queue") for s in (0.4, 0.8)}
    res["one_system_own_queue", 0.4][ir.STRICT] = rate_(0.2)
    for p in weak:
        res["one_system", 0.4][p] = rate_(0.5)  # seen at 0.8 only
    for cause in ("juniper", "queue_others"):
        for how, shows in (("same_hour", False), ("one_after_another", cause in pair_shows)):
            res["pair", ("prime", "seeing", cause, how, limit)] = {
                "2_copies": rate_(0.0), ir.HEADLINE: rate_(pair), ir.STRICT: rate_(0.0), "the_two_alone": rate_(1.0 if shows else 0.0)}
    res["outage_some", ("prime",)] = {p: rate_(0.04) for p in ic.CORE}
    res |= {(k, None): {"1_raw": rate_(1.0), "2_copies": rate_(0.0)} for k in ("copies", "copies_no_ids")}
    for k in ("juniper", "queue_others", "queue_all"):
        for h in ic.HOWS:
            for d in (0.25, 0.5, 1.5):
                res[k, (h, d)] = {"2_copies": rate_(0.0 if k in hidden else 1.0)} | {
                    p: rate_(1.0 if leak == (k, d, p) else 0.0) for p in (ir.HEADLINE, ir.STRICT)}
    return ic.judge(res, 100, limit, sight)


def test_a_pass_that_needs_too_strong_a_link_is_not_measured():
    j = judged(weak=(ir.SLOW, ir.STRICT))
    assert j["passed"] and set(j["passes_not_measured"]) == {ir.SLOW, ir.STRICT}
    assert not judged(weak=(ir.SLOW,), limit=1.0)["passes_not_measured"]
    assert set(judged(weak=(ir.SLOW,), limit=1.0, sight=0.5)["passes_not_measured"]) == {ir.SLOW}  # outreach may not loosen it
    assert any(ir.HEADLINE in f for f in judged(weak=(ir.HEADLINE,))["failures"])  # no headline, no result


def test_judge_fails_on_a_pair_leak_and_carries_the_worst_outage_rate():
    assert any("8 pair prime+seeing" in f for f in judged(pair=0.3)["failures"])
    assert ic.outage_reads(judged()) == 0.04


def test_control_8_fails_when_its_cause_shows_in_no_pair():
    assert judged()["passed"] and len([t for t in judged()["not_tested"] if t.startswith("8 pair")]) == 2  # listed, not hidden
    assert any("8 pair queue_others: not tested" in f for f in judged(pair_shows=("juniper",))["failures"])


def test_both_versions_leak_columns_cover_the_same_drivers():
    """The main parts leave room for 0.48, so main is judged up to 0.5. The column to read beside outreach must be too."""
    j = judged(leak=("juniper", 0.5, ir.HEADLINE), limit=0.75, sight=0.48)
    assert j["worst_leak_up_to_the_main_limit"]["above"] == 1.0
    assert judged(leak=("juniper", 1.5, ir.HEADLINE), limit=1.5, sight=0.48)["worst_leak_up_to_the_main_limit"]["above"] == 0.0


def test_judge_passes_a_clean_run_and_carries_what_the_strict_pass_finds():
    j = judged()
    assert j["passed"] and not j["leaks_beyond_the_limit"] and all(t.startswith("8 pair") for t in j["not_tested"])
    assert j["2_one_system"]["strict_pass_finds_it_when_own_jobs_fill_the_queue"] == 0.2


@pytest.mark.parametrize("kind,which", [("juniper", ir.HEADLINE), ("juniper", ir.STRICT), ("queue_others", ir.HEADLINE),
                                        ("queue_others", ir.STRICT), ("queue_all", ir.STRICT)])
def test_judge_fails_on_a_leak_above_the_first_strength_that_shows(kind, which):
    """The cause shows at 0.25 already. A leak at 0.5 still counts, because the parts leave room for 0.5."""
    assert any(kind in f and "0.5" in f for f in judged(leak=(kind, 0.5, which))["failures"])
    beyond = judged(leak=(kind, 1.5, which))
    assert beyond["passed"] and len(beyond["leaks_beyond_the_limit"]) == len(ic.HOWS)  # listed, not hidden


def test_judge_fails_on_a_blind_test_an_outage_and_a_cause_that_never_shows():
    assert any("2 one system" in f for f in judged(blind=True)["failures"])
    assert any("5 outage" in f for f in judged(outage=0.5)["failures"])
    j = judged(hidden=("queue_others",))
    assert any("6 queue_others: not tested" in f for f in j["failures"]) and len([t for t in j["not_tested"] if t.startswith("6")]) == len(ic.HOWS)


def test_the_drive_limit_is_the_second_largest_spread_rounded_up(world):
    assert ic.drive_limit(world.models) == 0.5  # spreads 0.7, 0.5, 0.4, 0.3
    assert ic.drive_limit(world.models[1:]) == 0.5  # 0.5, 0.4, 0.3
    models = [replace(world.models[0], spread=s) for s in (0.9, 0.52, 0.1)]
    assert ic.drive_limit(models) == 0.75 and ic.second_spread(models) == 0.52  # what a pass must see is never rounded up


def test_control_7_a_weekend_reads_as_a_link_until_slow_changes_are_taken_out(world):
    spec = ("weekend", 1.2, (ir.HEADLINE, ir.SLOW))
    assert rate(world, spec, ir.HEADLINE) >= 0.3
    assert rate(world, spec, ir.SLOW) <= 0.13


# --- What each pass takes out, by known answer ---------------------------------------------------


def test_each_pass_takes_out_exactly_its_own_causes():
    c = ir.Causes(*(np.full((5, 1), v) for v in (1.0, 2.0, 3.0)), sitting=np.full((5, 1), 4.0), slow=np.full((5, 1), 5.0))
    got = {p: None if (m := ir.causes_for(p, c)) is None else m[0].tolist() for p in ir.PASSES}
    assert got == {"1_raw": None, "2_copies": None, "3a_others_waits": [1, 2, 4], "3b_all_waits": [1, 2, 3, 4],
                   "juniper_only": [1], "queue_only": [2], "3a_and_slow_changes": [1, 2, 5, 4]}


def test_causes_carry_their_squares_and_the_last_twelve_hours():
    g = ir.window_grid(1.0)
    at, ms = np.array([50.5, 50.6, 200.1]), np.array([10.0, 20.0, 5.0])
    q = ir.queue_causes(at, ms, g)
    assert q.shape == (g.n, 20) and ir.juniper_causes(at, at, g).shape == (g.n, 11)
    assert np.allclose(q[:, 10:], (q[:, :10] - q[:, :10].mean(0)) ** 2)
    assert q[62, 8:10] == pytest.approx([np.log(3), np.log(31)]) and q[63, 8] == 0


def test_a_game_sitting_covers_every_step_it_touches():
    g = ir.window_grid(1.0)
    assert np.flatnonzero(ir.sitting_causes(np.array([3.5]), np.array([5.2]), g)[:, 0]).tolist() == [3, 4, 5]


def test_weekend_is_denvers():
    w = ir.slow_causes(ir.window_grid(1.0))[:, 0]
    on = np.flatnonzero(w)
    assert on[0] == 3 * 24 + 7  # Saturday 2026-11-28 00:00 in Denver is 07:00 UTC
    assert w[on[0]:on[0] + 48].all() and w[on[0] + 48] == 0


def test_only_waits_of_no_part_count_as_others(world):
    rp = script("integration_rung_replay")
    owner = np.array(["inquiry", rp.ELSE, "imagining"])
    at, ms = np.array([10.5, 20.5, 30.5]), np.ones(3)
    c = rp.causes_on(world.grid, np.array([]), np.array([]), at, ms, owner, NAMES)
    assert np.flatnonzero(c.queue_others[:, 0]).tolist() == [20]
    assert np.flatnonzero(c.queue_all[:, 0]).tolist() == [10, 20, 30]


# --- Wording (acceptance 5) ---------------------------------------------------------------------


def fake(p: float) -> ir.Score:
    parts = (((0, 1, 2, 3),), ((0, 1), (2, 3)))
    return ir.Score(NAMES, parts, np.array([0, 0.02]), np.zeros((4, 2)), 1, 0.02, 0.01, np.zeros(4), 497.0, p, 186, 497, 504)


def scores(**above) -> dict:
    return {p: fake(1.0 if above.get(p[:2].strip("_"), False) else 0.5) for p in ir.PASSES}


def test_the_sentence_is_picked_by_the_table():
    s = lambda **kw: ir.sentence(scores(**kw), copies={"shared_job_ids": 2, "rows_removed": 3}, detectable="X")  # noqa: E731
    assert s(**{"1": True, "3a": True, "3b": True})["sentence"].startswith("These organs (prime, inquiry, imagining, seeing) carry predictive links")
    assert "cannot be told apart from their sharing one GPU queue" in s(**{"1": True, "3a": True})["sentence"]
    assert "down to the strength this test can detect (X)" in s()["sentence"]
    for v in (s(), s(**{"1": True, "2": True}), s(**{"3a": True, "3b": True})):
        assert "2 job ids shared" in v["sentence"] and "took out 3 rows" in v["sentence"]
        assert "Talk, memory, body and noticing were not measured" in v["sentence"]
    assert ir.sentence(None, refused="a control failed") == {"verdict": "could_not_measure", "sentence": "Could not measure.", "why": "a control failed"}


@pytest.mark.parametrize("ju,qu,want", [
    (False, True, "once Juniper's turns is"), (True, False, "once other jobs on the GPU queue is"),
    (False, False, "once either Juniper's turns or other jobs"), (True, True, "only both together"),
])
def test_a_link_that_vanishes_is_put_down_to_the_right_cause(ju, qu, want):
    assert want in ir.sentence(scores(**{"1": True, "2": True, "ju": ju, "qu": qu}))["sentence"]


def test_the_sentence_says_what_is_not_ruled_out():
    up = {"1": True, "2": True, "3a": True, "3b": True}
    both = scores(**up)
    assert "weekly rhythm" in ir.sentence(both | {ir.SLOW: fake(0.5)})["sentence"]
    assert "weekly rhythm" not in ir.sentence(both | {ir.SLOW: fake(1.0)})["sentence"]
    assert "in only 21% of simulated runs" in ir.sentence(both, strict_finds=0.21)["sentence"]
    assert "in only" not in ir.sentence(scores(), strict_finds=0.21)["sentence"]
    assert "is not known" in ir.sentence(both)["sentence"]
    assert "read as a link in 7% of simulated runs" in ir.sentence(both, outage_reads=0.07)["sentence"]
    assert "outage" not in ir.sentence(scores(), outage_reads=0.07)["sentence"]
    assert " 20 checks for a shared cause say nothing" in ir.sentence(both, untested=20)["sentence"]
    assert " 0 checks for a shared cause say nothing" in ir.sentence(both, untested=0)["sentence"]
    assert "shared cause say nothing is not known" in ir.sentence(both)["sentence"]
    assert "checks for a shared cause" not in ir.sentence(scores(), untested=20)["sentence"]
    assert "Noticing: 5,236 rows" in ir.sentence(both, noticing=ir.noticing_text(5236, 2157, 32))["sentence"]
    beside = ir.sentence(both, second="Second version.")["sentence"]
    assert beside.startswith("Second version. ") and "printed beside it" not in beside
    assert "home but neither seen nor writing" in ir.sentence(both)["sentence"]


def test_a_pass_that_was_not_measured_gives_no_verdict():
    up = scores(**{"1": True, "2": True, "3a": True, "3b": True})
    no_slow = ir.sentence({k: v for k, v in up.items() if k != ir.SLOW})["sentence"]
    assert "was not measured" in no_slow and "not ruled out" in no_slow and "is not seen once weekends" not in no_slow
    no_strict = ir.sentence({k: v for k, v in up.items() if k != ir.STRICT}, strict_finds=0.2)
    assert no_strict["verdict"] == "above_queue_not_measured" and "GPU queue was not measured" in no_strict["sentence"]
    assert "cannot be told apart" not in no_strict["sentence"]
    assert "in only 20%" not in no_strict["sentence"]
    gone = scores(**{"1": True, "2": True})
    assert "which one was not measured" in ir.sentence({k: v for k, v in gone.items() if k != "queue_only"})["sentence"]


# --- Checks beside the score --------------------------------------------------------------------


def test_side_checks_see_what_they_are_for():
    rng = np.random.default_rng(0)
    slot = np.arange(480) % 24
    inside = rng.random(480) < 0.3
    d = ir.compare_steps(0.1 * inside + rng.normal(0, 0.02, 480), inside, slot, n_boot=200, rng=rng)
    assert d["difference_bits"] == pytest.approx(0.1, abs=0.02) and d["p_different"] > 0.95
    flat = ir.compare_steps(rng.normal(0, 0.02, 480), inside, slot, n_boot=200, rng=rng)
    assert abs(flat["difference_bits"]) < 0.02
    assert ir.compare_steps(np.zeros(48), np.zeros(48, bool), slot[:48], rng=rng)["difference_bits"] is None
    assert ir.total_correlation(rng.normal(size=(5000, 3))) == pytest.approx(0, abs=0.01)
    assert ir.rank_correlation([1, 2, 3, 4], [2, 4, 8, 16]) == pytest.approx(1)
    t = ir.CiteTable()
    for a in "wxyz":
        for b in "wxyz":
            t.offered[a, b] = 100
            t.cited[a, b] = 100 if a == b else (20 if {a, b} in ({"w", "x"}, {"y", "z"}) else 2)
    c = ir.cites_check(t, [["w", "x"], ["y", "z"]], rng=rng)
    assert c["pairs"] == 12 and c["within_minus_across"] == pytest.approx(0.18)  # same-organ cites are not counted


def linked(seed=0, link=0.9):
    """Part 0 follows part 1, and part 2 follows part 3. Cutting between the pairs is free."""
    g = ir.window_grid(1.0)
    x = np.random.default_rng(seed).normal(size=(g.n, 4))
    x[1:, 0] += link * x[:-1, 1]
    x[1:, 2] += link * x[:-1, 3]
    return g, x


def test_rest_compares_quiet_nights_with_the_null_on_the_same_steps():
    g, x = linked()
    prep = ir.prepare(x, g, values=True)
    s = replace(fake(1.0), partitions=(((0, 1, 2, 3),), ((0,), (1, 2, 3))), cut=1)
    night = np.arange(prep.resid.shape[3] - 1) % 24 < 8
    r = ir.rest_check(prep, night, s, n_null=20, rng=np.random.default_rng(0))
    assert r["falls_to_null"] is False and r["bits_per_step"] > 0.2 and r["steps"] == night[np.arange(503) % 72 != 71].sum()
    free = replace(s, partitions=(((0, 1, 2, 3),), ((0, 1), (2, 3))))
    assert ir.rest_check(prep, night, free, n_null=20, rng=np.random.default_rng(0))["bits_per_step"] < 0.02
    assert ir.rest_check(prep, np.zeros(503, bool), s, rng=np.random.default_rng(0))["steps"] == 0


def test_restatement_ranks_across_the_shifted_copies():
    g = ir.window_grid(1.0)
    common = np.random.default_rng(1).normal(size=(g.n, 1))
    for t in range(1, g.n):
        common[t] += 0.9 * common[t - 1]
    x = common + np.random.default_rng(2).normal(size=(g.n, 4))
    prep = ir.prepare(x, g, values=True)
    s = ir.score(prep, NAMES, n_null=20, rng=np.random.default_rng(0))
    r = ir.restatement_check(prep, s, draws=40, rng=np.random.default_rng(0))
    assert r["compared"] == 41 and r["rank_correlation"] > 0.3


def test_stability_looks_at_each_half_on_its_own():
    real = script("integration_rung_real")
    g, x = linked(3)
    _, y = linked(4)
    y = y[:, [0, 2, 1, 3]]  # in the second half part 0 goes with part 2, and part 1 with part 3
    half = np.concatenate([x[:g.n // 2], y[g.n // 2:]])
    counts, none = np.expm1(half - half.min() + 0.1), np.zeros((g.n, 1))
    r = real.stability(counts, none, g, ("a", "b", "c", "d"))
    assert r == {"first_half": "a+b | c+d", "second_half": "a+c | b+d", "same": False}


def test_arcs_and_quiet_nights_mark_the_right_steps():
    real = script("integration_rung_real")
    g = ir.window_grid(1.0)
    assert np.flatnonzero(real.arc_mask([(2.5, 4.0)], g, 10)).tolist() == [2, 3]
    q = np.flatnonzero(real.quiet_nights(np.array([24 + 7.5]), g, 72))
    assert q.tolist() == [*range(6, 14), *range(54, 62)]  # the second night has a turn in it
    assert real.joint_silence(np.array([[1, 0, 0, 9], [0, 0, 0, 9], [0, 0, 0, 9], [0, 1, 0, 9]]), NAMES, g)["longest_h"] == 2


# --- The old replay scores every run (acceptance 6, issue #3897) --------------------------------


def test_heartbeat_replay_uses_every_unbroken_run():
    rp = script("demon_network_replay")
    raw = np.random.default_rng(0).normal(size=(1000, 5))
    raw[[200, 500, 501, 760]] = np.nan
    lo, hi, info = rp.scored_span(raw, raw)
    assert (lo, hi) == (0, 1000)
    assert info == {"complete_buckets": 996, "usable_rows": 996, "unbroken_runs": 4, "share_used": 1.0}


def test_no_lag_crosses_a_hole_in_demon():
    ok = np.ones(10, dtype=bool)
    ok[4] = False
    assert demon.unbroken_starts(ok, 1).tolist() == [0, 1, 2, 5, 6, 7, 8]
    assert demon.unbroken_starts(ok, 3).tolist() == [0, 5, 6]
    levels = np.arange(10)[:, None]
    assert demon._pairs(levels, 3, ok).tolist() == [[0, 3], [5, 8], [6, 9]]


def test_gapped_lattice_scores_both_sides_of_a_hole_and_refuses_without_leave():
    rng = np.random.default_rng(2)
    x = np.zeros((900, 2))
    for t in range(1, 900):
        x[t] = [0.4 * x[t - 1, 0] + 0.8 * x[t - 1, 1], 0.4 * x[t - 1, 1]] + rng.normal(size=2)
    whole, _ = demon.held_out_lattice(x, lags=(1,), train_rows=600, bond_dims=(2, 4))
    x[[100, 300, 700]] = np.nan
    with pytest.raises(ValueError, match="missing"):
        demon.held_out_lattice(x, lags=(1,), train_rows=600, bond_dims=(2, 4))
    gapped, _ = demon.held_out_lattice(x, lags=(1,), train_rows=600, bond_dims=(2, 4), allow_gaps=True)
    assert gapped.n_test == whole.n_test - 2
    assert gapped.linear_bits[1, 0] == pytest.approx(whole.linear_bits[1, 0], abs=0.05)
    assert gapped.network_bits[1, 0] > 0.05


# --- The locked real run ------------------------------------------------------------------------


def test_the_real_run_refuses_after_a_failed_control_and_works_after_a_pass(world, monkeypatch):
    real, rp = script("integration_rung_real"), script("integration_rung_replay")
    worded, plain = [], ir.sentence
    monkeypatch.setattr(ir, "sentence", lambda s, **k: worded.append(set(s or ())) or plain(s, **k))
    rng = np.random.default_rng(9)
    rows = ic.to_rows(ic.simulate(world.models, world.grid, rng), NAMES, world.grid, rng)

    def record(passed):
        seen = {ir.HEADLINE: {"strength": 0.4, "bits_per_step": 0.03}}
        c = {"passed": passed, "failures": [] if passed else ["4 juniper: leaks"], "passes_not_measured": {ir.SLOW: "is blind"},
             "2_one_system": {"one_system": {"what_this_test_can_see": seen}, "strict_pass_finds_it_when_own_jobs_fill_the_queue": 0.2},
             "5_outage": {"short_unmarked": {ir.HEADLINE: {"above": 0.03}}}}
        record_failed = {"passed": False}
        return {"real_window_scored": False, "census": {"metacog_observation": {"rows": 5000}},
                "reach": {"metacog_observation": {"same_id_rows": 32}},
                "count_queries": {"noticing": {"rows": [["transport", "whole route", "2000"], ["chat_turn", "", "9"]]}},
                "versions": {"main": {"controls": {"1.0h": c, "3.0h": record_failed}, "pass_2": {"shared_job_ids": 0, "rows_removed": 0}}}}

    def read(sql):
        if "heartbeat_seat_rollup_5m" in sql:
            return [[str(h), str(s), str(rng.gamma(2)), "12", "1"] for h in range(648) for s in range(5)]
        if "temporal_self_arc" in sql:
            return [["conversation", str(h), str(h + 2)] for h in range(5, 600, 31)]
        return [["prime", "curiosity_run", "50"], ["reverie", "prime_thought", "40"], ["chat", "prime_thought", "9"]]

    down = np.zeros(648, bool)
    down[100:110] = True
    args = ({("main", 1.0): (world, rows)}, down, rp.to_grid, read)
    out = record(False)
    real.score_real(out, *args, seed=1)
    assert out["sentence"]["verdict"] == "could_not_measure" and "leaks" in out["sentence"]["why"]
    assert out["real_window_scored"] is False and "scores" not in out["versions"]["main"]
    out = record(True)
    saved = []
    real.score_real(out, *args, seed=1, network_nulls=2, save=lambda: saved.append("checks_beside_the_score" in out["versions"]["main"]))
    main = out["versions"]["main"]
    assert "Noticing: 5,000 rows, 2,000 summed over whole routes, 32 sharing" in out["sentence"]["sentence"]
    assert "The version with outreach was not run." in out["sentence"]["sentence"]
    assert main["scores"]["1.0h"]["1_raw"]["distinct_null_draws"] == 840
    assert saved == [False, True]  # the score is on disk before any side check runs
    assert main["scores"]["1.0h"]["1_raw"]["scored_pairs"] == 497 - 11  # ten missing hours touch eleven pairs
    assert main["scored_dates"].startswith("2026-11-25 to 2026-12-16 (21 days")
    assert not [k for k, v in main["checks_beside_the_score"].items() if "error" in v]
    assert out["real_window_scored"] and set(main["scores"]["1.0h"]) == set(ir.PASSES)
    assert main["scores"]["1.0h"][ir.SLOW] == {"not_measured": "is blind"}
    assert worded[-1] == set(ir.PASSES) - {ir.SLOW}  # the sentence never sees a blind pass
    assert main["scores"]["3.0h"] == {"not_measured": "its own controls failed"}
    assert main["scores"]["0.5h"] == {"not_measured": "its controls did not run"}
    assert set(main["checks_beside_the_score"]) == {"known_hand_offs", "cites", "arcs", "rest", "stability", "not_a_restatement", "joint_silence"}
    assert out["comparison_arm"]["complete_hours"] == 648 and main["network"]["decides"] is False
    assert "e^" not in out["sentence"]["sentence"] and "multiplies" in out["sentence"]["sentence"]
    refused = record(True)
    refused["versions"]["with_outreach"] = {"refused": "outreach dropped: too rare"}
    monkeypatch.setattr(real, "side_checks", lambda *a, **k: {})
    real.score_real(refused, *args, seed=1, network_nulls=2)
    said = refused["sentence"]["sentence"]
    assert "The version with outreach could not be measured." in said and "printed beside it" not in said


def test_a_broken_side_check_does_not_take_the_score_with_it():
    real = script("integration_rung_real")

    def boom():
        raise SystemExit("read failed")

    assert real.guarded(boom) == {"error": "SystemExit: read failed"}


def test_known_hand_offs_are_really_taken_out(world):
    real = script("integration_rung_real")
    rng = np.random.default_rng(3)
    rows = [replace(r, ref=f"r{i}") for i, r in enumerate(ic.to_rows(ic.simulate(world.models, world.grid, rng), NAMES, world.grid, rng))]
    first = {p: next(r for r in rows if r.part == p) for p in NAMES}
    woken = [i for i, r in enumerate(rows) if r.part == "prime"][5:300]
    for i in woken:
        rows[i] = replace(rows[i], names=(f"curiosity_run_outcomes:{first['inquiry'].ref}",), woke=True)
    out = real.known_hand_offs(rows, world, np.zeros((world.grid.n, 4), bool), seed=1)
    before = ir.run_passes(rows, NAMES, world.grid, world.causes, seed=1, passes=(ir.HEADLINE,))[ir.HEADLINE].to_dict()
    assert out["rows_taken_out"] == len(woken) and out["by_part"] == {"prime": len(woken)}
    assert out["score_without_them"]["every_cut"] != before["every_cut"]
    assert out["prime_thoughts"] - out["prime_thoughts_with_no_stored_wake"] == len(woken)


@pytest.mark.parametrize("flags", [["--runs", "5"], ["--main-only"]])
def test_the_real_score_needs_the_full_controls(flags, tmp_path, monkeypatch):
    rp = script("integration_rung_replay")
    monkeypatch.setattr(rp, "read", lambda sql: pytest.fail("read the database before refusing"))
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path), "--score-real", *flags])
    with pytest.raises(SystemExit) as e:
        rp.main()
    assert e.value.code == 2


def test_a_controls_run_never_looks_at_how_the_real_parts_line_up(tmp_path, monkeypatch):
    """Runs the whole command on stand-in rows, and fails if the real counts of two or more parts meet anywhere
    a score, a residual or a correlation is made."""
    import json

    rp = script("integration_rung_replay")
    rng = np.random.default_rng(0)
    kinds = {p: ks[0] for p, ks in ir.PARTS.items()}
    real_rows = [[kinds[p], str(t + rng.random()), f"{p}{t}{i}", "", "", "", "", "f", "f"]
                 for p, m in zip(NAMES, (1, 3, 1, 11)) for t in range(ir.WINDOW_HOURS) for i in range(rng.poisson(m * rng.gamma(2) / 2))]

    def read(sql):
        if "bus_traffic_rollup_5m" in sql:
            return [[str(h), f"b{h}", " ".join(f"{s}=30" for s in rp.NEEDED)] for h in range(ir.WINDOW_HOURS)]
        if "floor(" in sql:
            return [[str(h), "5"] for h in range(ir.WINDOW_HOURS)]
        if "FROM retro_sitting" in sql:
            return []
        if "waited_ms" in sql:
            return [[str(t + 0.5), "900", "cortex-exec", ""] for t in range(0, 648, 3)]
        if "WITH ids" in sql:
            return [["gpu_wait", "9", "3", "2"]]
        if "source_ref" in sql and "chr(31)" in sql:
            return real_rows
        if "GROUP BY 1" in sql and "source_kind, count(*)" in sql:
            return [["prime_thought", "3"], ["gpu_wait", "9"]]
        return [["x", "1", "1"]]

    grid = {h: ir.window_grid(h) for h in ir.GRAINS}
    mine, _ = ir.assign([ir.Row(r[0], float(r[1])) for r in real_rows])
    real = {len(c): c for c in (ir.count_rows(mine, NAMES, g) for g in grid.values())}

    def guard(fn, name):
        def inner(x, *a, **k):
            m = np.asarray(x, dtype=float)
            for c in (m, m.T) if m.ndim == 2 else ():
                if len(c) in real and c.shape[1] >= 2:
                    hits = sum(any(np.array_equal(c[:, i], real[len(c)][:, j]) for j in range(4)) for i in range(c.shape[1]))
                    assert hits < 2, f"{name} saw the real counts of {hits} parts side by side"
            return fn(x, *a, **k)
        return inner

    for name in ("prepare", "total_correlation"):
        monkeypatch.setattr(ir, name, guard(getattr(ir, name), name))
    monkeypatch.setattr(np, "corrcoef", guard(np.corrcoef, "corrcoef"))
    monkeypatch.setattr(np, "cov", guard(np.cov, "cov"))
    with pytest.raises(AssertionError, match="side by side"):  # the guard itself works
        ir.prepare(real[648], grid[1.0])
    monkeypatch.setattr(rp, "read", read)
    monkeypatch.setattr(ic, "STRENGTHS", (0.4,))
    monkeypatch.setattr(ic, "DRIVES", (0.5,))
    monkeypatch.setattr(rp, "pool_runner", lambda world, workers: ic.serial(world, 10))
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path), "--runs", "1", "--main-only"])
    saves, save = [], rp.save
    monkeypatch.setattr(rp, "save", lambda where, out: (saves.append("runtime_s" in out), save(where, out)))
    assert rp.main() == 0
    assert saves == [False, True]  # after the step, and again at the end: a stopped run keeps what it finished
    assert "refused" not in json.loads((tmp_path / "results.json").read_text())["versions"]["main"]  # it got as far as the controls
    out = json.loads((tmp_path / "results.json").read_text())
    assert out["real_window_scored"] is False and "sentence" not in out
    assert "result" not in out["versions"]["main"] and "scores" not in out["versions"]["main"]
    assert out["reach"] == {"gpu_wait": {"rows": 9, "same_id_rows": 3, "same_id_distinct": 2}}
    assert out["census"]["gpu_wait"]["part"] is None and out["changed_from_rev_6"] == list(ir.DEPARTURES)


@pytest.mark.parametrize("hours,n_causes", [(3.0, 3), (1.0, 40)])  # the second is the size of the real window's main score
def test_the_fast_sums_and_fits_equal_the_plain_ones(monkeypatch, hours, n_causes):
    """The quick road is for complete data only. Both roads must give the same numbers, or the controls and the real score part ways."""
    rng = np.random.default_rng(7)
    grid = ir.window_grid(hours)
    y = rng.poisson(2.0, (grid.n, 4)).astype(float)
    causes = np.column_stack([rng.normal(size=(grid.n, n_causes)), np.zeros(grid.n)])  # the last never happens: no weight, not a wild one
    prep = ir.prepare(y, grid, causes=causes)
    X = np.concatenate([np.eye(grid.per_day)[np.arange(grid.n) % grid.per_day], causes], axis=1)
    L = prep.resid.shape[3]
    for o, f in ((0, 0), (3, 2), (6, prep.resid.shape[2] - 1)):
        a = o * grid.per_day
        plain = ir.take_out(np.log1p(y[a:a + L]), X[a:a + L], prep.fold != f).T
        np.testing.assert_allclose(prep.resid[:, o, f], plain, atol=1e-10)
    shifts = np.concatenate([np.zeros((1, 4), dtype=int), ir.draw_shifts(4, 30, rng)])
    for f in range(prep.resid.shape[2]):
        for fast, plain in zip(ir._sums_complete(prep, shifts, f), ir._sums(prep, shifts, f)):
            np.testing.assert_allclose(fast, plain, atol=1e-8)
    parts = [((0,), (1, 2, 3)), ((0, 1), (2, 3)), ((0,), (1,), (2,), (3,))]
    fast = ir.cut_costs(prep, shifts, parts)[0]
    monkeypatch.setattr(ir, "_sums_complete", ir._sums)
    np.testing.assert_allclose(fast, ir.cut_costs(prep, shifts, parts)[0], atol=1e-10)


def test_a_missing_step_takes_the_plain_road(monkeypatch):
    grid = ir.window_grid(3.0)
    y = np.random.default_rng(8).poisson(2.0, (grid.n, 4)).astype(float)
    y[20, 1] = np.nan
    monkeypatch.setattr(ir, "_sums_complete", lambda *a: pytest.fail("a missing step must not be looked up as if it were there"))
    ir.score(ir.prepare(y, grid), ("a", "b", "c", "d"), n_null=20, rng=np.random.default_rng(1))


def test_fits_are_not_reused_for_other_causes_or_other_held_out_blocks():
    """Same shapes, other numbers: a cache that ignored either would hand one pass the fit of another."""
    rng = np.random.default_rng(9)
    grid = ir.window_grid(3.0)
    y = rng.poisson(2.0, (grid.n, 4)).astype(float)
    rare = np.zeros(grid.n)
    rare[1] = 1e-11  # all but absent: the cut-off must give it no weight
    for causes, block in ((rng.normal(size=(grid.n, 2)), 3), (rng.normal(size=(grid.n, 2)), 3), (rng.normal(size=(grid.n, 2)), 2),
                          (np.column_stack([rng.normal(size=grid.n), rare]), 3)):
        for days in {block, 3}:
            prep = ir.prepare(y, grid, causes=causes, block_days=days)
            X = np.concatenate([np.eye(grid.per_day)[np.arange(grid.n) % grid.per_day], causes], axis=1)
            L = prep.resid.shape[3]
            for f in (0, prep.resid.shape[2] - 1):
                np.testing.assert_allclose(prep.resid[:, 0, f], ir.take_out(np.log1p(y[:L]), X[:L], prep.fold != f).T, atol=1e-8)


@pytest.mark.parametrize("bad", [-1, 7])
def test_a_shift_the_data_does_not_hold_is_refused(bad):
    grid = ir.window_grid(3.0)
    prep = ir.prepare(np.random.default_rng(1).poisson(2.0, (grid.n, 4)).astype(float), grid)
    with pytest.raises(ValueError, match="shift outside"):
        ir.cut_costs(prep, np.array([[0, 1, bad, 3]]), [((0,), (1, 2, 3))])


def test_a_link_among_some_parts_reads_as_none_and_the_sentence_says_so():
    """Two parts that copy each other closely, two that stand alone: no integration of all four, and the pair alone shows it."""
    rng, grid = np.random.default_rng(3), ir.window_grid(1.0)
    a = rng.poisson(3.0, grid.n).astype(float)
    b = np.r_[0.0, a[:-1]] + rng.poisson(0.3, grid.n)
    a[2:] += b[1:-1] * (rng.random(grid.n - 2) < 0.5)
    y = np.column_stack([a, b, rng.poisson(3.0, (grid.n, 2))])
    score = lambda c, names: ir.score(ir.prepare(c, grid), names, n_null=60, rng=np.random.default_rng(1))  # noqa: E731
    assert score(y[:, :2], ("a", "b")).above
    four = score(y, ("a", "b", "c", "d"))
    assert not four.above and "null_lowest_cut_raw" in four.to_dict()
    said = ir.sentence({"1_raw": four, ir.HEADLINE: four})
    assert said["verdict"] == "none_seen" and ir.PARTIAL_LINK_TEXT in said["sentence"]
