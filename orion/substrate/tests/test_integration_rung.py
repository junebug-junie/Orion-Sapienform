"""The integration test over Orion's organs: rules, held-out scoring, null, passes, wording and controls.

Spec: docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md (rev 6), "Acceptance checks".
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
                       queue_all=ir.queue_causes(waits, ms, grid))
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
    assert (ir.SPEC_REVISION, ir.parts_hash()) == ("2026-12-22-integration-over-now-organs-design rev 6", "16dd9b7f307c8e74")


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
    assert seen == {"1_raw": 4, "2_copies": 4, "3a_others_waits": 1, "3b_all_waits": 1, "juniper_only": 1, "queue_only": 4}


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


def test_control_6_the_queue_needs_pass_3(world):
    spec = ("queue_others", ("over_twelve_hours", 0.75), ("2_copies", ir.HEADLINE, ir.STRICT, "juniper_only"))
    assert rate(world, spec, "2_copies") >= 0.8
    assert rate(world, spec, "juniper_only") >= 0.8
    assert max(rate(world, spec, ir.HEADLINE), rate(world, spec, ir.STRICT)) <= 0.1


def test_judge_fails_on_a_leak_and_on_a_blind_test():
    quiet, seen = {"above": 0.0, "median_bits": 0.0}, {"above": 1.0, "median_bits": 0.1}
    passes = ("1_raw", ir.HEADLINE)

    def results(leak=False, blind=False):
        res = {(k, None): {p: quiet for p in ("1_raw", "2_copies", *passes)} for k in ("independent", "outage", "outage_unmarked")}
        res |= {(k, s): {p: quiet if blind else seen for p in passes} for k in ("one_system", "one_system_own_queue") for s in (0.5,)}
        res |= {(k, None): {"1_raw": seen, "2_copies": quiet} for k in ("copies", "copies_no_ids")}
        res |= {("juniper", (h, 0.5)): {"2_copies": seen, ir.HEADLINE: seen if leak else quiet, ir.STRICT: quiet} for h in ic.HOWS}
        return res

    assert ic.judge(results(), passes, 1)["passed"]
    assert any("4 juniper" in f for f in ic.judge(results(leak=True), passes, 1)["failures"])
    assert any("2 one system" in f for f in ic.judge(results(blind=True), passes, 1)["failures"])


# --- Wording (acceptance 5) ---------------------------------------------------------------------


def fake(p: float) -> ir.Score:
    parts = (((0, 1, 2, 3),), ((0, 1), (2, 3)))
    return ir.Score(NAMES, parts, np.array([0, 0.02]), np.zeros((4, 2)), 1, 0.02, 0.01, np.zeros(4), p, 186, 497, 504)


def scores(**above) -> dict:
    return {p: fake(1.0 if above.get(p[:2].strip("_"), False) else 0.5) for p in ir.PASSES}


def test_the_sentence_is_picked_by_the_table():
    s = lambda **kw: ir.sentence(scores(**kw), copies={"shared_job_ids": 2, "rows_removed": 3}, detectable="X")  # noqa: E731
    assert s(**{"1": True, "3a": True, "3b": True})["sentence"].startswith("These organs (prime, inquiry, imagining, seeing) carry predictive links")
    assert "cannot be told apart from their sharing one GPU queue" in s(**{"1": True, "3a": True})["sentence"]
    assert "down to the strength this test can detect (X)" in s()["sentence"]
    for v in (s(), s(**{"1": True, "2": True}), s(**{"3a": True, "3b": True})):
        assert "2 job ids shared" in v["sentence"] and "took out 3 rows" in v["sentence"]
        assert "Talk, memory, body and noticing were not measured" in v["sentence"] and "2,157" in v["sentence"]
    assert ir.sentence(None, refused="a control failed") == {"verdict": "could_not_measure", "sentence": "Could not measure.", "why": "a control failed"}


@pytest.mark.parametrize("ju,qu,want", [
    (False, True, "once Juniper's turns is"), (True, False, "once other jobs on the GPU queue is"),
    (False, False, "once either Juniper's turns or other jobs"), (True, True, "only both together"),
])
def test_a_link_that_vanishes_is_put_down_to_the_right_cause(ju, qu, want):
    assert want in ir.sentence(scores(**{"1": True, "2": True, "ju": ju, "qu": qu}))["sentence"]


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


def test_the_real_run_refuses_after_a_failed_control_and_works_after_a_pass(world, capsys):
    real, rp = script("integration_rung_real"), script("integration_rung_replay")
    rng = np.random.default_rng(9)
    rows = ic.to_rows(ic.simulate(world.models, world.grid, rng), NAMES, world.grid, rng)

    def record(passed):
        seen = {ir.HEADLINE: {"strength": 0.4, "bits_per_step": 0.03}}
        c = {"passed": passed, "failures": [] if passed else ["4 juniper: leaks"], "2_one_system": {"one_system": {"what_this_test_can_see": seen}}}
        return {"real_window_scored": False, "versions": {"main": {"controls": {"1.0h": c}, "pass_2": {"shared_job_ids": 0, "rows_removed": 0}}}}

    def read(sql):
        if "heartbeat_seat_rollup_5m" in sql:
            return [[str(h), str(s), str(rng.gamma(2)), "12", "1"] for h in range(648) for s in range(5)]
        if "temporal_self_arc" in sql:
            return [["conversation", str(h), str(h + 2)] for h in range(5, 600, 31)]
        return [["prime", "curiosity_run", "50"], ["reverie", "prime_thought", "40"], ["chat", "prime_thought", "9"]]

    args = ({("main", 1.0): (world, rows)}, np.zeros(648, bool), rp.to_grid, read)
    out = record(False)
    real.score_real(out, *args, seed=1)
    assert out["sentence"]["verdict"] == "could_not_measure" and "leaks" in out["sentence"]["why"]
    assert out["real_window_scored"] is False and "scores" not in out["versions"]["main"]
    out = record(True)
    real.score_real(out, *args, seed=1, network_nulls=2)
    main = out["versions"]["main"]
    assert out["real_window_scored"] and set(main["scores"]["1.0h"]) == set(ir.PASSES)
    assert "not_printed" in main["scores"]["3.0h"]
    assert set(main["checks_beside_the_score"]) == {"known_hand_offs", "cites", "arcs", "rest", "stability", "not_a_restatement", "joint_silence"}
    assert out["comparison_arm"]["complete_hours"] == 648 and main["network"]["decides"] is False
    assert "e^" not in out["sentence"]["sentence"] and "multiplies" in out["sentence"]["sentence"]


def test_a_controls_run_cannot_reach_the_real_score():
    src = (REPO / "scripts" / "integration_rung_replay.py").read_text()
    head, tail = src.split("if args.score_real:")
    assert "integration_rung_real" not in head and "run_passes" not in src and "ir.score(" not in src
