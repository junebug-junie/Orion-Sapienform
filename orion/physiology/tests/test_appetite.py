"""Organ 3 Appetite (Patch C1): hunger grows with time unfunded, resets on close, ranks within family."""

from __future__ import annotations

import math
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pytest

from orion.physiology.appetite import (
    ACT_HISTORY_MIN,
    ActRecord,
    build_family_appetite,
    estimate_cost,
    hunger,
    intensity,
    lane_hunger_seed,
    mid_rank,
    rank_value,
)
from orion.physiology.families import FamilyConfig, load_families, parse_families

NOW = datetime(2026, 10, 27, 6, 0, tzinfo=timezone.utc)
CFG = FamilyConfig(family="thought.painting", tier=2, deferrable_window_s=21600, lanes=("diffusion",))


def act(i, *, hours_ago, outcome=None, source="producer", family="thought.painting", cost=None, dur_s=60):
    closed = NOW - timedelta(hours=hours_ago)
    return ActRecord(act_id=f"a{i}", family=family, opened_at=closed - timedelta(seconds=dur_s), closed_at=closed,
                     outcome_value=outcome, outcome_source=source, cost=cost or {})


def test_intensity_rests_at_zero_and_rises_toward_one():
    assert intensity(0, 3600) == 0.0 and intensity(None, 3600) == 0.0
    assert intensity(3600, 3600) == pytest.approx(1 - math.exp(-1))
    assert intensity(10 * 3600, 3600) > 0.99


def test_lifecycle_close_resets_hunger_then_it_regrows():
    acts = [act(i, hours_ago=h) for i, h in enumerate([10, 8, 6, 4, 2, 1])]
    app = build_family_appetite(CFG, acts, NOW)
    assert app.tau_basis.startswith("rhythm:") and app.last_close_at == NOW - timedelta(hours=1)
    before = hunger(app, NOW).intensity
    # A new act closes now: the drive discharges to 0.
    app2 = build_family_appetite(CFG, acts + [act(9, hours_ago=0)], NOW)
    assert hunger(app2, NOW).intensity == 0.0 < before
    later = NOW + timedelta(hours=3)
    assert hunger(app2, later).intensity > before


def test_lane_seed_is_a_floor_from_b1_waiting_self_work():
    app = build_family_appetite(CFG, [act(1, hours_ago=0.1)], NOW)
    seed, lane = lane_hunger_seed({"diffusion": {"deferrable_queued": 1, "deferrable_waiting_sec": 7200.0},
                                   "agent": {"deferrable_queued": 0, "deferrable_waiting_sec": 99999.0}},
                                  ["diffusion", "agent"])
    assert (seed, lane) == (7200.0, "diffusion")
    h = hunger(app, NOW, seed_sec=seed, seed_lane=lane)
    assert h.basis == "lane_seed:diffusion" and h.unfunded_sec == 7200.0
    # Nothing queued, or unread: no seed (unknown is not starving).
    assert lane_hunger_seed({"diffusion": {"deferrable_no_reading": "stale"}}, ["diffusion"]) == (None, None)


def test_a_family_that_never_closed_counts_from_the_want_and_unknown_is_zero():
    app = build_family_appetite(CFG, [], NOW)
    assert app.last_close_at is None and app.tau_basis == "deferrable_window"
    assert hunger(app, NOW).intensity == 0.0 and hunger(app, NOW).basis == "unknown"
    assert hunger(app, NOW, opened_at=NOW - timedelta(hours=6)).basis == "since_opened"


def test_ungraded_family_ranks_on_intensity_alone_and_is_labelled():
    acts = [act(i, hours_ago=2 * i + 1, outcome=0.0) for i in range(12)]
    app = build_family_appetite(CFG, acts, NOW)
    assert not app.graded and app.n_graded == 12
    rank, basis, out = rank_value(app, 0.99, outcome_value=0.0)
    assert basis == "ungraded" and out == 1.0 and rank > 0.9


def test_graded_family_needs_30_graded_closes_and_expired_is_not_a_grade():
    acts = [act(i, hours_ago=i + 1, outcome=1.0 if i % 2 else 0.0) for i in range(29)]
    acts += [act(100 + i, hours_ago=40 + i, outcome=0.0, source="expired") for i in range(5)]
    assert not build_family_appetite(CFG, acts, NOW).graded
    app = build_family_appetite(CFG, acts + [act(99, hours_ago=0.5, outcome=1.0)], NOW)
    assert app.graded and app.n_graded == 30 and app.mean_outcome == pytest.approx(15 / 30)
    hi, basis, _ = rank_value(app, 0.9, outcome_value=1.0)
    lo, _, _ = rank_value(app, 0.9, outcome_value=0.0)
    assert basis == "graded" and hi > lo


def test_a_short_history_ranks_by_the_wants_own_urgency_not_by_its_place_among_a_few():
    """Live 2026-12-25: one letter chore, one past act in the reference. Its intensity rose 0.34 -> 0.45 over nine
    bids and every one ranked exactly 0."""
    two = build_family_appetite(CFG, [act(1, hours_ago=30), act(2, hours_ago=4)], NOW)
    assert len(two.values) == 1 and two.values[0] > 0.9
    ranks = [rank_value(two, i, None) for i in (0.34, 0.39, 0.45)]
    assert [r[0] for r in ranks] == [0.34, 0.39, 0.45] and {r[1] for r in ranks} == {"short_history"}
    # The same few acts could also put a want at the very top for nothing.
    low = build_family_appetite(CFG, [act(1, hours_ago=4.1), act(2, hours_ago=4)], NOW)
    assert len(low.values) == 1 and low.values[0] < 0.3
    assert rank_value(low, 0.3, None)[0] == 0.3


def test_the_percentile_starts_at_exactly_the_minimum():
    # The first act has no gap before it, so n acts give n - 1 values.
    short = build_family_appetite(CFG, [act(i, hours_ago=2 * i + 1) for i in range(ACT_HISTORY_MIN)], NOW)
    assert len(short.values) == ACT_HISTORY_MIN - 1 and rank_value(short, 0.99, None)[:2] == (0.99, "short_history")
    full = build_family_appetite(CFG, [act(i, hours_ago=2 * i + 1) for i in range(ACT_HISTORY_MIN + 1)], NOW)
    assert len(full.values) == ACT_HISTORY_MIN and rank_value(full, 0.99, None)[:2] == (1.0, "ungraded")


def test_a_graded_family_whose_acts_overlapped_has_a_short_history_too():
    # 30 acts open before the first of them closes: 30 grades, and no gap to rank against.
    acts = [ActRecord(act_id=f"o{i}", family="thought.painting", opened_at=NOW - timedelta(hours=9), closed_at=NOW - timedelta(hours=5, minutes=i),
                      outcome_value=0.1, outcome_source="producer") for i in range(30)]
    app = build_family_appetite(CFG, acts + [act(99, hours_ago=1, outcome=0.1)], NOW)
    assert app.graded and len(app.values) == 1
    assert rank_value(app, 0.8, None)[:2] == (0.8, "short_history")


def test_a_short_history_keeps_the_personality_lift_and_the_event_label():
    app = build_family_appetite(CFG, [act(1, hours_ago=30), act(2, hours_ago=4)], NOW)
    assert rank_value(app, 0.4, None, care=1.0)[0] == pytest.approx(0.6)
    assert rank_value(app, 0.9, None, care=1.0)[0] == 1.0
    assert rank_value(app, 0.4, None, event=True)[:2] == (0.4, "event_cold:short_history")


def test_mid_rank_counts_ties_half():
    assert mid_rank(0.5, [0.1, 0.5, 0.9]) == pytest.approx(0.5)
    assert mid_rank(1.0, [0.1, 0.5]) == 1.0


def test_cost_estimate_want_then_fixed_then_p90_then_unpriced_never_zero():
    acts = [act(i, hours_ago=i + 1, cost={"seconds": 50.0 + i, "gpu_slot_s_by_lane": {"diffusion": 40.0 + i}})
            for i in range(10)]
    app = build_family_appetite(CFG, acts, NOW)
    c = estimate_cost(None, CFG, app)
    assert c.basis["seconds"] == "p90" and c.scalars["seconds"] == pytest.approx(58.1)
    assert c.one_of_slot_s == pytest.approx(48.1) and "juniper_msgs" in c.unpriced
    c2 = estimate_cost({"seconds": 5.0}, CFG, app)
    assert c2.scalars["seconds"] == 5.0 and c2.basis["seconds"] == "want"
    out = FamilyConfig(family="hub.outreach", tier=2, deferrable_window_s=3600, lanes=("chat",), placement="fixed",
                       fixed_cost={"juniper_msgs": 1})
    c3 = estimate_cost(None, out, build_family_appetite(out, [], NOW))
    assert c3.scalars["juniper_msgs"] == 1.0 and c3.basis["juniper_msgs"] == "fixed"
    assert "gpu_slot_s_by_lane" in c3.unpriced and "juniper_msgs" not in c3.unpriced


def test_live_families_config_parses_and_keeps_the_tier_decision():
    fams, err = load_families(Path(__file__).resolve().parents[3] / "config/physiology/families.yaml")
    assert err is None
    assert fams.get("hub.chat_reply").tier == 0 and fams.get("vision.council").tier == 0
    assert not fams.get("hub.chat_reply").bids
    assert fams.get("actions.journal").tier == 1 and fams.get("topic_foundry.run").tier == 2
    for f, c in fams.families.items():
        if c.bids:
            assert c.deferrable_window_s > 0, f


def test_families_config_rejects_lane_prefix_and_bad_tier():
    with pytest.raises(ValueError):
        parse_families({"version": 1, "families": {"x": {"tier": 3}}})
    with pytest.raises(ValueError):
        parse_families({"version": 1, "families": {"x": {"tier": 2, "deferrable_window_s": 10, "lanes": ["lane:agent"]}}})
    with pytest.raises(ValueError):
        parse_families({"version": 1, "families": {"x": {"tier": 2}}})   # a bidder needs a hunger clock


def test_an_attention_win_is_ranked_by_its_own_salience_however_many_came_before():
    """The 11th and later offers (attention winner design, step 3): all offers sit at 0.9 to 1.0, so a percentile among them
    would refuse the lowest. Any other family still ranks against its history."""
    fams, why = load_families(Path(__file__).resolve().parents[3] / "config/physiology/families.yaml")
    assert why is None
    cfg = fams.get("attention.win")
    assert cfg.event_rank == "salience" and cfg.weighted is False and cfg.lanes == () and cfg.tier == 2
    app = build_family_appetite(cfg, [], NOW, event_intensities=[0.95] * 40)
    assert rank_value(app, 0.9, None, event=True)[:2] == (0.9, "event_salience")
    other = build_family_appetite(fams.get("hub.world_pulse_read"), [], NOW, event_intensities=[0.95] * 40)
    assert rank_value(other, 0.9, None, event=True)[0] == 0.0
