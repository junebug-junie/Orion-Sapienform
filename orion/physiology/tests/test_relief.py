"""needs-not-cost Patch 3 (M3): relief learned with matched controls, shrinkage and BH."""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from orion.physiology.need_history import Tick, bind_lookup, build_series, connection_series, surprise_series
from orion.physiology.relief import (
    ActClose, KAPPA, NeedSeries, benjamini_hochberg, estimate_relief, shrink, t_two_sided_p,
)

T0 = datetime(2026, 11, 1, tzinfo=timezone.utc)
UTC = ZoneInfo("UTC")


def sawtooth(days=20, *, drops_at=(), drop=0.3, noise=0.0, seed=1):
    """A need that climbs 0.01 per 15 min and falls by drop right after each time in drops_at."""
    rnd = random.Random(seed)
    pts, v, t = [], 0.2, T0
    drops = sorted(drops_at)
    j = 0
    while t <= T0 + timedelta(days=days):
        while j < len(drops) and drops[j] <= t:
            v = max(0.0, v - drop)
            j += 1
        pts.append((t, min(1.0, max(0.0, v + rnd.gauss(0, noise)))))
        v = min(1.0, v + 0.01) if v < 0.9 else 0.3
        t += timedelta(minutes=15)
    return pts


def acts_every(hours, family, days=20, offset_min=7):
    return [ActClose(family, T0 + timedelta(hours=h, minutes=offset_min), 3600.0)
            for h in range(6, days * 24 - 6, hours)]


def test_student_t_and_bh():
    assert t_two_sided_p(0.0, 10) == pytest.approx(1.0)
    assert t_two_sided_p(2.228, 10) == pytest.approx(0.05, abs=1e-3)
    assert t_two_sided_p(1.96, 1e6) == pytest.approx(0.05, abs=1e-3)
    assert benjamini_hochberg([0.01, 0.02, 0.5], 0.10) == [True, True, False]
    assert benjamini_hochberg([0.2] * 5, 0.10) == [False] * 5
    assert shrink(0.4, 30) == pytest.approx(0.2) and shrink(0.4, 0) == 0.0


def test_a_family_that_relieves_a_need_is_learned_and_one_that_does_not_reads_zero():
    helper = acts_every(9, "helper")
    idle = acts_every(11, "idle", offset_min=37)
    series = {"connection": NeedSeries.of("connection", sawtooth(drops_at=[a.closed_at + timedelta(minutes=5)
                                                                           for a in helper], noise=0.01))}
    est = {e.family: e for e in estimate_relief(series, helper + idle, bind_of=lambda f, t: "no_lane",
                                                start=T0, end=T0 + timedelta(days=20), tz=UTC)}
    h, i = est["helper"], est["idle"]
    assert h.bh_pass and h.learned and h.r > 0.1 and h.n >= KAPPA
    assert h.r == pytest.approx(h.mean_drop * h.n / (h.n + KAPPA), rel=1e-4)   # shrunk
    assert not i.bh_pass and i.r == 0.0                                        # noise reads 0, not noise


def test_an_act_unrelated_to_the_fall_earns_nothing():
    """The need falls at a random time each morning by itself; the act lands at its own random morning time.
    Matched on the 4-hour block, acts and controls fall alike: no relief survives."""
    rnd = random.Random(7)
    days = 60
    falls = [T0 + timedelta(days=d, hours=8, minutes=rnd.randrange(240)) for d in range(days)]
    acts = [ActClose("bystander", T0 + timedelta(days=d, hours=8, minutes=rnd.randrange(240)), 3600.0)
            for d in range(days)]
    series = {"heat": NeedSeries.of("heat", sawtooth(days=days, drops_at=falls, noise=0.005))}
    est = estimate_relief(series, acts, bind_of=lambda f, t: "no_lane", start=T0, end=T0 + timedelta(days=days),
                          tz=UTC)
    assert not est[0].bh_pass and est[0].r == 0.0


def test_known_limit_a_clock_rhythm_inside_the_block_reads_as_relief():
    """Honest limit of the 4-hour block: a fall always at 09:00, an act always at 08:40. Controls near the act are
    excluded, so the block's controls rarely span the fall and the act is credited. The eval reports survivors
    for review; Patch 4 must not trust a pair without a plausible mechanism."""
    daily = [T0 + timedelta(days=d, hours=9) for d in range(20)]
    series = {"heat": NeedSeries.of("heat", sawtooth(drops_at=daily, noise=0.005))}
    acts = [ActClose("rider", t - timedelta(minutes=20), 3600.0) for t in daily]
    est = estimate_relief(series, acts, bind_of=lambda f, t: "no_lane", start=T0, end=T0 + timedelta(days=20),
                          tz=UTC, min_controls=1)
    assert est[0].bh_pass and est[0].r > 0


def test_a_burst_of_acts_is_one_episode_not_six_samples():
    """Relief events, each followed by a burst of 6 closes 5 min apart: n counts episodes, never closes, so a
    burst cannot buy the 'learned' floor (MIN_LEARNED_EPISODES = 10)."""
    def run(days):
        starts = [T0 + timedelta(days=d, hours=13, minutes=7) for d in range(1, days + 1)]
        burst = [ActClose("bursty", s + timedelta(minutes=5 * k), 3600.0) for s in starts for k in range(6)]
        series = {"connection": NeedSeries.of("connection", sawtooth(days=22, drops_at=[s + timedelta(minutes=2)
                                                                                        for s in starts], noise=0.01))}
        return estimate_relief(series, burst, bind_of=lambda f, t: "no_lane", start=T0,
                               end=T0 + timedelta(days=22), tz=UTC)[0]

    many = run(20)
    assert many.closes == 120 and many.n <= 20 and many.learned        # 20 real episodes: learned on its own merit
    few = run(8)
    assert few.closes == 48 and few.n <= 8 and not few.learned          # 48 closes, 8 episodes: below the floor


def test_learned_floor_is_ten_episodes_not_kappa():
    """Round 2, question 3: the floor is MIN_LEARNED_EPISODES (10); KAPPA (30) only shrinks."""
    from orion.physiology.relief import MIN_LEARNED_EPISODES

    assert MIN_LEARNED_EPISODES == 10 < KAPPA
    helper = acts_every(30, "helper")                         # ~15 episodes in 20 days
    series = {"connection": NeedSeries.of("connection", sawtooth(drops_at=[a.closed_at + timedelta(minutes=5)
                                                                           for a in helper], noise=0.01))}
    e = estimate_relief(series, helper, bind_of=lambda f, t: "no_lane", start=T0, end=T0 + timedelta(days=20),
                        tz=UTC)[0]
    assert MIN_LEARNED_EPISODES <= e.n < KAPPA and e.bh_pass and e.learned
    assert e.r == pytest.approx(e.mean_drop * e.n / (e.n + KAPPA), rel=1e-4)


def test_zero_spread_is_no_test_not_certainty():
    flat = {"heat": NeedSeries.of("heat", [(T0 + timedelta(minutes=15 * i), 0.0) for i in range(4 * 24 * 10)])}
    acts = acts_every(7, "still", days=10)
    est = estimate_relief(flat, acts, bind_of=lambda f, t: "no_lane", start=T0, end=T0 + timedelta(days=10), tz=UTC)[0]
    assert est.p_value == 1.0 and not est.bh_pass and est.r == 0.0


def test_status_says_why_r_is_zero_and_slow_families_are_unlearnable_in_window():
    """Orion's review of PR #4852, questions 4 and 5."""
    from orion.physiology.relief import untested_rows

    series = {"heat": NeedSeries.of("heat", sawtooth())}
    slow = [ActClose("slow", T0 + timedelta(days=2 * k + 1), 7 * 86400.0) for k in range(8)]   # a 7-day act
    est = {e.family: e for e in estimate_relief(series, slow, bind_of=lambda f, t: "no_lane", start=T0,
                                                end=T0 + timedelta(days=20), tz=UTC, families=["slow", "idle"])}
    assert est["idle"].status == "no_closes" and est["idle"].p_value == 1.0
    # Measured over the clipped 24 h, but the act claims 7 days: 20 days hold 2 such episodes, so not learnable
    # (round 2, question 4), and the unclipped horizon is on the row.
    assert est["slow"].horizon_sec == 86400.0 and est["slow"].act_horizon_sec == 7 * 86400.0
    assert est["slow"].max_episodes == 2 and not est["slow"].learnable
    from orion.physiology.relief import summarize
    s = summarize(list(est.values()))
    assert s["by_status"]["no_closes"] == 1 and s["in_bh"] == 1
    assert s["unlearnable"] == ["slow:heat"] and s["measured_null"] == 0
    rows = untested_rows(["slow"], ["learning"])
    assert rows[0].status == "no_series" and rows[0].r == 0.0 and not rows[0].learnable


def test_too_few_pairs_still_counts_in_bh_as_p_one():
    series = {"heat": NeedSeries.of("heat", sawtooth())}
    est = estimate_relief(series, [ActClose("rare", T0 + timedelta(days=3), 3600.0)],
                          bind_of=lambda f, t: "no_lane", start=T0, end=T0 + timedelta(days=20), tz=UTC)
    assert est[0].n <= 1 and est[0].p_value == 1.0 and not est[0].bh_pass and est[0].r == 0.0
    assert est[0].status == "too_few_pairs"


def test_a_gap_in_the_series_is_no_sample_not_a_stale_value():
    s = NeedSeries.of("heat", [(T0, 0.5), (T0 + timedelta(hours=5), 0.1)])
    assert s.at(T0 + timedelta(hours=1)) == 0.5
    assert s.at(T0 + timedelta(hours=3)) is None


def test_build_series_prefers_stored_needs_and_names_what_cannot_be_rebuilt():
    heat = {"constraint": "heat", "unit": "c", "level": 31.0, "budget": 30.0, "budget_kind": "soft_line"}
    stored = {"needs": [{"need": "heat", "deficit": 0.9}, {"need": "horizon", "deficit": 0.4}], "drive": 0.9}
    ticks = [Tick(T0 + timedelta(minutes=m), heat=heat) for m in range(0, 60, 15)]
    ticks += [Tick(T0 + timedelta(minutes=60 + m), heat=heat, needs=stored) for m in range(0, 60, 15)]
    series, source = build_series(ticks=ticks, start=T0, end=T0 + timedelta(hours=2), tz=UTC)
    assert series["heat"].at(T0 + timedelta(minutes=10)) == pytest.approx(0.25)   # (31-30)/(34-30), rebuilt
    assert series["heat"].at(T0 + timedelta(minutes=70)) == 0.9                   # stored wins from its first row
    assert source["heat"].startswith("reconstructed:physiology_state.heat+stored_from:")
    assert series["horizon"].at(T0 + timedelta(minutes=70)) == 0.4                 # stored-only need enters
    assert source["learning"] == "none:not_reconstructed:learning_progress_has_no_stored_history"
    assert "learning" not in series and source["connection"] == "none:unread:chat_history_log"


def test_connection_and_surprise_rebuild_rest_at_zero():
    msgs = [T0 + timedelta(days=d, hours=h) for d in range(25) for h in (15, 20)]
    con = connection_series(msgs, start=T0 + timedelta(days=15), end=T0 + timedelta(days=27))
    assert con and min(v for _, v in con) == 0.0 and max(v for _, v in con) <= 1.0
    rows = [{"occurred_at": T0 + timedelta(hours=1), "surprise_nats": 4.0, "first_used_at": T0 + timedelta(hours=3)}]
    sur = dict(surprise_series(rows, start=T0, end=T0 + timedelta(hours=5)))
    assert sur[T0] == 0.0 and sur[T0 + timedelta(hours=2)] > 0.5 and sur[T0 + timedelta(hours=4)] == 0.0


def test_bind_lookup_reads_the_familys_lanes_at_the_tick():
    ticks = [Tick(T0, lanes={"lane:agent": "binding", "lane:chat": "slack"})]
    bind = bind_lookup(ticks, {"a": ["agent"], "c": ["chat"], "none": []})
    assert bind("a", T0 + timedelta(minutes=5)) == "binding"
    assert bind("c", T0 + timedelta(minutes=5)) == "slack"
    assert bind("none", T0) == "no_lane"
    assert bind("a", T0 + timedelta(hours=1)) == "unknown"
