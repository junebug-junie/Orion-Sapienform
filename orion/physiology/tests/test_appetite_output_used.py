"""Act consequence bets, Patch 1b: appetite and the Tier 1 lane share keep pricing production after a family
switches to the output_used bet.

An output_used act's producer close ("I made it") does not close the row; the resolver closes it at the first use
or 24 h after the open. Without this, the switch would move a family's hunger clock up to 24 h late and drop its
graded closes, a body-economy change the spec rules out.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.physiology.appetite import ActRecord, build_family_appetite
from orion.physiology.families import load_families

FAMILIES = Path(__file__).resolve().parents[3] / "config" / "physiology" / "families.yaml"
NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)


def _pair(i: int, gap_h: float = 2.0, made: bool = True):
    """The same act, once as artifact_produced (closed by its producer after 300 s) and once as output_used
    (producer deferred after 300 s, still open, or closed by the resolver/expiry later)."""
    opened = NOW - timedelta(hours=gap_h * (i + 1))
    old = ActRecord(act_id=f"o{i}", family="thought.painting", opened_at=opened,
                    closed_at=opened + timedelta(seconds=300), outcome_value=1.0 if made else 0.0,
                    outcome_source="producer", signal_id="artifact_produced", cost={"seconds": 300.0})
    if made:
        # deferred: open, cost.seconds from the producer's close; later resolver/expiry close (here: unused at 24 h)
        closed = opened + timedelta(hours=24) if opened + timedelta(hours=24) <= NOW else None
        new = ActRecord(act_id=f"n{i}", family="thought.painting", opened_at=opened, closed_at=closed,
                        outcome_value=0.0 if closed else None, outcome_source="expired" if closed else None,
                        signal_id="output_used", cost={"seconds": 300.0})
    else:
        new = ActRecord(act_id=f"n{i}", family="thought.painting", opened_at=opened,
                        closed_at=opened + timedelta(seconds=300), outcome_value=0.0, outcome_source="producer",
                        signal_id="output_used", cost={"seconds": 300.0})
    return old, new


def test_done_at_and_production_grade_read_the_producer_close():
    old, new = _pair(0)
    assert new.done_at == old.done_at == old.closed_at
    assert new.production_grade == old.production_grade == 1.0
    old0, new0 = _pair(1, made=False)
    assert new0.production_grade == old0.production_grade == 0.0
    used = ActRecord(act_id="u", family="thought.painting", opened_at=NOW - timedelta(hours=3),
                     closed_at=NOW - timedelta(hours=1), outcome_value=1.0, outcome_source="resolver",
                     signal_id="output_used", cost={"seconds": 60.0})
    assert used.done_at == NOW - timedelta(hours=3) + timedelta(seconds=60) and used.production_grade == 1.0
    # No producer close (the process died): no production grade, and the close time is the expiry.
    lost = ActRecord(act_id="l", family="thought.painting", opened_at=NOW - timedelta(hours=30),
                     closed_at=NOW - timedelta(hours=6), outcome_value=0.0, outcome_source="expired",
                     signal_id="output_used", cost={})
    assert lost.production_grade is None and lost.done_at == lost.closed_at


def test_unlisted_signals_read_exactly_as_before():
    a = ActRecord(act_id="x", family="actions.journal", opened_at=NOW - timedelta(hours=2),
                  closed_at=NOW - timedelta(hours=1), outcome_value=1.0, outcome_source="producer",
                  signal_id="artifact_produced", cost={"seconds": 10.0})
    assert a.done_at == a.closed_at and a.production_grade == 1.0
    exp = ActRecord(act_id="y", family="actions.journal", opened_at=NOW - timedelta(hours=2),
                    closed_at=NOW - timedelta(hours=1), outcome_value=0.0, outcome_source="expired",
                    signal_id="artifact_produced")
    assert exp.production_grade is None


def test_appetite_is_the_same_before_and_after_the_switch():
    families, err = load_families(FAMILIES)
    assert err is None
    cfg = families.get("thought.painting")
    pairs = [_pair(i, made=(i % 7 != 3)) for i in range(40)]
    before = build_family_appetite(cfg, [o for o, _ in pairs], NOW)
    after = build_family_appetite(cfg, [n for _, n in pairs], NOW)
    assert after.last_close_at == before.last_close_at
    assert (after.n_closes, after.n_graded) == (before.n_closes, before.n_graded)
    assert after.tau_sec == before.tau_sec and after.graded == before.graded
    assert after.mean_outcome == before.mean_outcome
    assert after.values == before.values


def test_tier1_lane_share_counts_slot_seconds_when_the_work_ended():
    from orion.physiology.choice import tier1_reserved_share

    families, _ = load_families(FAMILIES)
    lane_cost = {"seconds": 300.0, "gpu_slot_s_by_lane": {"fast": 600.0}}
    old, new = [], []
    for i in range(24 * 14):
        opened = NOW - timedelta(hours=i + 1)
        old.append(ActRecord(act_id=f"o{i}", family="dream.cycle", opened_at=opened,
                             closed_at=opened + timedelta(seconds=300), outcome_value=1.0,
                             outcome_source="producer", signal_id="artifact_produced", cost=lane_cost))
        new.append(ActRecord(act_id=f"n{i}", family="dream.cycle", opened_at=opened, closed_at=None,
                             signal_id="output_used", cost=lane_cost))
    assert tier1_reserved_share(new, families, "fast", 3600.0, NOW) == tier1_reserved_share(old, families, "fast",
                                                                                              3600.0, NOW) > 0
