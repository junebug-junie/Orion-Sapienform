"""Patch C acceptance 6: the series replay shows the hold and the cut-over, step by step.

The live run (python -P -m orion.self_monitor.series_replay) reads the real tables; this pins the walk itself
on bets shaped like a family switching its signal (artifact_produced -> output_used).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.schemas.self_monitor import SettledBetV1
from orion.self_monitor.record import SERIES_CUTOVER
from orion.self_monitor.series_replay import replay_series

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
F = "act.actions.journal.make.walkway_grade"
OLD = "grammar_acts:make|actions.journal|artifact_produced"
NEW = "grammar_acts:make|actions.journal|output_used"


def _bet(i: int, key: str, at: datetime, upheld: bool) -> SettledBetV1:
    return SettledBetV1(bet_id=f"r:{key}:{i}", faculty=F, source="grammar_acts", belief_key=key,
                        made_at=at - timedelta(minutes=10), settled_at=at, claim_kind="success", stated=0.9,
                        outcome="upheld" if upheld else "refuted", settled_by="world", evidence_ref=f"r:{i}")


def test_a_switch_holds_the_old_status_for_the_first_30_new_bets_then_cuts_over() -> None:
    switch = NOW - timedelta(hours=60)
    old = [_bet(i, OLD, switch - timedelta(hours=1 + i), True) for i in range(60)]      # reliable
    new = [_bet(i, NEW, switch + timedelta(hours=1 + i), i % 5 == 0) for i in range(59)]  # ~20% works
    steps = [switch + timedelta(hours=h) for h in range(0, 61)]
    rows = replay_series(old + new, steps)[F]
    reads = [r["reads"] for r in rows]
    held_status = rows[0]["status"]
    assert reads[0] == "switch" and held_status in ("reliable", "miscalibrated")
    before = [r for r in rows if r["reads"] == "switch" and r["n_graded"] == 60]
    after = [r for r in rows if r["n_graded"] >= SERIES_CUTOVER and r["n_graded"] < 60]
    assert len(before) >= SERIES_CUTOVER - 1 and all(r["status"] == held_status for r in before)  # the hold
    assert after and after[0]["n_graded"] == SERIES_CUTOVER                    # the flip, at exactly 30
    assert after[0]["status"] == "unreliable" and after[0]["reliability"] < 0.4


def test_side_by_side_keys_read_as_one_blended_series() -> None:
    jr, ap = "k:juniper_replied", "k:artifact_produced"
    bets = []
    for i in range(80):
        at = NOW - timedelta(hours=80 - i)
        bets.append(_bet(i, jr if i % 4 else ap, at, i % 4 == 0))
    rows = replay_series(bets, [NOW])[F]
    assert rows[0]["reads"] == "side_by_side" and rows[0]["held_out"] == 0 and rows[0]["n_graded"] == 80
