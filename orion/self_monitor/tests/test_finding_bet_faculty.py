"""A curiosity finding bet (swing A, PR #4603) is graded under its own faculty and is never a turn that ran."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.curiosity.finding_bet import settle_row
from orion.self_monitor import adapters, collect

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
BET = {"run_id": "ab12cd34", "placed_at": NOW - timedelta(days=1), "stated_p": 0.95, "expected_op": ">",
       "expected_a": 5.0, "expected_b": None}


def test_a_settled_finding_bet_adapts_as_its_own_faculty():
    bet = adapters.turn_self_bet(settle_row(BET, NOW, value=2.0))
    assert bet is not None and bet.faculty == "curiosity.finding" and bet.claim_kind == "event"
    assert bet.stated == 0.95 and bet.settled_by == "world"


def test_a_grader_that_could_not_read_is_not_orions_miss():
    assert adapters.turn_self_bet(settle_row(BET, NOW, void_reason="expired_unread")) is None


def test_finding_bets_never_count_as_a_unified_turn():
    sql = dict((name, q) for name, q, _ in collect.SOURCES)["prediction_turn_run"]
    assert "faculty <> 'curiosity.finding'" in sql
