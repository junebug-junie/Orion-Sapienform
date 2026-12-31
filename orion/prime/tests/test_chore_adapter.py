"""The chore intention adapter. The two hours are the order's timeout, not its horizon."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from orion.chores.turn import mark_rank_event
from orion.prime.intention_sources import chore
from orion.schemas.intention import IntentionSourceV1

NOW = datetime(2026, 12, 18, 18, 0, tzinfo=timezone.utc)


def test_the_horizon_is_a_day_and_there_is_no_order_horizon():
    got = chore.adapt("chore:4991", {"issue": 4991}, why="the first open card", now=NOW)
    assert isinstance(got, IntentionSourceV1)
    assert got.source == "chore"
    assert got.route == "chore_pr"
    assert got.route_target == "4991"
    assert got.horizon_at == NOW + timedelta(seconds=chore.HORIZON_SEC)
    assert got.horizon_at - NOW == timedelta(hours=24)
    assert got.promised_at == NOW
    assert got.quote_ref == "github:issue:4991"
    assert "new_worktree.sh" in got.prompt
    assert "BLOCKED:" in got.prompt
    assert "primary checkout" in got.prompt
    assert chore.TIMEOUT_SEC == 7200
    assert chore.take_on_refusal(None) is None
    assert not hasattr(chore, "order_horizon")
    # A resend pins the stored deadline. That helper is not the room-check horizon.
    assert chore.ordered_horizon(NOW) == NOW + timedelta(hours=24)


def test_fetch_returns_the_issue_and_a_bad_ref_is_a_sentence():
    assert asyncio.run(chore.fetch(None, "chore:4991")) == {"issue": 4991}
    assert asyncio.run(chore.fetch(None, "turn:nope")) is None
    assert chore.adapt("nope", {"issue": 1}, why="x", now=NOW) == "not a chore concern: 'nope'"
    assert chore.adapt("chore:7", None, why="x", now=NOW) == "no chore issue 7"
    assert chore.adapt("chore:7", {"issue": 8}, why="x", now=NOW) == "no chore issue 7"


def test_a_rank_replaces_orions_list_with_the_one_issue():
    progress, order, event = chore.record_orion_rank(
        {}, [4, 10, 2], issue=4991, act_id="act-1", day="2026-12-18")
    assert order == [4991]
    assert progress["taken_issue"] == 4991
    assert progress["cards"]["4991"]["column"] == "working"
    assert event["verdict"] == "taken"
    # The act id stays so a later read can write the row. The flag is what means the row landed.
    assert progress["cards"]["4991"]["act_id"] == "act-1"
    assert progress["cards"]["4991"].get("taken_event") is not True
    stored = mark_rank_event(progress, 4991, "act-1")
    assert stored["cards"]["4991"]["act_id"] == "act-1"
    assert stored["cards"]["4991"]["taken_event"] is True
    _again, order2, event2 = chore.record_orion_rank(
        stored, order, issue=4991, act_id="act-1", day="2026-12-18")
    assert order2 == [4991]
    assert event2 is None
