"""The debt a failed graph look leaves behind (issue #6025): who still owes one, and when the owing ends. Pure rules, no database."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.exploration.rules import DEBT_TRIES, DebtStart, debt_plan

NOW = datetime(2026, 12, 29, 12, tzinfo=timezone.utc)


def owe(ref: str, tries: int = 0, failed_days_ago: float = 5, asked_hours_ago: float | None = None) -> DebtStart:
    return DebtStart(ref=ref, tries=tries, last_fail_at=NOW - timedelta(days=failed_days_ago),
                     last_ask_at=None if asked_hours_ago is None else NOW - timedelta(hours=asked_hours_ago))


def test_a_start_that_owes_a_graph_look_is_looked_at_not_written_off():
    look, off = debt_plan([owe("referent:a")], NOW)
    assert [d.ref for d in look] == ["referent:a"] and off == []


def test_the_oldest_failure_goes_first_and_cost_changes_nothing():
    rows = [owe("referent:b", failed_days_ago=2), owe("referent:a", failed_days_ago=6), owe("referent:c", failed_days_ago=4)]
    assert [d.ref for d in debt_plan(rows, NOW)[0]] == ["referent:a", "referent:c", "referent:b"]


def test_a_start_asked_for_yesterday_waits_rather_than_being_refused_again():
    rows = [owe("referent:a", tries=1, asked_hours_ago=23), owe("referent:b", tries=1, asked_hours_ago=25)]
    assert [d.ref for d in debt_plan(rows, NOW)[0]] == ["referent:b"]


def test_after_three_tries_the_start_is_written_off_once_and_stops_owing():
    rows = [owe("referent:a", tries=DEBT_TRIES - 1), owe("referent:b", tries=DEBT_TRIES)]
    look, off = debt_plan(rows, NOW)
    assert [d.ref for d in look] == ["referent:a"] and [d.ref for d in off] == ["referent:b"]


def test_a_start_asked_for_but_refused_has_spent_no_try():
    # A refused row says nothing about the graph: only looks that ran or failed count against DEBT_TRIES (the store's counts do this).
    assert debt_plan([owe("referent:a", tries=0, asked_hours_ago=2)], NOW) == ([], [])
