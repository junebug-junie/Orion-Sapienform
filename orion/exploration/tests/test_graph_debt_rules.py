"""The debt a failed graph look leaves behind (issue #6025): who still owes one, and when the owing ends. Pure rules, no database."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.exploration.rules import DEBT_TRIES, UNTESTED, DebtStart, debt_plan

NOW = datetime(2026, 12, 29, 12, tzinfo=timezone.utc)


def owe(ref: str, tries: int = 0, failed_days_ago: float = 5, asked_hours_ago: float | None = None, last_reason: str | None = None) -> DebtStart:
    return DebtStart(ref=ref, tries=tries, last_fail_at=NOW - timedelta(days=failed_days_ago), last_reason=last_reason,
                     last_ask_at=None if asked_hours_ago is None else NOW - timedelta(hours=asked_hours_ago))


def test_a_start_that_owes_a_graph_look_is_looked_at_not_written_off():
    look, off = debt_plan([owe("referent:a")], NOW)
    assert [d.ref for d in look] == ["referent:a"] and off == []


def test_the_oldest_failure_goes_first():
    rows = [owe("referent:b", failed_days_ago=2), owe("referent:a", failed_days_ago=6), owe("referent:c", failed_days_ago=4)]
    assert [d.ref for d in debt_plan(rows, NOW)[0]] == ["referent:a", "referent:c", "referent:b"]


def test_a_start_asked_for_yesterday_waits_rather_than_being_refused_again():
    rows = [owe("referent:a", tries=1, asked_hours_ago=23), owe("referent:b", tries=1, asked_hours_ago=25)]
    assert [d.ref for d in debt_plan(rows, NOW)[0]] == ["referent:b"]


def test_after_three_tries_the_start_is_written_off_with_what_the_last_look_said():
    rows = [owe("referent:a", tries=DEBT_TRIES - 1), owe("referent:b", tries=DEBT_TRIES, last_reason="not_found: no such record")]
    look, off = debt_plan(rows, NOW)
    assert [d.ref for d in look] == ["referent:a"] and [d.ref for d, _ in off] == ["referent:b"]
    assert off[0][1] == f"{UNTESTED}: 3 looks after the login failure of 2026-12-24 did not open it, the last: not_found: no such record (#6025)"


def test_no_start_stops_owing_because_time_went_by():
    look, off = debt_plan([owe("referent:a", failed_days_ago=200)], NOW)
    assert [d.ref for d in look] == ["referent:a"] and off == []


def test_a_start_the_agenda_rules_out_is_not_looked_at_and_gets_a_receipt_after_21_days():
    rows = [owe("referent:old", failed_days_ago=21), owe("referent:new", failed_days_ago=20.9)]
    look, off = debt_plan(rows, NOW, ruled_out={"referent:old": NOW - timedelta(days=30), "referent:new": NOW - timedelta(days=30)})
    assert look == [] and [d.ref for d, _ in off] == ["referent:old"]
    assert off[0][1] == (f"{UNTESTED}: the answer of 2026-11-29 12:00Z on the agenda rules it out, and so it stood for 21 days, "
                         "after the login failure of 2026-12-08 (#6025)")


def test_an_answer_given_late_does_not_end_a_debt_at_once():
    row = [owe("referent:a", failed_days_ago=60)]
    assert debt_plan(row, NOW, ruled_out={"referent:a": NOW}) == ([], [])
    assert debt_plan(row, NOW, ruled_out={"referent:a": NOW - timedelta(days=20.9)}) == ([], [])
    assert len(debt_plan(row, NOW, ruled_out={"referent:a": NOW - timedelta(days=21)})[1]) == 1
