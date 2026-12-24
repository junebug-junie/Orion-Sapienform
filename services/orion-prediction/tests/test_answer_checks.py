"""The checks Orion leaves on lived answers, run daily and scored by nobody (evolving-self Patch 7)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.answer_checks import PER_PASS, AnswerChecks
from app.finding_bets import ReadUnavailable

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)


def _check(sql="SELECT count(*) FROM journal_entries", op="between", a=4.0, b=40.0, cid="r:lived.work:1"):
    return {"check_id": cid, "query": sql, "expected_op": op, "expected_a": a, "expected_b": b}


class _Store:
    def __init__(self, checks, rows=None, error=None, plan=None):
        self.checks, self.rows, self.error, self.plan = checks, rows, error, plan or [{"Plan": {}}]
        self.readings, self.asked = [], None

    def due_answer_checks(self, read_before, limit):
        self.asked = (read_before, limit)
        return self.checks[:limit]

    def read_observable(self, sql, timeout_ms, refuse):
        if self.error:
            raise self.error
        reason = refuse(self.plan)
        return (None, reason) if reason else (self.rows, None)

    def insert_answer_check_reading(self, row):
        self.readings.append(row)


def _run(store):
    AnswerChecks(store, clock=lambda: NOW).read_due()
    return store.readings


def test_a_number_is_stored_with_whether_it_still_holds():
    store = _Store([_check()], rows=[{"n": 12}])
    assert _run(store) == [{"check_id": "r:lived.work:1", "read_at": NOW, "value": 12.0, "holds": True, "unread_reason": None}]
    assert store.asked == (NOW - timedelta(hours=24), PER_PASS)
    assert _run(_Store([_check()], rows=[{"n": 2}]))[0]["holds"] is False


def test_the_querys_own_failure_is_a_reading_with_a_reason_never_a_miss():
    class QueryCanceled(Exception):
        pass

    cases = [(_Store([_check()], error=QueryCanceled()), "too slow"),
             (_Store([_check()], error=RuntimeError("no such table")), "RuntimeError: no such table"),
             (_Store([_check()], rows=[]), "no row"),
             (_Store([_check("DROP TABLE x")]), "refused: read only"),
             (_Store([_check()], plan=[{"Plan": {"Function Name": "pg_sleep"}}]), "refused: the query calls pg_sleep")]
    for store, why in cases:
        (row,) = _run(store)
        assert row["value"] is None and row["holds"] is None and row["unread_reason"].startswith(why)


def test_when_the_database_cannot_be_read_the_check_waits():
    store = _Store([_check(), _check(cid="r:lived.work:2")], error=ReadUnavailable("role"))
    runner = AnswerChecks(store, clock=lambda: NOW)
    assert runner.read_due()["waiting"] == "role" and store.readings == []
