"""The checks Orion leaves on lived answers, run daily and scored by nobody (evolving-self Patch 7)."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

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


def test_a_query_that_exhausts_the_server_does_not_block_the_checks_behind_it():
    class DiskFull(Exception):
        sqlstate = "53100"

    class Store(_Store):
        def read_observable(self, sql, timeout_ms, refuse):
            if "big" in sql:
                raise ReadUnavailable("DiskFull: temp file") from DiskFull()
            return super().read_observable(sql, timeout_ms, refuse)

    first, second = _run(Store([_check("SELECT count(*) FROM big"), _check(cid="r:lived.work:2")], rows=[{"n": 12}]))
    assert first["holds"] is None and first["unread_reason"].startswith("DiskFull")
    assert second["check_id"] == "r:lived.work:2" and second["holds"] is True


def test_when_the_database_cannot_be_read_the_check_waits():
    store = _Store([_check(), _check(cid="r:lived.work:2")], error=ReadUnavailable("role"))
    runner = AnswerChecks(store, clock=lambda: NOW)
    assert runner.read_due()["waiting"] == "role" and store.readings == []


DSN = os.getenv("ORION_SCOUT_TEST_DSN")
REPO = Path(__file__).resolve().parents[3]


@pytest.mark.skipif(not DSN, reason="ORION_SCOUT_TEST_DSN (throwaway database) required")
def test_a_real_check_reads_what_orion_reads():
    """Orion reads some tables only through an orion_scope view of the same name. The runner must find the view: SET ROLE
    alone does not bring the login's search_path, and the bare name then answers "permission denied"."""
    import psycopg

    from app.store import PostgresStore

    migration = (REPO / "services/orion-sql-db/manual_migration_self_answer_check_v1.sql").read_text()
    with psycopg.connect(DSN, autocommit=True) as c:
        if not c.execute("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'").fetchone():
            c.execute("CREATE ROLE orion_readonly")
        try:
            c.execute(migration)
            c.execute("CREATE TABLE public.ac_probe (n int); INSERT INTO public.ac_probe VALUES (1), (2); "
                      "CREATE SCHEMA IF NOT EXISTS orion_scope; "
                      "CREATE VIEW orion_scope.ac_probe AS SELECT * FROM public.ac_probe; "
                      "GRANT USAGE ON SCHEMA orion_scope TO orion_readonly; GRANT SELECT ON orion_scope.ac_probe TO orion_readonly")
            c.execute("INSERT INTO self_answer_check VALUES ('r:q:1', 'r', 'q', 1, now(), 'two', "
                      "'SELECT count(*) FROM ac_probe', '==', 2, NULL, NULL, NULL)")
            at = datetime.now(timezone.utc)
            runner = AnswerChecks(PostgresStore(DSN), clock=lambda: at)
            assert runner.read_due()["counts"] == {"holds": 1}
            assert runner.read_due()["due"] == 0   # once a day
            assert c.execute("SELECT value, holds FROM self_answer_check_reading").fetchall() == [(2.0, True)]
        finally:
            c.execute("DROP TABLE IF EXISTS self_answer_check, self_answer_check_reading; "
                      "DROP VIEW IF EXISTS orion_scope.ac_probe; DROP TABLE IF EXISTS public.ac_probe")
