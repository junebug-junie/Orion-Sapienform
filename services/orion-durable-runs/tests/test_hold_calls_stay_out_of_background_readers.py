"""Since #4217 a hold's own calls carry the hold's priority, so a background run's calls read
'background'. Orion's review of #4265 (round 2, Q1-Q2): the readers that mean "a background run or
one-shot waited / was live" must not start counting them. A call inside a hold waits only for its
run's previous call (H2: one slot per hold). Live, 7 days to 12-02: 731 such waits against 1,307
gpu_wait events; the filter keeps the signal at 1,300 (the 12 dropped were already background).

The predicate runs on Postgres in test_physiology_report.py::test_report_sql_on_postgres (DSN-gated;
a hold call's held time stays out of "heavy"); here: every reader carries it."""
from __future__ import annotations

from orion.gpu_pool.priority_ceiling import is_hold_child, not_a_hold_child_sql


def test_the_predicate_names_the_events_alias_and_has_no_placeholder_characters():
    sql = not_a_hold_child_sql("e")
    assert "ha.lease_id = e.lease_id" in sql and "ha.detail->>'hold_lease_id' IS NOT NULL" in sql
    assert "gpu_pool_leases" not in sql      # lease rows are deleted after 7 days; events keep 30
    assert sql.startswith("NOT EXISTS")
    assert "%" not in sql and ":" not in sql      # safe in psycopg and SQLAlchemy text()


def test_is_hold_child():
    assert is_hold_child({"hold_lease_id": "h1"}) and not is_hold_child({"hold_lease_id": None})
    assert not is_hold_child({})


def test_gpu_wait_source_leaves_out_a_holds_own_calls():
    from app.temporal_self_sources import QUERIES

    (q,) = [q for q in QUERIES if q.kind == "gpu_wait"]
    assert not_a_hold_child_sql() in q.sql
    # The Understanding shadow's own waits would otherwise be ranked in Orion's now while it must change nothing.
    from orion.schemas.understanding import UNDERSTANDING_RUN_PREFIX
    assert f"holder NOT LIKE 'durable-runs:{UNDERSTANDING_RUN_PREFIX}%%'" in q.sql
    assert "priority = 'background'" in q.sql


def test_physiology_rhythm_heavy_hours_leave_out_a_holds_own_calls():
    from app.physiology_report import RHYTHM_SQL

    assert "priority = 'background' AND " + not_a_hold_child_sql() + " AS heavy" in RHYTHM_SQL

