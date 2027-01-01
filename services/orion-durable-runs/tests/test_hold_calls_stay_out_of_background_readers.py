"""Since #4217 a hold's own calls carry the hold's priority, so a background run's calls read
'background'. Orion's review of #4265 (round 2, Q1-Q2): the readers that mean "a background run or
one-shot waited / was live" must not start counting them. A call inside a hold waits only for its
run's previous call (H2: one slot per hold). Live, 7 days to 12-02: 731 such waits against 1,307
gpu_wait events; the filter keeps the signal at 1,300 (the 12 dropped were already background).

The predicate runs on Postgres in test_physiology_report.py::test_report_sql_on_postgres (DSN-gated;
a hold call's held time stays out of "heavy"); here: every reader carries it."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from orion.gpu_pool.priority_ceiling import is_hold_child, not_a_hold_child_sql, not_a_shadow_run_sql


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
    assert not_a_shadow_run_sql() in q.sql
    assert "priority = 'background'" in q.sql


def test_physiology_rhythm_heavy_hours_leave_out_a_holds_own_calls():
    from app.physiology_report import RHYTHM_SQL

    assert "priority = 'background' AND " + not_a_hold_child_sql() + " AS heavy" in RHYTHM_SQL


@pytest.mark.skipif(not os.getenv("ORION_ADMISSION_TEST_DSN"), reason="isolated ORION_ADMISSION_TEST_DSN required")
def test_an_eval_that_names_its_calls_is_counted_once_on_postgres():
    """PR #6129: a held eval's calls now carry the hold's own ``operator:<eval>`` name. The hold's 60 s already
    cover the 50 s its call ran, so every reader of held time must say 60 s for the eval, not 110 s. A one-off
    call with no hold, and a call that still comes in unnamed, keep their time. The wait the report shows for
    the eval is the wait for its seat, not its calls waiting for each other."""
    import psycopg
    from psycopg.conninfo import make_conninfo

    from app.physiology_report import HOSTS_HOLDERS_SQL, QUEUE_WAIT_SQL
    from orion.introspect.power_attribution import POOL_BUSY_SQL

    schema = f"t_{uuid4().hex[:10]}"
    hour = datetime(2026, 12, 31, 3, tzinfo=timezone.utc)
    with psycopg.connect(os.environ["ORION_ADMISSION_TEST_DSN"], autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            conn.execute(f'SET search_path TO "{schema}"')
            conn.execute("SET timezone = 'UTC'")
            conn.execute("CREATE TABLE durable_run_workflow (run_id text, workflow text)")
            conn.execute("CREATE TABLE want_ledger (want_id text, family text, producer text, decided_at timestamptz)")
            conn.execute("CREATE TABLE gpu_pool_events (generated_at timestamptz, event text, lease_id text, holder text, "
                         "priority text, cards json, held_ms double precision, reason text, detail json, event_id text, "
                         "role text, work_class text, turn_correlation_id text, waited_ms double precision)")
            for lease, holder, hold, held_s in (("h1", "operator:x-eval", None, 60), ("c1", "operator:x-eval", "h1", 50),
                                                ("c2", "http:openai", "h1", 5), ("o1", "operator:one-off", None, 7)):
                detail = '{"hold_lease_id": "%s"}' % hold if hold else "{}"
                conn.execute("INSERT INTO gpu_pool_events VALUES (%s, 'admitted', %s, %s, 'background', NULL, NULL, NULL, %s)",
                             (hour + timedelta(minutes=5), lease, holder, detail))
                conn.execute("INSERT INTO gpu_pool_events VALUES (%s, 'released', %s, %s, 'background', '[\"gpu1\"]', %s, 'ok', NULL)",
                             (hour + timedelta(minutes=10), lease, holder, held_s * 1000.0))
            # Still running at the window's end: granted 30 min before it, no end row.
            for lease, hold in (("h2", None), ("c3", "h2")):
                conn.execute("INSERT INTO gpu_pool_events VALUES (%s, 'admitted', %s, 'operator:open-eval', 'background', NULL, NULL, NULL, %s)",
                             (hour + timedelta(minutes=30), lease, '{"hold_lease_id": "h2"}' if hold else "{}"))
                conn.execute("INSERT INTO gpu_pool_events VALUES (%s, 'granted', %s, 'operator:open-eval', 'background', NULL, NULL, NULL, NULL)",
                             (hour + timedelta(minutes=30), lease))
            # The open eval waited 47 min for its seat; its call waited 0.2 s for the eval's previous call.
            conn.execute("UPDATE gpu_pool_events SET role = 'agent', waited_ms = CASE lease_id WHEN 'h2' THEN 2820000 ELSE 200 END "
                         "WHERE event = 'granted'")
            want = {"operator:x-eval": 60.0, "http:openai": 5.0, "operator:one-off": 7.0}
            rows = conn.execute(HOSTS_HOLDERS_SQL, {"since": hour, "until": hour + timedelta(hours=1), "top": 9,
                                                    "events": ["released", "aborted", "expired"]}).fetchall()
            assert {r[1]: pytest.approx(r[2]) for r in rows} == want
            with psycopg.RawCursor(conn) as cur:
                cur.execute(POOL_BUSY_SQL, (hour, hour + timedelta(hours=1)))
                busy = {r[1]: float(r[4]) * 3600 for r in cur.fetchall()}
            assert busy == {k: pytest.approx(v) for k, v in {**want, "operator:open-eval": 1800.0}.items()}
            waits = conn.execute(QUEUE_WAIT_SQL, {"since": hour, "until": hour + timedelta(hours=1), "family": None}).fetchall()
            assert [(r[0], r[1], r[3], r[5]) for r in waits] == [("agent", "operator", pytest.approx(2820.0), 1)]

            pytest.importorskip("psycopg2")
            from orion.mind_atlas.contacts import contacts_from_gpu
            from orion.mind_atlas.load import load_span

            conn.execute("CREATE TABLE bus_traffic_rollup_5m (bucket_start timestamptz, hops json, publishes json, partial boolean)")
            conn.execute("CREATE TABLE llm_call_usage (call_id text, recorded_at timestamptz, holder text, model text, "
                         "correlation_id text, prompt_tokens int, completion_tokens int, duration_ms int)")
            uri = make_conninfo(os.environ["ORION_ADMISSION_TEST_DSN"], options=f"-c search_path={schema}")
            gpu = contacts_from_gpu(load_span(uri, hour, hour + timedelta(hours=1))["gpu_events"])
            assert {c.src: c.work_gpu_sec for c in gpu} == {"operator:x-eval": 60.0, "operator:one-off": 7.0}
        finally:
            conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
