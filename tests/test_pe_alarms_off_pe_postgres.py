"""The alarm/camera history SQL against a REAL Postgres (#4187 review, #3831).

tests/test_pe_alarms_off_pe.py runs the shared history source on sqlite, after a regex turns the
Postgres array literals into IN lists. So the exact Postgres text the readers ship never ran in CI.
Here it runs verbatim: HISTORY_WITH_MOVED_SOURCE_SQL as a derived table, and the store's two alarm
reads (ALARM_COUNT_SINCE_SQL, ALARM_EVENT_TIMES_SQL) through the real store methods with real bind
parameters.

The trap it guards: every alarm row is scale 'v1'. If the alarm branch got the cameras' scale
predicate, the alarms would read zero rows and nothing else would notice.

Database: ORION_PE_ALARMS_TEST_DSN (CI: retired-pe-guards.yml runs a postgres service). Skipped
when unset. Each run makes its own throwaway schema and drops it. Never point it at the live DB.
"""
from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

DSN = os.environ.get("ORION_PE_ALARMS_TEST_DSN", "").strip()
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_PE_ALARMS_TEST_DSN not set (needs a throwaway Postgres)")

REPO = Path(__file__).resolve().parents[1]
SUBSTRATE_ROOT = REPO / "services" / "orion-substrate-runtime"

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
T = NOW - timedelta(minutes=10)
OLD = NOW - timedelta(days=30)  # outside the read window
SINCE = NOW - timedelta(hours=1)

# The tables come from the shipped migrations (all idempotent, schema-unqualified), so a migration
# change reaches this test. LIVE_COLUMNS pins them to the live shapes, read 2026-12-02 from
# orion-athena-sql-db with \d on both tables.
MIGRATIONS = [
    REPO / "services/orion-sql-db/manual_migration_node_prediction_error_history_v1.sql",
    REPO / "services/orion-sql-db/manual_migration_node_signal_history_v1.sql",
    REPO / "services/orion-sql-db/manual_migration_node_signal_history_scale_v1.sql",
]
LIVE_COLUMNS = {
    "substrate_node_prediction_error_history": [
        ("node_id", "text", "NO", None),
        ("observed_at", "timestamp with time zone", "NO", None),
        ("value", "double precision", "NO", None),
        ("recorded_at", "timestamp with time zone", "NO", "now()"),
    ],
    "substrate_node_signal_history": [
        ("node_id", "text", "NO", None),
        ("observed_at", "timestamp with time zone", "NO", None),
        ("value", "double precision", "NO", None),
        ("kind", "text", "NO", None),
        ("recorded_at", "timestamp with time zone", "NO", "now()"),
        ("scale", "text", "NO", "'v1'::text"),
    ],
}

ALARM = "node:substrate.strain"
CAMERA = "node:substrate.perception"
WALKWAY = "node:substrate.perception_walkway"
PE_NODE = "node:prediction.body"


@pytest.fixture()
def engine():
    sqlalchemy = pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    schema = f"pe_alarms_test_{uuid.uuid4().hex[:10]}"
    admin = sqlalchemy.create_engine(DSN)
    with admin.begin() as conn:
        conn.exec_driver_sql(f"CREATE SCHEMA {schema}")
    eng = sqlalchemy.create_engine(DSN, connect_args={"options": f"-csearch_path={schema}"})
    try:
        with eng.begin() as conn:
            for path in MIGRATIONS:
                conn.exec_driver_sql(path.read_text(encoding="utf-8"))
            # The alarm rows the store writes are 4-tuples: no scale, so the column default ('v1')
            # fills it. That default is the #3831 trap, so alarm rows here take it too.
            alarm = "INSERT INTO substrate_node_signal_history (node_id, observed_at, value, kind) VALUES (%s, %s, %s, %s)"
            for row in [
                (ALARM, T, 1.0, "alarm"),                              # read: alarms are all v1
                (ALARM, T + timedelta(minutes=1), 0.0, "alarm"),       # a rest reading: counted, not an event
                (ALARM, OLD, 1.0, "alarm"),                            # outside the window
            ]:
                conn.exec_driver_sql(alarm, row)
            sig = "INSERT INTO substrate_node_signal_history (node_id, observed_at, value, kind, scale) VALUES (%s, %s, %s, %s, %s)"
            for row in [
                (CAMERA, T, 0.4, "scene_change", "v1"),                           # old clipped z: hidden
                (CAMERA, T + timedelta(minutes=2), 1.5, "scene_change", "v2_partial"),  # current scale: read
                (WALKWAY, T, 2.5, "scene_change", "v2"),                          # current scale: read
            ]:
                conn.exec_driver_sql(sig, row)
            pe = "INSERT INTO substrate_node_prediction_error_history (node_id, observed_at, value) VALUES (%s, %s, %s)"
            for row in [
                (ALARM, T + timedelta(minutes=3), 0.9),   # a stale alarm PE row: never read
                (CAMERA, T + timedelta(minutes=3), 0.8),  # a stale camera PE row: never read
                (PE_NODE, T, 0.3),                        # a real PE node: read
            ]:
                conn.exec_driver_sql(pe, row)
        yield eng
    finally:
        eng.dispose()
        with admin.begin() as conn:
            conn.exec_driver_sql(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        admin.dispose()


def test_migrated_tables_match_the_live_shapes(engine) -> None:
    from sqlalchemy import text

    with engine.connect() as conn:
        for table, expected in LIVE_COLUMNS.items():
            rows = conn.execute(
                text(
                    "SELECT column_name, data_type, is_nullable, column_default FROM information_schema.columns "
                    "WHERE table_schema = current_schema() AND table_name = :t ORDER BY ordinal_position"
                ),
                {"t": table},
            ).fetchall()
            assert [tuple(r) for r in rows] == expected, table
        scales = conn.execute(
            text("SELECT DISTINCT scale FROM substrate_node_signal_history WHERE kind = 'alarm'")
        ).fetchall()
    assert [r[0] for r in scales] == ["v1"]


def _history(engine, sql: str):
    from sqlalchemy import text

    with engine.connect() as conn:
        rows = conn.execute(
            text(f"SELECT node_id, observed_at, value FROM {sql} WHERE observed_at >= :since"),
            {"since": SINCE},
        ).fetchall()
    return sorted((r[0], r[1], r[2]) for r in rows)


EXPECTED = sorted([
    (ALARM, T, 1.0),
    (ALARM, T + timedelta(minutes=1), 0.0),
    (CAMERA, T + timedelta(minutes=2), 1.5),
    (WALKWAY, T, 2.5),
    (PE_NODE, T, 0.3),
])


def test_shipped_history_source_runs_verbatim_on_postgres(engine) -> None:
    from orion.prediction.signal_history_sql import HISTORY_WITH_MOVED_SOURCE_SQL

    got = _history(engine, HISTORY_WITH_MOVED_SOURCE_SQL)
    assert (ALARM, T, 1.0) in got, "alarm v1 row must be read (#3831: no scale filter on alarms)"
    assert (CAMERA, T, 0.4) not in got, "camera v1 row must be hidden (Patch 3 scale predicate)"
    assert (CAMERA, T + timedelta(minutes=2), 1.5) in got and (WALKWAY, T, 2.5) in got, "camera v2 rows read"
    assert (ALARM, T + timedelta(minutes=3), 0.9) not in got, "alarm PE-table row must never be read"
    assert (CAMERA, T + timedelta(minutes=3), 0.8) not in got, "camera PE-table row must never be read"
    assert (PE_NODE, T, 0.3) in got, "a plain PE node is read from the PE table"
    assert got == EXPECTED


def test_shipped_history_source_runs_under_psycopg2_paramstyle(engine) -> None:
    """The same text works under a raw DB-API cursor (%s), as orion/introspect and the thought cue read it."""
    from orion.prediction.signal_history_sql import HISTORY_WITH_MOVED_SOURCE_SQL

    raw = engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(
            f"SELECT node_id, observed_at, value FROM {HISTORY_WITH_MOVED_SOURCE_SQL} WHERE observed_at >= %s",
            (SINCE,),
        )
        got = sorted(tuple(r) for r in cur.fetchall())
    finally:
        raw.close()
    assert got == EXPECTED


def _store(engine):
    for p in (str(REPO), str(SUBSTRATE_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from app.store import BiometricsSubstrateStore

    store = BiometricsSubstrateStore.__new__(BiometricsSubstrateStore)
    store._engine = engine
    return store


def test_store_alarm_reads_run_verbatim_with_bind_params(engine) -> None:
    """ALARM_COUNT_SINCE_SQL and ALARM_EVENT_TIMES_SQL through the real store methods."""
    store = _store(engine)
    assert store.count_alarm_signal_history(node_id=ALARM, since=SINCE) == 2
    assert store.fetch_alarm_event_times(node_id=ALARM, since=SINCE) == [T]
    # The old row counts once the window reaches it; the stale PE row never does.
    assert store.count_alarm_signal_history(node_id=ALARM, since=OLD - timedelta(seconds=1)) == 3
    assert store.fetch_alarm_event_times(node_id=ALARM, since=OLD - timedelta(seconds=1)) == [OLD, T]
