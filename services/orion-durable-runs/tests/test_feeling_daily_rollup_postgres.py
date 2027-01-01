"""feeling_daily_rollup's real SQL against a real Postgres (Orion PR #5639 r2 Q2).

The graph tests fake the pool, so no ON CONFLICT arithmetic runs there. This test applies the real
migration (twice) and the real grant file, pre-seeds a row with a family key outside
EVIDENCE_FAMILIES, runs record_daily_rollup twice, and checks the row, the reader, the
orion_readonly column grant and the prune floor.

Database: TEST_POSTGRES_DSN (CI, orion-durable-runs-tests.yml) gets a throwaway database; else a
local initdb cluster; else skipped. In CI a missing server fails the test. Never the live database.
"""
from __future__ import annotations

import asyncio
import glob
import json
import os
import socket
import subprocess
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("psycopg_pool")

from app import feeling_store  # noqa: E402
from orion.schemas.feeling import EVIDENCE_FAMILIES  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
MIGRATION = REPO / "services/orion-sql-db/manual_migration_feeling_daily_rollup_v1.sql"
EVENT_MIGRATION = REPO / "services/orion-sql-db/manual_migration_temporal_self_event_v1.sql"
GRANT = REPO / "scripts/sql/2026-12-21_grant_feeling_daily_rollup.sql"
DSN_ENV = "TEST_POSTGRES_DSN"
DAY = "2026-12-21"
LEGACY = "retired_family_x"
assert LEGACY not in EVIDENCE_FAMILIES

ROLES = """
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly') THEN CREATE ROLE orion_readonly; END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_durable_runs') THEN CREATE ROLE orion_durable_runs; END IF;
END $$;
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _conninfo(c: dict) -> str:
    return psycopg.conninfo.make_conninfo(host=c["host"], port=c["port"], user=c["user"],
                                          password=c["password"], dbname=c["dbname"])


def _run(c: dict, sql: str) -> None:
    with psycopg.connect(_conninfo(c), autocommit=True) as conn:
        conn.execute(sql)


def _prepare(c: dict) -> None:
    _run(c, ROLES)
    _run(c, MIGRATION.read_text(encoding="utf-8"))
    _run(c, MIGRATION.read_text(encoding="utf-8"))  # idempotent
    _run(c, EVENT_MIGRATION.read_text(encoding="utf-8"))
    _run(c, GRANT.read_text(encoding="utf-8"))


@pytest.fixture()
def rollup_db(tmp_path):
    dsn = os.environ.get(DSN_ENV, "").strip()
    if dsn:
        u = urlparse(dsn.replace("postgresql+psycopg://", "postgresql://"))
        server = dict(host=u.hostname or "localhost", port=u.port or 5432,
                      user=unquote(u.username or "postgres"), password=unquote(u.password or ""),
                      dbname=u.path.lstrip("/") or "postgres")
        name = f"feeling_rollup_{uuid.uuid4().hex[:10]}"
        _run(server, f'CREATE DATABASE "{name}"')
        db = {**server, "dbname": name}
        try:
            _prepare(db)
            yield db
        finally:
            _run(server, f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        return
    bins = sorted(glob.glob("/usr/lib/postgresql/*/bin/initdb"), key=lambda b: -int(Path(b).parts[-3]))
    if not bins:
        if os.environ.get("CI"):
            pytest.fail(f"CI must provide {DSN_ENV} or a local initdb")
        pytest.skip("no local initdb")
    bindir = Path(bins[0]).parent
    data, sock = tmp_path / "pgdata", tmp_path / "sock"
    sock.mkdir()
    subprocess.run([str(bindir / "initdb"), "-D", str(data), "-U", "postgres", "-A", "trust"],
                   check=True, capture_output=True)
    port = _free_port()
    subprocess.run([str(bindir / "pg_ctl"), "-D", str(data), "-w", "-l", str(tmp_path / "pg.log"),
                    "-o", f"-k {sock} -p {port} -c listen_addresses=''", "start"],
                   check=True, capture_output=True)
    db = dict(host=str(sock), port=port, user="postgres", password="", dbname="postgres")
    try:
        _prepare(db)
        yield db
    finally:
        subprocess.run([str(bindir / "pg_ctl"), "-D", str(data), "-m", "immediate", "stop"], capture_output=True)


def _fetch_row(c: dict, day: str) -> dict:
    from psycopg.rows import dict_row

    with psycopg.connect(_conninfo(c), autocommit=True, row_factory=dict_row) as conn:
        return conn.execute("SELECT * FROM feeling_daily_rollup WHERE day_id = %s::date", (day,)).fetchone()


def _delta(*, failed: bool, at: datetime) -> feeling_store.FeelingDailyRollup:
    known = {fam: 1 for fam in EVIDENCE_FAMILIES}
    return feeling_store.FeelingDailyRollup(
        day_id=DAY, ticks_evaluated=1, ticks_partial=1, per_source_known_ticks=known,
        arousal_read_failures_today=1 if failed else 0, suppressed_by_gap=2, transitions_emitted=1,
        last_tick_at=at, last_status="partial", last_valence=0.25, last_activation=-0.5,
        last_arousal_age_sec=12.0, last_elapsed_ms=40.0,
    )


async def _with_pool(c: dict, fn):
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    pool = AsyncConnectionPool(conninfo=_conninfo(c), min_size=1, max_size=2, open=False,
                               kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
    await pool.open()
    try:
        return await fn(pool)
    finally:
        await pool.close()


def test_upsert_adds_keeps_a_retired_family_key_and_matches_the_python_mirror(rollup_db):
    seed_known = {**{fam: 2 for fam in EVIDENCE_FAMILIES}, LEGACY: 5}
    _run(rollup_db, f"""
        INSERT INTO feeling_daily_rollup (day_id, ticks_evaluated, ticks_known, ticks_partial,
            per_source_known_ticks, arousal_read_failures_today, suppressed_by_gap, transitions_emitted)
        VALUES ('{DAY}', 3, 2, 1, '{json.dumps(seed_known)}'::jsonb, 1, 0, 0)
    """)
    before = _fetch_row(rollup_db, DAY)
    print("feeling_daily_rollup BEFORE:", json.dumps(before, default=str, sort_keys=True))
    assert before["per_source_known_ticks"][LEGACY] == 5

    t1 = datetime(2026, 12, 21, 18, 0, tzinfo=timezone.utc)
    t2 = t1 + timedelta(minutes=2)

    async def two_writes(pool):
        a = await feeling_store.record_daily_rollup(pool, _delta(failed=True, at=t1))
        b = await feeling_store.record_daily_rollup(pool, _delta(failed=False, at=t2))
        loaded = await feeling_store.load_daily_rollup(pool, DAY)
        return a, b, loaded

    a, b, loaded = asyncio.run(_with_pool(rollup_db, two_writes))
    after = _fetch_row(rollup_db, DAY)
    print("feeling_daily_rollup AFTER:", json.dumps(after, default=str, sort_keys=True))

    assert (a, b) == (4, 5)  # RETURNING ticks_evaluated after each write
    assert after["ticks_evaluated"] == 5
    assert after["ticks_known"] + after["ticks_partial"] + after["ticks_mixed"] + after["ticks_unknown"] == 5
    assert after["arousal_read_failures_today"] == 2 <= after["ticks_evaluated"]  # 1 seeded + 1 failed tick
    assert after["suppressed_by_gap"] == 4 and after["transitions_emitted"] == 2
    assert after["per_source_known_ticks"] == {**{fam: 4 for fam in EVIDENCE_FAMILIES}, LEGACY: 5}
    assert after["last_tick_at"] == t2 and after["last_status"] == "partial"
    assert after["updated_at"] >= before["updated_at"]

    # The reader sees the retired key too, and the row's freshness.
    assert loaded is not None
    assert loaded.per_source_known_ticks[LEGACY] == 5
    assert loaded.updated_at == after["updated_at"]
    assert feeling_store.serialize_daily_rollup(loaded)["per_source_known_ticks"][LEGACY] == 5

    # The Python mirror the graph tests use gives the same row as Postgres.
    base = feeling_store.deserialize_daily_rollup(before)
    mirror = feeling_store.merge_daily_rollups(
        feeling_store.merge_daily_rollups(base, _delta(failed=True, at=t1)), _delta(failed=False, at=t2))
    pg = feeling_store.deserialize_daily_rollup(after)
    assert {**feeling_store.serialize_daily_rollup(mirror), "updated_at": None} == {
        **feeling_store.serialize_daily_rollup(pg), "updated_at": None}


def test_orion_readonly_reads_every_granted_column(rollup_db):
    asyncio.run(_with_pool(rollup_db, lambda pool: feeling_store.record_daily_rollup(
        pool, _delta(failed=False, at=datetime(2026, 12, 21, 18, 0, tzinfo=timezone.utc)))))
    with psycopg.connect(_conninfo(rollup_db), autocommit=False) as conn:
        conn.execute("SET ROLE orion_readonly")
        row = conn.execute(feeling_store.LOAD_FEELING_DAILY_ROLLUP_SQL, {"day_id": DAY}).fetchone()
        assert row is not None and row[1] == 1
        conn.rollback()


def test_prune_keeps_the_first_day_row_as_the_floor(rollup_db):
    first = date(2025, 1, 1)
    old = date(2025, 6, 1)
    recent = date(2026, 12, 1)
    for d in (first, old, recent):
        _run(rollup_db, f"INSERT INTO feeling_daily_rollup (day_id, ticks_evaluated, ticks_unknown) VALUES ('{d}', 1, 1)")
    asyncio.run(_with_pool(rollup_db, lambda pool: feeling_store.record_daily_rollup(
        pool, _delta(failed=False, at=datetime(2026, 12, 21, 18, 0, tzinfo=timezone.utc)))))
    with psycopg.connect(_conninfo(rollup_db), autocommit=True) as conn:
        days = [r[0] for r in conn.execute("SELECT day_id FROM feeling_daily_rollup ORDER BY day_id")]
    # 2025-06-01 is older than 365 days before 2026-12-21: pruned. The first row stays.
    assert days == [first, recent, date.fromisoformat(DAY)]


def test_rollup_lane_failed_marker_is_one_row_a_day_and_readable(rollup_db):
    """Issue #5646: a second failed tick of the same local day must leave one Postgres row."""
    t1 = datetime(2026, 12, 21, 18, 0, tzinfo=timezone.utc)
    t2 = t1 + timedelta(minutes=2)

    async def two_writes(pool):
        first = await feeling_store.record_rollup_lane_failed(pool, DAY, t1, "rollup_write_failed")
        second = await feeling_store.record_rollup_lane_failed(pool, DAY, t2, "UndefinedTable")
        loaded = await feeling_store.load_rollup_lane_failed(pool, DAY)
        missing = await feeling_store.load_rollup_lane_failed(pool, "2026-12-22")
        return first, second, loaded, missing

    first, second, loaded, missing = asyncio.run(_with_pool(rollup_db, two_writes))
    assert first is True and second is True
    with psycopg.connect(_conninfo(rollup_db), autocommit=True) as conn:
        rows = conn.execute(
            "SELECT event_id, source_kind, day_id, payload_json FROM temporal_self_event "
            "WHERE source_kind = 'feeling_rollup_lane_failed'"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == f"feeling_rollup_lane_failed:{DAY}"
    assert rows[0][2] == DAY
    payload = rows[0][3]
    assert payload["day_id"] == DAY
    assert payload["error_class"] == "rollup_write_failed"
    assert payload["first_failed_at"] == t1.isoformat()
    assert loaded == payload
    assert missing is None


@pytest.mark.parametrize("cols, vals", [
    # status counters do not sum to ticks_evaluated
    ("ticks_evaluated, ticks_known", "2, 1"),
    # more arousal read failures than counted ticks
    ("ticks_evaluated, ticks_known, arousal_read_failures_today", "1, 1, 2"),
    # negative failure count
    ("ticks_evaluated, ticks_known, arousal_read_failures_today", "1, 1, -1"),
])
def test_checks_refuse_a_row_that_breaks_the_invariants(rollup_db, cols, vals):
    """Orion PR #5639 r3 Q3: a bad future edit fails at the write instead of storing a bad row."""
    with pytest.raises(psycopg.errors.CheckViolation):
        _run(rollup_db, f"INSERT INTO feeling_daily_rollup (day_id, {cols}) VALUES ('{DAY}', {vals})")
