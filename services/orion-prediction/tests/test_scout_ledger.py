"""C1 (issue #5157): a look says only what it saw, and the ledger keeps the forecast before the read.

The Postgres half needs ORION_SCOUT_TEST_DSN, a disposable database (CI provides one). Each test drops and remakes the
ledger's tables there."""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.scouts.store import TABLES, ScoutStore
from orion.schemas.registry import resolve
from orion.schemas.scout import MODE_TEST_HIDDEN, MODE_TEST_WINDOW, NOT_READ_YET, ScoutLookV1, ScoutRegionBaselineV1

REPO = Path(__file__).resolve().parents[3]
MIGRATION = REPO / "services/orion-sql-db/manual_migration_scout_look_v1.sql"
GRANT = REPO / "scripts/sql/2026-12-16_grant_orion_readonly_scouts.sql"
NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)


def look(**kw) -> ScoutLookV1:
    base = dict(look_id="a", scout="organ", region_id="organ:reading_turn", upstream="reading_turn", forecast_json={"k": 1},
                forecast_at=NOW, status="unavailable", reason=NOT_READ_YET, reach=1.0, picked_by="explore")
    return ScoutLookV1(**{**base, **kw})


GRADED = dict(read_at=NOW, surprise_nats=0.0, raw_nats=1.0, reason=None, grading_json={"inputs": []})


def test_a_failed_read_can_never_be_stable_and_has_no_surprise():
    for bad in (dict(status="stable", reason=None), dict(status="unavailable", surprise_nats=1.0, raw_nats=1.0),
                dict(status="inconclusive", reason=None), dict(status="changed", reason=None),
                dict(status="unavailable", grading_json={"a": 1}), dict(status="unavailable", independent=False)):
        with pytest.raises(ValidationError):
            look(**bad)
    assert look(status="stable", **GRADED).independent is None
    with pytest.raises(ValidationError):
        look(status="stable", **{**GRADED, "reason": "read_failed"})
    with pytest.raises(ValidationError):
        look(status="stable", **{**GRADED, "read_at": NOW - timedelta(seconds=1)})
    with pytest.raises(ValidationError):
        look(status="changed", **{**GRADED, "grading_json": None}, independent=True)


def test_the_contract_the_table_and_the_registry_name_the_same_columns():
    sql = MIGRATION.read_text()
    for table, model in (("scout_look", ScoutLookV1), ("scout_region_baseline", ScoutRegionBaselineV1)):
        body = re.search(rf"CREATE TABLE IF NOT EXISTS {table} \((.*?)\n\);", sql, re.S).group(1)
        cols = [m for m in re.findall(r"^    ([a-z_]+) (?:text|timestamptz|jsonb|double|boolean)", body, re.M)]
        assert tuple(cols) == TABLES[table] == tuple(model.model_fields)
        assert resolve(model.__name__) is model
    grant = GRANT.read_text()
    assert f"w.window_id = '{MODE_TEST_WINDOW}'" in grant
    for col in MODE_TEST_HIDDEN:
        assert f"CASE WHEN h.hidden THEN NULL ELSE l.{col} END AS {col}" in grant


def test_a_region_either_starts_again_or_has_ended():
    for bad in ({}, {"history_from": NOW, "ended_at": NOW}):
        with pytest.raises(ValidationError):
            ScoutRegionBaselineV1(region_id="r", accepted_by="juniper", accepted_at=NOW, **bad)


# --- real Postgres ------------------------------------------------------------------------------------------------------
DSN = os.environ.get("ORION_SCOUT_TEST_DSN", "")
needs_pg = pytest.mark.skipif(not DSN, reason="ORION_SCOUT_TEST_DSN is not set")


@pytest.fixture
def db():
    import psycopg

    from app.store import PostgresStore

    with psycopg.connect(DSN, autocommit=True) as conn:
        assert conn.info.dbname != "conjourney", "never the live database"
        conn.execute("DROP SCHEMA IF EXISTS orion_scope CASCADE")
        conn.execute("DROP TABLE IF EXISTS scout_look, scout_region_baseline, experience_blind_window CASCADE")
        if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'").fetchone():
            conn.execute("CREATE ROLE orion_readonly")
        conn.execute("CREATE TABLE experience_blind_window (window_id text PRIMARY KEY, closes_at timestamptz NOT NULL)")
        for _ in range(2):   # idempotent
            conn.execute(MIGRATION.read_text())
            conn.execute(GRANT.read_text())
    s = PostgresStore(DSN)
    yield s
    s.close()


@needs_pg
def test_the_forecast_is_stored_first_and_a_finished_look_does_not_change(db):
    s = ScoutStore(db)
    s.insert_forecast(look())
    assert s.looks(NOW)[0] == look()
    with pytest.raises(ValueError):
        s.insert_forecast(look(look_id="b", status="stable", **GRADED))
    done = look(status="stable", independent=True, opened_json={"refs": ["temporal_self_event:x"], "rows": 1, "seconds": 0.1,
                             "back_at": NOW.isoformat()},
                **GRADED)
    assert s.finish(done) is True and s.looks(NOW) == [done]
    assert s.finish(look(status="changed", **GRADED)) is False and s.looks(NOW) == [done]
    (slim,) = s.region_looks(NOW)
    assert slim["seconds"] == 0.1 and slim["back_at"] == NOW and slim["calibration"] is None and not {"reach", "picked_by"} & set(slim)
    s.insert_forecast(look(look_id="c", forecast_at=NOW + timedelta(seconds=1)))
    failed = look(look_id="c", forecast_at=NOW + timedelta(seconds=1), reason="read_failed: timeout")
    assert s.finish(failed) is True and s.finish(done.model_copy(update={"look_id": "c"})) is False


@needs_pg
def test_the_newest_acceptance_of_a_region_counts(db):
    s = ScoutStore(db)
    s.accept(ScoutRegionBaselineV1(region_id="r", history_from=NOW, accepted_by="juniper", accepted_at=NOW))
    last = ScoutRegionBaselineV1(region_id="r", ended_at=NOW, accepted_by="juniper", accepted_at=NOW + timedelta(hours=1))
    s.accept(last)
    assert s.baselines() == {"r": last}


@needs_pg
def test_orion_reads_the_arm_before_the_comparison_never_during_it_and_again_after(db):
    """Before the first context-led look there is nothing to hide. While it runs, past rows are hidden too."""
    ScoutStore(db).insert_forecast(look(forecast_json={"k": 1, "coverage": True}))

    def as_orion(sql):
        with db.pool.connection() as conn, conn.transaction():
            conn.execute("SET LOCAL ROLE orion_readonly")
            return conn.execute(sql).fetchall()

    seen = "SELECT reach, picked_by, status, region_id, forecast_json FROM orion_scope.scout_look"
    open_ = [{"reach": 1.0, "picked_by": "explore", "status": "unavailable", "region_id": "organ:reading_turn",
              "forecast_json": {"k": 1, "coverage": True}}]
    assert as_orion(seen) == open_
    db._all("INSERT INTO experience_blind_window VALUES (%s, now() + interval '28 days')", (MODE_TEST_WINDOW,))
    assert as_orion(seen) == [{**open_[0], "reach": None, "picked_by": None, "forecast_json": {"k": 1}}]
    db._all("UPDATE experience_blind_window SET closes_at = now() - interval '1 second'")
    assert as_orion(seen) == open_
    with pytest.raises(Exception, match="permission denied"):
        as_orion("SELECT picked_by FROM public.scout_look")
