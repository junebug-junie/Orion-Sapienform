"""orion_ladder_watch_run: routing, the migration, the read grant, and the real DDL against Postgres.

The Postgres test is skipped without ORION_TEST_PG_URI (a throwaway database: it creates and drops its own
schema). CI: .github/workflows/orion-sql-writer-tests.yml.
"""
from __future__ import annotations

import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

REPO = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(SERVICE_ROOT)]

from app.models.ladder_watch import LadderWatchRunSQL, ladder_watch_run_row  # noqa: E402
from app.settings import DEFAULT_ROUTE_MAP, Settings  # noqa: E402
from orion.schemas.ladder_watch import LadderWatchRunV1  # noqa: E402

MIGRATION = REPO / "services/orion-sql-db/manual_migration_orion_ladder_watch_run_v1.sql"
MIGRATION_V2 = REPO / "services/orion-sql-db/manual_migration_orion_ladder_watch_run_v2_run_seq_red_checks.sql"
GRANT = REPO / "scripts/sql/2026-12-24_grant_orion_readonly_orion_ladder_watch_run.sql"
T = datetime(2026, 12, 24, 21, 30, tzinfo=timezone.utc)
DSN = os.getenv("ORION_TEST_PG_URI")


def _ok(**kw):
    base = dict(checked_at=T, watch_result="green", organ_acts_verdict="ok", live_actors=31,
                organ_acts_line="organ_acts: 31 actors in grammar_acts, each filed under one organ",
                waiting=["vision.room_arrival (until 2027-01-31)"], owing=["reverie", "dream"])
    return LadderWatchRunV1(**{**base, **kw})


def test_subscribed_routed_and_insert_only():
    from app import worker

    assert "orion:record:ladder_watch_run" in Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=[]).effective_subscribe_channels
    assert DEFAULT_ROUTE_MAP["ladder.watch.run.v1"] == "LadderWatchRunSQL"
    assert Settings(SQL_WRITER_ROUTE_MAP_JSON="{}").route_map["ladder.watch.run.v1"] == "LadderWatchRunSQL"
    assert worker.MODEL_MAP["LadderWatchRunSQL"] == (LadderWatchRunSQL, LadderWatchRunV1)
    assert LadderWatchRunSQL in worker.INSERT_ONLY_MODELS
    example = (SERVICE_ROOT / ".env_example").read_text(encoding="utf-8")
    assert '"orion:record:ladder_watch_run"' in example and '"ladder.watch.run.v1":"LadderWatchRunSQL"' in example


def test_row_builder_keeps_every_field():
    run = _ok()
    row = ladder_watch_run_row(run)
    assert row["run_id"] == run.run_id and row["checked_at"] == T and row["live_actors"] == 31
    red = ladder_watch_run_row(_ok(run_seq=8, run_counter="athena:t", watch_result="red", red_checks=["skew:x.py:hub"],
                                   red_checks_total=1))
    assert (red["run_seq"], red["run_counter"], red["red_checks"], red["red_checks_total"]) == (
        8, "athena:t", ["skew:x.py:hub"], 1)
    assert row["owing"] == ["reverie", "dream"] and row["problems"] == [] and row["could_not_check"] == []
    assert set(row) == {c.name for c in LadderWatchRunSQL.__table__.columns} - {"stored_at"}
    assert set(row) == set(LadderWatchRunV1.model_fields) - {"schema_version"}


def test_migration_fits_auto_apply_and_the_grant_names_every_column():
    sql = MIGRATION.read_text(encoding="utf-8")
    assert sql.splitlines()[0] == "-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer"
    body = "\n".join(line.split("--", 1)[0] for line in sql.splitlines())
    assert "CREATE TABLE IF NOT EXISTS orion_ladder_watch_run" in body
    assert not re.search(r"\b(GRANT|DO|DROP|ALTER|SET)\b", body)
    # v1 is live: a column added to that file would never reach the live table.
    assert "run_seq" not in body and "red_checks" not in body
    v2 = MIGRATION_V2.read_text(encoding="utf-8")
    assert v2.splitlines()[0] == "-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer"
    v2_body = "\n".join(line.split("--", 1)[0] for line in v2.splitlines())
    assert re.findall(r"ADD COLUMN IF NOT EXISTS (\w+)", v2_body) == ["run_seq", "run_counter", "red_checks", "red_checks_total"]
    assert not re.search(r"\b(GRANT|DO|DROP|SET|NOT NULL|DEFAULT)\b", v2_body)
    grant = GRANT.read_text(encoding="utf-8")
    cols = re.search(r"GRANT SELECT \(([^)]*)\)\s+ON public\.orion_ladder_watch_run TO orion_readonly", grant)
    assert cols, "a whole-table grant is refused: name the columns"
    assert {c.strip() for c in cols.group(1).split(",")} == {c.name for c in LadderWatchRunSQL.__table__.columns}


@pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")
def test_the_real_ddl_stores_a_run_and_refuses_a_failed_read_that_carries_a_count():
    sqlalchemy = pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import Session

    schema = "ladder_watch_test_" + uuid4().hex[:10]
    admin = sqlalchemy.create_engine(DSN, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
    engine = sqlalchemy.create_engine(DSN, connect_args={"options": f"-csearch_path={schema}"})
    try:
        with engine.begin() as c:
            c.exec_driver_sql(MIGRATION.read_text(encoding="utf-8"))
            # A row from before v2, as on the live table.
            c.exec_driver_sql(
                "INSERT INTO orion_ladder_watch_run (run_id, checked_at, watch_result, organ_acts_verdict, "
                "organ_acts_line, live_actors) VALUES ('before-v2', now(), 'red', 'ok', 'organ_acts: 31', 31)")
            for _ in range(2):  # twice: changes nothing
                c.exec_driver_sql(MIGRATION_V2.read_text(encoding="utf-8"))
                c.exec_driver_sql(MIGRATION.read_text(encoding="utf-8"))
        with engine.connect() as c:
            old = c.exec_driver_sql("SELECT run_seq, run_counter, red_checks, red_checks_total FROM orion_ladder_watch_run").fetchall()
        assert old == [(None, None, None, None)], "an old red row says 'not recorded', never 'nothing was red'"
        with engine.begin() as c:
            c.exec_driver_sql("DELETE FROM orion_ladder_watch_run")
        ok = _ok(run_seq=7, run_counter="athena:t")
        red = _ok(run_seq=8, run_counter="athena:t", watch_result="red", red_checks=["skew:x.py:hub"], red_checks_total=1)
        blind = LadderWatchRunV1(checked_at=T, watch_result="cannot_check", organ_acts_verdict="cannot_check",
                                 organ_acts_line="organ_acts: OperationalError: permission denied",
                                 could_not_check=["organ_acts: OperationalError: permission denied"])
        with Session(engine) as s:
            s.add(LadderWatchRunSQL(**ladder_watch_run_row(ok)))
            s.add(LadderWatchRunSQL(**ladder_watch_run_row(blind)))
            s.add(LadderWatchRunSQL(**ladder_watch_run_row(red)))
            s.commit()
        with engine.connect() as c:
            seqs = c.exec_driver_sql(
                "SELECT run_seq, run_counter, red_checks, red_checks_total FROM orion_ladder_watch_run "
                "ORDER BY run_seq NULLS FIRST").fetchall()
            c.exec_driver_sql("DELETE FROM orion_ladder_watch_run WHERE run_seq = 8")
            c.commit()
        assert seqs == [(None, None, [], 0), (7, "athena:t", [], 0), (8, "athena:t", ["skew:x.py:hub"], 1)]
        with engine.connect() as c:
            rows = c.exec_driver_sql(
                "SELECT organ_acts_verdict, live_actors, owing, waiting, could_not_check, stored_at IS NOT NULL "
                "FROM orion_ladder_watch_run ORDER BY organ_acts_verdict").fetchall()
        assert rows[0] == ("cannot_check", None, [], [], ["organ_acts: OperationalError: permission denied"], True)
        assert rows[1] == ("ok", 31, ["reverie", "dream"], ["vision.room_arrival (until 2027-01-31)"], [], True)
        for bad in ({"watch_result": "fine"}, {"organ_acts_verdict": "cannot_check"}):  # the second keeps live_actors=31
            with Session(engine) as s, pytest.raises(IntegrityError):
                s.add(LadderWatchRunSQL(**{**ladder_watch_run_row(_ok()), **bad}))
                s.commit()
    finally:
        engine.dispose()
        with admin.connect() as c:
            c.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        admin.dispose()
