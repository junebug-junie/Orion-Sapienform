"""The retention delete (app/grammar_truth.py) against a REAL Postgres.

``ORION_TEST_PG_URI`` must be a throwaway database: these tests DROP the table they use.

    docker run -d --rm --init --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55511:5432 postgres:15-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55511/postgres pytest tests/test_retention_delete_pg.py
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
for p in (str(SERVICE), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")

CUTOFF = datetime(2026, 12, 27, 19, 0, tzinfo=timezone.utc)
OLD, NEW = 2500, 20000


@pytest.fixture()
def pg():
    from sqlalchemy import create_engine, text

    engine = create_engine(PG)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS retention_probe"))
        conn.execute(text("CREATE TABLE retention_probe (event_id VARCHAR PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL)"))
        # Random ids, as the live tables have. n seconds before (old) or after (new) the cutoff.
        conn.execute(text(
            "INSERT INTO retention_probe SELECT md5(n::text), CAST(:c AS timestamptz) - n * interval '1 second' "
            "FROM generate_series(1, :old) n"), {"c": CUTOFF, "old": OLD})
        conn.execute(text(
            "INSERT INTO retention_probe SELECT md5('new' || n), CAST(:c AS timestamptz) + (n - 1) * interval '1 second' "
            "FROM generate_series(1, :new) n"), {"c": CUTOFF, "new": NEW})
        conn.execute(text("CREATE INDEX retention_probe_created ON retention_probe (created_at, event_id)"))
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(text("VACUUM ANALYZE retention_probe"))
    yield engine
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE retention_probe"))
    engine.dispose()


def _delete(engine, batch: int) -> int:
    from app.grammar_truth import _batch_delete_sql

    with engine.begin() as conn:
        return conn.execute(_batch_delete_sql("retention_probe", "event_id"), {"cutoff": CUTOFF, "batch_size": batch}).rowcount


def test_a_batch_takes_the_oldest_rows_and_stops_at_the_cutoff(pg) -> None:
    from sqlalchemy import text

    assert _delete(pg, 1000) == 1000
    with pg.connect() as conn:
        oldest = conn.execute(text("SELECT min(created_at) FROM retention_probe")).scalar_one()
    assert oldest == CUTOFF - timedelta(seconds=OLD - 1000)

    assert [_delete(pg, 1000) for _ in range(3)] == [1000, 500, 0]
    with pg.connect() as conn:
        left, first = conn.execute(text("SELECT count(*), min(created_at) FROM retention_probe")).one()
    assert (left, first) == (NEW, CUTOFF)  # a row exactly at the cutoff stays


def test_the_delete_never_reads_the_random_id_index(pg) -> None:
    """The live fault of 2026-12-30: one cold id-index page per row, past the statement timeout."""
    from sqlalchemy import text

    from app.grammar_truth import _batch_delete_sql

    sql = "EXPLAIN " + str(_batch_delete_sql("retention_probe", "event_id"))
    with pg.connect() as conn:
        plan = "\n".join(r[0] for r in conn.execute(text(sql), {"cutoff": CUTOFF, "batch_size": 1000}))
    assert "Tid Scan" in plan
    assert "retention_probe_pkey" not in plan
