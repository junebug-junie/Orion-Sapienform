"""The real migration and the real statements of scripts/continuer.py, against a throwaway Postgres.

    docker run -d --rm --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55511:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55511/postgres pytest tests/test_voice_continuer_pg.py

It DROPS hub_spoken_continuer, and creates the role orion_hub when it is not there.
"""
from __future__ import annotations

import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts.continuer import CONTINUER_STATUSES, SPOKEN_SURFACES, ContinuerStore

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
ROOT = Path(__file__).resolve().parents[3]
MIGRATION = ROOT / "services/orion-sql-db/manual_migration_hub_spoken_continuer_v1.sql"
HUB_ROLE_SQL = ROOT / "scripts/sql/2026-12-11_create_role_orion_hub.sql"
T0 = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def engine():
    import sqlalchemy
    engine = sqlalchemy.create_engine(PG.replace("postgresql://", "postgresql+psycopg2://", 1))
    with engine.begin() as conn:
        conn.exec_driver_sql("DROP TABLE IF EXISTS hub_spoken_continuer")
        for _ in range(2):  # the deploy may run it again
            conn.exec_driver_sql(MIGRATION.read_text())
    yield engine
    engine.dispose()


def _row(**over):
    return {"continuer_id": "continuer-1", "correlation_id": "c1", "session_id": "s1", "surface": "hub_desktop",
            "speech_ended_at": T0, "heard_at": T0 + timedelta(seconds=1), "sent_at": T0 + timedelta(seconds=1),
            "status": "sent", "reason": None, "line_key": "heard_you", "audio_ms": 800, **over}


def test_rows_and_the_report(engine, caplog):
    store = ContinuerStore(engine_getter=lambda: engine)
    store.insert(**_row())
    store.outcome("continuer-1", status="played", reason=None, played_at=T0 + timedelta(seconds=1.5))
    store.outcome("continuer-1", status="failed", reason="late_second_report", played_at=None)
    for i, surface in enumerate(SPOKEN_SURFACES):
        store.insert(**_row(continuer_id=f"s{i}", surface=surface))
    for i, status in enumerate(CONTINUER_STATUSES):
        store.insert(**_row(continuer_id=f"t{i}", surface="car", status=status, reason="voice_busy"))
    store._thread.shutdown(wait=True)
    assert "continuer_store_failed" not in caplog.text, "every surface and status in the code is one the table takes"
    with engine.connect() as conn:
        first = conn.exec_driver_sql(
            "select kind, status, extract(epoch from played_at - speech_ended_at) from hub_spoken_continuer "
            "where continuer_id = 'continuer-1'").one()
        assert conn.exec_driver_sql("select count(*) from hub_spoken_continuer").scalar() == 1 + len(SPOKEN_SURFACES) + len(CONTINUER_STATUSES)
        assert (first[0], first[1], float(first[2])) == ("continuer", "played", 1.5)
        sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
        import report_time_to_first_sound as report
        desk = next(r for r in report.read(conn, days=36500) if r["surface"] == "hub_desktop")
        assert (desk["spoken"], desk["played"], desk["within_2s"]) == (2, 1, 1) and float(desk["median_sec"]) == 1.5


def test_hub_can_write_it_with_its_own_login(engine, caplog):
    """Hub logs in as orion_hub, not as the owner. Its grant is the one line of its role file about this table."""
    import sqlalchemy
    grants = re.findall(r"^GRANT .* ON public\.hub_spoken_continuer TO orion_hub;$", HUB_ROLE_SQL.read_text(), re.M)
    assert len(grants) == 1, "without it every spoken message is one warning line and no row"
    with engine.begin() as conn:
        conn.exec_driver_sql("DO $$ BEGIN CREATE ROLE orion_hub; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
        conn.exec_driver_sql(grants[0])
    as_hub = sqlalchemy.create_engine(engine.url, connect_args={"options": "-c role=orion_hub"})
    try:
        store = ContinuerStore(engine_getter=lambda: as_hub)
        store.insert(**_row())
        store.outcome("continuer-1", status="played", reason=None, played_at=T0 + timedelta(seconds=1.5))
        store._thread.shutdown(wait=True)
        assert "continuer_store_failed" not in caplog.text
        with as_hub.connect() as conn:
            assert conn.exec_driver_sql("select current_user").scalar() == "orion_hub"
            assert conn.exec_driver_sql("select status from hub_spoken_continuer").scalars().all() == ["played"]
        with pytest.raises(sqlalchemy.exc.ProgrammingError, match="permission denied"), as_hub.begin() as conn:
            conn.exec_driver_sql("delete from hub_spoken_continuer")
    finally:
        as_hub.dispose()
