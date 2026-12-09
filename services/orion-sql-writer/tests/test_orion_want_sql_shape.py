"""orion_want_event (issue #4693) shape gates: routed, subscribed, migrated, granted, insert-only."""
from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(SERVICE_ROOT)]

from app.settings import DEFAULT_ROUTE_MAP, Settings  # noqa: E402
from app.models.orion_want import OrionWantEventSQL, orion_want_event_row  # noqa: E402
from orion.schemas.orion_want import OrionWantEventV1  # noqa: E402

MIGRATION = REPO / "services/orion-sql-db/manual_migration_orion_want_v1.sql"
GRANT = REPO / "scripts/sql/2026-12-09_grant_orion_readonly_orion_want_event.sql"


def _worker():
    spec = importlib.util.spec_from_file_location("sql_writer_worker_want_tests", SERVICE_ROOT / "app" / "worker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_subscribed_and_routed_even_with_a_stale_env():
    stale = Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=[])
    assert "orion:dig:want" in stale.effective_subscribe_channels
    assert DEFAULT_ROUTE_MAP["orion.want.v1"] == "OrionWantEventSQL"
    assert Settings(SQL_WRITER_ROUTE_MAP_JSON="{}").route_map["orion.want.v1"] == "OrionWantEventSQL"
    assert "orion:dig:want" in (SERVICE_ROOT / ".env_example").read_text(encoding="utf-8")


def test_insert_only_and_mapped_to_the_schema():
    w = _worker()
    assert OrionWantEventSQL in w.INSERT_ONLY_MODELS
    assert w.MODEL_MAP["OrionWantEventSQL"] == (OrionWantEventSQL, OrionWantEventV1)


def test_migration_matches_the_model_and_fits_the_allowlist():
    sql = MIGRATION.read_text(encoding="utf-8")
    assert sql.splitlines()[0] == "-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub"
    assert "CREATE TABLE IF NOT EXISTS orion_want_event" in sql
    # The post-pull applier's own rule (scripts/apply_post_pull_migrations.py): auto-applied, never by hand.
    from orion import sql_migration_drift as drift

    assert drift.auto_apply_refusals(sql, set()) == []
    rb = drift.parse_required_by(sql)
    assert rb is not None and not rb.errors
    for col in OrionWantEventSQL.__table__.columns:
        assert col.name in sql
    assert "GRANT SELECT ON public.orion_want_event TO orion_readonly" in GRANT.read_text(encoding="utf-8")


def test_row_keeps_orions_words_exactly():
    ev = OrionWantEventV1(want_id="want_0123456789ab", action="spoke", words="  build the senses tool\n",
                          because="you said so", status="active", at=datetime(2026, 12, 9, tzinfo=timezone.utc),
                          turn_corr="turn-1")
    row = orion_want_event_row(ev)
    assert row["words"] == "  build the senses tool\n" and row["turn_corr"] == "turn-1"
    # stored_at is Postgres's clock at insert (server default): the writer never sends it, so a turn's clock
    # cannot decide which of two raced writes is the head (Orion review round 1, question 4).
    assert set(row) == {c.name for c in OrionWantEventSQL.__table__.columns} - {"stored_at"}
    assert OrionWantEventSQL.__table__.c.stored_at.server_default is not None
    # Per row: clock_timestamp(), not now() (the transaction's start). test_orion_want_pg.py runs the real default.
    assert "stored_at            timestamptz NOT NULL DEFAULT clock_timestamp()" in MIGRATION.read_text(encoding="utf-8")
    assert "clock_timestamp()" in str(OrionWantEventSQL.__table__.c.stored_at.server_default.arg)
    assert row["also_supersedes"] == []
