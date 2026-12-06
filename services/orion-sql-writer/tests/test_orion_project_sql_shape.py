"""orion_project (Swing B slice 1) shape gates."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(SERVICE_ROOT)]

from app.settings import DEFAULT_ROUTE_MAP, Settings  # noqa: E402
from app.models.orion_project import OrionProjectSQL, orion_project_row  # noqa: E402
from orion.schemas.orion_project import OrionProjectV1  # noqa: E402

MIGRATION = REPO / "services/orion-sql-db/manual_migration_orion_project_v1.sql"
CHANNELS = REPO / "orion/bus/channels.yaml"
GRANT = REPO / "scripts/sql/2026-12-05_grant_orion_readonly_orion_project.sql"


def test_subscribed_and_routed() -> None:
    stale = Settings(SQL_WRITER_SUBSCRIBE_CHANNELS=[])
    assert "orion:dig:project" in stale.effective_subscribe_channels
    assert DEFAULT_ROUTE_MAP["orion.project.v1"] == "OrionProjectSQL"
    assert Settings(SQL_WRITER_ROUTE_MAP_JSON="{}").route_map["orion.project.v1"] == "OrionProjectSQL"
    env = (REPO / "services/orion-sql-writer/.env_example").read_text(encoding="utf-8")
    assert "orion:dig:project" in env


def test_channels_catalogued() -> None:
    text = CHANNELS.read_text(encoding="utf-8")
    assert 'name: "orion:dig:project"' in text
    assert 'schema_id: "OrionProjectV1"' in text
    assert 'message_kind: "orion.project.v1"' in text
    assert "orion-sql-writer" in text


def test_migration_and_grant() -> None:
    sql = MIGRATION.read_text(encoding="utf-8")
    assert sql.splitlines()[0] == "-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer"
    assert "CREATE TABLE IF NOT EXISTS orion_project" in sql
    assert "opened_corr" in sql
    grant = GRANT.read_text(encoding="utf-8")
    assert "GRANT SELECT ON public.orion_project TO orion_readonly" in grant


def test_row_builder() -> None:
    opened = datetime(2026, 12, 5, tzinfo=timezone.utc)
    project = OrionProjectV1(
        title="Alpha", why="ship it", workdir="/mnt/orion-fcc/projects/p1",
        opened_at=opened, opened_corr="turn-1",
    )
    row = orion_project_row(project)
    assert row["project_id"].startswith("proj_") and row["status"] == "active"
    assert row["opened_corr"] == "turn-1"
    assert OrionProjectSQL.__tablename__ == "orion_project"