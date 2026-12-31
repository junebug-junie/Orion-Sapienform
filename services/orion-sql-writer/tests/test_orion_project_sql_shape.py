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
    assert "orion:dig:project_idea" in stale.effective_subscribe_channels
    assert "orion:dig:project_choice" in stale.effective_subscribe_channels
    assert DEFAULT_ROUTE_MAP["orion.project.v1"] == "OrionProjectSQL"
    assert DEFAULT_ROUTE_MAP["orion.project_idea.v1"] == "OrionProjectIdeaSQL"
    assert DEFAULT_ROUTE_MAP["orion.project_choice.v1"] == "OrionProjectChoiceSQL"
    assert Settings(SQL_WRITER_ROUTE_MAP_JSON="{}").route_map["orion.project.v1"] == "OrionProjectSQL"
    env = (REPO / "services/orion-sql-writer/.env_example").read_text(encoding="utf-8")
    assert "orion:dig:project" in env
    assert "orion:dig:project_idea" in env
    assert "orion:dig:project_choice" in env


def test_channels_catalogued() -> None:
    text = CHANNELS.read_text(encoding="utf-8")
    assert 'name: "orion:dig:project"' in text
    assert 'name: "orion:dig:project_idea"' in text
    assert 'name: "orion:dig:project_choice"' in text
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
    assert "active_slot" in {c.name for c in OrionProjectSQL.__table__.columns}


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _Sess:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def execute(self, stmt, params=None):
        self.calls.append(str(stmt))
        rows = self.script.pop(0) if self.script else []
        return _Result(rows)


def test_prepare_assigns_a_free_slot_and_clears_on_close():
    from orion.dig.project import ACTIVE_SLOT_LOCK as DIG_LOCK
    from app.models.orion_project import ACTIVE_SLOT_LOCK, ProjectSlotFull, prepare_project_write

    assert ACTIVE_SLOT_LOCK == DIG_LOCK
    closed = prepare_project_write(_Sess([]), {"status": "closed", "project_id": "proj_a"})
    assert closed["active_slot"] is None
    kept_link = prepare_project_write(
        _Sess([[("idea_aaaaaaaaaaaa", "done: finished", "turn-9", "step-1", "want_aaaaaaaaaaaa")]]),
        {"status": "closed", "project_id": "proj_a", "last_step_corr": ""})
    assert kept_link["idea_id"] == "idea_aaaaaaaaaaaa"
    assert kept_link["close_note"] == "done: finished"
    assert kept_link["close_corr"] == "turn-9"
    assert kept_link["last_step_corr"] == "step-1"
    assert kept_link["from_want_id"] == "want_aaaaaaaaaaaa"  # a close that does not name the want keeps it

    # Script order: stored links, lock, existing row, used slots, active count.
    fresh = _Sess([[], [], [], [], [(0,)]])
    row = prepare_project_write(fresh, {"status": "active", "project_id": "proj_new"})
    assert row["active_slot"] == 1
    assert any("pg_advisory_xact_lock" in sql for sql in fresh.calls)

    kept = _Sess([[], [], [("active", 2)]])
    again = prepare_project_write(kept, {"status": "active", "project_id": "proj_old"})
    assert again["active_slot"] == 2

    full = _Sess([[], [], [], [(1,), (2,), (3,)], [(3,)]])
    try:
        prepare_project_write(full, {"status": "active", "project_id": "proj_fourth"})
    except ProjectSlotFull:
        pass
    else:
        raise AssertionError("a fourth active project must be refused")


def test_a_redelivered_idea_keeps_a_later_start():
    from app.models.orion_project_shelf import prepare_idea_write

    stored = [("proj_aaaaaaaaaaaa", "turn-9", "turn-8", "read the map", "drawn", "lost", "no")]
    wiped = {
        "idea_id": "idea_aaaaaaaaaaaa", "title": "Ridge", "why": "because",
        "started_project_id": None, "started_corr": None, "card_corr": None,
        "first_step": "", "done_when": "", "stop_when": "", "needs_hecate": "",
    }
    kept = prepare_idea_write(_Sess([stored]), wiped)
    assert kept["started_project_id"] == "proj_aaaaaaaaaaaa"
    assert kept["started_corr"] == "turn-9" and kept["card_corr"] == "turn-8"
    assert kept["first_step"] == "read the map"
    fresh = prepare_idea_write(_Sess([[]]), dict(wiped))
    assert fresh["started_project_id"] is None and fresh["first_step"] == ""