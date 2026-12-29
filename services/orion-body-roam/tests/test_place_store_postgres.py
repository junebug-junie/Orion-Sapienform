"""The place store and the speed-table fit on real Postgres, logged in as the service's own role.

The tables come from the real migration file and the grants from the real role file, so a missing grant fails here
and not at deploy. Opt-in: set BODY_ROAM_TEST_ADMIN_DSN to a superuser URL of a DISPOSABLE database (this test makes
the tables in public and the role orion_body_roam there, and drops both at the end).
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ADMIN = os.getenv("BODY_ROAM_TEST_ADMIN_DSN")
pytestmark = pytest.mark.skipif(not ADMIN, reason="disposable BODY_ROAM_TEST_ADMIN_DSN required")

REPO = Path(__file__).resolve().parents[3]
MIGRATION = REPO / "services/orion-sql-db/manual_migration_body_roam_v1.sql"
ROLLBACK = REPO / "services/orion-sql-db/manual_migration_body_roam_v1_rollback.sql"
ROLE_FILE = REPO / "scripts/sql/2026-12-11_create_role_orion_body_roam.sql"
T0 = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
PASSWORD = "test-only"


def _statements(path: Path) -> list[str]:
    body = "\n".join(line for line in path.read_text().splitlines() if not line.strip().startswith("--"))
    return [s for s in body.split(";") if s.strip()]


def _grants() -> list[str]:
    """The plain GRANT lines of the role file (its CREATE ROLE block needs psql variables)."""
    return [line.strip() for line in ROLE_FILE.read_text().splitlines() if line.strip().startswith("GRANT ")]


@pytest.fixture
def role_dsn():
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    admin = create_engine(ADMIN)
    db = make_url(ADMIN).database
    with admin.begin() as conn:
        for stmt in _statements(MIGRATION):
            conn.execute(text(stmt))
        conn.execute(text(f"CREATE ROLE orion_body_roam LOGIN PASSWORD '{PASSWORD}'"))
        for grant in _grants():
            conn.execute(text(re.sub(r"ON DATABASE \S+", f'ON DATABASE "{db}"', grant)))
    try:
        yield make_url(ADMIN).set(username="orion_body_roam", password=PASSWORD).render_as_string(hide_password=False), admin
    finally:
        with admin.begin() as conn:
            for stmt in _statements(ROLLBACK):
                conn.execute(text(stmt))
            conn.execute(text("DROP OWNED BY orion_body_roam"))
            conn.execute(text("DROP ROLE orion_body_roam"))
        admin.dispose()


def test_the_role_file_grants_what_the_service_does(role_dsn):
    from sqlalchemy import text

    from app.place_store import PlaceStore
    from orion.embodiment.roam.places import PlaceMemory

    dsn, admin = role_dsn
    assert _grants(), "the role file has no GRANT lines"
    store = PlaceStore(dsn)
    store.connect()
    assert store.available, store.why_down
    assert store.load_places() == []

    # A place is saved, seen again, and comes back after a restart.
    memory = PlaceMemory(threshold=0.25)
    first = memory.observe([1.0, 0.0, 0.0], model="siglip-test", at=T0, caption="a hallway", look_sha256="ab" * 32)
    store.save_place(first.place)
    again = memory.observe([0.99, 0.05, 0.0], model="siglip-test", at=T0 + timedelta(seconds=3), caption="the hallway",
                           look_sha256="cd" * 32)
    assert again.place.place_id == first.place.place_id and not again.is_new
    store.save_place(again.place)
    other = memory.observe([0.0, 1.0, 0.0], model="siglip-test", at=T0 + timedelta(seconds=6), look_sha256="ef" * 32)
    store.save_place(other.place)
    loaded = {p.place_id: p for p in PlaceStore_reload(dsn)}
    assert set(loaded) == {first.place.place_id, other.place.place_id}
    assert loaded[first.place.place_id].visits == 2 and loaded[first.place.place_id].first_seen_at == T0
    assert PlaceMemory(loaded.values(), threshold=0.25).novelty([1.0, 0.0, 0.0], "siglip-test") < 0.01

    # The fit reads the stored segments and stores one table. sql-writer wrote the segment (here: the admin).
    with admin.begin() as conn:
        conn.execute(text(
            "INSERT INTO embodied_roam_segment (segment_id, roam_id, lease_id, seq_no, started_by, intent, started_at,"
            " ended_at, speed_ceiling, trace, events, driven_share, shift_px_total)"
            " VALUES ('s1', 'r1', 'window:juniper:1', 0, 'juniper', 'look around', :a, :b, 180, CAST(:t AS jsonb),"
            " '[]'::jsonb, 1.0, 24.0)"),
            {"a": T0, "b": T0 + timedelta(seconds=8),
             "t": json.dumps([[t * 1000, 150, 150, 80, 30, 1] for t in range(9)])})
    table = store.learn()
    assert "129-160" in table and "3.00" in table  # the speed bin of the one segment, 3 px of shift a second
    with admin.connect() as conn:
        rows = conn.execute(text("SELECT fitted_by, segments, samples, bins FROM body_roam_motion_model")).mappings().all()
    assert len(rows) == 1 and rows[0]["fitted_by"] == "orion-body-roam" and rows[0]["segments"] == 1
    assert rows[0]["samples"] > 0 and rows[0]["bins"]

    # What the role may NOT do: write the tables sql-writer owns.
    from sqlalchemy.exc import ProgrammingError

    with pytest.raises(ProgrammingError, match="permission denied"):
        with store.engine.begin() as conn:
            conn.execute(text("DELETE FROM embodied_roam_segment"))
    store.close()


def PlaceStore_reload(dsn: str):
    from app.place_store import PlaceStore

    fresh = PlaceStore(dsn)
    fresh.connect()
    try:
        return fresh.load_places()
    finally:
        fresh.close()


def test_an_unreachable_database_is_said_and_does_not_raise():
    from app.place_store import PlaceStore

    store = PlaceStore("postgresql://nobody:x@127.0.0.1:1/none")
    store.connect()
    assert not store.available and store.why_down
    empty = PlaceStore("")
    empty.connect()
    assert not empty.available and "BODY_ROAM_PG_DSN" in empty.why_down
