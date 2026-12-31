"""The contest row's "newest wins" upsert on real Postgres (issue #5004).

The SQLite test cannot show how ``timestamptz`` and ``jsonb`` behave. Runs only when
SUBSTRATE_RUNTIME_TEST_POSTGRES_URI names a throwaway database; CI always sets it. The
table comes from the migration file and lives in its own schema, dropped afterwards.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text

REPO_ROOT = Path(__file__).resolve().parents[3]
SUBSTRATE_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT, SUBSTRATE_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from app.store import BiometricsSubstrateStore
from orion.schemas.attention_frame import AttentionBroadcastProjectionV1, AttentionFrameV1

URI = os.environ.get("SUBSTRATE_RUNTIME_TEST_POSTGRES_URI", "")
MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_attention_broadcast_v1.sql"

pytestmark = pytest.mark.skipif(not URI, reason="SUBSTRATE_RUNTIME_TEST_POSTGRES_URI is not set")


@pytest.fixture
def store():
    schema = f"contest_upsert_{uuid4().hex[:8]}"
    admin = create_engine(URI)
    with admin.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    try:
        scoped = BiometricsSubstrateStore(f"{URI}?options=-csearch_path%3D{schema}")
        with scoped._engine.begin() as conn:
            conn.exec_driver_sql(MIGRATION.read_text())
        yield scoped
        scoped._engine.dispose()
    finally:
        with admin.begin() as conn:
            conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        admin.dispose()


def _projection(label: str, at: datetime) -> AttentionBroadcastProjectionV1:
    return AttentionBroadcastProjectionV1(
        generated_at=at, frame=AttentionFrameV1(), selected_description=label
    )


def test_the_newest_contest_row_wins(store, caplog):
    now = datetime(2026, 12, 15, 6, 0, tzinfo=timezone.utc)

    def save(label: str, at: datetime) -> tuple[bool, str]:
        stored = store.save_attention_broadcast(_projection(label, at))
        return stored, store.load_attention_broadcast().selected_description

    assert save("first", now) == (True, "first")
    assert save("same moment", now) == (True, "same moment")
    assert save("newer", now + timedelta(seconds=30)) == (True, "newer")
    assert "older_write_skipped" not in caplog.text
    assert save("late", now + timedelta(seconds=10)) == (False, "newer")
    assert "substrate_projection_older_write_skipped" in caplog.text
    # 05:00 at UTC-2 is 07:00 UTC: later than "newer", although the clock reads earlier.
    # Text order would get this wrong; timestamptz must not.
    other_zone = datetime(2026, 12, 15, 5, 0, tzinfo=timezone(timedelta(hours=-2)))
    assert save("another time zone", other_zone) == (True, "another time zone")
