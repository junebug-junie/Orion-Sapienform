"""Birth demand and archive SQL on fixture Postgres rows (Swing 5).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one).
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

SERVICE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_DIR.parents[1]
for p in (str(REPO_ROOT), str(SERVICE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

psycopg = pytest.importorskip("psycopg")
from psycopg.rows import dict_row  # noqa: E402

from app.concept_birth_dry_run import _psycopg_sql  # noqa: E402
from orion.memory.pages.birth import ARCHIVE_CANDIDATES_SQL, BIRTH_DEMAND_SQL, BIRTH_WINDOW_TOTALS_SQL  # noqa: E402

NOW = datetime.now(timezone.utc)
MEM_A = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
MEM_B = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"


def _connect():
    return psycopg.connect(DSN, row_factory=dict_row)


@pytest.fixture(autouse=True)
def _clean_tables():
    yield
    with _connect() as conn:
        _drop(conn)


def _setup(conn) -> None:
    conn.execute("DROP TABLE IF EXISTS memory_page_status, memory_page_read, memory_page_birth_dry_run, episode_memory_referent, recall_telemetry, cockpit_turn_sighting, chat_history_log, self_concept_history CASCADE")
    conn.execute(
        """
        CREATE TABLE chat_history_log (
            correlation_id text, source text, prompt text, created_at timestamptz,
            speaker text, speaker_basis text, door text
        );
        CREATE TABLE cockpit_turn_sighting (
            correlation_id text, created_at timestamptz
        );
        CREATE TABLE recall_telemetry (
            corr_id text, selected_ids jsonb, lived_status text, created_at timestamptz
        );
        CREATE TABLE episode_memory_referent (
            memory_id uuid, referent_key text, role text
        );
        CREATE TABLE self_concept_history (
            concept_id text, created_at timestamptz
        );
        """
    )
    migration = (REPO_ROOT / "services/orion-sql-db/manual_migration_memory_page_phase2_v1.sql").read_text()
    conn.execute(migration)
    conn.commit()


def _drop(conn) -> None:
    conn.execute("DROP TABLE IF EXISTS memory_page_status, memory_page_read, memory_page_birth_dry_run, episode_memory_referent, recall_telemetry, cockpit_turn_sighting, chat_history_log, self_concept_history CASCADE")
    conn.commit()


def _spoke(
    conn,
    corr: str,
    *,
    source: str = "hub_orion",
    prompt: str = "hello",
    sighting: bool = True,
    speaker: str | None = None,
    speaker_basis: str | None = None,
    door: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO chat_history_log (correlation_id, source, prompt, created_at, speaker, speaker_basis, door) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s)",
        (corr, source, prompt, NOW - timedelta(days=1), speaker, speaker_basis, door),
    )
    if sighting:
        conn.execute(
            "INSERT INTO cockpit_turn_sighting (correlation_id, created_at) VALUES (%s, %s)",
            (corr, NOW - timedelta(days=1)),
        )


def _serve(conn, corr: str, memory_id: str) -> None:
    conn.execute(
        "INSERT INTO recall_telemetry (corr_id, selected_ids, lived_status, created_at) VALUES (%s, %s::jsonb, 'ok', %s)",
        (corr, f'["episode_memory:{memory_id}"]', NOW - timedelta(days=1)),
    )


def test_three_spoke_turns_list_a_key_and_two_do_not():
    with _connect() as conn:
        _setup(conn)
        conn.execute(
            "INSERT INTO episode_memory_referent (memory_id, referent_key, role) VALUES (%s, 'concept:drag-race', 'about'), (%s, 'concept:drag-race', 'about')",
            (MEM_A, MEM_B),
        )
        for i, corr in enumerate(("spoke-1", "spoke-2", "spoke-3")):
            _spoke(conn, corr)
            _serve(conn, corr, MEM_A if i < 2 else MEM_B)
        _spoke(conn, "town-1", source="chat_quick")
        _serve(conn, "town-1", MEM_A)
        _spoke(conn, "hub-only", sighting=False)
        _serve(conn, "hub-only", MEM_A)
        conn.commit()
        rows = conn.execute(_psycopg_sql(BIRTH_DEMAND_SQL), (14,)).fetchall()
    by_key = {r["referent_key"]: r for r in rows}
    assert by_key["concept:drag-race"]["juniper_spoke_turns"] == 3
    assert by_key["concept:drag-race"]["all_hub_turns"] == 4
    assert by_key["concept:drag-race"]["distinct_memories"] == 2
    with _connect() as conn:
        totals = conn.execute(_psycopg_sql(BIRTH_WINDOW_TOTALS_SQL), (14,)).fetchone()
    assert totals["juniper_spoke_total_turns"] == 3
    assert totals["all_hub_total_turns"] == 4

    with _connect() as conn:
        _setup(conn)
        conn.execute(
            "INSERT INTO episode_memory_referent (memory_id, referent_key, role) VALUES (%s, 'concept:drag-race', 'about'), (%s, 'concept:drag-race', 'about')",
            (MEM_A, MEM_B),
        )
        for i, corr in enumerate(("spoke-1", "spoke-2")):
            _spoke(conn, corr)
            _serve(conn, corr, MEM_A if i == 0 else MEM_B)
        conn.commit()
        rows = conn.execute(_psycopg_sql(BIRTH_DEMAND_SQL), (14,)).fetchall()
    by_key = {r["referent_key"]: r for r in rows}
    assert by_key["concept:drag-race"]["juniper_spoke_turns"] == 2


def test_a_stranger_prompt_does_not_count_as_juniper_spoke():
    with _connect() as conn:
        _setup(conn)
        conn.execute(
            "INSERT INTO episode_memory_referent (memory_id, referent_key, role) VALUES (%s, 'concept:drag-race', 'about'), (%s, 'concept:drag-race', 'about')",
            (MEM_A, MEM_B),
        )
        for i, corr in enumerate(("spoke-1", "spoke-2", "spoke-3")):
            _spoke(conn, corr)
            _serve(conn, corr, MEM_A if i < 2 else MEM_B)
        _spoke(conn, "guest-1", speaker="someone")
        _serve(conn, "guest-1", MEM_A)
        _spoke(conn, "car-1", speaker_basis="assumed", door="car")
        _serve(conn, "car-1", MEM_B)
        conn.commit()
        rows = conn.execute(_psycopg_sql(BIRTH_DEMAND_SQL), (14,)).fetchall()
        totals = conn.execute(_psycopg_sql(BIRTH_WINDOW_TOTALS_SQL), (14,)).fetchone()
    by_key = {r["referent_key"]: r for r in rows}
    assert by_key["concept:drag-race"]["juniper_spoke_turns"] == 3
    assert by_key["concept:drag-race"]["all_hub_turns"] == 5
    assert totals["juniper_spoke_total_turns"] == 3
    assert totals["all_hub_total_turns"] == 5


def test_archive_counts_dig_page_turn_opens_and_ignores_list_and_know():
    old = NOW - timedelta(days=40)
    recent = NOW - timedelta(days=1)
    with _connect() as conn:
        _setup(conn)
        conn.execute(
            "INSERT INTO self_concept_history (concept_id, created_at) VALUES ('page:concept:drag-race', %s), ('page:concept:kept', %s), ('page:juniper', %s)",
            (old, old, old),
        )
        conn.execute(
            """
            INSERT INTO memory_page_read (read_id, concept_id, version, turn_id, read_at, source_kind, ref_id)
            VALUES
              (%s, 'page:concept:kept', 1, 'turn-keep', %s, 'dig.page', 'kept'),
              (%s, 'page:concept:drag-race', 1, 'turn-list', %s, 'dig.pages', 'drag-race'),
              (%s, 'page:concept:drag-race', 1, 'turn-know', %s, 'dig.know', 'drag-race')
            """,
            (str(uuid4()), recent, str(uuid4()), recent, str(uuid4()), recent),
        )
        conn.commit()
        rows = conn.execute(_psycopg_sql(ARCHIVE_CANDIDATES_SQL), (30,)).fetchall()
    ids = {r["concept_id"] for r in rows}
    assert "page:concept:drag-race" in ids
    assert "page:concept:kept" not in ids
    assert "page:juniper" not in ids
