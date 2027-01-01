"""Graduation spoke SQL on fixture Postgres rows (Swing 6).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one).
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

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

from app.wiki_graduate_dry_run import _psycopg_sql  # noqa: E402
from orion.memory.pages.graduate import SPOKE_JOIN_TOTALS_SQL, SPOKE_TURN_IDS_SQL  # noqa: E402

NOW = datetime.now(timezone.utc)


def _connect():
    return psycopg.connect(DSN, row_factory=dict_row)


def _setup(conn) -> None:
    conn.execute("DROP TABLE IF EXISTS cockpit_turn_sighting, chat_history_log CASCADE")
    conn.execute(
        """
        CREATE TABLE chat_history_log (
            correlation_id text, reply_turn_id text, source text, prompt text, created_at timestamptz,
            speaker text, speaker_basis text, door text
        );
        CREATE TABLE cockpit_turn_sighting (
            correlation_id text, created_at timestamptz
        );
        """
    )
    conn.commit()


def _drop(conn) -> None:
    conn.execute("DROP TABLE IF EXISTS cockpit_turn_sighting, chat_history_log CASCADE")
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
    reply_turn_id: str | None = None,
    sighting_id: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO chat_history_log (correlation_id, reply_turn_id, source, prompt, created_at, speaker, speaker_basis, door) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
        (corr, reply_turn_id, source, prompt, NOW - timedelta(days=1), speaker, speaker_basis, door),
    )
    if sighting:
        conn.execute(
            "INSERT INTO cockpit_turn_sighting (correlation_id, created_at) VALUES (%s, %s)",
            (sighting_id or reply_turn_id or corr, NOW - timedelta(days=1)),
        )


def test_spoke_sql_keeps_juniper_and_drops_a_stranger():
    with _connect() as conn:
        _setup(conn)
        for corr in ("spoke-1", "spoke-2", "spoke-3"):
            _spoke(conn, corr)
        _spoke(conn, "town-1", source="chat_quick")
        _spoke(conn, "hub-only", sighting=False)
        _spoke(conn, "guest-1", speaker="someone")
        _spoke(conn, "car-1", speaker_basis="assumed", door="car")
        conn.commit()
        ids = {
            r["spoke_turn_id"]
            for r in conn.execute(_psycopg_sql(SPOKE_TURN_IDS_SQL), (14,)).fetchall()
        }
        totals = conn.execute(_psycopg_sql(SPOKE_JOIN_TOTALS_SQL), (14,)).fetchone()
        _drop(conn)
    assert ids == {"spoke-1", "spoke-2", "spoke-3"}
    assert totals["joined"] == 3
    assert totals["hub_orion_with_prompt"] == 4


def test_spoke_sql_counts_an_open_id_stored_as_reply_turn_id():
    """Wiki opens store the motor turn id. Live, that id is chat.reply_turn_id, not chat.correlation_id."""
    with _connect() as conn:
        _setup(conn)
        _spoke(conn, "chat-1", reply_turn_id="motor-1", sighting_id="motor-1")
        conn.commit()
        ids = {
            r["spoke_turn_id"]
            for r in conn.execute(_psycopg_sql(SPOKE_TURN_IDS_SQL), (14,)).fetchall()
        }
        totals = conn.execute(_psycopg_sql(SPOKE_JOIN_TOTALS_SQL), (14,)).fetchone()
        _drop(conn)
    assert ids == {"chat-1", "motor-1"}
    assert totals["joined"] == 1
    assert totals["hub_orion_with_prompt"] == 1
