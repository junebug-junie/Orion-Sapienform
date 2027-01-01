"""Graduation spoke SQL on fixture Postgres rows (Swing 6).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one).
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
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

from app.wiki_graduate_dry_run import WikiGraduateDryRunner, _psycopg_sql  # noqa: E402
from app.settings import Settings  # noqa: E402
from orion.memory.pages.graduate import (  # noqa: E402
    DRY_RUN_UPSERT_SQL,
    NIGHT_SLUG,
    SPOKE_JOIN_TOTALS_SQL,
    SPOKE_TURN_IDS_SQL,
)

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


def test_unreadable_wiki_rewrite_keeps_only_the_night_row(tmp_path):
    """A restart rewrite must drop first-attempt slug rows and keep the night sentinel."""
    import asyncio
    import json
    from datetime import date

    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    migration = (
        REPO_ROOT / "services/orion-sql-db/manual_migration_wiki_graduate_dry_run_v1.sql"
    ).read_text(encoding="utf-8")
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "cats.md").write_text(
        "wiki:cats v1 turn:turn-a written:2026-12-20T00:00:00Z\nCats\nThe office cat sat on the sill.\n",
        encoding="utf-8",
    )
    opened = (NOW - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    (wiki / ".opens.jsonl").write_text(
        json.dumps({"slug": "cats", "version": 1, "turn_id": "turn-a", "opened_at": opened}) + "\n",
        encoding="utf-8",
    )

    with _connect() as conn:
        conn.execute("DROP TABLE IF EXISTS wiki_graduate_dry_run")
        conn.execute(migration)
        conn.commit()
        _setup(conn)
        _spoke(conn, "turn-a")
        conn.commit()

    async def _run(wiki_root):
        pool = AsyncConnectionPool(
            conninfo=DSN, min_size=1, max_size=2, open=False,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        )
        await pool.open()
        try:
            settings = Settings.model_construct(
                orion_wiki_graduate_apply=False,
                postgres_uri=DSN,
                emergence_projector_wiki_dir=str(wiki_root),
            )
            runner = WikiGraduateDryRunner(settings=settings, pool=pool, wiki_root=wiki_root)
            await runner.run_once(now=NOW)
        finally:
            await pool.close()

    asyncio.run(_run(wiki))
    missing = tmp_path / "no-wiki"
    asyncio.run(_run(missing))

    run_date = NOW.astimezone(ZoneInfo("America/Denver")).date()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT slug, status, wiki_unreadable FROM wiki_graduate_dry_run WHERE run_date = %s ORDER BY slug",
            (run_date,),
        ).fetchall()
        conn.execute("DROP TABLE IF EXISTS wiki_graduate_dry_run")
        _drop(conn)
        conn.commit()
    assert [r["slug"] for r in rows] == [NIGHT_SLUG]
    assert rows[0]["wiki_unreadable"] is True
    assert rows[0]["status"] == "night"
