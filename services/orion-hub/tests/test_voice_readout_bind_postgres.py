"""Real asyncpg bind smoke for voice READOUT_SQL (PR #4622 / issue #4633).

Skips without ORION_TEST_PG_URI. CI runs it from voice-mirror-tests.yml against a
throwaway local Postgres. Asserts:

1. The table uses ``timestamp without time zone`` (live column contract).
2. Naive-UTC binds through ``read_voice_readout`` succeed.
3. Aware binds against that column raise DataError (the bug this PR fixes).
4. READOUT_SQL has no ``::timestamp`` cast (so a future timestamptz migration
   fails loud instead of shifting the window via session TimeZone).
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")

NOW = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)
LONG = ("That is a choice, not a rule. " * 10).strip()


@pytest.mark.asyncio
async def test_readout_sql_binds_naive_utc_against_timestamp_without_tz() -> None:
    asyncpg = pytest.importorskip("asyncpg")
    from scripts.voice_readout import READOUT_SQL, read_voice_readout

    # Bind sites only — comments may mention the cast by name.
    assert ">= $1::timestamp" not in READOUT_SQL
    assert "< $2::timestamp" not in READOUT_SQL
    assert "created_at >= $1 AND h.created_at < $2" in READOUT_SQL

    schema = "voice_readout_bind_" + uuid4().hex[:10]
    admin = await asyncpg.connect(DSN)
    await admin.execute(f'CREATE SCHEMA "{schema}"')
    try:
        pool = await asyncpg.create_pool(
            DSN, min_size=1, max_size=2, server_settings={"search_path": schema}
        )
        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    CREATE TABLE chat_history_log (
                      correlation_id text,
                      reply_turn_id text,
                      response text,
                      source text,
                      created_at timestamp without time zone
                    )
                    """
                )
                await conn.execute(
                    """
                    CREATE TABLE cockpit_turn_sighting (
                      correlation_id text,
                      seq int,
                      stage text,
                      raw jsonb
                    )
                    """
                )
                typ = await conn.fetchval(
                    """
                    SELECT data_type FROM information_schema.columns
                    WHERE table_schema = current_schema()
                      AND table_name = 'chat_history_log'
                      AND column_name = 'created_at'
                    """
                )
                assert typ == "timestamp without time zone"

                # Window is [now-28d, now); land the row inside it.
                await conn.execute(
                    """
                    INSERT INTO chat_history_log (correlation_id, response, source, created_at)
                    VALUES ('c1', $1, 'hub_orion', $2)
                    """,
                    LONG,
                    (NOW - timedelta(hours=1)).replace(tzinfo=None),
                )
                await conn.execute(
                    """
                    INSERT INTO cockpit_turn_sighting (correlation_id, seq, stage, raw)
                    VALUES ('c1', 1, 'finalize', '{"fcc_served_model":"flash"}'::jsonb)
                    """
                )

                # Aware bind against without-tz: the pre-fix failure mode.
                with pytest.raises(asyncpg.DataError):
                    await conn.fetch(READOUT_SQL, NOW - timedelta(days=28), NOW)

            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    READOUT_SQL,
                    (NOW - timedelta(days=28)).replace(tzinfo=None),
                    NOW.replace(tzinfo=None),
                )
            assert len(rows) == 1, rows
            assert rows[0]["served_model"] == "flash"

            readout = await read_voice_readout(
                pool,
                now=NOW,
                shown_habits=["contrast_not"],
                choices={},
                arm="self_inquiry",
            )
            assert readout.error is None, readout.error
            assert readout.rates is not None and readout.rates["n"] == 1
            assert readout.model == "flash"
        finally:
            await pool.close()
    finally:
        await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
        await admin.close()
