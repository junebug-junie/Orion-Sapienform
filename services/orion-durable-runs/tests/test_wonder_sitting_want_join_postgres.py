"""A wonder sitting's chronology made_want is true only when the want row exists.

Live 2026-12-31: sitting wonder-20261231T212248 stamped made_want_id, orion_want_event stayed empty,
and the stored chronology still said made_want true. The source query must join the ledger.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema.
"""
from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

FINISHED = datetime(2026, 12, 31, 21, 31, 23, tzinfo=timezone.utc)
LO = FINISHED - timedelta(minutes=5)
HI = FINISHED + timedelta(minutes=5)


def test_made_want_is_false_when_the_stamp_has_no_want_row():
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    from app.temporal_self_sources import QUERIES

    sql = next(q.sql for q in QUERIES if q.kind == "wonder_sitting")

    async def go():
        schema = "ts_wonder_want_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                    "options": f"-c search_path={schema}"}) as pool:
                async with pool.connection() as conn:
                    await conn.execute(
                        "CREATE TABLE wonder_sitting ("
                        "sitting_id text PRIMARY KEY, kind text, thread_id text, queued_at timestamptz, "
                        "finished_at timestamptz, outcome text, asked_id text, made_want_id text, made_concern_id text)"
                    )
                    await conn.execute(
                        "CREATE TABLE orion_want_event (want_id text, words text, because text)"
                    )
                    await conn.execute(
                        "INSERT INTO wonder_sitting VALUES ("
                        "'wonder-stale', 'take_a_stand', 'becoming', %s, %s, 'stand', NULL, 'want_missing', NULL)",
                        (FINISHED, FINISHED),
                    )
                    stale = await conn.execute(sql, {"lo": LO, "hi": HI})
                    stale_row = await stale.fetchone()
                    await conn.execute(
                        "INSERT INTO orion_want_event VALUES ('want_missing', 'kept', 'because')"
                    )
                    landed = await conn.execute(sql, {"lo": LO, "hi": HI})
                    landed_row = await landed.fetchone()
            return stale_row, landed_row
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')

    stale_row, landed_row = asyncio.run(go())
    assert stale_row["made_want"] is False
    assert landed_row["made_want"] is True
