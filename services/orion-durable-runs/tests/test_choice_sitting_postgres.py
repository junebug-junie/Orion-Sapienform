"""choice_sitting's read on real Postgres (issue #5348): the live table's own migration, one event per sitting.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO_ROOT), str(Path(__file__).resolve().parents[1])]
DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

LO = datetime(2026, 12, 24, tzinfo=timezone.utc)
MID, HI = LO + timedelta(hours=1), LO + timedelta(hours=2)
MIN = timedelta(minutes=1)
# (choice_id, lane, chosen at, stored at, picks in the decision, correlation id, declined)
ROWS = [
    ("reading:reading:s1:a", "reading", LO + MIN, LO + 5 * MIN, 2, "turn-1", False),
    ("reading:reading:s1:b", "reading", LO + MIN, LO + 5 * MIN, 2, "turn-1", False),
    # one sitting cut by the window's edge: whole, once, in the window its last row lands in
    ("reading:reading:s2:a", "reading", LO + 50 * MIN, MID - MIN, 2, "turn-2", False),
    ("reading:reading:s2:b", "reading", LO + 50 * MIN, MID + MIN, 2, "turn-2", False),
    # announced two picks, stored one: offered ten minutes later, here in the next window
    ("reading:reading:s3:a", "reading", LO + 50 * MIN, MID - 2 * MIN, 2, "turn-3", False),
    ("reading:reading:s4:none", "reading", LO + 2 * MIN, LO + 6 * MIN, 1, "turn-4", True),
    # chosen hours before it was stored; prior ids hold colons
    ("curiosity:run1:self:x:y", "curiosity", LO - 5 * 60 * MIN, LO + 9 * MIN, 2, None, False),
    ("curiosity:run1:self:z", "curiosity", LO - 5 * 60 * MIN, LO + 9 * MIN, 2, None, False),
    ("outreach:w1", "outreach", LO + 3 * MIN, LO + 4 * MIN, 1, "turn-5", False),
    # the same seed read again: its own sitting
    ("reading:reading:s1:c", "reading", LO + 20 * MIN, LO + 21 * MIN, 1, "turn-6", False),
    ("prime:t1", "prime", LO + 3 * MIN, LO + 4 * MIN, 1, None, False),
]


def test_one_event_per_sitting_across_a_window_edge():
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    from app.temporal_self_sources import SourceReader

    ddl = (REPO_ROOT / "services/orion-sql-db/manual_migration_personality_choice_v1.sql").read_text()
    ddl = ddl[ddl.index("CREATE TABLE IF NOT EXISTS personality_choice"):ddl.index("ALTER TABLE personality_disposition")]

    async def go():
        schema = f"choice_sitting_{os.getpid()}"
        async with await AsyncConnection.connect(DSN, autocommit=True) as admin:
            await admin.execute(f'CREATE SCHEMA "{schema}"')
            try:
                async with AsyncConnectionPool(DSN, min_size=1, max_size=1, open=False, kwargs={
                        "autocommit": True, "row_factory": dict_row, "options": f"-c search_path={schema}"}) as pool:
                    async with pool.connection() as conn:
                        await conn.execute(ddl, prepare=False)
                        for cid, lane, at, stored, n, corr, declined in ROWS:
                            await conn.execute(
                                "INSERT INTO personality_choice (choice_id, lane, occurred_at, created_at, picks_in_decision,"
                                " correlation_id, declined_all, chosen, alternatives, written_by, situation)"
                                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, 'bus', %s::jsonb)",
                                (cid, lane, at, stored, n, corr, declined, None if declined else json.dumps({"key": cid, "text": cid[-1]}),
                                 json.dumps([{"key": "k", "text": "other"}] * 3), json.dumps({"curiosity_arm": "SECRET"})))
                    reader = SourceReader(pool, "America/Denver")
                    return [(await reader.read(a, b, ticks=False, kinds=["choice_sitting"]))[1] for a, b in ((LO, MID), (MID, HI))]
            finally:
                await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')

    first, second = asyncio.run(go())
    sitting = lambda e: e.source_ref.rsplit(":t", 1)[0]  # noqa: E731
    assert sorted(map(sitting, first)) == ["curiosity:run1", "outreach:w1", "reading:reading:s1", "reading:reading:s1", "reading:reading:s4"]
    assert sorted(map(sitting, second)) == ["reading:reading:s2", "reading:reading:s3"]
    assert len({e.event_id for e in first + second}) == 7
    by = {sitting(e): e for e in sorted(first + second, key=lambda e: e.occurred_at, reverse=True)}  # the earlier s1 wins
    assert by["reading:reading:s1"].label == "chose 2 links to read next, passed on 3: a; b"
    assert by["reading:reading:s1"].correlation_id == "turn-1" and by["outreach:w1"].correlation_id == "turn-5"
    assert by["reading:reading:s2"].payload["choice_ids"] == ["reading:reading:s2:a", "reading:reading:s2:b"]
    assert by["curiosity:run1"].payload["choice_ids"] == ["curiosity:run1:self:x:y", "curiosity:run1:self:z"]
    assert by["reading:reading:s4"].verdict == "declined_all"
    assert "SECRET" not in "".join(e.model_dump_json() for e in by.values())
