"""Act consequence bets Patch 2 (#3953) on real Postgres: the goal_episode read runs its SQL against the real
field_goal_episode table (both migration files), and only verdicts written inside the window come back, each
through its adapter.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

TZ = "America/Denver"
MIGRATIONS = [REPO_ROOT / "services/orion-sql-db/manual_migration_field_goal_episode_v1.sql",
              REPO_ROOT / "services/orion-sql-db/manual_migration_field_goal_episode_verdict_v1.sql"]
LO = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
HI = LO + timedelta(hours=12)


def with_db(fn):
    from uuid import uuid4

    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    async def go():
        schema = "ts_goal_episode_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                    "options": f"-c search_path={schema}"}) as pool:
                async with pool.connection() as conn:
                    for path in MIGRATIONS:
                        for stmt in re.sub(r"--[^\n]*", "", path.read_text()).split(";"):
                            if stmt.strip():
                                await conn.execute(stmt, prepare=False)
                await fn(pool)
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
    asyncio.run(go())


async def seed(pool) -> None:
    rows = [
        # (episode_id, verdict, verdict_at, acts)
        ("ep-done", "completed", LO + timedelta(hours=1), [{"act_id": "a1", "outcome_value": 1.0}]),
        ("ep-failed", "failed", LO + timedelta(hours=2), [{"act_id": "a2", "outcome_value": 0.0}]),
        ("ep-void", "void", LO + timedelta(hours=3), [{"act_id": "a3", "outcome_value": 0.0}]),
        ("ep-pending", None, None, None),  # no verdict yet: never an experience
        ("ep-before", "completed", LO - timedelta(minutes=1), []),  # the previous window's
        ("ep-after", "failed", HI, []),  # the next window's (hi is exclusive)
    ]
    async with pool.connection() as conn:
        for i, (eid, verdict, at, acts) in enumerate(rows):
            first = LO - timedelta(hours=10 - i)
            await conn.execute(
                "INSERT INTO field_goal_episode (episode_id, field_target_id, target_kind, first_artifact_id, first_ts,"
                " last_ts, repeat_count, max_salience, last_salience, first_payload_json, verdict, verdict_at, acts_n,"
                " acts_used_n, failure_discount_after, verdict_detail_json)"
                " VALUES (%s, 'world:chat', 'system', %s, %s, %s, 10, 0.9, 0.9, '{}'::jsonb, %s, %s, %s, %s, %s, %s)",
                (eid, f"artifact-{eid}", first, first + timedelta(minutes=20), verdict, at,
                 len(acts) if acts is not None else None,
                 sum(1 for a in acts if a["outcome_value"] == 1.0) if acts is not None else None,
                 0.8 if verdict == "failed" else (0.0 if verdict else None),
                 json.dumps({"reason": "r", "acts": acts}) if acts is not None else None))


def test_goal_episode_read_returns_only_window_verdicts_through_the_adapter():
    from app.temporal_self_sources import SourceReader

    async def scenario(pool):
        await seed(pool)
        _, events = await SourceReader(pool, TZ).read(LO, HI, ticks=False, kinds=("goal_episode",))
        by_id = {e.event_id: e for e in events}
        assert set(by_id) == {"goal_episode:ep-done", "goal_episode:ep-failed", "goal_episode:ep-void"}
        failed = by_id["goal_episode:ep-failed"]
        assert failed.verdict == "failed" and failed.payload["failure_discount_after"] == 0.8
        assert failed.related_refs == ["act:a2", "field_goal:artifact-ep-failed"]
        assert failed.label.startswith("I wanted world:chat for 20 min; 1 act(s) served it, 0 landed: failed")
        # A row that does not record discount_shadow reads as shadow (Orion r3 on #4106); verdict_rule is selected.
        assert failed.label.endswith("shadow grade, my attention does not use it yet)")
        assert failed.payload["discount_shadow"] is True and failed.payload["verdict_rule"] is None

    with_db(scenario)
