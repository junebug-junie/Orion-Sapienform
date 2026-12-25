"""expectation_result on real Postgres: the chronicle reads each settled guess once, and never the one made without the picture.
Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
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
MIGRATION = (REPO_ROOT / "services/orion-sql-db/manual_migration_mind_expectation_v1.sql").read_text(encoding="utf-8")
T = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def test_the_chronicle_reads_each_settled_guess_once():
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    from app.temporal_self_sources import SourceReader

    async def go():
        schema = "expectation_result_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as admin:
            await admin.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row, "options": f"-c search_path={schema}"}) as pool:
                async def read(at):
                    return (await SourceReader(pool, "America/Denver").read(at, at + timedelta(minutes=5), ticks=False,
                                                                            kinds={"expectation_result"}))[1]

                assert await read(T) == [], "without the tables the kind is skipped"
                async with pool.connection() as conn:
                    await conn.execute(MIGRATION, prepare=False)
                    await conn.execute("CREATE TABLE grammar_acts (act_id text, actor text, signal_id text, opened_at timestamptz, horizon_at timestamptz, "
                                       "closed_at timestamptz, outcome_value double precision)")  # as a database without the surprise columns has it
                    for name, shown, act in (("exp_a", True, None), ("exp_b", False, None), ("exp_act", True, "a1")):
                        await conn.execute(
                            "INSERT INTO mind_expectation (expectation_id, version_id, run_id, with_picture, claim_ids, root_claim_ids, item_key, "
                            "family, item_text, usual, usual_n, usual_kind, opened_at, deadline, act_id, word, stated, placed_at) VALUES "
                            "(%s, 'uv_1', %s, %s, %s, %s, 'street_24h', 'street_event', 'a kite is seen', 0.5, 28, 'clock', %s, %s, %s, 'more', 0.6667, %s)",
                            (name, name, shown, ["c1"] if shown else [], ["c1"] if shown else [], T, T, act, T))
                        await conn.execute("INSERT INTO mind_expectation_result VALUES (%s, 'did_not_happen', NULL, NULL, 1.1, -0.4, %s)", (name, T))
                events = {e.event_id: e for e in await read(T)}
                assert set(events) == {"expectation_result:exp_a", "expectation_result:exp_act"}
                assert events["expectation_result:exp_a"].payload["surprise_nats"] == 1.1
                assert events["expectation_result:exp_act"].payload.get("surprise_nats") is None
                assert await read(T + timedelta(minutes=5)) == [], "the next window does not read them again"
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as admin:
                await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')

    asyncio.run(go())
