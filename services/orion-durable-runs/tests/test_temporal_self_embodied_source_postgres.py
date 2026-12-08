"""Body car Phase 4 (spec 2026-12-08 section 4.3) on real Postgres: the embodied_action / embodied_body_event reads run
their SQL against the real tables (the migration file), and only consequential, now-worthy rows stored inside the window
come back through their adapters.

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
MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_embodied_body_v1.sql"
LO = datetime(2026, 12, 8, 0, 0, tzinfo=timezone.utc)
HI = LO + timedelta(hours=12)


def with_db(fn, *, migrate: bool = True):
    from uuid import uuid4

    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    async def go():
        schema = "ts_embodied_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                    "options": f"-c search_path={schema}"}) as pool:
                if migrate:
                    async with pool.connection() as conn:
                        for stmt in re.sub(r"--[^\n]*", "", MIGRATION.read_text()).split(";"):
                            if stmt.strip():
                                await conn.execute(stmt, prepare=False)
                await fn(pool)
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
    asyncio.run(go())


async def seed(pool) -> None:
    t = LO + timedelta(hours=1)
    actions = [
        # (action_id, source, status, reason, motion_observed, witness_reason, stored_at)
        ("a-done", "attended_operator", "completed", "applied_output_ttl_elapsed", None, None, t),  # no witness: nothing
        ("a-fail", "attended_operator", "failed", "no_ack_from_uno", None, None, t),
        ("a-safety", "attended_operator", "stopped_by_safety", "uno reports estop", None, None, t),
        ("a-refused", "attended_operator", "rejected", "gate:link_not_ready", None, None, t),  # Juniper's: nothing
        ("o-refused", "orion", "rejected", "gate:link_not_ready", None, None, t),
        ("a-seen", "attended_operator", "completed", "applied_output_ttl_elapsed", True, "witnessed", t),
        ("a-open", "attended_operator", "applied", "uno_ack", None, None, t),  # not terminal
        ("a-late", "attended_operator", "failed", "no_ack_from_uno", None, None, HI + timedelta(minutes=1)),
    ]
    events = [
        ("pbs-lost", "link_lost", None, None, {}),
        ("pbs-back", "link_restored", None, None, {}),
        ("pbs-clean", "session_opened", None, None, {"session_open_fault": 0}),
        ("pbs-faulted", "session_opened", None, None, {"session_open_fault": 2, "fw": "v2"}),
        ("pbs-rc", "control_changed", "SAFE_IDLE", "RC_CONTROL", {}),
        ("pbs-idle", "control_changed", "RC_CONTROL", "SAFE_IDLE", {}),
        ("pbs-fault", "fault", "0x00", "0x04", {}),
    ]
    async with pool.connection() as conn:
        for aid, source, status, reason, motion, witness, stored in actions:
            await conn.execute(
                "INSERT INTO embodied_action (action_id, body_id, node, source, who, correlation_id, requested, applied,"
                " status, reason, motion_observed, witness_reason, started_at, ended_at, stored_at)"
                " VALUES (%s, 'hermes-car', 'hermes', %s, 'hermes', %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s, %s, %s)",
                (aid, source, f"corr-{aid}", json.dumps({"left": 40, "right": 40, "ttl_ms": 200}),
                 json.dumps({"left": 40, "right": 40}), status, reason, motion, witness,
                 t - timedelta(seconds=5), t - timedelta(seconds=4), stored))
        for eid, kind, frm, to, detail in events:
            await conn.execute(
                "INSERT INTO embodied_body_event (event_id, body_id, node, kind, from_value, to_value, detail,"
                " observed_at, stored_at) VALUES (%s, 'hermes-car', 'hermes', %s, %s, %s, %s::jsonb, %s, %s)",
                (eid, kind, frm, to, json.dumps(detail), t - timedelta(seconds=3), t))


def test_embodied_reads_return_only_consequential_rows_through_the_adapters():
    from app.temporal_self_sources import SourceReader

    async def scenario(pool):
        await seed(pool)
        _, events = await SourceReader(pool, TZ).read(LO, HI, ticks=False,
                                                      kinds=("embodied_action", "embodied_body_event"))
        ids = {e.event_id for e in events}
        assert ids == {"embodied_action:a-fail", "embodied_action:a-safety", "embodied_action:o-refused",
                       "embodied_action:a-seen", "embodied_body_event:pbs-lost", "embodied_body_event:pbs-faulted",
                       "embodied_body_event:pbs-rc", "embodied_body_event:pbs-fault"}
        seen = next(e for e in events if e.event_id == "embodied_action:a-seen")
        assert seen.label.endswith("applied, motion witnessed")

    with_db(scenario)


def test_without_the_migration_the_kinds_are_skipped_not_failed():
    from app.temporal_self_sources import SourceReader

    async def scenario(pool):
        _, events = await SourceReader(pool, TZ).read(LO, HI, ticks=False,
                                                      kinds=("embodied_action", "embodied_body_event"))
        assert events == []

    with_db(scenario, migrate=False)
