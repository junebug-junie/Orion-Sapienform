"""scripts/restore_missed_turns.py ``claim`` against a real Postgres, through the script's own psycopg pool.

Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server); CI does, and fails on a
skip. Synthetic rows only.
"""
from __future__ import annotations

import asyncio
import os
import uuid
from datetime import datetime, timezone

import pytest

import scripts.restore_missed_turns as R

ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
NOW = datetime(2026, 12, 15, 19, 0, tzinfo=timezone.utc)


def _with_db(fn):
    import psycopg

    async def main():
        name = f"restoremt_{uuid.uuid4().hex[:10]}"
        dsn = ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}"
        async with await psycopg.AsyncConnection.connect(ADMIN_DSN, autocommit=True) as admin:
            await admin.execute(f'CREATE DATABASE "{name}"')
        try:
            async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn:
                for f in ("manual_migration_memory_consolidation_v1.sql", "manual_migration_memory_episode_v1.sql"):
                    await conn.execute((R.REPO / "services/orion-sql-db" / f).read_text(encoding="utf-8"))
            await fn(R.B.OneShotPool(dsn), dsn)
        finally:
            async with await psycopg.AsyncConnection.connect(ADMIN_DSN, autocommit=True) as admin:
                await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')

    asyncio.run(main())


def _episode():
    row = {"correlation_id": "a", "session_id": "s", "prompt": "hello", "response": "reply",
           "created_at": datetime(2026, 12, 4, 6, 27), "client_meta": None, "spark_meta": {}}
    return R.build_episodes([row], [row], now=NOW)[0]


async def _count(pool):
    return (await R.B._fetch(pool, "SELECT count(*) AS n FROM memory_episode_shadow", {}))[0]["n"]


def test_a_second_claim_adds_nothing_and_a_held_turn_is_refused():
    async def body(pool, _dsn):
        ep = _episode()
        for _ in range(2):
            await R.claim(pool, ep, [ep["episode_id"]])
        assert await _count(pool) == 1
        with pytest.raises(SystemExit, match="already in another episode"):
            await R.claim(pool, {**ep, "episode_id": "other"}, ["other"])
        assert await _count(pool) == 1
    _with_db(body)


def test_claim_waits_on_the_services_lock_and_gives_up(monkeypatch):
    """Both statements in LOCK_SQL run under psycopg: the lock is asked for, and its wait is bounded."""
    async def body(pool, dsn):
        import psycopg

        assert "lock_timeout = '5s'" in R.LOCK_SQL
        monkeypatch.setattr(R, "LOCK_SQL", R.LOCK_SQL.replace("5s", "200ms"))
        ep = _episode()
        async with await psycopg.AsyncConnection.connect(dsn) as service:
            await service.execute("SELECT pg_advisory_xact_lock(hashtext('memory_episode_shadow'))")
            with pytest.raises(psycopg.errors.LockNotAvailable):
                await asyncio.wait_for(R.claim(pool, ep, [ep["episode_id"]]), 5)
        assert await _count(pool) == 0
        await R.claim(pool, ep, [ep["episode_id"]])   # the lock is free again
        assert await _count(pool) == 1
    _with_db(body)
