"""Hub's sweep for unanswered chat messages reads the rows the REAL run store writes (issue #5699, Orion's review of
PR #5763). Hub's own tests build those rows by hand and would not notice a changed key or payload."""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, with_database
from orion.hub import chat_turn_path as path
from orion.hub.durable_chat_submit import build_durable_chat_run_request
from orion.schemas.chat_turn_run import CHAT_ORION_TURN_WORKFLOW, ChatOrionTurnBriefV1

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")


class _AsPool:
    """The sweep's one call shape (asyncpg) over this suite's psycopg pool."""

    def __init__(self, pool):
        self._pool = pool

    def acquire(self):
        outer = self

        class _Ctx:
            async def __aenter__(self):
                self._ctx = outer._pool.connection()
                self._conn = await self._ctx.__aenter__()
                return self

            async def __aexit__(self, *exc):
                return await self._ctx.__aexit__(*exc)

            async def fetch(self, sql, *args):
                for i, _ in enumerate(args, 1):
                    sql = sql.replace(f"${i}", f"%(a{i})s")
                return await (await self._conn.execute(sql, {f"a{i}": a for i, a in enumerate(args, 1)})).fetchall()

        return _Ctx()


async def _claimed_run(pool, store, *, deadline=timedelta(hours=1)):
    async with pool.connection() as conn:
        for table in ("chat_history_log", "aitown_chat_history_log"):
            await conn.execute(f"CREATE TABLE {table} (id text PRIMARY KEY, response text)")
        await conn.execute("CREATE TABLE chat_turn_path (chat_correlation_id text PRIMARY KEY, path text, session_id text, "
                           "claimed_at timestamptz, first_turn_at timestamptz, taken_live_at timestamptz, message text, "
                           "unanswered_reason text, unanswered_at timestamptz, told_at timestamptz, closed_at timestamptz, "
                           "shown_turn_id text)")
    message_id = str(uuid4())
    brief = ChatOrionTurnBriefV1(chat=CHAT_ORION_TURN_WORKFLOW, chat_correlation_id=message_id, session_id="s1",
                                 message="how was your day?", sent_at=datetime.now(timezone.utc),
                                 timeout_sec=600)
    request = build_durable_chat_run_request(brief, deadline_at=datetime.now(timezone.utc) + deadline)
    await store.submit(request.model_dump(mode="json"))
    async with pool.connection() as conn:
        await conn.execute("INSERT INTO chat_turn_path (chat_correlation_id, path, session_id, claimed_at) "
                           "VALUES (%s, 'durable', 's1', now())", (message_id,))
    return message_id, request


def test_a_run_the_store_ended_is_found_with_its_error_and_the_message():
    async def scenario(pool, saver, store):
        message_id, request = await _claimed_run(pool, store)
        assert await path.mark_unanswered(_AsPool(pool), grace_sec=0) == []    # registered and not ended: alive
        assert await store.finish_projection(request.run_id, "failed", {"error": "deadline_exceeded"}) == "failed"
        await asyncio.sleep(0.05)
        [marked] = await path.mark_unanswered(_AsPool(pool), grace_sec=0)
        assert marked == {"chat_correlation_id": message_id, "unanswered_reason": "run_failed: deadline_exceeded"}
        [told] = await path.unanswered_to_tell(_AsPool(pool))
        assert told["message"] == "how was your day?"

    asyncio.run(with_database(scenario))


def test_a_run_whose_gpu_was_lent_away_is_not_overdue_until_its_extended_deadline():
    """The run's own rule (admission_runtime.guard): no deadline while the GPU is lent, then a later one."""
    async def scenario(pool, saver, store):
        now = datetime.now(timezone.utc)
        message_id, request = await _claimed_run(pool, store, deadline=-timedelta(hours=2))

        async def marked():
            return [row["unanswered_reason"] for row in await path.mark_unanswered(_AsPool(pool), grace_sec=0)]

        await store.record_event(request.run_id, "run.yielded", {"yielded_at": now.isoformat()})
        assert await marked() == []
        await asyncio.sleep(0.02)
        await store.record_event(request.run_id, "run.yield_resumed", {"deadline_at": (now - timedelta(minutes=30)).isoformat()})
        assert await marked() == []
        await asyncio.sleep(0.02)
        await store.record_event(request.run_id, "run.yield_resumed", {"deadline_at": (now - timedelta(minutes=70)).isoformat()})
        assert await marked() == ["run_overdue"]

    asyncio.run(with_database(scenario))
