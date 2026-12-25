"""The after-reply reading loop (living memory, build 1): what it reads, when it waits, and what it calls unreadable."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "services/orion-durable-runs")]

from app import living_memory_loop as L  # noqa: E402
from orion.core.bus.async_service import RpcPublishedToNobody  # noqa: E402
from orion.living_memory.tests import world as WORLD  # noqa: E402

from orion.living_memory.reading import MAX_OFFERED as L_MAX  # noqa: E402

NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)
TEXTS = {WORLD.KILN: "The kiln was left to cool overnight.", WORLD.CANAL: "The canal walk was cold.", WORLD.BAKERY: "The bakery had closed."}


def turn(n=1, **kw):
    return {"correlation_id": str(uuid4()), "chat_id": f"chat-{n}", "session_id": "s", "prompt": "How should I fire this pot?",
            "response": WORLD.REPLY, "replied_at": NOW - timedelta(hours=n), "injected": [[WORLD.KILN, WORLD.CANAL]],
            "candidates": [[WORLD.KILN, WORLD.CANAL, WORLD.BAKERY]], "list_ids": ["7"], "degraded": False, "seen": [], "earlier": [], **kw}


def answers(*notes):
    """A model that names the note holding each word, with the reply's own words."""
    def reply(prompt):
        lines = [ln for ln in prompt.splitlines() if ln[:1] == "M" and ". " in ln[:5]]
        return json.dumps({"uses": [{"note": ln.split(".")[0], "quote": WORLD.QUOTE} for ln in lines for n in notes if n in ln]})
    return reply


class Bench:
    def __init__(self, turns, reply=answers("kiln"), today=0, stored=(), payload=None, texts=TEXTS):
        self.asked, self.sent, self.payload = [], [], payload
        self.turns, self.reply, self.today, self.stored, self.texts = turns, reply, today, stored, texts
        self.publishes, self.busy, self.at = True, False, NOW
        self.reader = L.LivingMemoryReader(pool=None, ask=self.ask, publish=self.publish, lookback_days=28, now=lambda: self.at)
        self.reader._rows = self.rows

    async def rows(self, sql, args):
        return {L.TODAY_SQL: [{"n": self.today}], L.READ_SQL: [{"output_ref": r} for r in self.stored], 
                L.TURNS_SQL: [t for t in self.turns if f"chat_history_log:{t['chat_id']}" not in args.get("skip", ())][:args.get("limit")],
                L.TURN_ACTIVE_SQL: [{"yes": 1}] if self.busy else [],
                L.TEXTS_SQL: [{"ref": r, "text": t} for r, t in self.texts.items()]}[sql]

    async def ask(self, verb, metadata, route, **kw):
        self.asked.append((verb, route, metadata["memory_use_prompt"]))
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload or {"ok": True, "final_text": self.reply(metadata["memory_use_prompt"]), "metadata": {"model": "qwen"}}

    async def publish(self, reading):
        self.sent.append(reading)
        return self.publishes

    def look(self, after=timedelta(0)):
        self.at += after
        return asyncio.run(self.reader.look())

    def store(self):
        self.stored = [r.output_ref for r in self.sent]


def test_a_reply_is_read_once_and_only_what_it_used_is_marked():
    b = Bench([turn()])
    assert (b.look(), b.look()) == (1, 0)
    [r] = b.sent
    assert [m.memory_ref for m in r.marks] == [WORLD.KILN] and r.decoys == [WORLD.BAKERY] and r.decoys_claimed == []
    assert r.output_ref == "chat_history_log:chat-1" and r.list_refs == ["recall_telemetry:7"] and r.model_id == "qwen"
    assert b.asked[0][:2] == ("memory_use_reading_v1", "memory_distill") and len(b.asked) == 1


def test_a_claimed_decoy_is_counted_and_never_marked():
    b = Bench([turn()], reply=answers("bakery"))
    b.look()
    assert b.sent[0].marks == [] and b.sent[0].decoys_claimed == [WORLD.BAKERY]


def test_stored_replies_are_skipped_and_the_day_has_a_limit():
    assert Bench([turn()], stored=["chat_history_log:chat-1"]).look() == 0
    assert Bench([turn()], today=L.MAX_PER_DAY).look() == 0
    assert Bench([turn(n) for n in range(1, 9)]).look() == L.PER_LOOK
    assert Bench([turn(n) for n in range(1, 9)], today=L.MAX_PER_DAY - 1).look() == 1


def test_the_day_s_limit_counts_calls_not_stored_rows():
    b = Bench([turn(n) for n in range(1, 200)], reply=lambda p: "no json")
    for _ in range(100):
        b.look(timedelta(minutes=5))
    assert len(b.asked) == L.MAX_PER_DAY


def test_a_reading_that_never_lands_is_sent_again_without_a_new_call_and_then_given_up():
    b = Bench([turn()])
    for _ in range(24 * 14):
        b.look(timedelta(hours=1))
    assert len(b.asked) == 1 and len(b.sent) == L.MAX_TRIES and len({r.reading_id for r in b.sent}) == 1
    assert b.reader.health()["given_up"] == ["chat_history_log:chat-1"]


def test_a_stored_reading_is_done():
    b = Bench([turn()])
    b.look()
    b.store()
    assert b.look(timedelta(hours=3)) == 0 and b.reader.health()["waiting"] == 0


def test_a_reading_the_record_refuses_does_not_hold_up_the_replies_after_it():
    bad = turn(1, injected=[[f"episode_memory:m{n}" for n in range(L_MAX + 1)]])
    b = Bench([bad, turn(2)], texts={**TEXTS, **{f"episode_memory:m{n}": f"note {n}" for n in range(L_MAX + 1)}})
    assert b.look() == 1 and "65 offered" in b.reader.last_error
    assert b.look() == 0 and b.asked and len(b.sent) == 1


@pytest.mark.parametrize("payload", [
    RpcPublishedToNobody("nobody"), TimeoutError(), {"ok": False, "error": "gpu_pool_recalled"}, {"ok": True, "final_text": " "},
    {"ok": False, "steps": [{"result": {"LLMGatewayService": {"raw": {"error": "gpu_pool_unavailable"}}}}]},
])
def test_a_failed_call_never_makes_a_reply_unreadable(payload):
    b = Bench([turn(1), turn(2)], payload=payload)
    assert (b.look(), len(b.asked)) == (0, 1)  # it ends the look
    for _ in range(8):
        assert b.look(timedelta(hours=7)) == 0
    assert b.sent == []
    b.payload = None
    assert b.look(timedelta(hours=7)) == 2 and {r.status for r in b.sent} == {"read"}


def test_nothing_is_asked_while_a_turn_runs():
    b = Bench([turn()])
    b.busy = True
    assert b.look() == 0 and b.asked == []
    b.busy = False
    assert b.look() == 1


def test_an_answer_that_is_not_the_asked_shape_is_stored_as_unreadable_after_three_tries():
    b = Bench([turn()], reply=lambda p: "I think it used the kiln.")
    assert [b.look(timedelta(hours=1)) for _ in range(L.MAX_ASKS)] == [0, 0, 1]
    assert b.sent[0].status == "unreadable" and b.sent[0].marks == []


def test_a_reply_whose_memories_are_gone_is_stored_without_asking():
    b = Bench([turn()], texts={})
    assert b.look() == 1 and b.asked == [] and b.sent[0].without_text == [WORLD.KILN, WORLD.CANAL]


def test_a_reading_the_bus_did_not_take_is_sent_again_without_a_new_call():
    b = Bench([turn()])
    b.publishes = False
    assert b.look() == 0 and "not published" in b.reader.last_error
    b.publishes = True
    assert b.look(timedelta(minutes=11)) == 1 and len(b.asked) == 1


def test_the_verb_is_registered_with_its_prompt_and_budget():
    verb = (REPO_ROOT / "orion/cognition/verbs/memory_use_reading_v1.yaml").read_text()
    assert "memory_use_reading_v1.j2" in verb
    assert 'metadata.get("memory_use_prompt"' in (REPO_ROOT / "orion/cognition/prompts/memory_use_reading_v1.j2").read_text()
    assert '"memory_use_reading_v1"' in (REPO_ROOT / "services/orion-cortex-exec/app/executor.py").read_text()


DSN = os.getenv("ORION_ADMISSION_TEST_DSN")


@pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
def test_on_real_postgres_the_real_queries_find_juniper_s_turn_and_not_the_test_run():
    from psycopg import AsyncConnection
    from psycopg_pool import AsyncConnectionPool

    async def go():
        schema = "living_memory_loop_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False,
                                           kwargs={"autocommit": True, "options": f"-c search_path={schema}"}) as pool:
                async with pool.connection() as conn:
                    for sql in (WORLD.TABLES, WORLD.rows(), WORLD.TURN_TABLES,
                                (REPO_ROOT / "services/orion-sql-db/manual_migration_living_memory_v1.sql").read_text()):
                        await conn.execute(sql, prepare=False)
                b = Bench([])
                reader = L.LivingMemoryReader(pool=pool, ask=b.ask, publish=b.publish, lookback_days=28)
                assert await reader.look() == 1
                [r] = b.sent
                assert (r.correlation_id, [m.memory_ref for m in r.marks], r.decoys) == (WORLD.TURN_A, [WORLD.KILN], [WORLD.BAKERY])
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')

    asyncio.run(go())
