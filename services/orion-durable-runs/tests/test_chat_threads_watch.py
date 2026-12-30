"""The check that conversation threads still work, on real tables (app/chat_threads_watch.py). Every message here is invented.

The database tests need ORION_ADMISSION_TEST_DSN, a throw-away database (CI has one). Each uses a schema of its own."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from app.chat_threads_watch import STALE, WATCH_KEY, ChatThreadsWatch, build_chat_threads_router, notify_sender
from app.settings import Settings
from orion.hub.durable_chat_reply import run_with_text
from orion.memory.threads.outage import Outage
from orion.schemas.chat_thread import ThreadOutageV1
from orion.schemas.harness_finalize import HarnessRunV1

DSN = os.environ.get("ORION_ADMISSION_TEST_DSN", "")
postgres = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
ROOT = Path(__file__).resolve().parents[3]
SQL = ROOT / "services/orion-sql-db"
T0 = datetime(2026, 12, 29, 12, tzinfo=timezone.utc)
SECRET = "marzipan submarine"      # stands for what she said: it may appear nowhere outside the chat tables
TABLES = """
CREATE TABLE chat_history_log (id varchar, correlation_id varchar, source varchar, prompt text, response text, session_id varchar, turn_origin varchar,
  client_meta jsonb, created_at timestamp);
CREATE TABLE harness_turn_trace (correlation_id varchar PRIMARY KEY, created_at timestamp, run_artifact jsonb);
CREATE TABLE durable_admission_runs (run_id text PRIMARY KEY, request jsonb);
"""


class Redis:
    def __init__(self):
        self.kv = {}

    async def get(self, key):
        return self.kv.get(key)

    async def set(self, key, value):
        self.kv[key] = value


class World:
    def __init__(self, pool):
        self.pool, self.redis, self.at, self.sent, self.refuse = pool, Redis(), T0, [], 0

    def watch(self, *, keep=True, block=True):
        """A new process: nothing but the tables and Redis is shared."""
        async def send(request):
            self.sent.append(request)
            if self.refuse:
                self.refuse -= 1
                return None
            return str(request.notification_id)

        return ChatThreadsWatch(pool=self.pool, redis_getter=lambda: self.redis, send=send, keep_on=keep, block_on=block, now=lambda: self.at)

    async def run(self, sql, *args):
        async with self.pool.connection() as conn:
            cur = await conn.execute(sql, args or None)
            return await cur.fetchall() if cur.description else []

    async def said(self, name, *, ago=timedelta(0), prompt=SECRET, reply=SECRET, source="hub_orion", session="s1", meta=None, turn_origin=None):
        await self.run("INSERT INTO chat_history_log VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)", name, name, source, prompt, reply, session, turn_origin,
                       Jsonb(meta) if meta else None, (self.at - ago).replace(tzinfo=None))

    async def ran(self, name, *, turn=None, artifact=None, **fields):
        """One stored run of a message, in the shape the governor publishes and orion-sql-writer keeps."""
        fields = {"chat_threads_hub": "sent", **fields}
        run = artifact or HarnessRunV1(correlation_id=turn or name, final_text=SECRET, finalize_ran=True, step_count=3, grounding_status="grounded",
                                       **{"compliance_verdict": "completed", **fields}).model_dump(mode="json")
        await self.run("INSERT INTO harness_turn_trace (correlation_id, chat_correlation_id, created_at, run_artifact) VALUES (%s, %s, now(), %s)",
                       turn or name, name if turn else None, Jsonb(run))

    async def kept(self, name, outcome="kept", *, attempts=1, read_no=1):
        waits = outcome == "waiting"
        await self.run("INSERT INTO chat_thread_keep (turn_id, read_no, outcome, attempts, refused, asked_at, finished_at) VALUES (%s, %s, %s, %s, %s, %s, %s) "
                       "ON CONFLICT (turn_id, read_no) DO UPDATE SET outcome = excluded.outcome, attempts = excluded.attempts, asked_at = excluded.asked_at, "
                       "finished_at = excluded.finished_at", name, read_no, outcome, 0 if waits else attempts, int(waits), self.at, None if waits else self.at)

    async def outages(self):
        return [ThreadOutageV1.model_validate(r) for r in await self.run("SELECT * FROM chat_thread_outage ORDER BY started_at")]


def world(test):
    async def go():
        schema = "threads_watch_" + uuid4().hex
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=8, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row, "options": f"-c search_path={schema}"}) as pool:
                async with pool.connection() as conn:
                    await conn.execute(TABLES, prepare=False)
                    for name in ("chat_turn_path_v1", "chat_turn_path_v2", "chat_turn_path_v3", "chat_threads_v1"):
                        await conn.execute((SQL / f"manual_migration_{name}.sql").read_text(), prepare=False)
                await test(World(pool))
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')

    asyncio.run(go())


def get(watch):
    app = FastAPI()
    app.include_router(build_chat_threads_router(lambda: watch))
    return TestClient(app).get("/chat-threads/outage")


async def answer(watch):
    """The route, on this loop: the pool belongs to it."""
    import httpx

    app = FastAPI()
    app.include_router(build_chat_threads_router(lambda: watch))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        return await client.get("/chat-threads/outage")


async def broken(w, *, block=False):
    """An open outage of the keeper. Returns the process that found it."""
    first = w.watch(block=block)
    await first.look()
    await w.said("m1")
    w.at += timedelta(hours=2)
    await first.look()
    return first


# --- finding it -------------------------------------------------------------------------------

@postgres
def test_a_keeper_that_was_never_woken_is_one_outage_and_the_days_before_the_first_look_are_none():
    async def test(w):
        for h in (3, 30, 70):
            await w.said(f"old{h}", ago=timedelta(hours=h))
        watch = w.watch(block=False)
        for _ in range(3):
            assert await watch.look() is None
            w.at += timedelta(hours=1)
        await w.said("new")
        w.at += timedelta(hours=1, minutes=59)
        assert await w.watch(block=False).look() is None
        w.at += timedelta(minutes=1)
        for _ in range(3):      # and it stays one, in a new process each time
            await w.watch(block=False).look()
            w.at += timedelta(minutes=15)
        [o] = await w.outages()
        assert (o.reason, o.detail["messages"], o.closed_at) == ("not_kept", 1, None)
    world(test)


@postgres
def test_two_looks_at_once_are_one_row_and_one_notice():
    async def test(w):
        await w.watch(block=False).look()
        await w.said("m1")
        w.at += timedelta(hours=3)
        await asyncio.gather(*(w.watch(block=False).look() for _ in range(4)))
        assert len(await w.outages()) == 1 and len(w.sent) == 1
    world(test)


@postgres
def test_only_her_own_chats_count_and_a_finished_row_is_finished():
    async def test(w):
        watch = w.watch(block=False)
        await watch.look()
        await w.said("guest", session="retro-guest-1")
        await w.said("car", turn_origin="car")
        await w.said("room", meta={"external_room": {"platform": "aitown"}})
        await w.said("empty", prompt="", reply="")
        await w.said(None)
        for name, outcome, attempts in (("a", "kept", 1), ("b", "nothing", 1), ("c", "failed", 3)):
            await w.said(name)
            await w.kept(name, outcome, attempts=attempts)
        w.at += timedelta(hours=5)
        assert await watch.look() is None
        # Two tries out of three: the keeper still owes this one a try.
        await w.said("d", ago=timedelta(hours=3))
        await w.kept("d", "failed", attempts=2)
        assert (await watch.look()).messages == 1
    world(test)


@postgres
def test_a_durable_message_that_was_never_saved_counts_and_an_unasked_one_does_too():
    async def test(w):
        watch = w.watch(block=False)
        await watch.look()
        for name, brief in (("lost", None), ("ran", {"client_meta": {"origin": "x"}}), ("car", {"turn_origin": "car"})):
            await w.run("INSERT INTO chat_turn_path (chat_correlation_id, path, session_id, message, claimed_at) VALUES (%s, 'durable', 's1', %s, %s)", name, SECRET, w.at)
            if brief:
                await w.run("INSERT INTO durable_admission_runs VALUES (%s, %s)", f"chat-{name}", Jsonb({"brief": brief}))
        await w.said("unasked", prompt="", source=None, meta={"unsolicited": True})
        w.at += timedelta(hours=2)
        assert (await watch.look()).messages == 3
    world(test)


@postgres
def test_a_hot_afternoon_is_nobodys_news_until_it_has_been_12_hours():
    async def test(w):
        watch = w.watch(block=False)
        await watch.look()
        for name in ("m1", "m2", "m3"):
            await w.said(name)
        for _ in range(11):
            w.at += timedelta(hours=1)
            await w.kept("m1", "waiting")         # refused again. The two behind it were never asked
            assert await watch.look() is None
        assert not w.sent
        w.at += timedelta(hours=1)
        await w.kept("m1", "waiting")
        assert (await watch.look()).reason == "too_hot"
        [n] = w.sent
        assert "too hot" in n.body_text and "Nothing is broken" in n.body_text
    world(test)


@postgres
def test_a_keeper_that_dies_on_a_hot_day_is_told_as_what_it_is():
    async def test(w):
        watch = w.watch(block=False)
        await watch.look()
        await w.said("m1")
        w.at += timedelta(hours=12)
        await w.kept("m1", "waiting")
        await watch.look()
        w.at += timedelta(hours=1)                # nobody asks for m1 any more
        await watch.look()
        [hot] = await w.outages()
        assert (hot.reason, hot.closed_at) == ("too_hot", None) and len(w.sent) == 1      # one look can be chance
        w.at += timedelta(minutes=15)
        await w.watch(block=False).look()         # also after a restart
        hot, dead = await w.outages()
        assert hot.detail["ended"] == "became_other" and (dead.reason, dead.closed_at) == ("not_kept", None)
        assert [n.title for n in w.sent] == ["Conversation threads have stopped", "Conversation threads have stopped", "Conversation threads: the outage is over"]
        assert "Nothing is broken" not in w.sent[1].body_text and "another one has taken its place" in w.sent[2].body_text
        w.at += timedelta(minutes=15)
        await watch.look()
        assert len(w.sent) == 3 and len(await w.outages()) == 2
    world(test)


@postgres
def test_two_other_reasons_in_turn_are_not_two_looks_at_one():
    async def test(w):
        watch = await broken(w, block=True)
        found = [Outage("no_receipt", w.at, 6), Outage("block_unread", w.at, 6), Outage("not_kept", w.at, 1), Outage("no_receipt", w.at, 6)]
        async with w.pool.connection() as conn:
            for one in found:
                await watch._store(conn, one, [], w.at)
        [still] = await w.outages()
        assert still.reason == "not_kept" and still.closed_at is None
    world(test)


# --- the receipts -----------------------------------------------------------------------------

async def six(w, **fields):
    for i in range(6):
        await w.said(f"m{i}", ago=timedelta(minutes=6 - i))
        await w.ran(f"m{i}", **fields)


@postgres
@pytest.mark.parametrize("fields, reason", [
    ({}, "no_receipt"),
    ({"chat_threads_sha256": "x", "chat_threads_health": "unread"}, "block_unread"),
    ({"chat_threads_sha256": "x", "chat_threads_health": "ok"}, None),
    ({"compliance_verdict": "failed"}, None),
    ({"compliance_verdict": "refused"}, None),
])
def test_six_replies_as_the_governor_records_them(fields, reason):
    async def test(w):
        watch = w.watch(keep=False)
        await watch.look()
        w.at += timedelta(minutes=30)
        await six(w, **fields)
        found = await watch.look()
        assert (found.reason if found else None) == reason
    world(test)


@postgres
def test_an_outage_that_another_process_is_just_storing_is_not_stored_twice():
    async def test(w):
        await w.watch(block=False).look()
        await w.said("m1")
        w.at += timedelta(hours=3)
        async with w.pool.connection() as other:
            async with other.transaction():
                await other.execute("INSERT INTO chat_thread_outage (outage_id, reason, started_at) VALUES (%s, 'not_kept', %s)", (uuid4(), w.at))
                look = asyncio.create_task(w.watch(block=False).look())
                await asyncio.sleep(0.3)
                assert not look.done(), "it waits for the other one's row"
        await look
        assert len(await w.outages()) == 1
    world(test)


@postgres
@pytest.mark.parametrize("kind", ["old", "bare", "old_hub", "switched_off"])
def test_a_run_that_was_never_offered_a_block_proves_nothing(kind):
    """A governor from before the threads, a reply that was handed back, a new governor behind an old or rolled back Hub, and a Hub with its switch off."""
    async def test(w):
        watch = w.watch(keep=False)
        await watch.look()
        w.at += timedelta(minutes=30)
        old = {"compliance_verdict": "completed", "grounding_status": "grounded"}      # no receipt key at all
        bare = run_with_text(None, turn_id="t", text=SECRET).model_dump(mode="json")
        assert "chat_threads_sha256" in bare, "it has the key, and no governor wrote it"
        old_hub = {**old, "chat_threads_sha256": None, "chat_threads_hub": None}
        for i in range(6):
            await w.said(f"m{i}")
            await w.ran(f"m{i}", artifact={"old": old, "bare": bare, "old_hub": old_hub, "switched_off": {**old_hub, "chat_threads_hub": "off"}}[kind])
        assert await watch.look() is None and watch.health()["hub_offers"] is (None if kind == "bare" else False)
        for i in range(6):      # the same runs, from a Hub that says it knows of the threads
            await w.said(f"n{i}")
            await w.ran(f"n{i}")
            await w.said(f"x{i}")      # and between them, what the Hub took for somebody else's. It proves nothing either way
            await w.ran(f"x{i}", chat_threads_hub="not_hers")
        assert (await watch.look()).reason == "no_receipt" and watch.health()["hub_offers"] is True
    world(test)


@postgres
def test_a_durable_message_is_good_when_one_of_its_two_runs_is():
    async def test(w):
        watch = w.watch(keep=False)
        await watch.look()
        w.at += timedelta(minutes=30)
        for i in range(6):
            await w.said(f"m{i}", ago=timedelta(minutes=6 - i))
            await w.ran(f"m{i}", turn=f"m{i}-t1")
            await w.ran(f"m{i}", turn=f"m{i}-t2", **({"chat_threads_sha256": "x", "chat_threads_health": "ok"} if i == 0 else {}))
        assert await watch.look() is None
        await w.said("m6")
        await w.ran("m6", turn="m6-t1")
        assert (await watch.look()).reason == "no_receipt"
    world(test)


@postgres
def test_a_quiet_weekend_does_not_end_an_outage_of_the_block():
    async def test(w):
        watch = w.watch(keep=False)
        await watch.look()
        w.at += timedelta(minutes=30)
        await six(w)
        for _ in range(3):
            assert (await watch.look()).reason == "no_receipt"
            w.at += timedelta(days=2)
    world(test)


# --- what is switched on ----------------------------------------------------------------------

@postgres
def test_a_part_that_is_off_is_no_outage_and_the_time_it_was_off_does_not_count_later():
    async def test(w):
        await w.watch().look()
        w.at += timedelta(minutes=30)
        await six(w)
        w.at += timedelta(hours=3)
        assert await w.watch(keep=False, block=False).look() is None and w.redis.kv[WATCH_KEY] == "{}"
        w.at += timedelta(minutes=15)
        assert await w.watch().look() is None
        assert set(json.loads(w.redis.kv[WATCH_KEY])) == {"keep", "block"}
    world(test)


@postgres
def test_switching_it_off_ends_an_open_outage_and_does_not_say_that_it_works():
    async def test(w):
        await broken(w)
        off = w.watch(keep=False, block=False)
        for _ in range(2):
            w.at += timedelta(minutes=15)
            await off.look()
        [o] = await w.outages()
        assert o.closed_at and o.detail["ended"] == "switched_off" and "switched off" in w.sent[-1].body_text
    world(test)


# --- a check that failed ----------------------------------------------------------------------

@postgres
@pytest.mark.parametrize("fault", ["database", "redis"])
def test_a_failed_look_is_a_503_and_closes_nothing(fault):
    async def test(w):
        watch = await broken(w)
        assert (await answer(watch)).json()["open"]["reason"] == "not_kept"
        await w.kept("m1")
        if fault == "database":
            await w.run("ALTER TABLE chat_thread_keep RENAME TO away")
        else:
            w.redis = SimpleNamespace(get=None)
        for _ in range(3):
            w.at += timedelta(minutes=15)
            with pytest.raises(Exception):
                await watch.look()
        reply = await answer(watch)
        assert reply.status_code == 503 and "open" not in reply.json()
        [o] = await w.outages()
        assert o.closed_at is None and o.detail["good_looks"] == 0
    world(test)


@postgres
def test_an_old_check_is_a_503_too():
    async def test(w):
        watch = w.watch()
        await watch.look()
        body = (await answer(watch)).json()
        assert body == {"checked_at": w.at.isoformat(), "open": None, "recently_closed": []}
        w.at += STALE + timedelta(seconds=1)
        assert (await answer(watch)).status_code == 503
    world(test)


def test_no_check_yet_and_no_watch_are_503():
    assert get(None).status_code == 503
    assert get(ChatThreadsWatch(pool=None, redis_getter=lambda: None, send=None, keep_on=True, block_on=True)).status_code == 503


def test_it_looks_at_once_when_it_starts_and_soon_again_after_a_failure(monkeypatch):
    monkeypatch.setattr("app.chat_threads_watch.RETRY_SEC", 0.01)

    async def go():
        stop, looks = asyncio.Event(), []
        watch = ChatThreadsWatch(pool=None, redis_getter=lambda: None, send=None, keep_on=True, block_on=True)

        async def look():
            looks.append(1)
            if len(looks) == 1:
                raise RuntimeError("the table is not there yet")
            stop.set()

        watch.look = look
        await asyncio.wait_for(watch.run_forever(stop), 2)
        assert len(looks) == 2
    asyncio.run(go())


# --- the end of it ----------------------------------------------------------------------------

@postgres
def test_it_closes_on_the_second_good_look_in_a_row_also_across_a_restart():
    async def test(w):
        await broken(w)
        await w.kept("m1")
        w.at += timedelta(minutes=15)
        await w.watch(block=False).look()
        [o] = await w.outages()
        assert o.closed_at is None and o.detail["good_looks"] == 1
        # A bad look starts the count again.
        await w.said("m2", ago=timedelta(hours=2))
        await w.watch(block=False).look()
        assert (await w.outages())[0].detail["good_looks"] == 0
        await w.kept("m2")
        for closed in (False, True):
            w.at += timedelta(minutes=15)
            watch = w.watch(block=False)
            await watch.look()
            assert bool((await w.outages())[0].closed_at) is closed
        body = (await answer(watch)).json()
        assert body["open"] is None and [c["detail"]["ended"] for c in body["recently_closed"]] == ["works_again"]
        w.at += timedelta(hours=48)
        await watch.look()
        assert (await answer(watch)).json()["recently_closed"] == []
    world(test)


@postgres
def test_messages_that_only_grew_too_old_are_not_called_working():
    async def test(w):
        watch = await broken(w)
        w.at += timedelta(hours=73)
        await watch.look()
        await watch.look()
        [o] = await w.outages()
        assert o.closed_at and o.detail["ended"] == "not_seen" and "work again" not in w.sent[-1].body_text
    world(test)


@postgres
def test_one_that_comes_back_after_it_closed_is_a_new_outage_with_its_own_notice():
    async def test(w):
        watch = await broken(w)
        await w.kept("m1")
        await watch.look()
        await watch.look()
        await w.said("m2")
        w.at += timedelta(hours=2)
        await watch.look()
        first, second = await w.outages()
        assert first.closed_at and second.closed_at is None and first.outage_id != second.outage_id
        assert [n.severity for n in w.sent] == ["error", "info", "error"] and len({n.dedupe_key for n in w.sent}) == 3
    world(test)


# --- telling Juniper --------------------------------------------------------------------------

@postgres
def test_refused_twice_and_then_taken_is_one_notice_and_a_restart_sends_no_second():
    async def test(w):
        w.refuse = 2
        await broken(w)
        assert (await w.outages())[0].notified_at is None
        for _ in range(4):
            w.at += timedelta(minutes=15)
            await w.watch(block=False).look()
        [o] = await w.outages()
        assert len(w.sent) == 3 and o.notify_tries == 3 and o.notice_id == str(w.sent[-1].notification_id) and o.notified_at
        assert len({n.notification_id for n in w.sent}) == 1, "a second send is the same notice"
    world(test)


@postgres
def test_what_she_gets_goes_to_both_places_and_the_end_is_one_line_in_the_app():
    async def test(w):
        watch = await broken(w)
        w.at += timedelta(minutes=5)
        await w.kept("m1")
        for _ in range(4):
            w.at += timedelta(minutes=15)
            await watch.look()
        start, end = w.sent
        assert (start.event_kind, start.severity, start.channels_requested) == ("chat_threads_outage", "error", ["in_app", "email"])
        assert "no longer sorted" in start.body_text and "2026-12-29 05:00 Denver time, 1 message so far" in start.body_text
        assert (end.event_kind, end.severity, end.channels_requested) == ("chat_threads_outage", "info", ["in_app"])
        assert "work again" in end.body_text and (await w.outages())[0].recovery_notified_at
    world(test)


@postgres
def test_she_is_not_told_of_the_end_of_something_she_never_heard_of():
    async def test(w):
        w.refuse = 99
        watch = await broken(w)
        await w.kept("m1")
        for _ in range(4):
            w.at += timedelta(minutes=15)
            await watch.look()
        assert (await w.outages())[0].closed_at and {n.severity for n in w.sent} == {"error"}
    world(test)


@postgres
def test_no_word_of_a_chat_is_in_a_notice_a_row_an_answer_or_a_log(caplog):
    async def test(w):
        watch = await broken(w)
        await w.kept("m1")
        said = (await answer(watch)).text
        await watch.look()
        await watch.look()
        await w.run("ALTER TABLE chat_thread_keep RENAME TO away")
        with pytest.raises(Exception):
            await watch.look()
        everything = " ".join([said, *(n.model_dump_json() for n in w.sent), *(o.model_dump_json() for o in await w.outages()), json.dumps(watch.health()), caplog.text])
        assert "Conversation threads" in everything and not any(word in everything for word in SECRET.split())
    with caplog.at_level(logging.DEBUG):
        world(test)


@pytest.mark.parametrize("ok, url, sent", [(True, "http://notify", True), (False, "http://notify", False), (True, "", False)])
def test_the_sender_says_taken_only_when_orion_notify_did(monkeypatch, ok, url, sent):
    from app.chat_threads_watch import notice
    from orion.notify.client import NotifyClient
    from orion.schemas.notify import NotificationAccepted

    monkeypatch.setattr(NotifyClient, "send", lambda self, request: NotificationAccepted(ok=ok, notification_id=request.notification_id if ok else None))
    request = notice(ThreadOutageV1(outage_id=uuid4(), reason="too_hot", started_at=T0), source="t")
    send = notify_sender(SimpleNamespace(hecate_session_notify_url=url, hecate_session_notify_api_token=""))
    assert asyncio.run(send(request)) == (str(request.notification_id) if sent else None)


# --- sentences that a repair took out -----------------------------------------------------------

@postgres
def test_three_replies_that_lost_a_sentence_are_one_notice_a_week():
    async def reply(w, name, lost=0, **fields):
        w.at += timedelta(minutes=1)
        await w.said(name)
        run = HarnessRunV1(correlation_id=name, final_text=SECRET, finalize_ran=True, step_count=3, grounding_status="grounded", compliance_verdict="completed",
                           **{"chat_threads_hub": "sent", "chat_threads_sha256": "x", "chat_threads_health": "ok", **fields}).model_dump(mode="json")
        await w.ran(name, artifact={**run, "reflection": {"alignment_verdict": "aligned", "thread_sentences_lost": lost}})

    async def test(w):
        await reply(w, "before", 1)      # said before the block was on, so it does not count
        w.at += timedelta(minutes=1)
        watch = w.watch(keep=False)
        await watch.look()
        await reply(w, "unshown", 1, chat_threads_sha256=None)
        for i in range(2):
            await reply(w, f"lost{i}", 2)
            await reply(w, f"fine{i}")
        await watch.look()
        assert watch.health()["sentences"] == {"shown": 4, "lost": 2} and not w.sent
        await reply(w, "lost2", 1)
        w.refuse = 1
        await watch.look()
        await watch.look()      # refused, so it is sent again
        await w.watch(keep=False).look()      # another process, or a restart
        assert [n.event_kind for n in w.sent] == ["chat_threads_sentences_lost"] * 2
        assert "In at least 3 of the last 5 replies" in w.sent[-1].body_text and SECRET not in w.sent[-1].body_text and not await w.outages()
        w.at += timedelta(days=6)
        await watch.look()
        assert len(w.sent) == 2
        w.at += timedelta(days=1, hours=1)
        await watch.look()
        assert len(w.sent) == 2      # the same three are not news twice
        for i in range(3, 6):
            await reply(w, f"lost{i}", 1)
        await reply(w, "odd", "many")      # a record that is not a number does not stop the check
        await watch.look()
        assert len(w.sent) == 3 and "In at least 3 of the last 4 replies" in w.sent[-1].body_text
        off = w.watch(keep=False, block=False)
        w.at += timedelta(days=5)
        await off.look()
        assert len(w.sent) == 3 and off.health()["sentences"] == {"shown": 0, "lost": 0}
    world(test)


# --- the switches -----------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["CHAT_THREADS_KEEP_ENABLED", "CHAT_THREADS_BLOCK_ENABLED"])
def test_both_switches_ship_off_and_reach_the_container(key):
    service = ROOT / "services/orion-durable-runs"
    assert Settings.model_fields[key.lower()].default is False
    assert f"\n{key}=false\n" in (service / ".env_example").read_text()
    assert f"- {key}=${{{key}:-false}}" in (service / "docker-compose.yml").read_text()


@postgres
@pytest.mark.parametrize("hub", ["off", None])
def test_a_hub_that_was_switched_off_or_rolled_back_ends_the_outage_and_nobody_says_it_works(hub):
    async def test(w):
        watch = w.watch(keep=False)
        await watch.look()
        w.at += timedelta(minutes=30)
        await six(w)
        assert (await watch.look()).reason == "no_receipt"
        for looks in range(2):
            w.at += timedelta(minutes=15)
            await w.said(f"later{looks}")
            await w.ran(f"later{looks}", chat_threads_hub=hub)
            assert await watch.look() is None
        [o] = await w.outages()
        assert o.closed_at and o.detail["ended"] == "not_offered" and "nobody knows whether it works" in w.sent[-1].body_text
    world(test)


@postgres
def test_her_messages_that_the_hub_took_for_somebody_elses_show_in_health():
    async def test(w):
        watch = w.watch(keep=False)
        await watch.look()
        w.at += timedelta(minutes=30)
        await six(w, chat_threads_hub="not_hers")
        assert await watch.look() is None and watch.health()["hub_said"] == {"not_hers": 6} and watch.health()["hub_offers"] is None
    world(test)


@postgres
def test_a_missed_row_is_a_loss_and_never_proof_that_it_works():
    async def test(w):
        watch = await broken(w)
        w.at += timedelta(hours=71)
        await w.kept("m1", "missed", attempts=0)      # the keeper gave m1 up. Nothing went right yet
        for _ in range(2):
            w.at += timedelta(minutes=15)
            await watch.look()
        [o] = await w.outages()
        assert o.closed_at and o.detail["ended"] == "not_seen" and o.detail["never_read"] == 1
        assert "1 message was never read, or only half of it" in w.sent[-1].body_text
    world(test)
