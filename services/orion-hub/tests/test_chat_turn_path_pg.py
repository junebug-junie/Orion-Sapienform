"""One message gets one path, against a REAL Postgres (issue #5683).

Runs the real migration file and the real claim SQL. ``ORION_TEST_PG_URI`` must be a throwaway database:
these tests DROP chat_turn_path and both chat tables.

    docker run -d --rm --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55511:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55511/postgres pytest tests/test_chat_turn_path_pg.py
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest
import pytest_asyncio

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.hub import chat_turn_path as path
from orion.hub.durable_chat_submit import submit_durable_chat_turn
from orion.schemas.chat_turn_run import CHAT_ORION_TURN_WORKFLOW, ChatOrionTurnBriefV1, chat_turn_run_id

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
SQL = Path(__file__).resolve().parents[3] / "services/orion-sql-db"
MIGRATIONS = [SQL / f"manual_migration_chat_turn_path_{v}.sql" for v in ("v1", "v2", "v3")]


@pytest_asyncio.fixture
async def pool():
    asyncpg = pytest.importorskip("asyncpg")
    pool = await asyncpg.create_pool(PG, min_size=1, max_size=8)
    async with pool.acquire() as conn:
        await conn.execute("DROP TABLE IF EXISTS chat_turn_path, chat_reply_refusal, harness_turn_trace, chat_history_log, "
                           "aitown_chat_history_log, durable_admission_runs CASCADE")
        for table in ("chat_history_log", "aitown_chat_history_log"):
            await conn.execute(f"CREATE TABLE {table} (id varchar primary key, prompt text, response text)")
        await conn.execute("CREATE TABLE harness_turn_trace (correlation_id varchar primary key)")
        await conn.execute("CREATE TABLE durable_admission_runs (run_id text primary key, terminal text, control text)")
        for _ in range(2):    # applied twice: the deploy may run it again
            for migration in MIGRATIONS:
                await conn.execute(migration.read_text())
    yield pool
    await pool.close()


async def _claim(pool, corr, session="s1"):
    """None: claimed. Else why not."""
    return await path.claim_durable(pool, chat_correlation_id=corr, session_id=session, message="hi")


async def _begin(pool, corr, session="s1", *, run=(None, None)):
    """A turn of the message's run, which is ``run`` = (terminal, control) in the registry; None: there is no run."""
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM durable_admission_runs WHERE run_id = $1", chat_turn_run_id(corr))
        if run is not None:
            await conn.execute("INSERT INTO durable_admission_runs VALUES ($1, $2, $3)", chat_turn_run_id(corr), *run)
    return await path.begin_durable_turn(pool, chat_correlation_id=corr, session_id=session)


async def _take(pool, corr):
    return await path.take_over_for_live(pool, chat_correlation_id=corr)


async def _saved(pool, corr, response, run_id=None):
    async with pool.acquire() as conn:
        await conn.execute("INSERT INTO chat_history_log (id, response, reply_run_id) VALUES ($1, $2, $3)",
                           corr, response, run_id)


@pytest.mark.asyncio
async def test_a_claimed_message_runs_and_every_retry_may_run(pool):
    assert await _claim(pool, "m1") is None
    assert await _begin(pool, "m1") is None
    assert await _begin(pool, "m1") is None
    assert await _claim(pool, "m1") is None    # the same message submitted again is the same run


@pytest.mark.asyncio
@pytest.mark.parametrize("run", [None, ("failed", None), (None, "cancelled")])
async def test_a_turn_with_no_live_run_behind_it_is_refused_and_live_chat_may_still_answer(pool, run):
    """The request's fields can be forged; the run registry's row is not the sender's to give."""
    await _claim(pool, "m1")
    assert await _begin(pool, "m1", run=run) == path.REFUSED_NO_RUN
    assert await _take(pool, "m1")


@pytest.mark.asyncio
async def test_a_message_live_chat_already_answered_can_not_be_claimed(pool):
    await _saved(pool, "m1", "the live reply")
    assert await _claim(pool, "m1") == path.REFUSED_LIVE
    assert await _begin(pool, "m1") == path.REFUSED_UNKNOWN


@pytest.mark.asyncio
async def test_a_live_reply_saved_after_the_claim_stops_the_durable_turn(pool):
    """Also when the message is submitted again: the old claim row is no longer worth anything."""
    assert await _claim(pool, "m1") is None
    await _saved(pool, "m1", "the live reply")
    assert await _begin(pool, "m1") == path.REFUSED_LIVE
    assert await _claim(pool, "m1") == path.REFUSED_LIVE


@pytest.mark.asyncio
async def test_a_live_reply_committed_while_the_message_was_being_claimed_stops_the_turn(pool):
    async with pool.acquire() as conn:
        saving = conn.transaction()
        await saving.start()
        await conn.execute("INSERT INTO chat_history_log (id, response) VALUES ('m1', 'the live reply')")
        assert await _claim(pool, "m1") is None    # not committed yet, so the claim can not see it
        await saving.commit()
    assert await _begin(pool, "m1") == path.REFUSED_LIVE


@pytest.mark.asyncio
async def test_the_runs_own_saved_reply_does_not_stop_its_retry(pool):
    await _claim(pool, "m1")
    await _saved(pool, "m1", "the run's own reply", chat_turn_run_id("m1"))
    assert await _begin(pool, "m1") is None
    assert await _claim(pool, "m1") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("response", ["", None])
async def test_a_row_with_only_junipers_words_can_still_be_claimed(pool, response):
    await _saved(pool, "m1", response)
    assert await _claim(pool, "m1") is None
    assert await _begin(pool, "m1") is None


@pytest.mark.asyncio
async def test_an_unknown_message_is_refused(pool):
    assert await _begin(pool, "never-claimed") == path.REFUSED_UNKNOWN


@pytest.mark.asyncio
async def test_live_takes_over_first_then_the_durable_turn_is_refused(pool):
    await _claim(pool, "m1")
    assert await _take(pool, "m1") is True
    assert await _begin(pool, "m1") == path.REFUSED_LIVE
    assert await _take(pool, "m1") is False    # one live answer, not two
    assert await _claim(pool, "m1") == path.REFUSED_LIVE


@pytest.mark.asyncio
async def test_the_durable_turn_begins_first_then_live_may_not_answer(pool):
    await _claim(pool, "m1")
    assert await _begin(pool, "m1") is None
    assert await _take(pool, "m1") is False
    assert await _begin(pool, "m1") is None


@pytest.mark.asyncio
async def test_when_both_race_exactly_one_wins(pool):
    for n in range(60):
        corr = f"race-{n}"
        await _claim(pool, corr)
        calls = [_begin(pool, corr), _take(pool, corr)]
        if n % 2:
            took, refused = await asyncio.gather(*reversed(calls))
        else:
            refused, took = await asyncio.gather(*calls)
        assert (refused is None) != took, (corr, refused, took)


@pytest.mark.asyncio
async def test_another_session_can_not_use_the_claim(pool):
    await _claim(pool, "m1", "s1")
    assert await _claim(pool, "m1", "s2") == path.REFUSED_SESSION
    assert await _begin(pool, "m1", "s2") == path.REFUSED_SESSION
    assert await _take(pool, "m1") is True    # the refused turn did not mark it begun


@pytest.mark.asyncio
async def test_an_old_claim_can_not_rewrite_an_old_reply(pool):
    await _claim(pool, "m1")
    async with pool.acquire() as conn:
        await conn.execute("UPDATE chat_turn_path SET claimed_at = now() - interval '6 days 1 minute'")
    assert await _begin(pool, "m1") == path.REFUSED_EXPIRED
    assert await _claim(pool, "m1") == path.REFUSED_EXPIRED


@pytest.mark.asyncio
async def test_only_the_runs_own_reply_is_its_saved_reply(pool):
    from orion.hub.durable_chat_reply import SavedReply, attempt_run, saved_reply
    from test_durable_chat_turn_patch1 import _make_run

    await _saved(pool, "m1", "its reply", chat_turn_run_id("m1"))
    await _saved(pool, "m2", "a live reply")
    await _saved(pool, "m3", "", chat_turn_run_id("m3"))
    async with pool.acquire() as conn:
        await conn.execute("UPDATE chat_history_log SET reply_turn_id = 'a1', reply_attempt = 2 WHERE id = 'm1'")
        await conn.execute("ALTER TABLE harness_turn_trace ADD COLUMN IF NOT EXISTS run_artifact jsonb")
        await conn.execute("INSERT INTO harness_turn_trace (correlation_id, run_artifact) VALUES ('a1', $1::jsonb), "
                           "('a2', '{\"not\": \"a run\"}')", _make_run("its reply").model_dump_json())
    assert await saved_reply(pool, chat_correlation_id="m1") == SavedReply(text="its reply", turn_id="a1", attempt=2)
    for corr in ("m2", "m3", "m4"):
        assert await saved_reply(pool, chat_correlation_id=corr) is None
    assert (await attempt_run(pool, "a1")).final_text == "its reply"
    assert await attempt_run(pool, "a2") is None and await attempt_run(pool, "a9") is None


class _SilentOrch:
    """cortex-orch never answers. ``on_send`` is what happened to the run meanwhile."""

    def __init__(self, on_send=None):
        self.codec, self.on_send, self.sent = OrionCodec(), on_send, 0

    async def rpc_request(self, *_a, **_kw):
        self.sent += 1
        if self.on_send is not None:
            await self.on_send()
        raise TimeoutError("no receipt")


async def _submit(bus, pool, corr, *, sent_at=None):
    brief = ChatOrionTurnBriefV1(chat=CHAT_ORION_TURN_WORKFLOW, chat_correlation_id=corr, session_id="s1",
                                 message="hello", sent_at=sent_at or datetime.now(timezone.utc), timeout_sec=900.0)
    return await submit_durable_chat_turn(
        bus, pool, brief, source=ServiceRef(name="hub", version="0", node="athena"),
        deadline_at=datetime(2026, 12, 23, tzinfo=timezone.utc), max_attempts=2, retry_delay_sec=0.0)


@pytest.mark.asyncio
async def test_a_lost_receipt_hands_the_message_to_live_and_the_run_is_refused(pool):
    corr = str(uuid4())
    out = await _submit(_SilentOrch(), pool, corr)
    assert (out["accepted"], out["live_may_answer"]) == (False, True)
    assert await _begin(pool, corr) == path.REFUSED_LIVE


@pytest.mark.asyncio
async def test_a_lost_receipt_for_a_run_that_already_began_keeps_live_out(pool):
    corr = str(uuid4())
    out = await _submit(_SilentOrch(on_send=lambda: _begin(pool, corr)), pool, corr)
    assert (out["accepted"], out["live_may_answer"]) == (False, False)
    assert await _begin(pool, corr) is None


@pytest.mark.asyncio
async def test_an_answered_message_is_never_submitted(pool):
    corr, bus = str(uuid4()), _SilentOrch()
    await _saved(pool, corr, "the live reply")
    out = await _submit(bus, pool, corr)
    assert (out["accepted"], out["live_may_answer"], bus.sent) == (False, False, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_began", [False, True])
async def test_an_expired_claim_goes_to_live_unless_a_turn_began(pool, turn_began):
    """Submitting it would leave the message with no reply: Hub refuses the turn."""
    corr, bus = str(uuid4()), _SilentOrch()
    await _claim(pool, corr)
    if turn_began:
        await _begin(pool, corr)
    async with pool.acquire() as conn:
        await conn.execute("UPDATE chat_turn_path SET claimed_at = now() - interval '7 days'")
    out = await _submit(bus, pool, corr)
    assert (out["error"], out["live_may_answer"], bus.sent) == (path.REFUSED_EXPIRED, not turn_began, 0)


async def _show(pool, corr, turn, attempt=1):
    return await path.mark_shown(pool, chat_correlation_id=corr, turn_id=turn, attempt=attempt, text=f"reply of {turn}")


@pytest.mark.asyncio
async def test_the_first_reply_she_was_shown_is_never_replaced(pool):
    await _claim(pool, "m1")
    assert await _show(pool, "m1", "a1")
    assert await _show(pool, "m1", "a1")             # the same reply again, to a page that came back
    assert not await _show(pool, "m1", "a2", 2)
    assert (await path.shown_reply(pool, chat_correlation_id="m1"))["shown_text"] == "reply of a1"


@pytest.mark.asyncio
async def test_a_reply_that_did_not_reach_her_page_leaves_room_for_the_next(pool):
    await _claim(pool, "m1")
    await _show(pool, "m1", "a1")
    await path.unmark_shown(pool, chat_correlation_id="m1", turn_id="a2")    # another attempt can not undo it
    assert await path.shown_reply(pool, chat_correlation_id="m1") is not None
    await path.unmark_shown(pool, chat_correlation_id="m1", turn_id="a1")
    assert await path.shown_reply(pool, chat_correlation_id="m1") is None
    assert await _show(pool, "m1", "a2", 2)


@pytest.mark.parametrize("reason", [path.CLOSED_STOPPED, path.CLOSED_DECLINED])
@pytest.mark.asyncio
async def test_a_closed_message_gets_no_attempt_no_live_reply_and_no_notice(pool, reason):
    await _claim(pool, "m1")
    assert await path.close_message(pool, chat_correlation_id="m1", reason=reason)
    assert not await path.close_message(pool, chat_correlation_id="m1", reason=reason)
    assert await _begin(pool, "m1") == path.REFUSED_CLOSED
    assert not await _take(pool, "m1")
    assert not await _show(pool, "m1", "a1")


class _RegistryOrch:
    """cortex-orch in front of the real run registry: a request the registry refuses comes back as failed."""

    def __init__(self, store):
        self.codec, self.store, self.conflicts = OrionCodec(), store, 0

    async def rpc_request(self, _channel, envelope, **_kw):
        from orion.durable_runs.registry_store import SubmissionConflict

        result = {"ok": True, "status": "accepted"}
        try:
            await self.store.submit(envelope.payload["context"]["metadata"]["durable_run"])
        except SubmissionConflict as exc:
            self.conflicts += 1
            result = {"ok": False, "status": "fail", "error": {"type": "SubmissionConflict", "message": str(exc)}}
        return {"data": self.codec.encode(BaseEnvelope(
            kind="cortex.orch.result", source=ServiceRef(name="orch"), correlation_id=envelope.correlation_id,
            payload=result))}


@pytest_asyncio.fixture
async def registry():
    """The real store, in its own schema of the same database."""
    psycopg_pool = pytest.importorskip("psycopg_pool")
    from psycopg.rows import dict_row

    from orion.durable_runs.registry_store import DurableRunRegistryStore

    schema = "chat_path_registry"
    async with psycopg_pool.AsyncConnectionPool(
            PG, min_size=1, max_size=2, open=False,
            kwargs={"autocommit": True, "row_factory": dict_row, "options": f"-csearch_path={schema}"}) as runs:
        async with runs.connection() as conn:
            await conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            await conn.execute(f"CREATE SCHEMA {schema}")
        store = DurableRunRegistryStore(runs)
        await store.setup()
        yield store


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_began", [False, True])
async def test_the_same_message_submitted_with_another_send_time_still_gets_one_reply(pool, registry, turn_began):
    """The registry refuses the second request (issue #5805). Her message is not lost and is not answered twice: live
    chat gets it when no turn of the run began, else the first run answers it, with the first send time."""
    corr, bus, sent = str(uuid4()), _RegistryOrch(registry), datetime(2026, 12, 22, 11, 0, tzinfo=timezone.utc)
    assert (await _submit(bus, pool, corr, sent_at=sent))["accepted"] is True
    assert (await _submit(bus, pool, corr, sent_at=sent))["accepted"] is True    # the same time: the same request
    if turn_began:
        assert await _begin(pool, corr) is None
    out = await _submit(bus, pool, corr, sent_at=sent + timedelta(minutes=5))
    assert bus.conflicts == 2    # both tries of the third submit
    assert (out["accepted"], out["live_may_answer"]) == (False, not turn_began)
    assert await _begin(pool, corr) == (None if turn_began else path.REFUSED_LIVE)
    stored = (await registry.get_run(chat_turn_run_id(corr)))["request"]["brief"]["sent_at"]
    assert datetime.fromisoformat(stored) == sent
