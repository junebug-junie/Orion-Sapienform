"""A chat message never ends in silence, against a REAL Postgres (issue #5699).

Runs the real migrations, the real sweep and the real notice loop. ``ORION_TEST_PG_URI`` must be a throwaway
database: these tests DROP the chat tables and the durable run registry.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from orion.hub import chat_turn_path as path
from orion.hub.durable_chat_submit import build_durable_chat_run_request
from orion.schemas.chat_turn_run import CHAT_ORION_TURN_WORKFLOW, ChatOrionTurnBriefV1, chat_turn_run_id
from scripts.unanswered_chat import UnansweredChatLoop

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
SQL = Path(__file__).resolve().parents[3] / "services/orion-sql-db"
M1, M2 = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"
OLD = timedelta(seconds=path.UNANSWERED_GRACE_SEC + 60)


@pytest_asyncio.fixture
async def pool():
    asyncpg = pytest.importorskip("asyncpg")
    pool = await asyncpg.create_pool(PG, min_size=1, max_size=8)
    async with pool.acquire() as conn:
        await conn.execute("DROP TABLE IF EXISTS chat_turn_path, chat_reply_refusal, chat_history_log, "
                           "aitown_chat_history_log, harness_turn_trace, durable_admission_runs, "
                           "durable_resource_events CASCADE")
        for table in ("chat_history_log", "aitown_chat_history_log"):
            await conn.execute(f"CREATE TABLE {table} (id varchar primary key, prompt text, response text)")
        await conn.execute("CREATE TABLE harness_turn_trace (correlation_id varchar primary key, run_artifact jsonb)")
        await conn.execute("CREATE TABLE durable_admission_runs (run_id text primary key, request jsonb not null, "
                           "terminal text, updated_at timestamptz not null default now(), control text)")
        await conn.execute("CREATE TABLE durable_resource_events (entry_id text primary key, run_id text, event text, "
                           "generated_at timestamptz, payload jsonb not null)")
        for _ in range(2):
            for name in ("chat_turn_path_v1", "chat_turn_path_v2", "chat_turn_path_v3"):
                await conn.execute((SQL / f"manual_migration_{name}.sql").read_text())
    yield pool
    await pool.close()


class _Notify:
    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def attention_request(self, message, **kw):
        self.sent.append(message)
        return SimpleNamespace(ok=self.answers.pop(0) if self.answers else True, detail="down")


class _Runs:
    """durable-runs' GET /runs/<id>."""

    def __init__(self, text=None, *, down=False):
        self.text, self.down, self.asked = text, down, 0

    async def get_run(self, run_id):
        self.asked += 1
        if self.down:
            raise ConnectionError("down")
        return {"status": "completed", "harness_steps": {"turn": {
            "text": self.text, "cut_short": True, "attempts": 3, "turn_correlation_id": "a3"}}}


def _loop(pool, notify, runs=None, **kw):
    return UnansweredChatLoop(pool, notify, bus=object(), runs=runs or _Runs(), **kw)


async def _claimed(pool, corr=M1, *, ago=OLD):
    assert await path.claim_durable(pool, chat_correlation_id=corr, session_id="s1", message="where are  you?") is None
    async with pool.acquire() as conn:
        await conn.execute("UPDATE chat_turn_path SET claimed_at = now() - $1::interval WHERE chat_correlation_id = $2",
                           ago, corr)


async def _run(pool, terminal, corr=M1, *, ago=OLD, error=None, event=True, deadline=timedelta(hours=1)):
    """The registry row and terminal event durable-runs writes, with the request Hub really submits."""
    brief = ChatOrionTurnBriefV1(chat=CHAT_ORION_TURN_WORKFLOW, chat_correlation_id=corr, session_id="s1",
                                 message="how was  your day?", sent_at=datetime.now(timezone.utc),
                                 timeout_sec=600)
    request = build_durable_chat_run_request(brief, deadline_at=datetime.now(timezone.utc) + deadline)
    run_id = chat_turn_run_id(corr)
    async with pool.acquire() as conn:
        await conn.execute("INSERT INTO durable_admission_runs VALUES ($1, $2, $3, now() - $4::interval)",
                           run_id, request.model_dump_json(), terminal, ago)
        if terminal and event:
            await conn.execute("INSERT INTO durable_resource_events (entry_id, payload) VALUES ($1, $2)",
                               f"{run_id}:terminal:{terminal}", json.dumps({"detail": {"error": error}}))


async def _reply(pool, table="chat_history_log", corr=M1):
    async with pool.acquire() as conn:
        await conn.execute(f"INSERT INTO {table} (id, response) VALUES ($1, 'a reply')", corr)


async def _row(pool, corr=M1):
    async with pool.acquire() as conn:
        return await conn.fetchrow("SELECT * FROM chat_turn_path WHERE chat_correlation_id = $1", corr)


@pytest.mark.asyncio
async def test_a_run_that_began_and_died_ends_in_a_notice_with_her_words_and_the_reason(pool):
    await _claimed(pool)
    await _run(pool, None)
    assert await path.begin_durable_turn(pool, chat_correlation_id=M1, session_id="s1") is None
    async with pool.acquire() as conn:
        await conn.execute("UPDATE chat_turn_path SET first_turn_at = now() - $1::interval", OLD)
        await conn.execute("DELETE FROM durable_admission_runs")
    await _run(pool, "failed", error="deadline_exceeded")
    notify = _Notify()
    loop = _loop(pool, notify)
    assert await loop.run_once() == 1
    assert '"how was your day?"' in notify.sent[0] and "run_failed: deadline_exceeded" in notify.sent[0]
    row = await _row(pool)
    assert row["path"] == "live" and row["told_at"] is not None
    # A late turn of the dead run is refused, and she is told once.
    assert await path.begin_durable_turn(pool, chat_correlation_id=M1, session_id="s1") == path.REFUSED_LIVE
    assert await loop.run_once() == 0 and len(notify.sent) == 1


@pytest.mark.asyncio
async def test_a_message_claimed_but_never_registered_is_found(pool):
    """Hub died between the claim and the submit, or the database failed before live chat could take over."""
    await _claimed(pool)
    notify = _Notify()
    assert await _loop(pool, notify).run_once() == 1
    # Her words come from the claim: no run row holds them.
    assert "never_started" in notify.sent[0] and '"where are you?"' in notify.sent[0]


@pytest.mark.asyncio
async def test_a_turn_that_begins_while_the_sweep_waits_is_left_alone(pool):
    """The sweep has already read "no run", then waits for the row the beginning turn holds."""
    await _claimed(pool)
    async with pool.acquire() as conn:
        begun = conn.transaction()
        await begun.start()
        await conn.execute("UPDATE chat_turn_path SET first_turn_at = now() WHERE chat_correlation_id = $1", M1)
        sweep = asyncio.create_task(path.mark_unanswered(pool))
        await asyncio.sleep(0.3)
        assert not sweep.done()
        await begun.commit()
    assert await sweep == []
    assert (await _row(pool))["path"] == "durable"


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal,reason", (("completed", "run_completed: it finished, but no reply was saved"),
                                             ("cancelled", "run_cancelled")))
async def test_a_run_that_ended_without_a_saved_reply_is_found(pool, terminal, reason):
    await _claimed(pool)
    await _run(pool, terminal)
    assert [r["unanswered_reason"] for r in await path.mark_unanswered(pool)] == [reason]


@pytest.mark.asyncio
async def test_a_run_inside_its_deadline_is_left_alone_however_old(pool):
    await _claimed(pool, ago=timedelta(days=5))
    await _run(pool, None, ago=timedelta(days=5))
    assert await path.mark_unanswered(pool) == []
    assert (await _row(pool))["path"] == "durable"


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", (None, "completed"))
async def test_nothing_is_said_inside_the_grace_period(pool, terminal):
    """A submit is still retrying, or the reply is on its way to the table."""
    fresh = timedelta(seconds=path.UNANSWERED_GRACE_SEC - 60)
    await _claimed(pool, ago=OLD if terminal else fresh)
    if terminal:
        await _run(pool, terminal, ago=fresh)
    assert await path.mark_unanswered(pool) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("table", ("chat_history_log", "aitown_chat_history_log"))
async def test_an_answered_message_is_never_reported(pool, table):
    await _claimed(pool)
    await _run(pool, "completed")
    await _reply(pool, table)
    assert await path.mark_unanswered(pool) == []


@pytest.mark.asyncio
async def test_a_failed_notice_is_sent_again_and_a_reply_saved_meanwhile_stops_it(pool):
    await _claimed(pool)
    await _claimed(pool, M2)
    notify = _Notify(False, False)
    loop = _loop(pool, notify)
    assert await loop.run_once() == 0 and (await _row(pool))["told_at"] is None
    await _reply(pool, corr=M2)
    assert await loop.run_once() == 1 and len(notify.sent) == 3
    assert (await _row(pool))["told_at"] is not None and (await _row(pool, M2))["told_at"] is None


@pytest.mark.asyncio
async def test_the_loop_survives_a_database_that_is_down():
    class _Down:
        calls = 0

        def acquire(self):
            self.calls += 1
            raise ConnectionError("down")

    down = _Down()
    loop = _loop(down, _Notify(), poll_sec=0.01)
    await loop.start()
    await asyncio.sleep(0.1)
    await loop.stop()
    assert down.calls > 1


@pytest.mark.asyncio
@pytest.mark.parametrize("past,marked", ((timedelta(minutes=50), []), (timedelta(minutes=70), ["run_overdue"])))
async def test_a_run_stuck_past_its_own_deadline_is_reported(pool, past, marked):
    """Nothing ends it: orion-durable-runs is down, or the run is stuck."""
    await _claimed(pool)
    await _run(pool, None, deadline=-past)
    assert [r["unanswered_reason"] for r in await path.mark_unanswered(pool)] == marked


@pytest.mark.asyncio
@pytest.mark.parametrize("error,event,reason", (
    ("deadline_exceeded", True, "run_failed: deadline_exceeded"),
    (None, True, "run_failed: no error recorded"),
    (None, False, "run_failed: its last event is missing"),
))
async def test_the_reason_says_when_the_error_was_lost(pool, error, event, reason):
    await _claimed(pool)
    await _run(pool, "failed", error=error, event=event)
    assert [r["unanswered_reason"] for r in await path.mark_unanswered(pool)] == [reason]


@pytest.mark.parametrize("ended", ["shown", "stopped", "declined"])
@pytest.mark.asyncio
async def test_a_message_she_read_the_reply_to_or_that_was_closed_is_not_unanswered(pool, ended):
    await _claimed(pool)
    await _run(pool, "failed")
    if ended == "shown":
        await path.mark_shown(pool, chat_correlation_id=M1, turn_id="a1", attempt=1, text="a reply")
    else:
        await path.close_message(pool, chat_correlation_id=M1, reason=ended)
    assert await path.mark_unanswered(pool) == []


async def _resume(pool, *named, session="s1"):
    rows = await path.messages_to_resume(pool, session_id=session, named=list(named), max_age_sec=86400)
    return [row["chat_correlation_id"] for row in rows]


@pytest.mark.asyncio
async def test_a_page_gets_back_what_is_still_open_in_its_session_oldest_first(pool):
    await _claimed(pool, M2, ago=timedelta(minutes=2))
    assert await _resume(pool) == [], "no run was registered, so there is no brief to give back"
    await _run(pool, None, M2)
    await _claimed(pool, M1, ago=timedelta(hours=2))
    await _run(pool, "completed", M1)
    assert await _resume(pool) == [M1, M2]
    assert await _resume(pool, M1, session="s2") == []
    row = (await path.messages_to_resume(pool, session_id="s1", named=[], max_age_sec=86400))[0]
    brief = json.loads(row["brief"]) if isinstance(row["brief"], str) else row["brief"]
    assert ChatOrionTurnBriefV1.model_validate(brief).message == "how was  your day?"


@pytest.mark.parametrize("ended, named, given", [
    ("shown", False, False), ("shown", True, True),      # a dead socket can take a frame: the page still waits
    ("told", False, False), ("told", True, True),
    ("stopped", True, False), ("declined", True, False), ("unanswered", True, False), ("old", True, False)])
@pytest.mark.asyncio
async def test_what_is_over_is_given_back_only_to_a_page_that_still_waits_for_it(pool, ended, named, given):
    await _claimed(pool, ago=timedelta(hours=25) if ended == "old" else OLD)
    await _run(pool, "failed")
    if ended == "shown":
        await path.mark_shown(pool, chat_correlation_id=M1, turn_id="a1", attempt=1, text="a reply")
    elif ended == "told":
        await path.mark_told(pool, chat_correlation_id=M1)
    elif ended == "unanswered":
        assert await path.mark_unanswered(pool)
    elif ended != "old":
        await path.close_message(pool, chat_correlation_id=M1, reason=ended)
    assert await _resume(pool, *([M1] if named else [])) == ([M1] if given else [])


# --- a reply that is only missing from the table ----------------------------


@pytest.fixture
def saves(monkeypatch):
    """What orion-sql-writer would be sent. ``land``: it writes the row."""
    import orion.hub.turn_orchestrator as orch
    import scripts.unanswered_chat as sweep

    got = SimpleNamespace(sent=[], land=None, now=0.0)

    async def _settle(**kw):
        got.sent.append(kw)
        if got.land is not None:
            await _reply(got.land, corr=kw["persist_correlation_id"])

    monkeypatch.setattr(orch, "settle_saved_reply", _settle)
    monkeypatch.setattr(sweep.time, "monotonic", lambda: got.now)
    return got


def _said(saves):
    return [(s["persist_correlation_id"], s["turn_id"], s["persist_attempt"], s["run"].final_text, s["user_message"])
            for s in saves.sent]


@pytest.mark.asyncio
async def test_an_unfinished_reply_is_saved_when_hub_restarted_and_she_stayed_away(pool, saves):
    """Nothing waited for the run's end. The first pass after a long outage must not tell her there is no reply."""
    await _claimed(pool)
    await _run(pool, "completed")
    notify, loop_runs = _Notify(), _Runs("I got this far")
    loop = _loop(pool, notify, loop_runs)
    assert await loop.run_once() == 0
    assert _said(saves) == [(M1, "a3", 3, "I got this far", "how was  your day?")]
    assert (await _row(pool))["path"] == "durable" and notify.sent == []
    await _reply(pool)
    saves.now += 3600
    assert await loop.run_once() == 0 and len(saves.sent) == 1 and loop._saves == {}
    # She comes back: the message is still hers to see.
    assert await _resume(pool) == [M1]


@pytest.mark.parametrize("terminal", ["completed", "failed", "cancelled"])
@pytest.mark.asyncio
async def test_a_reply_she_read_is_saved_again_when_its_save_was_lost(pool, saves, terminal):
    saves.land = pool
    await _claimed(pool)
    await _run(pool, terminal)
    await path.mark_shown(pool, chat_correlation_id=M1, turn_id="a2", attempt=2, text="It is up.")
    runs = _Runs("another text")
    loop = _loop(pool, _Notify(), runs)
    assert await loop.run_once() == 0
    assert _said(saves) == [(M1, "a2", 2, "It is up.", "how was  your day?")] and runs.asked == 0
    saves.now += 3600
    await loop.run_once()
    assert len(saves.sent) == 1


@pytest.mark.parametrize("why", ["just ended", "still runs", "saved", "stopped", "long ago", "failed, nothing shown", "no text"])
@pytest.mark.asyncio
async def test_what_needs_no_save_gets_none(pool, saves, why):
    await _claimed(pool)
    ago = {"just ended": timedelta(seconds=60), "long ago": timedelta(hours=25)}.get(why, OLD)
    await _run(pool, {"still runs": None, "failed, nothing shown": "failed"}.get(why, "completed"), ago=ago)
    if why == "saved":
        await _reply(pool)
    elif why == "stopped":
        await path.close_message(pool, chat_correlation_id=M1, reason="stopped")
    await _loop(pool, _Notify(), _Runs("" if why == "no text" else "a text")).run_once()
    assert saves.sent == []


async def _minutes(loop, saves, until, *, start=0):
    """One pass a minute. Returns the minutes in which she was told something."""
    told = []
    for minute in range(start, until):
        saves.now = minute * 60.0
        if await loop.run_once():
            told.append(minute)
    return told


@pytest.mark.asyncio
async def test_a_save_that_never_lands_is_told_and_then_tried_once_an_hour(pool, saves):
    await _claimed(pool)
    await _run(pool, "completed")
    notify, runs = _Notify(), _Runs("I got this far")
    loop = _loop(pool, notify, runs)
    assert await _minutes(loop, saves, 60) == [33] and "no reply was saved" in notify.sent[0]
    assert len(saves.sent) == 6
    # orion-sql-writer is back an hour later: the text still reaches the table, and she is not told again.
    saves.land = pool
    assert await _minutes(loop, saves, 200, start=60) == []
    assert len(saves.sent) == 7 and len(notify.sent) == 1 and loop._saves == {}
    # She was told there is none, so the late one opens no act: it expects no answer and promises nothing.
    assert [s["open_acts"] for s in saves.sent] == [True] * 6 + [False]
    assert (await _row(pool))["unanswered_at"] is not None


@pytest.mark.asyncio
async def test_durable_runs_being_away_spends_no_try_and_does_not_hold_the_notice_back_for_ever(pool, saves):
    await _claimed(pool)
    await _run(pool, "completed")
    notify, runs = _Notify(), _Runs("I got this far", down=True)
    loop = _loop(pool, notify, runs)
    assert await _minutes(loop, saves, 20) == [] and (runs.asked, saves.sent) == (20, [])
    assert loop._saves[M1].tries == 0
    assert await _minutes(loop, saves, 60, start=20) == [33]
    # It is back: the reply it held is saved on the next hourly try.
    runs.down, saves.land = False, pool
    assert await _minutes(loop, saves, 120, start=60) == []
    assert [s["run"].final_text for s in saves.sent] == ["I got this far"] and len(notify.sent) == 1


@pytest.mark.asyncio
async def test_a_run_that_ended_with_no_text_is_asked_once_and_told_at_once(pool, saves):
    await _claimed(pool)
    await _run(pool, "completed")
    runs = _Runs("")
    assert await _minutes(_loop(pool, _Notify(), runs), saves, 30) == [0]
    assert (runs.asked, saves.sent) == (1, [])


@pytest.mark.asyncio
async def test_a_shown_reply_that_never_lands_is_tried_once_an_hour_and_never_told(pool, saves):
    await _claimed(pool)
    await _run(pool, "failed")
    await path.mark_shown(pool, chat_correlation_id=M1, turn_id="a2", attempt=2, text="It is up.")
    notify = _Notify()
    assert await _minutes(_loop(pool, notify), saves, 200) == []
    assert len(saves.sent) == 8 and notify.sent == []    # six, then minutes 93 and 153
