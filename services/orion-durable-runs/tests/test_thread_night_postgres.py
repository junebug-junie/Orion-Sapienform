"""memory.thread_night against a real Postgres: what it reads, its one write, and the clock that starts it.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema.
"""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1]), str(Path(__file__).parent)]

from langgraph.checkpoint.memory import InMemorySaver

from test_admitted_graph import CFG, World
from thread_night_world import BREAD, DAY, DOG, MISSED, MORNING, MOVES, NIGHT, NOTHING, THREADS, TURNS, Model, graph, initial
from app import thread_night_store as store
from app.thread_night_graph import ThreadNightDeps
from app.thread_night_poll import ThreadNightTicker
from orion.memory.threads.tests.helpers import fix, move, tid
from orion.schemas.chat_thread import DroppedV1, ThreadNightV1

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
MIGRATION = ROOT / "services/orion-sql-db/manual_migration_chat_threads_v1.sql"
OTHER_TABLES = """
CREATE TABLE chat_history_log (id varchar PRIMARY KEY, correlation_id varchar, source varchar, session_id varchar, turn_origin varchar, client_meta jsonb,
    prompt text, response text, created_at timestamp);
CREATE TABLE person (person_id text PRIMARY KEY, display_name text, merged_into text, status text);
CREATE TABLE person_fact (person_id text, category text, value_text text, removed_at timestamptz, created_at timestamptz);
CREATE TABLE dream_day (day date PRIMARY KEY);
CREATE TABLE durable_admission_runs (run_id text PRIMARY KEY, terminal text, created_at timestamptz, updated_at timestamptz);
"""
LATER = date(2026, 3, 3)


def with_tables(test):
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    async def run():
        schema = f"thread_night_{uuid4().hex[:12]}"
        admin = await AsyncConnection.connect(DSN, autocommit=True)
        await admin.execute(f"CREATE SCHEMA {schema}")
        pool = AsyncConnectionPool(DSN, min_size=1, max_size=4, open=False,
                                   kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row, "options": f"-c search_path={schema}"})
        try:
            await pool.open(wait=True)
            async with pool.connection() as conn:
                await conn.execute(MIGRATION.read_text(encoding="utf-8"), prepare=False)
                await conn.execute(OTHER_TABLES, prepare=False)
                for n, t in enumerate(TURNS):
                    await conn.execute("INSERT INTO chat_history_log VALUES (%s, %s, 'hub_ws', 's', NULL, '{}', %s, %s, %s)",
                                       (str(n), t.turn_id, t.juniper, t.orion, t.said_at.replace(tzinfo=None)))
                await conn.execute("INSERT INTO chat_history_log VALUES ('x', 'x', 'hub_ws', 's', NULL, '{\"room_claude\": true}', 'not hers', '', %s)", (MORNING.replace(tzinfo=None),))
            await test(pool)
        finally:
            await pool.close()
            await admin.execute(f"DROP SCHEMA {schema} CASCADE")
            await admin.close()
    asyncio.run(run())


async def seed(pool, moves=MOVES, turns=TURNS, day=DAY):
    """The keeper's work: threads, moves and one keep row for each turn."""
    async with pool.connection() as conn, conn.transaction():
        for record in (*THREADS, *moves):
            await store._save(conn, record)
        for t in turns:
            await conn.execute("INSERT INTO chat_thread_keep (turn_id, outcome, attempts, asked_at, finished_at) VALUES (%s, 'kept', 1, %s, %s)", (t.turn_id, t.said_at, t.said_at))


def deps(pool, model):
    return ThreadNightDeps(lambda day: store.day_turns(pool, day), lambda ids: store.turns_by_id(pool, ids), lambda through: store.world(pool, through), lambda: store.people(pool),
                           lambda day: store.refused_before(pool, day), lambda **kw: store.save(pool, **kw), model)


async def night(pool, model):
    seat = World()
    seat.now = NIGHT
    seat.grant()
    return await graph(seat, InMemorySaver(), None, model, deps(pool, model)).ainvoke(initial(), CFG)


async def rows(pool, sql, args=None):
    async with pool.connection() as conn:
        return await store._all(conn, sql, args)


def test_a_whole_night_is_saved_once():
    async def body(pool):
        await seed(pool)
        assert [t.turn_id for t in await store.day_turns(pool, DAY)] == ["a", "b"]      # not the one that is not hers
        state = await night(pool, Model(MISSED, BREAD, DOG))
        assert state["saved"]["saved"] and state["saved"]["told"] == 2
        [row] = await rows(pool, "SELECT * FROM chat_thread_night")
        assert (row["day"], row["outcome"], row["moves_added"], row["told"]) == (DAY, "done", 1, 2)
        assert [r["made_by"] for r in await rows(pool, "SELECT made_by FROM chat_thread_move ORDER BY seq")] == ["keeper", "keeper", "night"]
        again = await night(pool, Model(NOTHING))
        assert again["saved"] == {"saved": False, "outcome": "done"} and len(await rows(pool, "SELECT 1 FROM chat_thread_telling")) == 2
    with_tables(body)


def test_a_second_telling_adds_a_version_and_leaves_what_changed_to_orion():
    async def body(pool):
        await seed(pool)
        await night(pool, Model(MISSED, BREAD, DOG))
        await rows(pool, "UPDATE chat_thread_night SET outcome = 'failed' RETURNING 1")
        async with pool.connection() as conn:
            await store._save(conn, fix("again", "dog", NIGHT + timedelta(hours=1), None, n=1))
        seat = World()
        seat.now = NIGHT + timedelta(hours=2)
        seat.grant()
        model = Model(NOTHING, DOG)
        await graph(seat, InMemorySaver(), None, model, deps(pool, model)).ainvoke(initial(), CFG)
        assert [(r["version"], r["why_now"]) for r in await rows(pool, "SELECT version, why_now FROM chat_thread_telling WHERE thread_id = %s ORDER BY version", (tid("dog"),))] == [
            (1, "first"), (2, "orion_asked")]
        [note] = await rows(pool, "SELECT kind, owed_by, made_by, source_ref FROM chat_thread_move WHERE source_ref IS NOT NULL")
        assert note == {"kind": "asks", "owed_by": "orion", "made_by": "night", "source_ref": "telling:2"}
        assert await rows(pool, "SELECT 1 FROM chat_thread_move WHERE kind = 'changed'") == []
    with_tables(body)


def test_a_thread_that_orion_fixed_while_the_night_ran_is_not_told_from_the_old_memory():
    async def body(pool):
        await seed(pool)

        class Meanwhile(Model):
            async def __call__(self, prompt, **kw):
                if len(self.asked) == 2:
                    async with pool.connection() as conn:
                        await store._save(conn, fix("cut", "dog", NIGHT + timedelta(minutes=1), "a", n=2, responds_to=MOVES[1].move_id, right_place="none"))
                return await super().__call__(prompt, **kw)

        state = await night(pool, Meanwhile(MISSED, BREAD, DOG))
        assert (state["saved"]["told"], state["saved"]["waiting"]) == (1, 1)
        assert [r["thread_id"] for r in await rows(pool, "SELECT thread_id FROM chat_thread_telling")] == [tid("bread")]
        [row] = await rows(pool, "SELECT refused FROM chat_thread_night")
        assert row["refused"] == [{"reason": "changed_while_told", "offered": {"thread_id": str(tid("dog"))}}]
    with_tables(body)


def test_a_save_that_breaks_leaves_nothing():
    async def body(pool):
        await seed(pool)
        bad = ThreadNightV1(day=DAY, outcome="done", prompt_version="p", latency_ms=0, finished_at=NIGHT).model_copy(update={"outcome": "nonsense"})
        with pytest.raises(Exception, match="chat_thread_night_outcome_check"):
            await store.save(pool, night=bad, moves=[fix("cut", "dog", NIGHT, "a", n=4, responds_to=MOVES[1].move_id)])
        assert len(await rows(pool, "SELECT 1 FROM chat_thread_move")) == 2
    with_tables(body)


def test_the_keepers_number_of_tries_is_the_same_here():
    keeper = (ROOT / "services/orion-memory-consolidation/app/chat_threads.py").read_text(encoding="utf-8")
    assert f"\nTRIES = {store.KEEP_TRIES}\n" in keeper.replace("  #", "\n")
    assert f"\nLOOK_BACK = timedelta(hours={store.READ_BACK // timedelta(hours=1)})\n" in keeper      # and how far it looks back


# --- the clock ---------------------------------------------------------------------------------


def clock(pool, now, submitted, **settings):
    async def submit(request):
        submitted.append(request)
        async with pool.connection() as conn:
            await conn.execute("INSERT INTO durable_admission_runs VALUES (%s, NULL, %s, %s)", (request.run_id, now, now))

    values = {"chat_threads_night_start_hour_local": 1, "chat_threads_night_end_hour_local": 5, "chat_threads_night_route": "memory_distill", "chat_threads_night_work_sec": 1800.0,
              "chat_threads_night_enabled": True, "dream_day_enabled": True, "dream_day_start_hour_local": 1, "dream_day_end_hour_local": 3, **settings}
    return ThreadNightTicker(settings=SimpleNamespace(**values), pool=pool, submit=submit, now=lambda: now)


async def end_run(pool, run_id, terminal):
    await rows(pool, "UPDATE durable_admission_runs SET terminal = %s WHERE run_id = %s RETURNING 1", (terminal, run_id))


def test_the_clock_waits_for_the_keeper_and_for_the_dream_and_starts_one_run():
    async def body(pool):
        sent = []
        assert (await clock(pool, NIGHT, sent).tick_once()).decision == "not_begun"
        await seed(pool, turns=TURNS[:1])
        first = await clock(pool, NIGHT, sent).tick_once()
        assert first.decision == "waiting" and "1 of the day's turns" in first.why
        await rows(pool, "INSERT INTO chat_thread_keep (turn_id, outcome, attempts, asked_at, finished_at) VALUES ('b', 'failed', 1, now(), now()) RETURNING 1")
        assert "1 of the day's turns" in (await clock(pool, NIGHT, sent).tick_once()).why      # the keeper will try it again
        await rows(pool, "UPDATE chat_thread_keep SET attempts = 3 WHERE turn_id = 'b' RETURNING 1")
        assert "day dream" in (await clock(pool, NIGHT, sent).tick_once()).why
        assert (await clock(pool, NIGHT + timedelta(hours=1), sent).tick_once(dry_run=True)).decision == "would_submit"      # its hours are over
        await rows(pool, "INSERT INTO dream_day VALUES (%s) RETURNING 1", (DAY,))
        got = await clock(pool, NIGHT, sent).tick_once()
        [request] = sent
        assert (got.decision, request.run_id, request.brief.day, request.brief.llm_route) == ("submitted", "thread-night-2026-03-02", DAY, "memory_distill")
        assert request.brief.start_by == datetime(2026, 3, 3, 12, 0, tzinfo=timezone.utc) < request.admission.deadline_at
        assert (await clock(pool, NIGHT, sent).tick_once()).decision == "in_flight"
    with_tables(body)


def test_a_failed_night_is_tried_once_more_and_then_the_row_says_so():
    async def body(pool):
        sent = []
        await seed(pool)
        await rows(pool, "INSERT INTO dream_day VALUES (%s) RETURNING 1", (DAY,))
        await clock(pool, NIGHT, sent).tick_once()
        await end_run(pool, "thread-night-2026-03-02", "failed")
        assert (await clock(pool, NIGHT + timedelta(minutes=10), sent).tick_once()).decision == "waiting"
        assert (await clock(pool, NIGHT + timedelta(minutes=30), sent).tick_once()).run_id == "thread-night-2026-03-02-a2"
        await end_run(pool, "thread-night-2026-03-02-a2", "failed")
        assert (await clock(pool, NIGHT + timedelta(minutes=60), sent).tick_once()).decision == "spent"
        done = await clock(pool, NIGHT + timedelta(hours=4), sent).tick_once()
        assert done.decision == "wrote_not_run" and done.owed_days == ["2026-03-02"]
        [row] = await rows(pool, "SELECT outcome, refused FROM chat_thread_night")
        assert row["outcome"] == "not_run" and "ended as failed" in row["refused"][0]["reason"]
        assert (await clock(pool, NIGHT + timedelta(hours=5), sent).tick_once()).decision == "outside_hours"      # said once
    with_tables(body)


def test_a_missed_day_is_read_first_the_next_night():
    async def body(pool):
        sent = []
        await seed(pool)
        await clock(pool, NIGHT + timedelta(hours=8), sent).tick_once()
        [row] = await rows(pool, "SELECT day, outcome, refused FROM chat_thread_night")
        assert (row["day"], row["outcome"], row["refused"][0]["reason"]) == (DAY, "not_run", "no run was started in its hours")
        got = await clock(pool, NIGHT + timedelta(days=1), sent).tick_once()
        assert (got.day, got.owed_days) == ("2026-03-02", ["2026-03-02", "2026-03-03"]) and sent[0].brief.day == DAY
        await end_run(pool, sent[0].run_id, "completed")
        await store.save(pool, night=ThreadNightV1(day=DAY, outcome="done", prompt_version="p", latency_ms=0, finished_at=NIGHT + timedelta(days=1)))
        assert (await rows(pool, "SELECT outcome FROM chat_thread_night")) == [{"outcome": "done"}]
        assert (await clock(pool, NIGHT + timedelta(days=1, hours=1), sent).tick_once()).day == "2026-03-03"
    with_tables(body)


def test_every_day_that_did_not_run_has_a_row_and_an_old_day_waits_for_the_keeper_too():
    async def body(pool):
        sent = []
        await seed(pool, turns=TURNS[:1])
        away = await clock(pool, NIGHT + timedelta(days=9, hours=8), sent).tick_once()      # the service was down for nine nights
        got = await rows(pool, "SELECT day, outcome FROM chat_thread_night ORDER BY day")
        assert away.decision == "wrote_not_run" and [r["day"] for r in got] == [DAY + timedelta(days=n) for n in range(10)] and {r["outcome"] for r in got} == {"not_run"}
        await rows(pool, "DELETE FROM chat_thread_night RETURNING 1")
        await rows(pool, "INSERT INTO dream_day VALUES (%s) RETURNING 1", (LATER,))
        next_night = await clock(pool, NIGHT + timedelta(days=1), sent).tick_once()
        assert next_night.decision == "submitted" and sent[0].brief.day == LATER      # DAY still waits: one of its turns is not kept yet
        by_hand = await clock(pool, NIGHT + timedelta(days=1), []).submit_for(DAY)
        assert by_hand.decision == "in_flight"
        await end_run(pool, sent[0].run_id, "completed")
        assert "1 of the day's turns" in (await clock(pool, NIGHT + timedelta(days=1), []).submit_for(DAY)).why
    with_tables(body)


def test_a_day_does_not_wait_for_a_message_the_keeper_will_never_read():
    """The keeper looks back 72 hours. A message that failed once and is older stays as it is, so the day is told without it."""
    async def body(pool):
        await seed(pool, turns=TURNS[:1])
        await rows(pool, "INSERT INTO chat_thread_keep (turn_id, outcome, attempts, asked_at, finished_at) VALUES ('b', 'failed', 1, now(), now()) RETURNING 1")
        said = TURNS[1].said_at
        assert "1 of the day's turns" in (await clock(pool, said + timedelta(hours=71), []).submit_for(DAY)).why
        assert (await clock(pool, said + timedelta(hours=73), []).submit_for(DAY)).decision == "submitted"
    with_tables(body)


def test_a_message_the_keeper_gave_up_as_missed_is_finished_and_does_not_hold_the_day():
    """"missed" is the keeper's own word that nobody will read it. Also when that was said of a reply that was saved late, after the first read."""
    async def body(pool):
        await seed(pool, turns=TURNS[:1])
        soon = TURNS[1].said_at + timedelta(hours=71)      # inside the 72 hours, so only the row can say it
        keep = "INSERT INTO chat_thread_keep (turn_id, read_no, outcome, attempts, finished_at) VALUES ('b', %s, %s, %s, now()) RETURNING 1"
        assert "1 of the day's turns" in (await clock(pool, soon, []).submit_for(DAY)).why
        await rows(pool, keep, (1, "missed", 0))
        sent = []
        assert (await clock(pool, soon, sent).submit_for(DAY)).decision == "submitted"
        await end_run(pool, sent[0].run_id, "failed")
        await rows(pool, "UPDATE chat_thread_keep SET outcome = 'kept', attempts = 1 WHERE turn_id = 'b' RETURNING 1")
        await rows(pool, keep, (2, "missed", 0))
        assert (await clock(pool, soon, []).submit_for(DAY)).decision == "submitted"
    with_tables(body)


def test_by_hand_any_hour_but_not_twice_and_not_an_old_day():
    async def body(pool):
        sent, noon = [], NIGHT + timedelta(hours=10)
        await seed(pool)
        assert (await clock(pool, noon, sent).submit_for(date(2026, 1, 1))).decision == "day_out_of_range"
        assert (await clock(pool, noon, sent).submit_for(DAY)).decision == "submitted" and sent[0].brief.start_by is None
        assert (await clock(pool, noon, sent).submit_for(DAY)).decision == "in_flight"
        await end_run(pool, sent[0].run_id, "completed")
        await store.save(pool, night=ThreadNightV1(day=DAY, outcome="partly_read", prompt_version="p", latency_ms=0, finished_at=noon))
        assert (await clock(pool, noon, sent).submit_for(DAY)).decision == "complete"
    with_tables(body)


def test_by_hand_works_with_the_clock_off_from_the_route_to_the_saved_night(monkeypatch):
    """CHAT_THREADS_NIGHT_ENABLED=false: nothing starts by itself, and one night can still be started."""
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")      # read once, when app.main is imported
    from app import main, thread_night_poll

    async def body(pool):
        sent, stop = [], asyncio.Event()
        await seed(pool)
        model = clock(pool, NIGHT, sent, chat_threads_night_enabled=False)
        on, task = thread_night_poll.start(settings=clock(pool, NIGHT, sent).settings, pool=pool, submit=model.submit, stop=stop)
        assert task is not None
        stop.set()
        await task
        ticker, task = thread_night_poll.start(settings=model.settings, pool=pool, submit=model.submit, stop=asyncio.Event())
        assert task is None and ticker.health()["decision"] == "clock_off"
        ticker.now = lambda: NIGHT
        monkeypatch.setattr(main, "thread_night", ticker)
        assert (await main.thread_night_plan())["decision"] == "clock_off" and (await main.thread_night_plan(DAY.isoformat()))["decision"] == "would_submit" and sent == []
        assert (await main.thread_night_run(DAY.isoformat()))["decision"] == "submitted"
        [request] = sent
        seat = World()
        seat.now = NIGHT
        seat.grant()
        answers = Model(MISSED, BREAD, DOG)
        brief = request.brief.model_dump(mode="json")
        state = await graph(seat, InMemorySaver(), None, answers, deps(pool, answers)).ainvoke({**initial(), "run_id": request.run_id, "brief": brief}, CFG)
        assert state["saved"] == {**state["saved"], "saved": True, "outcome": "done", "told": 2}
        assert await rows(pool, "SELECT day, outcome FROM chat_thread_night") == [{"day": DAY, "outcome": "done"}]
        await end_run(pool, request.run_id, "completed")
        with pytest.raises(main.HTTPException) as e:
            await main.thread_night_run(DAY.isoformat())
        assert e.value.status_code == 409 and e.value.detail["decision"] == "complete"
        monkeypatch.setattr(main, "thread_night", None)
        with pytest.raises(main.HTTPException) as e:
            await main.thread_night_run(DAY.isoformat())
        assert e.value.status_code == 503
    with_tables(body)


# --- the leak guard ----------------------------------------------------------------------------


def words_in(value):
    """Every text in a row, also inside its JSON."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from words_in(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from words_in(v)


def test_the_leak_guard_reads_every_word_a_night_writes():
    """Whatever text is in a row the night wrote, and is long enough to be looked for, is refused on GitHub. A column added later is caught here."""
    from psycopg.rows import tuple_row

    from orion.memory import mesh_edge
    from orion.memory.threads.checks import Turn

    first = Turn("a", "The oven ran much too hot on Monday evening. The dog limps on his back left leg.", "Noted, and I will ask about it.", MORNING)
    second = Turn("b", "The bread was late because the oven ran much too hot. We should also sell the old green boat.", "I am sorry to hear it.", MORNING + timedelta(hours=1))
    long_ago = [move("opens", "bread", MORNING, "a", "The oven ran much too hot on Monday evening.", seq=1), move("opens", "dog", MORNING + timedelta(minutes=1), "a", "The dog limps on his back left leg.", seq=2)]
    look = {**NOTHING, "moves": [
        {"message": "m2", "half": "juniper", "quote": "The bread was late because the oven ran much too hot.", "thread": "t1", "kind": "adds"},
        {"message": "m2", "half": "juniper", "quote": "We should also sell the old green boat.", "thread": "new", "kind": "opens", "title": "Sell the boat that is old and green"},
        {"message": "m2", "half": "juniper", "quote": "These words are in no message at all.", "thread": "t1", "kind": "adds"}]}
    cause = {"from": "v1", "to": "v2", "quote": "because the oven ran much too hot"}
    bread = {"title": "Late bread and a very hot oven", "gist": "The bread was late on the day the oven ran hot.", "story": [
        {"text": "Juniper said the bread was late because the oven ran too hot.", "messages": ["m2.juniper"], "cause": cause},
        {"text": "A sentence that rests on no message is dropped.", "messages": [], "cause": None}]}
    dog = {"title": "The leg of the dog at the back", "gist": "The dog limps on one of his back legs.", "story": [{"text": "Juniper said that the dog limps on his back left leg.", "messages": ["m1.juniper"], "cause": None}]}
    refused = {"title": "The boat", "gist": "They want to sell a boat they do not have.", "story": [{"text": "Nobody in this story is named by a message.", "messages": [], "cause": None}]}

    async def body(pool):
        async with pool.connection() as conn:
            for t in (first, second):
                await conn.execute("UPDATE chat_history_log SET prompt = %s, response = %s WHERE id = (SELECT id FROM chat_history_log WHERE correlation_id = %s)", (t.juniper, t.orion, t.turn_id))
        await seed(pool, moves=long_ago)
        state = await night(pool, Model(look, bread, dog, refused))
        assert state["saved"]["told"] == 2 and state["saved"]["untold"] == 1

        lived = mesh_edge.THREAD_MEMORY_SQL
        async with pool.connection() as conn:
            told = await (await conn.cursor(row_factory=tuple_row).execute(lived)).fetchall()
            kept = [r["text"] for r in await store._all(conn, mesh_edge.THREAD_WORDS_SQL, None)]
        guard = mesh_edge.MeshEdgeGuard.from_texts(told)
        guard.chat = mesh_edge.chat_guard([], [], kept)
        looked_for = {}
        for table in ("chat_thread", "chat_thread_move", "chat_thread_telling", "chat_thread_night"):
            for row in await rows(pool, f"SELECT * FROM {table}"):
                for column, value in row.items():
                    for text in words_in(value):
                        if len(mesh_edge.normalize(text).split()) >= mesh_edge.MIN_WORDS and " " in text:
                            looked_for.setdefault((table, column), []).append(text)
                            assert guard.public_hits(f"I read this: {text}"), (table, column, text)
        assert set(looked_for) == {("chat_thread", "title"), ("chat_thread_move", "quote"), ("chat_thread_telling", "title"), ("chat_thread_telling", "gist"),
                                   ("chat_thread_telling", "story"), ("chat_thread_night", "refused")}
        assert "because the oven ran much too hot" in looked_for["chat_thread_telling", "story"]
        assert guard.find("I read this: The bread was late on the day the oven ran hot.")       # a telling is held back from an email too
    with_tables(body)


def test_a_table_that_is_not_there_shows_and_does_not_stop_the_clock():
    async def body(pool):
        await seed(pool)
        async with pool.connection() as conn:
            await conn.execute("DROP TABLE chat_thread_night")
        ticker = clock(pool, NIGHT, [])
        await ticker.tick_once()
        assert ticker.health()["decision"] == "unreadable" and "chat_thread_night" in ticker.health()["why"]
    with_tables(body)


def test_the_threads_refused_last_night_go_last():
    async def body(pool):
        for day, name in ((DAY, "dog"), (LATER, "bread")):
            await store.save(pool, night=ThreadNightV1(day=day, outcome="done", prompt_version="p", latency_ms=0, finished_at=NIGHT + timedelta(days=(day - DAY).days),
                                                       refused=[DroppedV1(reason="not_told:no_story", offered={"thread_id": str(tid(name))}), DroppedV1(reason="unknown_thread", offered={"x": 1})]))
        await store.save(pool, night=ThreadNightV1(day=date(2026, 3, 4), outcome="not_run", prompt_version="p", latency_ms=0, finished_at=NIGHT + timedelta(days=2)))
        assert await store.refused_before(pool, date(2026, 3, 5)) == [tid("bread")]      # a night that did not run forgets nothing
    with_tables(body)
