"""The six tables in a real Postgres: they take every record whole, refuse what the design refuses, and keep the order of moves.

``ORION_MEMORY_EPISODE_TEST_DATABASE_URL`` is the admin URL of a throw-away server. Each test makes its own database and drops it.
"""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from pathlib import Path

import pytest

from orion.memory.threads import store
from orion.memory.threads.tests.helpers import at, fix, move, thread, tid
from orion.schemas.chat_thread import (
    CauseV1, CheckedMoveV1, DroppedV1, FoundThreadV1, KeeperShownV1, LeftOutV1, MessageRefV1, StorySentenceV1, ThreadKeepV1, ThreadNightV1, ThreadOutageV1,
    ThreadTellingV1)

ROOT = Path(__file__).resolve().parents[4]
MIGRATION = ROOT / "services/orion-sql-db/manual_migration_chat_threads_v1.sql"
GRANT = ROOT / "scripts/sql/2026-12-29_grant_orion_readonly_chat_threads.sql"
ADMIN_DSN = os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
NUL, HALF = chr(0), chr(0xD83D)      # Postgres text takes neither, and a model can write both
SHOWN = KeeperShownV1(now=at(1), recent_turns=["t0"], open_threads=[tid("dog")], older_threads=[FoundThreadV1(thread_id=tid("vet"), rank=1, score=0.25)],
                      tellings={tid("vet"): 2}, seen_through_seq=4)


def world(test):
    """Run ``test(connect)`` with the migration applied, twice."""
    import asyncpg

    async def go():
        name = f"threads_{uuid.uuid4().hex[:12]}"
        admin = await asyncpg.connect(ADMIN_DSN)
        opened = []
        await admin.execute(f"CREATE DATABASE {name}")

        async def connect():
            opened.append(await asyncpg.connect(ADMIN_DSN, database=name))
            return opened[-1]

        try:
            conn = await connect()
            for _ in range(2):
                await conn.execute(MIGRATION.read_text(encoding="utf-8"))
            await test(connect)
        finally:
            for c in opened:
                await c.close()
            await admin.execute(f"DROP DATABASE {name} WITH (FORCE)")
            await admin.close()

    asyncio.run(go())


def keep(**more):
    return ThreadKeepV1(**{**dict(turn_id="t1", outcome="kept", attempts=1, shown=SHOWN, input_sha256="a", juniper_sha256="b", raw_answer="{" + NUL + "}", asked_at=at(1),
                                  dropped=[DroppedV1(reason="bad_shape", offered={"quote": f"half {HALF} and {NUL}"})], left_out=LeftOutV1(open_threads=[tid("x")]),
                                  model="m", prompt_version="p@1", latency_ms=7, finished_at=at(1)), **more})


def telling(version=1):
    story = [StorySentenceV1(id="s1", text="It was a sprain.", messages=[MessageRefV1(id="t1", side="juniper")], basis="orion_reading",
                             cause=CauseV1(from_move=uuid.uuid4(), to_move=uuid.uuid4()))]
    return ThreadTellingV1(thread_id=tid("dog"), version=version, title="The dog", gist="A limp.", story=story, why_now="first", model="m", prompt_version="p@1",
                           run_id="r", created_at=at(9))


def night(**more):
    return ThreadNightV1(**{**dict(day=at(0).date(), outcome="done", turns_read=3, checked=[CheckedMoveV1(move_id=uuid.uuid4(), thread_id=tid("dog"), belongs=True)],
                                   refused=[DroppedV1(reason="unknown_message")], prompt_version="p@1", latency_ms=5, finished_at=at(17)), **more})


async def _saved(conn, threads, moves):
    async with conn.transaction():
        return await store.save_moves(conn, threads, moves)


def test_every_record_comes_back_as_it_went_in():
    async def test(connect):
        conn = await connect()
        columns = {r["table_name"]: set(r["c"]) for r in await conn.fetch(
            "SELECT table_name, array_agg(column_name::text) AS c FROM information_schema.columns WHERE table_schema = 'public' GROUP BY 1")}
        for record, table in store.TABLES.items():
            assert columns[table] == set(record.model_fields), table

        moves = [move("opens", "dog", at(1), "t3", "The dog's been limping."),
                 fix("cut", "dog", at(2), "t9", responds_to=uuid.uuid4(), right_place="new", other_thread=tid("vet"), read_turns=["t3"], prompted_by=uuid.uuid4()),
                 fix("stands", None, at(3), "t3", side="juniper", right_place="none", read_turns=[]),
                 move("happens", "dog", at(4), "t4", "It's a sprain.", closes=True, by_model="m")]
        threads = [thread("dog"), thread("vet")]
        assert await _saved(conn, threads, moves) == 4 and await _saved(conn, threads, moves) == 0
        back = await store.load_moves(conn)
        assert [m.model_copy(update={"seq": None}) for m in back] == moves and [m.seq for m in back] == sorted(m.seq for m in back)
        assert sorted(await store.load_threads(conn), key=str) == sorted(threads, key=str)

        assert await store.save_keep(conn, keep())
        row = store.from_row(ThreadKeepV1, await conn.fetchrow("SELECT * FROM chat_thread_keep"))
        assert row.raw_answer == "{}" and row.dropped[0].offered == {"quote": "half ? and "}
        assert row == keep(raw_answer="{}", dropped=row.dropped)
        for n in (1, 2):
            assert await store.save_telling(conn, telling(n))
        assert not await store.save_telling(conn, telling(2)) and (await store.load_newest_tellings(conn))[tid("dog")].version == 2
        assert await store.save_night(conn, night(outcome="not_run")) and await store.save_night(conn, night()) and not await store.save_night(conn, night(told=5))
        assert store.from_row(ThreadNightV1, await conn.fetchrow("SELECT * FROM chat_thread_night")).told == 0
        out = ThreadOutageV1(outage_id=uuid.uuid4(), reason="too_hot", started_at=at(1), detail={"messages": 3})
        await conn.execute(store.insert_sql(ThreadOutageV1), *store.params(out).values())
        assert store.from_row(ThreadOutageV1, await conn.fetchrow("SELECT * FROM chat_thread_outage")) == out

    world(test)


def test_a_finished_turn_has_one_row_and_a_second_read_has_its_own():
    async def test(connect):
        conn = await connect()
        waiting = ThreadKeepV1(turn_id="t1", outcome="waiting", attempts=0, refused=1, last_refusal="shed:cabinet_hot", asked_at=at(1))
        assert await store.save_keep(conn, waiting) and await store.save_keep(conn, keep(outcome="failed")) and await store.save_keep(conn, keep())
        assert not await store.save_keep(conn, keep(outcome="nothing")) and not await store.save_keep(conn, waiting)
        assert await store.save_keep(conn, keep(read_no=2))
        assert [(r["read_no"], r["outcome"]) for r in await conn.fetch("SELECT * FROM chat_thread_keep ORDER BY read_no")] == [(1, "kept"), (2, "kept")]

    world(test)


BAD = {
    "move kind": "UPDATE chat_thread_move SET kind = 'hums'", "side": "UPDATE chat_thread_move SET side = 'guest'", "owed_by": "UPDATE chat_thread_move SET owed_by = 'dog'",
    "made_by": "UPDATE chat_thread_move SET made_by = 'claude'", "right_place": "UPDATE chat_thread_move SET right_place = 'there'",
    "why_now": "UPDATE chat_thread_telling SET why_now = 'bored'", "keep outcome": "UPDATE chat_thread_keep SET outcome = 'fine'",
    "night outcome": "UPDATE chat_thread_night SET outcome = 'fine'", "outage reason": "UPDATE chat_thread_outage SET reason = 'tired'",
    "a move with no thread": "UPDATE chat_thread_move SET thread_id = NULL", "a cut with no place": "UPDATE chat_thread_move SET kind = 'cut', owed_by = NULL",
    "a place with no thread": "UPDATE chat_thread_move SET right_place = 'thread'", "orion with no reason": "UPDATE chat_thread_move SET made_by = 'orion'",
    "a stands with no thread and no place": "UPDATE chat_thread_move SET thread_id = NULL, kind = 'stands', owed_by = NULL, made_by = 'orion', fix_id = move_id, made_in_turn = 'o', because = 'b'",
    "asks that nobody owes": "UPDATE chat_thread_move SET owed_by = NULL", "a finished row that waits": "UPDATE chat_thread_keep SET outcome = 'waiting'",
    "a third read": "UPDATE chat_thread_keep SET read_no = 3", "a move on a thread that is not there": "UPDATE chat_thread_move SET thread_id = move_id",
    "a second open outage": "INSERT INTO chat_thread_outage (outage_id, reason, started_at) VALUES (gen_random_uuid(), 'not_kept', now())",
}


def test_what_the_tables_refuse():
    import asyncpg

    async def test(connect):
        conn = await connect()
        await _saved(conn, [thread("dog")], [move("asks", "dog", at(1), "t3", "Which leg?", "orion", owed_by="juniper")])
        await store.save_keep(conn, keep())
        await store.save_telling(conn, telling())
        await store.save_night(conn, night())
        await conn.execute("INSERT INTO chat_thread_outage (outage_id, reason, started_at) VALUES (gen_random_uuid(), 'not_kept', now())")
        taken = []
        for what, sql in BAD.items():
            try:
                await conn.execute(sql)
                taken.append(what)
            except (asyncpg.CheckViolationError, asyncpg.UniqueViolationError, asyncpg.ForeignKeyViolationError):
                pass
        assert taken == []
        await conn.execute("UPDATE chat_thread_outage SET closed_at = now()")
        await conn.execute(BAD["a second open outage"])      # the first is closed

    world(test)


def test_each_service_may_do_what_the_registry_says_and_nobody_edits_a_move():
    import asyncpg
    import yaml

    from orion.postgres.role_sql import grants_for, sequences_for

    reg = yaml.safe_load((ROOT / "config/integration/postgres_table_writers.yaml").read_text(encoding="utf-8"))

    async def test(connect):
        conn = await connect()
        for service in ("orion-memory-consolidation", "orion-sql-writer", "orion-durable-runs", "orion-hub", "orion-thought"):
            role = f"t_{uuid.uuid4().hex[:8]}"
            grants = {t: p for t, p in grants_for(reg, service).items() if t.startswith("public.chat_thread")}
            assert not {"UPDATE", "DELETE"} & (grants["public.chat_thread_move"] | grants.get("public.chat_thread_telling", set())), service
            await conn.execute(f"CREATE ROLE {role}")
            try:
                for table, privs in grants.items():
                    await conn.execute(f"GRANT {', '.join(privs)} ON {table} TO {role}")
                for seq in (s for s in sequences_for(grants_for(reg, service)) if "chat_thread" in s):
                    await conn.execute(f"GRANT USAGE ON SEQUENCE {seq} TO {role}")
                await conn.execute(f"SET ROLE {role}")
                writes = "INSERT" in grants["public.chat_thread_move"]
                try:
                    assert await _saved(conn, [thread(service)], [move("opens", service, at(1), "t3", "words")]) == 1 and writes
                except asyncpg.InsufficientPrivilegeError:
                    assert not writes, service
                for sql in ("UPDATE chat_thread_move SET quote = 'x'", "DELETE FROM chat_thread_move", "UPDATE chat_thread SET title = 'x'", "DELETE FROM chat_thread_keep"):
                    with pytest.raises(asyncpg.InsufficientPrivilegeError):
                        await conn.execute(sql)
                if service == "orion-memory-consolidation":
                    assert await store.save_keep(conn, keep(outcome="failed")) and await store.save_keep(conn, keep()) and await store.load_newest_tellings(conn) == {}
                if service == "orion-durable-runs":
                    await _saved(conn, [thread("dog")], [])
                    assert await store.save_telling(conn, telling()) and await store.save_night(conn, night(outcome="failed")) and await store.save_night(conn, night())
            finally:
                await conn.execute("RESET ROLE")
                await conn.execute(f"DROP OWNED BY {role}; DROP ROLE {role}")

    world(test)


def test_orions_read_grant_names_every_column():
    async def test(connect):
        conn = await connect()
        made = not await conn.fetchval("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'")
        if made:
            await conn.execute("CREATE ROLE orion_readonly")
        await conn.execute(GRANT.read_text(encoding="utf-8"))
        closed = await conn.fetch("SELECT table_name, column_name FROM information_schema.columns WHERE table_name LIKE 'chat_thread%' AND table_schema = 'public' "
                                  "AND NOT has_column_privilege('orion_readonly', format('%I', table_name), column_name, 'SELECT')")
        assert closed == []
        if made:
            await conn.execute("DROP OWNED BY orion_readonly; DROP ROLE orion_readonly")

    world(test)


async def _two_writers(connect, locked: bool) -> list[int]:
    """The first writer gets its number and is slow to commit. Gives the numbers a reader sees before the first one commits."""
    a, b, reader = [await connect() for _ in range(3)]
    await store._insert(a, thread("one"))
    await store._insert(a, thread("two"))
    slow = a.transaction()
    await slow.start()
    if locked:
        await store.lock_moves(a)
    await store._insert(a, move("opens", "one", at(1), "t1", "one"))

    async def other():
        async with b.transaction():
            if locked:
                await store.lock_moves(b)
            await store._insert(b, move("opens", "two", at(2), "t2", "two"))

    task = asyncio.create_task(other())
    await asyncio.sleep(0.4)
    seen = [r["seq"] for r in await reader.fetch("SELECT seq FROM chat_thread_move ORDER BY seq")]
    await slow.commit()
    await task
    return seen


def test_with_the_lock_nobody_sees_a_later_move_before_an_earlier_one():
    async def test(connect):
        assert await _two_writers(connect, locked=True) == []

    world(test)


def test_without_the_lock_somebody_does():
    """The control: it shows that the test above can fail."""
    async def test(connect):
        assert await _two_writers(connect, locked=False) == [2]

    world(test)


def test_moves_are_never_saved_outside_a_transaction():
    async def test(connect):
        with pytest.raises(RuntimeError, match="transaction"):
            await store.save_moves(await connect(), [], [])

    world(test)


def test_a_writer_that_does_not_know_ids_and_times_can_write_too():
    """orion-sql-writer uses SQLAlchemy."""
    from sqlalchemy import create_engine, text

    made = fix("cut", "dog", at(2), "t9", responds_to=uuid.uuid4(), read_turns=["t3"])

    async def test(connect):
        conn = await connect()
        name = await conn.fetchval("SELECT current_database()")
        engine = create_engine(re.sub(r"/[^/?]*(\?|$)", rf"/{name}\1", ADMIN_DSN).replace("postgresql://", "postgresql+psycopg2://"))
        with engine.begin() as c:
            c.execute(text(store.LOCK_SQL))
            for record in (thread("dog"), made):
                c.execute(text(store.insert_sql(type(record), named=True)), store.params(record, text=True))
        engine.dispose()
        [back] = await store.load_moves(conn)
        assert back.model_copy(update={"seq": None}) == made

    world(test)
