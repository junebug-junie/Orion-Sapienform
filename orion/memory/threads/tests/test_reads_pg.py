"""The two reads that decide what Orion sees and what may leave, against a real Postgres and the real migration.

``ORION_TEST_PG_URI`` must be a throwaway server. The test makes a database of its own and drops it.

    timeout 900 docker run --rm --init --name threads-pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55519:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55519/postgres pytest orion/memory/threads/tests/test_reads_pg.py
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from datetime import timedelta
from pathlib import Path

import pytest

from orion.hub import chat_threads
from orion.hub.chat_threads import load_block
from orion.memory import mesh_edge
from orion.memory.threads.fold import fold
from orion.memory.threads.store import save_moves
from orion.memory.threads.tests.helpers import at, fix, move, thread, tid

PG = os.getenv("ORION_TEST_PG_URI") or os.getenv("ORION_MEMORY_EPISODE_TEST_DATABASE_URL") or ""      # the second is what CI sets for this folder
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
SQL = Path(__file__).resolve().parents[4] / "services/orion-sql-db"
MIGRATION, INDEXES = SQL / "manual_migration_chat_threads_v1.sql", SQL / "manual_migration_chat_threads_v2.sql"
NOW = at(3)
# The columns of the live tables that the two reads use.
CHAT = """
CREATE TABLE chat_history_log (id text PRIMARY KEY, correlation_id text, source text, session_id text, turn_origin text, client_meta jsonb, prompt text, response text,
                               created_at timestamp);
CREATE TABLE chat_turn_path (chat_correlation_id text PRIMARY KEY, path text, session_id text, message text, claimed_at timestamptz);
"""


def _with_db(body, *, threads=True, with_dsn=False):
    asyncpg = pytest.importorskip("asyncpg")

    async def run():
        name = f"threads_{uuid.uuid4().hex[:10]}"
        admin = await asyncpg.connect(PG)
        await admin.execute(f'CREATE DATABASE "{name}"')
        dsn = PG.rsplit("/", 1)[0] + f"/{name}"
        pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
        try:
            async with pool.acquire() as conn:
                await conn.execute(CHAT)
                for part in (MIGRATION, INDEXES) if threads else ():
                    await conn.execute(part.read_text())
            await (body(pool, dsn) if with_dsn else body(pool))
        finally:
            await pool.close()
            await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            await admin.close()

    asyncio.run(run())


async def _say(conn, turn, hours, prompt="hello", response="hi", source="hub_orion", meta=None):
    await conn.execute("INSERT INTO chat_history_log VALUES ($1, $1, $2, 's', NULL, $3::jsonb, $4, $5, $6)", turn, source, json.dumps(meta or {}), prompt, response,
                       at(hours).replace(tzinfo=None))


async def _kept(conn, turn, outcome="kept", attempts=1, refused=0, asked=None):
    await conn.execute("INSERT INTO chat_thread_keep (turn_id, outcome, attempts, refused, asked_at, finished_at) VALUES ($1, $2, $3, $4, $5, $6)", turn, outcome,
                       attempts, refused, asked, None if outcome == "waiting" else NOW)


LIMP = [move("opens", "limp", at(0), "t0", "The dog is limping"), move("asks", "limp", at(0.1), "t1", "Which leg?", "orion", owed_by="juniper")]


def test_the_block_is_read_from_the_real_tables():
    async def body(pool):
        async with pool.acquire() as conn:
            for turn, hours in (("t0", 0), ("t1", 0.1), ("t2", 2.9)):
                await _say(conn, turn, hours)
                await _kept(conn, turn)
            await _say(conn, "guest", 2.95, source="retro_guest")
            # An old thread joined to a new one has to come along, or the joined thread would lose its first half.
            old = move("opens", "vet", at(days=-200), "v0", "We should see the vet")
            joined = fix("join", "limp", at(2), "t1", other_thread=tid("vet"), made_in_turn="o1")
            # Joined to the old one, and older still: joins are followed to the end.
            first, second = move("asks", "food", at(days=-201), "w0", "What does he eat?", owed_by="orion"), fix("join", "vet", at(days=-150), "v0", other_thread=tid("food"), made_in_turn="o0")
            forgotten = move("opens", "forgotten", at(days=-200), "f0", "Something from long ago")
            async with conn.transaction():
                await save_moves(conn, [thread("limp", "The dog's limp"), thread("vet", "The vet"), thread("food", "His food"), thread("forgotten")], [first, second, *LIMP, old, joined, forgotten])
        block = await load_block("c", NOW, pool=pool, timeout_sec=10)
        assert block.health == "ok" and block.thread_ids == (str(tid("food")),)
        assert "kept up to 11:54, nothing waiting" in block.text and "- His food" in block.text
        assert '"Which leg?"' in block.text and '"What does he eat?"' in block.text      # owed in the oldest of the three
        assert "from long ago" not in block.text

        async with pool.acquire() as conn:
            await _say(conn, "t3", 2.95)
            await conn.execute("INSERT INTO chat_turn_path VALUES ('lost', 'durable', 's', 'her words', $1), ('young', 'durable', 's', 'just sent', $2)",
                               NOW - timedelta(minutes=40), NOW - timedelta(minutes=5))
        # One saved and not read, and one durable message whose reply never came. The one sent five minutes ago is still being answered.
        assert "2 messages not read yet, last kept 11:54" in (await load_block("c", NOW, pool=pool, timeout_sec=10)).text
        async with pool.acquire() as conn:
            await _kept(conn, "t3", "waiting", 0, 1, NOW - timedelta(minutes=5))
        assert (await load_block("c", NOW, pool=pool, timeout_sec=10)).health == "waiting"
        # Nothing answered the durable one, so the Hub gave it up (chat_turn_path.py sets its path to "live"). Her words are still not read.
        async with pool.acquire() as conn:
            await conn.execute("UPDATE chat_thread_keep SET outcome = 'kept', attempts = 1, finished_at = $1 WHERE turn_id = 't3'", NOW)
            await conn.execute("UPDATE chat_turn_path SET path = 'live' WHERE chat_correlation_id = 'lost'")
            await conn.execute("INSERT INTO chat_history_log (id, source, session_id, client_meta, prompt, response, created_at) VALUES ('no-turn-id', 'hub_orion', 's', '{}', 'a', 'b', $1)",
                               at(2.9).replace(tzinfo=None))      # the keeper never reads a row like this one
        assert "1 message not read yet" in (await load_block("c", NOW, pool=pool, timeout_sec=10)).text
        async with pool.acquire() as conn:
            await conn.execute("DROP TABLE chat_thread_keep")
        assert (await load_block("c", NOW, pool=pool, timeout_sec=10)).health == "unread"      # and not "nothing open"

    _with_db(body)


def test_a_cause_cut_long_ago_in_another_thread_is_not_in_the_title_the_hub_shows():
    async def body(pool):
        ends = [move("opens", "old", at(days=-120), "t0", "The oven ran hot"), move("adds", "old", at(days=-119), "t1", "The bread was late")]
        cut = fix("cut_cause", "old", at(days=-118), "t1", responds_to=ends[0].move_id, other_move=ends[1].move_id)
        here = [move("opens", "bread", at(0), "t0", "The oven ran hot"), move("adds", "bread", at(1), "t1", "The bread was late")]
        async with pool.acquire() as conn, conn.transaction():
            await save_moves(conn, [thread("old", "Something old"), thread("bread", "Late bread because of the hot oven")], [*ends, *here])
        assert "because of the hot oven" in (await load_block("c", NOW, pool=pool, timeout_sec=10)).text
        async with pool.acquire() as conn, conn.transaction():
            await save_moves(conn, [], [cut])
        block = await load_block("c", NOW, pool=pool, timeout_sec=10)
        assert block.thread_ids == (str(tid("bread")),) and "because" not in block.text and "Something old" not in block.text

    _with_db(body)


def test_the_guard_reads_every_place_a_thread_keeps_words():
    async def body(pool):
        told = "The dog hurt his back leg the day the replies were fixed"
        async with pool.acquire() as conn:
            async with conn.transaction():
                await save_moves(conn, [thread("limp", "A title that is long enough to matter")], [
                    move("opens", "limp", at(0), "t0", "He will not put weight on it"),
                    fix("let_go", "limp", at(1), "t0", made_in_turn="o1", because="She asked me to forget all about the kettle")])
            await conn.execute("INSERT INTO chat_thread_keep (turn_id, outcome, raw_answer, dropped, finished_at) VALUES ('t0', 'failed', $1, $2::jsonb, now())",
                               json.dumps({"moves": [{"quote": "my cousin is moving to Quillville soon"}]}),
                               json.dumps([{"reason": "x", "offered": {"quote": "the boat keys fell into the lake"}}]))
            await conn.execute("INSERT INTO chat_thread_night (day, outcome, refused, prompt_version, latency_ms, finished_at) "
                               "VALUES ('2026-03-02', 'done', $1::jsonb, 'p', 1, now())", json.dumps([{"reason": "x", "offered": {"gist": "they never found the old boat"}}]))
            await conn.execute("INSERT INTO chat_thread_telling (thread_id, version, title, gist, story, why_now, created_at) VALUES ($1, 1, 'T', 'G', $2::jsonb, 'first', now())",
                               tid("limp"), json.dumps([{"id": "s1", "text": told, "cause": {"quote": "all of it because the ladder was wet"}}]))
            await conn.execute("INSERT INTO chat_thread_night (day, outcome, refused, prompt_version, latency_ms, finished_at) "
                               "VALUES ('2026-03-03', 'not_run', $1::jsonb, 'p', 1, now())", json.dumps([{"reason": "the keeper had not read 3 of the day's turns"}]))

        async with pool.acquire() as conn:
            lived = [tuple(r) for r in await conn.fetch(mesh_edge.THREAD_MEMORY_SQL)]
            words = [r[0] for r in await conn.fetch(mesh_edge.THREAD_WORDS_SQL)]
        guard = mesh_edge.MeshEdgeGuard.from_texts(lived)
        guard.chat = mesh_edge.chat_guard([], [], words)
        assert {h.source for h in guard.find(f"I heard: {told}!")} == {f"thread_telling:{tid('limp')}:v1"}      # an email is refused too
        assert guard.find("she asked me to forget all about the kettle")
        for said in ("A title that is long enough to matter", "he will not put weight on it", "my cousin is moving to quillville soon",
                      "the boat keys fell into the lake", "they never found the old boat", "all of it because the ladder was wet"):
            assert guard.public_hits(said) and not guard.find(said), said
        assert not guard.public_hits("Fixed: the keeper had not read 3 of the day's turns")      # the clock's words, not a chat's

    _with_db(body)


def test_a_year_of_moves_is_read_in_time_and_what_was_left_out_is_counted(monkeypatch):
    """Orion's review of PR #6037, question 5. 365 days of 30 messages, three times today's rate, half of the new threads joined to an old one."""
    async def body(pool):
        import random

        r, threads, moves, live = random.Random(1), [], [], []
        for n in range(365 * 30 * 3):
            when, turn = NOW - timedelta(days=365) + timedelta(minutes=16 * n), f"t{n // 3}"
            fresh = not live or r.random() < 0.2
            t = uuid.uuid4() if fresh else r.choice(live[-12:])
            if fresh:
                threads.append((t, "An invented title", turn, when))
                if live and r.random() < 0.5:
                    moves.append((uuid.uuid4(), t, "join", turn, None, None, None, r.choice(live[-60:]), "orion", "b", "o", uuid.uuid4(), when, when))
                live.append(t)
            asks = not fresh and r.random() < 0.3
            moves.append((uuid.uuid4(), t, "opens" if fresh else "asks" if asks else "adds", turn, "juniper", "some invented words", "orion" if asks else None, None,
                          "keeper", None, None, None, when, when))
        async with pool.acquire() as conn:
            await conn.copy_records_to_table("chat_thread", records=threads, columns=["thread_id", "title", "opened_turn", "created_at"])
            await conn.copy_records_to_table("chat_thread_move", records=moves, columns=[
                "move_id", "thread_id", "kind", "turn_id", "side", "quote", "owed_by", "other_thread", "made_by", "because", "made_in_turn", "fix_id", "said_at", "created_at"])
            await conn.execute("ANALYZE")
            picked = await conn.fetchrow(chat_threads.PICK_SQL, NOW - chat_threads.TOUCHED_WITHIN)
            read = await conn.fetch(chat_threads.MOVES_SQL, picked["ids"])
        assert len(moves) > 33000 and len(read) < 3000 and picked["not_read"] > 1000
        assert {r["thread_id"] for r in read} == set(picked["ids"])      # whole threads
        block = await load_block("c", NOW, pool=pool)      # with the budget it has in a turn
        assert block.health == "quiet" or block.health == "ok"
        assert f"{picked['not_read']} older" in block.text.splitlines()[-1]
        monkeypatch.setattr(chat_threads, "MOST_MOVES", len(read) - 1)
        assert (await load_block("c", NOW, pool=pool)).health == "unread"      # never a state worked out from half a thread

    _with_db(body)


def test_a_message_that_was_given_up_is_counted_for_three_days_and_so_is_a_late_reply():
    async def body(pool):
        row = "INSERT INTO chat_thread_keep (turn_id, read_no, outcome, attempts, finished_at) VALUES ($1, $2, $3, $4, $5)"
        async with pool.acquire() as conn:
            await conn.execute(row, "lost", 1, "missed", 0, NOW - timedelta(hours=5))
            await conn.execute(row, "long ago", 1, "missed", 0, NOW - timedelta(hours=80))
            await conn.execute(row, "half", 1, "kept", 1, NOW - timedelta(hours=9))
            await conn.execute(row, "half", 2, "missed", 0, NOW - timedelta(hours=5))
        block = await load_block("c", NOW, pool=pool, timeout_sec=20)
        assert block.health == "behind" and "2 older messages were never read" in block.text

    _with_db(body)


@pytest.mark.parametrize("what", ["doubt", "telling"])
def test_what_waits_for_orion_is_shown_behind_any_number_of_newer_threads(what):
    async def body(pool):
        old, moves, threads = NOW - timedelta(days=99), [], [thread("waits", "The one that waits")]
        moves.append(move("opens", "waits", old, "t0", "An invented start"))
        moves.append(move("doubts", "waits", old, "t1", "No, it was the green one") if what == "doubt" else
                     move("asks", "waits", old, None, "A telling was changed", None, owed_by="orion", source_ref="telling:2", made_by="night"))
        for n in range(170):
            when = NOW - timedelta(hours=170 - n)
            threads.append(thread(f"n{n}"))
            moves.append(move("opens", f"n{n}", when, f"a{n}", "An invented start"))
            if n < 40:      # doubted too, and Orion stood by it
                moves += [move("doubts", f"n{n}", when, f"b{n}", "No"), fix("stands", f"n{n}", when + timedelta(minutes=1), f"c{n}", n=n)]
            elif n < 60:
                moves.append(fix("let_go", f"n{n}", when + timedelta(minutes=1), f"c{n}", n=n))
        async with pool.acquire() as conn:
            async with conn.transaction():
                await save_moves(conn, threads, moves)
            # Saved in the wrong order, as a bulk catch-up does. What was said last is still last.
            await conn.execute("UPDATE chat_thread_move SET created_at = $1::timestamptz - (said_at - $2::timestamptz) / 10 WHERE turn_id LIKE 'a%'", NOW, NOW - timedelta(days=8))
            picked = (await conn.fetch(chat_threads.PICK_SQL, NOW - chat_threads.TOUCHED_WITHIN))[0]
        assert tid("waits") in picked["ids"] and tid("n169") in picked["ids"] and tid("n61") in picked["ids"]
        block = await load_block("c", NOW, pool=pool, timeout_sec=20)
        assert str(tid("waits")) in block.thread_ids
        assert ('IN DOUBT: Juniper said "No, it was the green one"' if what == "doubt" else "what is different in its last telling") in block.text
        assert picked["not_read"] == 40 and "40 older" in block.text      # n0 to n49 were not read. Ten of them Orion let go, and nobody waits for those

    _with_db(body)


def test_only_what_the_fold_calls_an_answer_hides_an_old_doubt_and_dead_questions_hide_nothing():
    """Two reviews found doubts that the fold still held open and the read had dropped (2026-12-29)."""
    async def body(pool):
        old = NOW - timedelta(days=99)
        threads, moves = [], []
        for name in ("placed", "moved_in", "undone", "answered"):
            threads.append(thread(name))
            moves += [move("opens", name, old, f"{name}0", "An invented start"), move("doubts", name, old + timedelta(hours=2), f"{name}1", "No, the green one")]
        fixed = old + timedelta(hours=3)
        moves.append(move("adds", "placed", old + timedelta(hours=1), "p", "older words", made_by="orion", fix_id=uuid.uuid5(uuid.NAMESPACE_OID, "p"), because="b", made_in_turn="o"))
        # Words that Orion cut out of another thread and moved in here
        wrong, f = move("adds", "elsewhere", old, "w", "moved words"), uuid.uuid5(uuid.NAMESPACE_OID, "m")
        threads.append(thread("elsewhere"))
        moves += [move("opens", "elsewhere", old, "e0", "An invented start"), wrong,
                  fix("cut", "elsewhere", fixed, "e1", responds_to=wrong.move_id, right_place="thread", other_thread=tid("moved_in"), fix_id=f),
                  move("adds", "moved_in", old, "w", "moved words", made_by="orion", fix_id=f, because="b", made_in_turn="o")]
        settled = fix("settle", "undone", fixed, "u2", n=71)
        moves += [settled, fix("cut", "undone", fixed + timedelta(hours=1), "u3", n=72, responds_to=settled.move_id), fix("stands", "answered", fixed, "a2", n=73)]
        for n in range(130):
            when = NOW - timedelta(hours=130 - n)
            threads.append(thread(f"n{n}"))
            moves.append(move("opens", f"n{n}", when, f"a{n}", "An invented start"))
        for n in range(12):      # a telling that nobody has to describe any more
            moves += [move("asks", f"n{n}", NOW - timedelta(hours=120), None, "changed", None, owed_by="orion", source_ref="telling:2", made_by="night"),
                      fix("let_go", f"n{n}", NOW - timedelta(hours=119), f"g{n}", n=100 + n)]
        moves.append(move("asks", "answered", old, None, "changed", None, owed_by="orion", source_ref="telling:2", made_by="night"))
        # A fix that Orion took back from the other thread it touched
        for name in ("joined", "other"):
            threads.append(thread(name))
        g, h = uuid.uuid5(uuid.NAMESPACE_OID, "g"), uuid.uuid5(uuid.NAMESPACE_OID, "h")
        slip = move("adds", "joined", old, "s", "a slip")
        placed = move("adds", "other", old, "s", "a slip", made_by="orion", fix_id=g, because="b", made_in_turn="o")
        moves += [move("opens", "joined", old, "j0", "An invented start"), move("opens", "other", old, "o0", "An invented start"), slip,
                  move("doubts", "joined", old + timedelta(hours=2), "j1", "No, the green one"),
                  fix("cut", "joined", fixed, "j2", responds_to=slip.move_id, right_place="thread", other_thread=tid("other"), fix_id=g), placed,
                  fix("cut", "other", fixed + timedelta(hours=1), "j3", responds_to=placed.move_id, fix_id=h)]
        async with pool.acquire() as conn:
            async with conn.transaction():
                await save_moves(conn, threads, moves)
            picked = set((await conn.fetch(chat_threads.PICK_SQL, NOW - chat_threads.TOUCHED_WITHIN))[0]["ids"])
        states = fold(moves, NOW, threads)
        open_doubts = {t for t, s in states.items() if s.in_doubt}
        assert {tid("placed"), tid("moved_in"), tid("joined")} <= open_doubts and open_doubts <= picked      # taking a fix back is one more look at the thread, so it answers the doubt
        assert not {tid("answered"), tid("undone")} & open_doubts and tid("answered") in picked      # for its question about a telling

    _with_db(body)


def test_a_join_is_one_thread_less_and_a_join_taken_back_is_not():
    async def body(pool):
        old = NOW - timedelta(days=99)
        threads = [thread(n, when=old + timedelta(hours=i)) for i, n in enumerate(("a", "b", "c", "d", "e"))]
        moves = [move("opens", n, old, f"{n}0", "An invented start") for n in ("a", "b", "c", "d", "e")]
        back = fix("join", "e", old + timedelta(days=1), "x", n=3, other_thread=tid("d"))
        moves += [fix("join", "a", old + timedelta(days=1), "x", n=1, other_thread=tid("b")), fix("join", "a", old + timedelta(days=1), "x", n=2, other_thread=tid("c")),
                  back, fix("cut", "e", old + timedelta(days=2), "y", n=4, responds_to=back.move_id)]
        async with pool.acquire() as conn:
            async with conn.transaction():
                await save_moves(conn, threads, moves)
            # Nothing was touched in the last 90 days, so nothing is read but one that is new.
            await conn.execute("UPDATE chat_thread_move SET created_at = $1", old)
            async with conn.transaction():
                await save_moves(conn, [thread("new")], [move("opens", "new", NOW, "n0", "An invented start")])
            row = (await conn.fetch(chat_threads.PICK_SQL, NOW - chat_threads.TOUCHED_WITHIN))[0]
        assert row["ids"] == [tid("new")] and row["not_read"] == 3 == len(fold(moves, NOW, threads))      # a with b and c, d, e

    _with_db(body)


# What waits for Juniper now, behind doubts that nobody ever answered (Orion's second review of PR #6037, question 3).
@pytest.mark.parametrize("answered", [False, True])
@pytest.mark.parametrize("long", ["", " and then it went on about one thing and another" * 4])
def test_what_she_talks_about_now_has_a_place_behind_any_number_of_old_doubts(answered, long):
    async def body(pool):
        threads, moves = [], []
        for n in range(9):
            threads.append(thread(f"old{n}", f"Old {n}{long}"))
            moves += [move("opens", f"old{n}", NOW - timedelta(days=30 + n), f"a{n}", f"An invented start{long}"),
                      move("doubts", f"old{n}", NOW - timedelta(days=20 + n), f"b{n}", f"No, it was {n}{long}")]
        asked = move("asks", "limp", NOW - timedelta(hours=5), "t1", f"Which leg?{long}", "orion", owed_by="juniper")
        moves += [move("opens", "limp", NOW - timedelta(hours=6), "t0", f"The dog is limping{long}"), asked]
        if answered:      # an hour ago, so she owes nothing now
            moves.append(move("answers", "limp", NOW - timedelta(hours=1), "t2", f"The back left one{long}", responds_to=asked.move_id))
        async with pool.acquire() as conn:
            async with conn.transaction():
                await save_moves(conn, [*threads, thread("limp", f"The dog's limp{long}")], moves)
        block = await load_block("c", NOW, pool=pool, timeout_sec=20)
        assert str(tid("limp")) in block.thread_ids and 3 <= len(block.thread_ids) <= 6 and len(block.text) <= 1200
        assert ("Which leg?" in block.text) is not answered
        assert block.text.splitlines()[1].startswith("- Old 0") and f"{10 - len(block.thread_ids)} more open" in block.text      # a doubt still stands first

    _with_db(body)


# The tables the guard reads besides those of the threads, with the columns it uses.
GUARDED = """
CREATE TABLE self_concept_history (concept_id text, content text);
CREATE TABLE episode_memory (memory_id int, statement text);
CREATE TABLE memory_crystallizations (crystallization_id int, summary text, kind text);
CREATE TABLE person (person_id int, display_name text, role text, status text);
CREATE TABLE person_fact (fact_id text, person_id int, category text, value_text text);
CREATE TABLE orion_session_turn (body text);
CREATE TABLE attention_salience_trace (correlation_id text, scope text, target_type text, description text, created_at timestamptz);
ALTER TABLE chat_history_log ADD COLUMN reply_turn_id text;
INSERT INTO person VALUES (1, 'Quillon', 'friend', 'known');
INSERT INTO chat_history_log (id, correlation_id, source, prompt, created_at) VALUES ('g', 'g', 'hub_orion', 'nothing much today', now());
"""


@pytest.mark.parametrize("role", ["orion_readonly", "orion_hub", "orion_durable_runs", "orion_thought"])
def test_the_guard_tells_a_table_that_is_not_there_from_one_it_may_not_read(role):
    """Question 1. Every role that runs the guard. A permission that is missing must never read as a table that is missing."""
    pytest.importorskip("psycopg2")
    said = "he will not put weight on it"

    def load(dsn):
        mesh_edge._cache.clear()
        return mesh_edge.load_guard(dsn)

    async def body(pool, dsn):
        name, tables = f"{role}_{uuid.uuid4().hex[:8]}", ", ".join(mesh_edge.THREAD_TABLES)
        as_role = dsn.replace(dsn.split("//")[1].split("@")[0], f"{name}:t")
        async with pool.acquire() as conn:
            await conn.execute(GUARDED)
            await conn.execute(f"CREATE ROLE {name} LOGIN PASSWORD 't'")
            try:
                await conn.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA public TO {name}")
                assert not (await asyncio.to_thread(load, as_role)).public_hits(said)      # no such table: no such words, and Orion can post

                await conn.execute(MIGRATION.read_text())
                async with conn.transaction():
                    await save_moves(conn, [thread("limp")], [move("opens", "limp", at(0), "t0", said)])

                async def refused(why):
                    with pytest.raises(mesh_edge.MeshEdgeUnavailable):
                        (await asyncio.to_thread(load, as_role)).public_hits(said)
                        pytest.fail(why)

                await refused("there, and no right to read it")
                await conn.execute(f"GRANT SELECT ON chat_thread, chat_thread_move, chat_thread_telling TO {name}")
                await refused("some of them can be read")
                await conn.execute(f"GRANT SELECT ON {tables} TO {name}")
                assert (await asyncio.to_thread(load, as_role)).public_hits(said)

                # In a schema this role may not use, to_regclass says there is no such table.
                await conn.execute("CREATE SCHEMA elsewhere")
                for t in mesh_edge.THREAD_TABLES:
                    await conn.execute(f"ALTER TABLE {t} SET SCHEMA elsewhere")
                await conn.execute(f"ALTER ROLE {name} SET search_path = public, elsewhere")
                await refused("there, in a schema that is closed")
                for t in mesh_edge.THREAD_TABLES:
                    await conn.execute(f"ALTER TABLE elsewhere.{t} SET SCHEMA public")
                await conn.execute("DROP TABLE chat_thread_night")
                await refused("a set with a hole in it")
            finally:
                await conn.execute(f"DROP OWNED BY {name}")
                await conn.execute(f"DROP ROLE {name}")

    _with_db(body, threads=False, with_dsn=True)


def test_each_writer_is_held_exactly_when_something_it_must_not_say_can_not_be_read():
    """Orion's second review of PR #6037, question 1. Tellings are memories, which the email is checked for too. Titles, quotes and answers are chat
    words, which only GitHub is. The login gets the columns of the grant file and no more, so the file and the guard can not drift apart."""
    pytest.importorskip("psycopg2")
    told, said = "The dog hurt his back leg the day the replies were fixed", "he will not put weight on it"

    def load(dsn):
        mesh_edge._cache.clear()
        return mesh_edge.load_guard(dsn)

    async def body(pool, dsn):
        name = f"orion_readonly_{uuid.uuid4().hex[:8]}"
        as_role = dsn.replace(dsn.split("//")[1].split("@")[0], f"{name}:t")
        async with pool.acquire() as conn:
            await conn.execute(GUARDED)
            await conn.execute(f"CREATE ROLE {name} LOGIN PASSWORD 't'")
            try:
                await conn.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA public TO {name}")
                await conn.execute(MIGRATION.read_text())
                await conn.execute((SQL.parents[1] / "scripts/sql/2026-12-29_grant_orion_readonly_chat_threads.sql").read_text().replace("TO orion_readonly", f"TO {name}"))
                async with conn.transaction():
                    await save_moves(conn, [thread("limp")], [move("opens", "limp", at(0), "t0", said)])
                await conn.execute("INSERT INTO chat_thread_telling (thread_id, version, title, gist, story, why_now, created_at) VALUES ($1, 1, 'T', 'G', $2::jsonb, 'first', now())",
                                   tid("limp"), json.dumps([{"id": "s1", "text": told}]))
                guard = await asyncio.to_thread(load, as_role)
                assert guard.find(told) and guard.public_hits(told) and guard.public_hits(said) and not guard.find(said)

                await conn.execute(f"REVOKE ALL ON chat_thread_keep FROM {name}")
                await conn.execute(f"REVOKE SELECT (raw_answer, dropped) ON chat_thread_keep FROM {name}")
                guard = await asyncio.to_thread(load, as_role)      # chat words closed: the email goes, checked for the telling, and GitHub is held
                assert guard.find(told) and not guard.find("Good morning, the build is green")
                with pytest.raises(mesh_edge.MeshEdgeUnavailable, match="threads_unread"):
                    guard.public_hits("Good morning, the build is green")

                await conn.execute(f"REVOKE ALL ON chat_thread_telling FROM {name}")
                await conn.execute(f"REVOKE SELECT (title, gist, story) ON chat_thread_telling FROM {name}")
                with pytest.raises(mesh_edge.MeshEdgeUnavailable):      # tellings closed: nobody sends
                    await asyncio.to_thread(load, as_role)
            finally:
                await conn.execute(f"DROP OWNED BY {name}")
                await conn.execute(f"DROP ROLE {name}")

    _with_db(body, threads=False, with_dsn=True)


def test_tables_without_their_grants_hold_a_write_and_the_reason_says_so(tmp_path, monkeypatch):
    """The drill of Orion's third review of PR #6037, question 1: the migration ran, the grants did not. Each writer says which it is."""
    pytest.importorskip("psycopg2")
    from orion.fcc import mesh_edge_hook, turn_end_review_hook

    monkeypatch.setattr(turn_end_review_hook, "turn_correlation_id", lambda: "turn-1")
    monkeypatch.setattr(turn_end_review_hook, "state_dir", lambda: tmp_path)
    monkeypatch.setattr(turn_end_review_hook, "heard_this_turn", lambda: "")
    write = {"tool_name": "Bash", "tool_input": {"command": "gh pr comment 5 --body 'The build is green.'"}}

    def noted():
        lines = (tmp_path / mesh_edge.WRITES_FILE).read_text().splitlines()
        return [(json.loads(x)["outcome"], json.loads(x)["why"]) for x in lines]

    async def body(pool, dsn):
        name = f"orion_readonly_{uuid.uuid4().hex[:8]}"
        as_role = dsn.replace(dsn.split("//")[1].split("@")[0], f"{name}:t")

        def go():
            mesh_edge._cache.clear()
            return mesh_edge_hook.decide(write, guard_loader=lambda: mesh_edge.load_guard(as_role))

        async with pool.acquire() as conn:
            await conn.execute(GUARDED)
            await conn.execute(f"CREATE ROLE {name} LOGIN PASSWORD 't'")
            try:
                await conn.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA public TO {name}")
                assert await asyncio.to_thread(go) is None      # no thread table yet
                await conn.execute(MIGRATION.read_text())
                said = await asyncio.to_thread(go)
                assert said and "threads_unread" in said and "scripts/threads_open_reads.py" in said
                await conn.execute((SQL.parents[1] / "scripts/sql/2026-12-29_grant_orion_readonly_chat_threads.sql").read_text().replace("TO orion_readonly", f"TO {name}"))
                assert await asyncio.to_thread(go) is None      # the grants landed
                assert noted() == [("pass", ""), ("held", "threads_unread"), ("pass", "")]
            finally:
                await conn.execute(f"DROP OWNED BY {name}")
                await conn.execute(f"DROP ROLE {name}")

    _with_db(body, threads=False, with_dsn=True)
