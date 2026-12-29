"""What Juniper took back with "Forget this" stays off GitHub, by one-way marks (design of 2026-12-29), on real Postgres.

Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only."""
from __future__ import annotations

import asyncio
import hashlib

import asyncpg
import pytest
from test_ask_names_pg import ADMIN_DSN, REPO_ROOT, _run
from test_juniper_card_memory_pg import card, memory_tables
from test_juniper_guess_routes_pg import _every_word_in_the_database

from orion.memory import mesh_edge
from scripts import juniper_guess as jg

pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
VIEW_SQL = (REPO_ROOT / "scripts/sql/2026-12-29_grant_orion_readonly_juniper_guess.sql").read_text()
SAID = "I keep the green kettle because it whistles in two notes at once. The tin one always stays shut."
FIRST = "No, the kettle stays because my sister painted the small handle red."
LAST = "No, the neighbour once fixed its wobbly lid for me."
SHORT = "The loud one, always."
WORDS = ("kettle", "whistles", "tin one", "sister", "neighbour", "wobbly")


async def _ready(pool, answer=SAID):
    await memory_tables(pool)
    await pool.execute("CREATE TABLE IF NOT EXISTS self_concept_history (concept_id text, content text);"
                       "CREATE TABLE IF NOT EXISTS memory_crystallizations (crystallization_id text, summary text, kind text);"
                       "CREATE TABLE IF NOT EXISTS person (person_id text, display_name text, role text, status text);"
                       "CREATE TABLE IF NOT EXISTS person_fact (fact_id text, person_id text, category text, value_text text);"
                       "CREATE TABLE IF NOT EXISTS chat_history_log (prompt text, source text, correlation_id text, reply_turn_id text);"
                       "CREATE TABLE IF NOT EXISTS orion_session_turn (body text);"
                       "CREATE TABLE IF NOT EXISTS attention_salience_trace (description text, correlation_id text, scope text, target_type text, created_at timestamptz);"
                       "INSERT INTO chat_history_log (prompt) VALUES ('hello there');"
                       "INSERT INTO person VALUES ('p1', 'Quillon', 'friend', 'active')")
    for role in ("orion_readonly", "orion_hub"):
        await pool.execute(f"DO $$ BEGIN CREATE ROLE {role} LOGIN; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
    await pool.execute(VIEW_SQL)
    await pool.execute("GRANT SELECT ON self_concept_history, episode_memory, memory_crystallizations, person, person_fact, chat_history_log, orion_session_turn, "
                       "attention_salience_trace TO orion_readonly")
    await card(pool, "c1", status="answered", answer=answer)


async def _guard(pool):
    """The filter as Orion's own login loads it."""
    name = await pool.fetchval("SELECT current_database()")
    dsn = f"{ADMIN_DSN.rsplit('/', 1)[0]}/{name}?options=-c%20role%3Dorion_readonly"
    return await asyncio.to_thread(mesh_edge.load_guard, dsn, ttl_sec=0)


def _held(guard, text):
    with pytest.raises(mesh_edge.MeshEdgeLeak) as err:
        mesh_edge.check_outbound(text, surface="email", guard=guard)
    return str(err.value)


def test_what_she_took_back_is_still_held_and_nothing_stored_says_it(monkeypatch, caplog):
    async def body(pool, client, published):
        caplog.set_level("INFO")
        await _ready(pool)
        assert await jg.correct(pool, "c1", FIRST) == "ok" and await jg.correct(pool, "c1", LAST) == "ok"
        assert (await _guard(pool)).find(SAID.replace("green", "tall")) != []      # still her live words, and nothing taken back yet
        assert await jg.forget(pool, "c1") == "ok"

        stored = (await _every_word_in_the_database(pool)).lower()
        assert [w for w in WORDS if w in stored] == []
        marks = await pool.fetch("SELECT to_jsonb(m) AS m, mark FROM juniper_taken_back_mark m")
        assert marks and set(await pool.fetchval("SELECT array_agg(attname::text) FROM pg_attribute WHERE attnum > 0 AND attrelid = "
                                                 "'juniper_taken_back_mark'::regclass")) == {"mark"}
        plain = {hashlib.sha256(d.encode()).digest() for d in mesh_edge.runs_to_mark([SAID, FIRST, LAST])}
        plain |= {bytes.fromhex(d) for d in mesh_edge.runs_to_mark([SAID, FIRST, LAST])}
        assert not plain & {bytes(r["mark"]) for r in marks}   # without the key a mark cannot be made from the words

        guard = await _guard(pool)
        assert guard.card_words == 0
        for text in (SAID, FIRST, LAST, "The tin one always stays shut!", "We kept it: <b>the green kettle because it whistles in two notes at</b> dawn."):
            said = _held(guard, text)
            assert guard.public_hits(text) and guard.cards.find(text)
            assert "juniper_taken_back" in said and not [w for w in WORDS if w in said]
            assert guard.quoted(text) == []
            safe, hits = guard.redact(f"Fine words first. {text} Fine words last.")
            assert hits and guard.find(safe) == [] and not [w for w in WORDS if w in safe], safe
        for text in ("Tidy the kettle page.", "The green kettle is on the shelf because it is the one she likes to use at once.", ""):
            assert guard.find(text) == []
        assert not [w for w in WORDS if w in caplog.text.lower()] and "marks=kept" in caplog.text
        assert not [r for r in marks if bytes(r["mark"]).hex() in caplog.text]
        assert await jg.forget(pool, "c1") == "ok"          # a second press changes nothing
        assert await pool.fetchval("SELECT count(*) FROM juniper_taken_back_mark") == len(marks)
    _run(body, monkeypatch)


def test_orions_login_gets_yes_or_no_and_neither_the_marks_nor_the_key(monkeypatch):
    async def body(pool, client, published):
        await _ready(pool)
        await jg.forget(pool, "c1")
        key = await pool.fetchval("SELECT key FROM juniper_taken_back_key")
        assert len(key) == 32 and await pool.fetchval("SELECT count(*) FROM juniper_taken_back_key") == 1
        with pytest.raises(asyncpg.UniqueViolationError):
            await pool.execute("INSERT INTO juniper_taken_back_key DEFAULT VALUES")
        yes = mesh_edge.run_digest(mesh_edge.fold_words("the tin one always stays shut"))
        assert yes in mesh_edge.runs_to_mark([SAID])
        async with pool.acquire() as conn:
            await conn.execute("SET ROLE orion_readonly")
            for table in ("juniper_taken_back_mark", "juniper_taken_back_key"):
                with pytest.raises(asyncpg.InsufficientPrivilegeError):
                    await conn.fetch(f"SELECT * FROM public.{table}")
            assert await conn.fetch("SELECT * FROM orion_scope.taken_back_match") == []      # nothing asked
            await conn.execute("SELECT set_config('orion.taken_back_ask', $1, false)", "00" * 32 + "," + yes)
            assert [dict(r) for r in await conn.fetch("SELECT * FROM orion_scope.taken_back_match")] == [{"n": 2}]
            for many, want in ((mesh_edge.ASK_AT_ONCE, [{"n": mesh_edge.ASK_AT_ONCE}]), (mesh_edge.ASK_AT_ONCE + 1, [{"n": 0}])):
                await conn.execute("SELECT set_config('orion.taken_back_ask', $1, false)", ",".join(["00" * 32] * (many - 1) + [yes]))
                assert [dict(r) for r in await conn.fetch("SELECT * FROM orion_scope.taken_back_match")] == want     # one too many: no answer
            await conn.execute("RESET ROLE")
    _run(body, monkeypatch)


def test_hubs_own_login_can_keep_marks_with_the_rights_in_the_registry(monkeypatch):
    async def body(pool, client, published):
        await _ready(pool)
        role_sql = (REPO_ROOT / "scripts/sql/2026-12-11_create_role_orion_hub.sql").read_text().splitlines()
        grants = [l for l in role_sql if l.startswith("GRANT ") and "juniper_taken_back" in l]
        assert len(grants) == 2
        await pool.execute("GRANT USAGE ON SCHEMA public TO orion_hub;" + "".join(grants))
        async with pool.acquire() as conn:
            await conn.execute("SET ROLE orion_hub")
            assert await jg._keep_marks(conn, [SAID]) == "kept"
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                await conn.fetch("SELECT mark FROM juniper_taken_back_mark")
            await conn.execute("RESET ROLE")
        assert _held(await _guard(pool), "The tin one always stays shut!")
    _run(body, monkeypatch)


def test_marks_that_cannot_be_kept_never_stop_forget(monkeypatch, caplog):
    async def body(pool, client, published):
        caplog.set_level("INFO")
        await _ready(pool)
        await jg.correct(pool, "c1", FIRST)
        await pool.execute("ALTER TABLE juniper_taken_back_mark ADD CONSTRAINT boom CHECK (length(mark) < 0)")
        assert await jg.forget(pool, "c1") == "ok_unmarked"    # the page tells her (test_juniper_guess_counts_pg.py)
        stored = (await _every_word_in_the_database(pool)).lower()
        assert [w for w in WORDS if w in stored] == [] and await pool.fetchval("SELECT count(*) FROM juniper_taken_back_mark") == 0
        assert await pool.fetchval("SELECT status FROM orion_ask") == "taken_back"
        assert "juniper_taken_back_marks_not_kept err=CheckViolationError" in caplog.text and "marks=failed" in caplog.text
        assert not [w for w in WORDS if w in caplog.text.lower()]
    _run(body, monkeypatch)


def test_a_sentence_under_six_words_gets_no_mark(monkeypatch, caplog):
    async def body(pool, client, published):
        caplog.set_level("INFO")
        await _ready(pool, answer=SHORT)
        assert await jg.forget(pool, "c1") == "ok" and "marks=none" in caplog.text
        assert await pool.fetchval("SELECT count(*) FROM juniper_taken_back_key") == 0
        assert (await _guard(pool)).find(SHORT) == []
    _run(body, monkeypatch)


@pytest.mark.parametrize("had_a_row", [True, False])
@pytest.mark.parametrize("first", ["correction", "forget"])
def test_a_correction_at_the_same_moment_leaves_no_words_and_no_missing_mark(monkeypatch, first, had_a_row):
    async def body(pool, client, published):
        await _ready(pool)
        if had_a_row:
            await pool.execute("INSERT INTO juniper_guess (ask_id) VALUES ('c1')")
        if first == "correction":      # typed and not yet committed when she presses Forget
            async with pool.acquire() as conn:
                tx = conn.transaction()
                await tx.start()
                assert await conn.fetchval(jg.CORRECT_SQL, "c1", LAST) == "c1"
                forgetting = asyncio.create_task(jg.forget(pool, "c1"))
                await asyncio.sleep(0.3)
                assert not forgetting.done()
                await tx.commit()
            assert await forgetting == "ok"
        else:                          # Forget has read her words and is not done yet
            at, go, keep = asyncio.Event(), asyncio.Event(), jg._keep_marks

            async def slow(conn, words):
                at.set()
                await go.wait()
                return await keep(conn, words)
            monkeypatch.setattr(jg, "_keep_marks", slow)
            forgetting = asyncio.create_task(jg.forget(pool, "c1"))
            await at.wait()
            correcting = asyncio.create_task(jg.correct(pool, "c1", LAST))
            await asyncio.sleep(0.3)
            assert not correcting.done()
            go.set()
            assert await forgetting == "ok" and await correcting == "taken_back"
        stored = (await _every_word_in_the_database(pool)).lower()
        assert [w for w in WORDS if w in stored] == []
        guard = await _guard(pool)
        assert _held(guard, SAID)
        if first == "correction":
            assert _held(guard, LAST)
        else:                          # refused, so it was never stored: she was told, and there is nothing to mark
            assert guard.find(LAST) == []
    _run(body, monkeypatch)


def test_a_check_that_cannot_ask_holds_the_write(monkeypatch):
    async def body(pool, client, published):
        await _ready(pool)
        await jg.forget(pool, "c1")
        guard = await _guard(pool)
        await pool.execute("REVOKE SELECT ON orion_scope.taken_back_match FROM orion_readonly")
        assert guard.chat is not None and not guard.chat_unread
        for call in (guard.find, guard.redact, guard.public_hits, guard.redact_public, guard.cards.find):
            with pytest.raises(mesh_edge.MeshEdgeUnavailable, match="this login may not read taken_back_match: apply scripts/sql/2026-12-29") as err:
                call("Words that are perfectly fine to post.")
            assert err.value.__cause__ is None
        await pool.execute("GRANT SELECT ON orion_scope.taken_back_match TO orion_readonly; DELETE FROM juniper_taken_back_key")      # marks nothing can match any more
        with pytest.raises(mesh_edge.MeshEdgeUnavailable, match="no key"):
            guard.find("Words that are perfectly fine to post.")
        with pytest.raises(mesh_edge.MeshEdgeUnavailable, match="no key"):
            await _guard(pool)
    _run(body, monkeypatch)


@pytest.mark.parametrize("view, name", [("juniper_card_words", "the card-words view"), ("taken_back_match", "the view of what Juniper took back")])
def test_a_missing_view_is_named_with_the_file_that_makes_it(monkeypatch, caplog, view, name):
    async def body(pool, client, published):
        await _ready(pool)
        guard = await _guard(pool)
        await pool.execute(f"DROP VIEW orion_scope.{view}")
        want = f"{name} (orion_scope.{view}) is not in the database: apply {mesh_edge.VIEWS_SQL_FILE}"
        with caplog.at_level("WARNING"), pytest.raises(mesh_edge.MeshEdgeUnavailable) as err:
            await _guard(pool)
        assert str(err.value) == want and f"why={want}" in caplog.text and "err=UndefinedTable" in caplog.text
        assert (REPO_ROOT / mesh_edge.VIEWS_SQL_FILE).is_file()
        if view == "taken_back_match":      # it went away after the load
            with pytest.raises(mesh_edge.MeshEdgeUnavailable, match="what she took back could not be checked: the view"):
                guard.find("Words that are perfectly fine to post.")
    _run(body, monkeypatch)


def test_a_long_text_is_checked_quickly(monkeypatch):
    async def body(pool, client, published):
        import time

        await _ready(pool)
        await jg.forget(pool, "c1")
        guard = await _guard(pool)
        started = time.monotonic()
        # A hundred and twenty questions. The marked run is in the last one, and its place in the text is still right.
        text = " ".join(f"word{i}" for i in range(20_000)) + " " + SAID
        safe, hits = guard.redact(text)
        assert hits and "word19999" not in safe and "word1 " not in safe and guard.find(f"{text.split(' word10000')[0]}") == []
        assert time.monotonic() - started < 9
        assert "word3 " in guard.redact("word1 word2 word3 word4. " * 900 + SAID)[0]
    _run(body, monkeypatch)


def test_the_number_the_view_answers_is_the_number_the_filter_sends():
    assert VIEW_SQL.count(f"> {mesh_edge.ASK_AT_ONCE} ") == VIEW_SQL.count(f"<= {mesh_edge.ASK_AT_ONCE}\n") == 1
