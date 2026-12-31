"""What Juniper took back with "Forget this" stays off GitHub, by one-way marks (design of 2026-12-29), on real Postgres.

Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only."""
from __future__ import annotations

import asyncio
import hashlib
import json
import socket
import sys
import threading
import time
from contextlib import contextmanager

import asyncpg
import pytest
from test_ask_names_pg import ADMIN_DSN, REPO_ROOT, _run
from test_juniper_card_memory_pg import card, memory_tables
from test_juniper_guess_routes_pg import _every_word_in_the_database

from orion.memory import mesh_edge
from scripts import curiosity_ask_juniper as caj
from scripts import juniper_guess as jg
from scripts import taken_back, taken_back_routes

pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
VIEW_SQL = (REPO_ROOT / "scripts/sql/2026-12-29_grant_orion_readonly_juniper_guess.sql").read_text()
SAID = "I keep the green kettle because it whistles in two notes at once. The tin one always stays shut."
FIRST = "No, the kettle stays because my sister painted the small handle red."
LAST = "No, the neighbour once fixed its wobbly lid for me."
SHORT = "The loud one, always."
WORDS = ("kettle", "whistles", "tin one", "sister", "neighbour", "wobbly")


@pytest.fixture(autouse=True)
def _outside_hub(monkeypatch):
    """scripts.main, when another test imported it, has told the filter that it runs inside Hub."""
    monkeypatch.setattr(mesh_edge, "_marks_here", None)
    taken_back._held_before.clear()


def _marks_switch(monkeypatch, on):
    monkeypatch.setattr(sys.modules["scripts.settings"].settings, "HUB_TAKEN_BACK_MARKS_ENABLED", on)


def _folded(text):
    return mesh_edge.fold_words(mesh_edge.normalize(text))


async def _ready(pool, answer=SAID):
    await memory_tables(pool)
    await pool.execute("CREATE TABLE IF NOT EXISTS self_concept_history (concept_id text, content text);"
                       "CREATE TABLE IF NOT EXISTS memory_crystallizations (crystallization_id text, summary text, kind text);"
                       "CREATE TABLE IF NOT EXISTS person (person_id text, display_name text, role text, status text);"
                       "CREATE TABLE IF NOT EXISTS person_fact (fact_id text, person_id text, category text, value_text text);"
                       "CREATE TABLE IF NOT EXISTS chat_history_log (prompt text, source text, correlation_id text, reply_turn_id text, "
                       "speaker text, speaker_basis text, door text, client_meta jsonb);"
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


async def _dsn(pool, role):
    name = await pool.fetchval("SELECT current_database()")
    return f"{ADMIN_DSN.rsplit('/', 1)[0]}/{name}?options=-c%20role%3D{role}"


async def _hub_login(pool, monkeypatch):
    """Hub's own login, with the rights its registry gives it on the four tables of this file and nothing more."""
    role_sql = (REPO_ROOT / "scripts/sql/2026-12-11_create_role_orion_hub.sql").read_text().splitlines()
    grants = [l for l in role_sql if l.startswith("GRANT ") and "juniper_taken_back" in l]
    assert len(grants) == 4
    await pool.execute("GRANT USAGE ON SCHEMA public TO orion_hub;" + "".join(grants))
    monkeypatch.setenv(mesh_edge.DSN_ENV_KEYS[0], await _dsn(pool, "orion_hub"))


@contextmanager
def _hub_over_http(monkeypatch, address="172.18.0.7"):
    """The real route on a real port. The caller stands at ``address``, as the harness governor does on its Docker network."""
    import uvicorn
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(taken_back_routes.router)

    async def from_there(scope, receive, send):
        await app({**scope, "client": (address, 1)} if scope["type"] == "http" else scope, receive, send)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(from_there, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    monkeypatch.setenv("ORION_DIG_HUB_URL", f"http://127.0.0.1:{port}")
    try:
        yield
    finally:
        server.should_exit = True
        thread.join()


async def _guard(pool, role="orion_readonly"):
    """The filter as the harness governor loads it, with Orion's own login."""
    return await asyncio.to_thread(mesh_edge.load_guard, await _dsn(pool, role), ttl_sec=0)


async def _spent(pool):
    return {r["caller"]: (r["asks"], r["held"], r["refused"]) for r in await pool.fetch("SELECT * FROM juniper_taken_back_ask_day")}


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

        await _hub_login(pool, monkeypatch)
        texts = (SAID, FIRST, LAST, "The tin one always stays shut!", "We kept it: <b>the green kettle because it whistles in two notes at</b> dawn.")
        fine = ("Tidy the kettle page.", "The green kettle is on the shelf because it is the one she likes to use at once.", "")
        with _hub_over_http(monkeypatch):           # the harness governor
            guard = await _guard(pool)
            assert guard.card_words == 0
            for text in texts:
                said = await asyncio.to_thread(_held, guard, text)
                assert await asyncio.to_thread(guard.public_hits, text)
                assert "juniper_taken_back" in said and not [w for w in WORDS if w in said]
                assert guard.quoted(text) == []
            for text in fine:
                assert await asyncio.to_thread(guard.find, text) == []
        # Each text was asked about twice. The second time is no new yes, and not counted. The short text and the empty one asked nothing.
        assert await _spent(pool) == {"docker": (6, 5, 0)}
        mesh_edge.marks_are_here(taken_back.HERE)   # Hub itself: in place, and it says no more than yes or no either
        guard = await _guard(pool)
        for text in texts:
            safe, hits = await asyncio.to_thread(guard.redact, f"Fine words first. {text} Fine words last.")
            assert safe == mesh_edge.REDACTION_MARKER and [h.source for h in hits] == ["juniper_taken_back"]
        assert (await _spent(pool))["hub"] == (5, 5, 0) and "caller=docker from=172.18.0.7 runs=" in caplog.text
        assert not [w for w in WORDS if w in caplog.text.lower()] and "marks=kept" in caplog.text
        assert not [r for r in marks if bytes(r["mark"]).hex() in caplog.text]
        assert await jg.forget(pool, "c1") == "ok"          # a second press changes nothing
        assert await pool.fetchval("SELECT count(*) FROM juniper_taken_back_mark") == len(marks)
    _run(body, monkeypatch)


TABLES = ("juniper_taken_back_mark", "juniper_taken_back_key", "juniper_taken_back_question", "juniper_taken_back_ask_day")


def test_orions_login_has_no_way_to_ask_and_learns_only_that_there_are_marks(monkeypatch):
    async def body(pool, client, published):
        await _ready(pool)
        await pool.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO orion_readonly")     # as a broad grant would
        await pool.execute(VIEW_SQL)
        await jg.forget(pool, "c1")
        assert len(await pool.fetchval("SELECT key FROM juniper_taken_back_key")) == 32
        with pytest.raises(asyncpg.UniqueViolationError):
            await pool.execute("INSERT INTO juniper_taken_back_key DEFAULT VALUES")
        async with pool.acquire() as conn:
            await conn.execute("SET ROLE orion_readonly")
            for table in TABLES:
                with pytest.raises(asyncpg.InsufficientPrivilegeError):
                    await conn.fetch(f"SELECT * FROM public.{table}")
            assert [dict(r) for r in await conn.fetch("SELECT * FROM orion_scope.juniper_card_words")] == [
                {"ask_id": None, "kind": "taken_back_marks", "words": None}]
            await conn.execute("RESET ROLE")
        views = await pool.fetch("SELECT c.relname FROM pg_depend d JOIN pg_rewrite r ON r.oid = d.objid JOIN pg_class c ON c.oid = r.ev_class "
                                 "WHERE d.refobjid = ANY($1::regclass[]) GROUP BY 1", list(TABLES))
        assert [r["relname"] for r in views] == ["juniper_card_words"]
    _run(body, monkeypatch)


def test_hub_answers_only_its_own_machines_docker_networks(monkeypatch):
    async def body(pool, client, published):
        await _ready(pool)
        await jg.forget(pool, "c1")
        await _hub_login(pool, monkeypatch)
        for address in ("192.168.1.20", "100.92.216.81", "127.0.0.1", ""):
            with _hub_over_http(monkeypatch, address):
                with pytest.raises(mesh_edge.MeshEdgeUnavailable, match="only to the services on its own machine"):
                    await asyncio.to_thread(mesh_edge.ask_hub, mesh_edge.fold_words(mesh_edge.normalize(SAID)))
        assert await _spent(pool) == {}
        with _hub_over_http(monkeypatch), pytest.raises(mesh_edge.MeshEdgeUnavailable, match="longer than"):
            await asyncio.to_thread(mesh_edge._ask_hub_part, "word " * (mesh_edge.ASK_WORDS + 1), time.monotonic() + 9)
    _run(body, monkeypatch)


ANY = "The tin one always stays shut, and that is all, said number"


@pytest.mark.parametrize("limit, most, answered", [("ASKS_A_DAY", 3, 3), ("RUNS_A_DAY", 70, 3), ("HELD_A_DAY", 2, 2)])
def test_past_a_daily_limit_nothing_is_answered(monkeypatch, caplog, limit, most, answered):
    async def body(pool, client, published):
        await _ready(pool)
        await jg.forget(pool, "c1")
        await _hub_login(pool, monkeypatch)
        monkeypatch.setattr(taken_back, limit, most)
        assert len(mesh_edge.mark_spots(len(_folded(f"{ANY} 1")))) == 21
        with _hub_over_http(monkeypatch):
            for i in range(answered):
                assert await asyncio.to_thread(mesh_edge.ask_hub, _folded(f"{ANY} {i}")) is True
            for words in (_folded(f"{ANY} 99"), ["nothing"] * 14):        # the same answer for both: past the limit there is no yes or no
                with pytest.raises(mesh_edge.MeshEdgeUnavailable, match="It opens again at midnight UTC"):
                    await asyncio.to_thread(mesh_edge.ask_hub, words)
            assert await asyncio.to_thread(mesh_edge.ask_hub, _folded(f"{ANY} 0")) is True      # known already, and tells nothing new
        assert await _spent(pool) == {"docker": (answered, answered, 2)}
        if limit == "HELD_A_DAY":       # Orion can see what became of a consult too, so Hub's own yeses count with the rest
            with pytest.raises(mesh_edge.MeshEdgeUnavailable, match="opens again"):
                await asyncio.to_thread(taken_back.look, _folded(f"{ANY} 98"), taken_back.HUB)
        else:
            assert await asyncio.to_thread(taken_back.look, _folded(f"{ANY} 98"), taken_back.HUB) is True
        assert {r.levelname for r in caplog.records if "taken_back_limit_reached" in r.getMessage()} == {"ERROR"}
        (day,) = await taken_back.asked_lately(pool)
        assert (day["asks"], day["held"], day["hub_asks"]) == (answered, answered, 0 if limit == "HELD_A_DAY" else 1)
        await pool.execute("UPDATE juniper_taken_back_ask_day SET day = day - 1")       # the next day
        with _hub_over_http(monkeypatch):
            assert await asyncio.to_thread(mesh_edge.ask_hub, _folded(f"{ANY} 97")) is True
    _run(body, monkeypatch)


def test_many_at_once_do_not_get_past_the_limit(monkeypatch):
    async def body(pool, client, published):
        await _ready(pool)
        await jg.forget(pool, "c1")
        await _hub_login(pool, monkeypatch)
        monkeypatch.setattr(taken_back, "HELD_A_DAY", 2)
        got = await asyncio.gather(*(asyncio.to_thread(taken_back.look, _folded(f"{ANY} {i}"), taken_back.GOVERNOR) for i in range(16)),
                                   return_exceptions=True)
        assert sorted(type(g).__name__ for g in got) == ["LimitReached"] * 14 + ["bool"] * 2
        assert await _spent(pool) == {"docker": (2, 2, 14)}
    _run(body, monkeypatch)


def test_a_refused_text_leaves_the_day_open_for_the_others(monkeypatch):
    async def body(pool, client, published):
        await _ready(pool)
        await jg.forget(pool, "c1")
        await _hub_login(pool, monkeypatch)
        monkeypatch.setattr(taken_back, "RUNS_A_DAY", 100)
        with _hub_over_http(monkeypatch):
            with pytest.raises(mesh_edge.MeshEdgeUnavailable, match="opens again"):
                await asyncio.to_thread(mesh_edge.ask_hub, ["word"] * 200)
            assert await asyncio.to_thread(mesh_edge.ask_hub, ["word"] * 12) is False
            with pytest.raises(mesh_edge.MeshEdgeUnavailable, match="longer than 60000 words. Send it in smaller parts"):
                await asyncio.to_thread(mesh_edge.ask_hub, ["word"] * (mesh_edge.TEXT_WORDS + 1))
        assert await _spent(pool) == {"docker": (1, 0, 1)}
    _run(body, monkeypatch)


def test_a_consult_with_many_guesses_in_it_does_not_say_which_was_right(monkeypatch):
    """Orion can read orion_consult.pending_prompt: one blanked sentence among hundreds would name the right guess."""
    from scripts import consult_loop

    async def body(pool, client, published):
        await _ready(pool)
        await jg.forget(pool, "c1")
        await _hub_login(pool, monkeypatch)
        guesses = [f"The {w} one always stays shut." for w in ("red", "old", "tin", "big", "wet")]
        loop = consult_loop.ConsultLoop.__new__(consult_loop.ConsultLoop)
        loop._mesh_edge_guard_loader = lambda: mesh_edge.MeshEdgeGuard(taken_back=taken_back.HERE)
        prompt = "Which of these reads best? " + " ".join(guesses)
        assert await loop._mesh_edge(prompt) == (prompt, consult_loop.MESH_EDGE_MOSTLY_WITHHELD)      # held whole
    _run(body, monkeypatch)


def test_marks_without_a_key_and_a_missing_table_are_not_an_answer(monkeypatch):
    async def body(pool, client, published):
        await _ready(pool)
        await jg.forget(pool, "c1")
        await _hub_login(pool, monkeypatch)
        folded = mesh_edge.fold_words(mesh_edge.normalize(SAID))
        with _hub_over_http(monkeypatch):
            for broken, want in (("ALTER TABLE juniper_taken_back_ask_day RENAME TO gone", "juniper_taken_back_ask_day is not in the database"),
                                 ("DELETE FROM juniper_taken_back_key", "have no key")):
                await pool.execute(broken)
                with pytest.raises(mesh_edge.MeshEdgeUnavailable, match=want):
                    await asyncio.to_thread(mesh_edge.ask_hub, folded)
    _run(body, monkeypatch)


def test_no_marks_wanted_means_none_kept_none_asked_and_her_live_words_still_held(monkeypatch, caplog):
    """HUB_TAKEN_BACK_MARKS_ENABLED=false, Juniper's possible no on issue #6050. Nothing Orion sends may wait for it, with Hub down too."""
    async def body(pool, client, published):
        caplog.set_level("INFO")
        _marks_switch(monkeypatch, False)
        monkeypatch.setenv("ORION_DIG_HUB_URL", "http://127.0.0.1:9")
        await _ready(pool)
        await card(pool, "c2", status="answered", answer="The blue jug leaks when it is filled past the painted line.")
        assert await jg.forget(pool, "c1") == "ok" and "marks=off" in caplog.text
        assert [await pool.fetchval(f"SELECT count(*) FROM {t}") for t in TABLES] == [0, 0, 0, 0]
        guard = await _guard(pool)
        assert guard.taken_back is None and guard.find(SAID) == []
        assert _held(guard, "The blue jug leaks when it is filled past the painted line.")

        # Switched off later, with marks from before: they are not asked, and not counted.
        _marks_switch(monkeypatch, True)
        assert await jg.forget(pool, "c2") == "ok" and await pool.fetchval("SELECT count(*) FROM juniper_taken_back_mark") > 0
        _marks_switch(monkeypatch, False)
        await _hub_login(pool, monkeypatch)
        with _hub_over_http(monkeypatch):
            guard = await _guard(pool)
            assert await asyncio.to_thread(guard.find, "The blue jug leaks when it is filled past the painted line.") == []
        assert await _spent(pool) == {} and (await jg.between_us(pool))["marks"] is False
    _run(body, monkeypatch)


ASKED = "Which of the small kettles on your shelf do you reach for first, and why that one?"


@pytest.mark.parametrize("again, same", [
    (ASKED, True), ("WHICH of the small kettles on your shelf do you reach for first, and why that one", True),
    (ASKED.replace("small ", ""), True), (ASKED.replace("first", "today"), True), (ASKED.replace("your shelf", "your own shelf"), True),
    ("Which of the small lamps on your desk do you reach for first, and why that one?", False), ("Which kettle?", False),
])
def test_a_question_she_took_back_is_not_asked_again_and_the_run_is_not_told_why(monkeypatch, again, same):
    async def body(pool, client, published):
        await _ready(pool)
        await pool.execute("CREATE TABLE IF NOT EXISTS orion_want_event (id int)")
        await pool.execute("UPDATE orion_ask SET question = $1, created_at = now() - interval '3 days'", ASKED)
        assert await jg.forget(pool, "c1") == "ok"
        assert "shelf" not in (await _every_word_in_the_database(pool)).lower()
        ask = caj.AskForJuniper(question=again, why="I only have the picture.", found="", known_by="")
        assert await caj.open_card(pool, run_id="r2", ask=ask) == ("not_asked" if same else "asked")
        row = await pool.fetchrow("SELECT status, answer_detail FROM orion_ask WHERE ask_id = $1", caj.ask_id_for("r2"))
        told = json.loads(row["answer_detail"]).get("not_asked")
        if same:      # and her erased question does not come back in Orion's new words
            assert "shelf" not in (await _every_word_in_the_database(pool)).lower() and "picture" not in row["answer_detail"]
        assert (row["status"], told) == (("withdrawn", caj.ASKED_BEFORE) if same else ("open", None))
        await pool.execute("DELETE FROM orion_ask WHERE ask_id <> 'c1'")
        assert (await caj.open_wonder_card(pool, sitting_id="s1", question=again))[0::2] == (("not_asked", caj.ASKED_BEFORE) if same else ("asked", None))
        assert not same or await pool.fetchval("SELECT question FROM orion_ask WHERE ask_id <> 'c1'") == caj.NOT_KEPT
        # Off, or a broken table: the question goes out, and that is logged.
        await pool.execute("DELETE FROM orion_ask WHERE ask_id <> 'c1'")
        _marks_switch(monkeypatch, False)
        assert await caj.open_card(pool, run_id="r3", ask=ask) == "asked"
        _marks_switch(monkeypatch, True)
        await pool.execute("DELETE FROM orion_ask WHERE ask_id <> 'c1'; DROP TABLE juniper_taken_back_question")
        assert await caj.open_card(pool, run_id="r4", ask=ask) == "asked"
        # The same when a module behind the card cannot be imported, the guess included.
        import scripts

        for name in ("taken_back", "juniper_guess"):
            monkeypatch.setitem(sys.modules, f"scripts.{name}", None)
            monkeypatch.delattr(scripts, name)
        await pool.execute("DELETE FROM orion_ask WHERE ask_id <> 'c1'")
        guess = caj.AskForJuniper(question=again, why="", found="", known_by="", guess="You'll say the loud one.")
        assert await caj.open_card(pool, run_id="r5", ask=guess, with_guess=True) == "asked"
    _run(body, monkeypatch)


def test_the_question_marks_follow_the_same_rule_as_the_live_check():
    """At most one word off on each side, and never looser than ``is_same_question``."""
    words = [f"w{i}" for i in range(20)]
    for n in range(1, 20):
        base = words[:n]
        for other in (base, base[1:], base + ["new"], base[1:] + ["new"]):
            hit = bool(set(taken_back.question_marks(" ".join(base))) & set(taken_back.question_asks(" ".join(other))))
            assert hit == (n >= 3 and caj.is_same_question(" ".join(base), " ".join(other))), (n, other)
    assert taken_back.question_marks("Why?") == taken_back.question_marks("Why now?") == []
    assert not set(taken_back.question_marks("one two three")) & set(taken_back.question_asks("one"))      # no word can be tried alone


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
        assert await jg.forget(pool, "c1") == "ok" and "marks=question_only" in caplog.text
        assert await pool.fetchval("SELECT count(*) FROM juniper_taken_back_mark") == 0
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

            async def slow(conn, words, question):
                at.set()
                await go.wait()
                return await keep(conn, words, question)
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
        await _hub_login(pool, monkeypatch)
        marked = lambda text: taken_back.look(_folded(text), taken_back.HUB)  # noqa: E731
        # After "forget" the correction was refused, so it was never stored: she was told, and there is nothing to mark.
        assert marked(SAID) and marked(LAST) is (first == "correction")
    _run(body, monkeypatch)


def test_a_missing_view_is_named_with_the_file_that_makes_it(monkeypatch, caplog):
    async def body(pool, client, published):
        await _ready(pool)
        await _guard(pool)
        await pool.execute("DROP VIEW orion_scope.juniper_card_words")
        want = f"the card-words view (orion_scope.juniper_card_words) is not in the database: apply {mesh_edge.VIEWS_SQL_FILE}"
        with caplog.at_level("WARNING"), pytest.raises(mesh_edge.MeshEdgeUnavailable) as err:
            await _guard(pool)
        assert str(err.value) == want and f"why={want}" in caplog.text and "err=UndefinedTable" in caplog.text
        assert (REPO_ROOT / mesh_edge.VIEWS_SQL_FILE).is_file()
    _run(body, monkeypatch)


def test_the_longest_text_is_checked_quickly(monkeypatch):
    async def body(pool, client, published):
        await _ready(pool)
        await jg.forget(pool, "c1")
        await _hub_login(pool, monkeypatch)
        said = mesh_edge.fold_words(mesh_edge.normalize(SAID))
        words = [f"word{i}" for i in range(mesh_edge.ASK_WORDS - len(said))]
        with _hub_over_http(monkeypatch):
            started = time.monotonic()
            assert await asyncio.to_thread(mesh_edge.ask_hub, words + said) is True
            assert time.monotonic() - started < 6
            assert await asyncio.to_thread(mesh_edge.ask_hub, words) is False
    _run(body, monkeypatch)


def test_the_limits_are_far_above_an_ordinary_day():
    """The busiest day so far: 24 GitHub writes and pushes. The longest text: 7,000 words. Neither side keeps its own copy of the size."""
    assert taken_back.ASKS_A_DAY > 5 * 24 and taken_back.RUNS_A_DAY > 10 * len(mesh_edge.mark_spots(7_000))
    assert taken_back.RUNS_A_DAY > len(mesh_edge.mark_spots(mesh_edge.TEXT_WORDS)) and taken_back_routes.ASK_WORDS is mesh_edge.ASK_WORDS
