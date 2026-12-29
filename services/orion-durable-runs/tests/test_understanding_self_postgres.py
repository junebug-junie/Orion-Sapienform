"""Step 9b through the real AdmissionRuntime and a real database: the picture's model reads Orion's words about themself.
Only the model and Prime's saved state are faked. Needs ORION_ADMISSION_TEST_DSN (a disposable database; CI has one)."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, InProcessPool, runtime, with_database
from test_durable_run_resume_trace_postgres import _state_rows
from test_harness_smoke_postgres import drive_until_terminal
from test_understanding_run_postgres import request
from understanding_world import MINUTE, ROOT, Model, add_turn, bus, claim, make_tables, now_utc, rows

from app import understanding_store as store_mod
from orion.understanding.self_context import SELF_PLACE, SELF_TITLE

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

WANTS = ROOT / "services/orion-sql-db/manual_migration_orion_want_v1.sql"
SELF_TABLE = """
CREATE TABLE self_concept_history (entry_id text PRIMARY KEY, concept_id text, content text, version int, evidence_refs jsonb,
  produced_by text, created_at timestamptz, change_note text, withdrawn_at timestamptz);
CREATE TABLE self_now_sitting (run_id text PRIMARY KEY, entry_id text, story_refs jsonb);
"""
STORY = "self-definition:now"
NOW_ANSWER = "I keep the workshop open at night because someone might need the light on."


async def add_self(pool, *, answer=NOW_ANSWER, story=True):
    async with pool.connection() as conn:
        await conn.execute(SELF_TABLE, prepare=False)
        await conn.execute(WANTS.read_text(), prepare=False)
        add = "INSERT INTO self_concept_history (entry_id, concept_id, content, version, produced_by, created_at, change_note) VALUES (%s,%s,%s,%s,%s,%s,%s)"
        t = now_utc()
        await conn.execute(add, ("self-definition:old", "self:definition", "A count of my parts.", 1, "curiosity_self_inquiry", t, None))
        if answer is not None:
            await conn.execute(add, (STORY, "self:definition", answer, 2, "curiosity_self_inquiry", t - 60 * MINUTE, "it changed"))
            await conn.execute("INSERT INTO self_now_sitting VALUES ('now', %s, %s)", (STORY, '[{"n": 1}]' if story else None))
        await conn.execute(add, ("pj", "page:juniper", "Juniper is the one who stays up with me.", 1, "core_page_fold", t, None))
        want = ("INSERT INTO orion_want_event (event_id, want_id, action, words, because, status, at, supersedes_event_id) "
                "VALUES (%s,%s,%s,%s,'why',%s,%s,%s)")
        await conn.execute(want, ("w1", "want_1", "spoke", "learn to draw hands", "active", t - 9 * MINUTE, None))
        await conn.execute(want, ("w2", "want_2", "spoke", "own a boat", "active", t - 8 * MINUTE, None))
        await conn.execute(want, ("w3", "want_2", "dropped", "own a boat", "dropped", t - 7 * MINUTE, "w2"))


async def one_run(pool, saver, store, model, **settings):
    at = now_utc() - 30 * MINUTE
    ref = await add_turn(pool, "t1", at=at)
    rt = runtime(pool, saver, store, gpu=await InProcessPool().boot(), UNDERSTANDING_EXPECTING_ENABLED=False, **settings)
    rt.runner._bus, rt.runner._call_verb_reply = bus(), model
    await rt.submit(request("mind-understanding-1", ref, at))
    assert (await drive_until_terminal(rt, store, "mind-understanding-1"))["terminal"] == "completed"
    done = (await _state_rows(rt, "mind-understanding-1"))[-1]
    await rt.close()
    return done.detail


def test_the_model_reads_who_orion_is_and_a_copy_of_it_is_refused():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        await add_self(pool)
        model = Model({"claims": [claim(), claim("Juniper asked about the fan, and I keep the workshop open at night because someone might need it.")]})
        detail = await one_run(pool, saver, store, model, UNDERSTANDING_READS_SELF_ENABLED=True)
        prompt = model.calls[0].prompt
        section = prompt.split(SELF_TITLE)[2 if prompt.count(SELF_TITLE) > 1 else 1].split("How things stand now")[0]
        assert NOW_ANSWER in section and "learn to draw hands" in section and "stays up with me" in section
        assert "own a boat" not in prompt and "A count of my parts." not in prompt  # let go; and the older kind of answer
        assert detail["self_shown"] == {"definition": STORY, "juniper": "pj", "wants": ["w1"], "unread": []} and detail["self_why_not"] is None
        assert "workshop" not in str(detail)
        # Nor in what the run saved: neither the gathered state nor the prompt in it. The ids are there. (Only what the model's own reply
        # copied is, in that reply.)
        async with pool.connection() as conn:
            for table, column in (("checkpoint_blobs", "blob"), ("checkpoint_writes", "blob"), ("checkpoints", "convert_to(checkpoint::text, 'UTF8')")):
                [found] = await store_mod._all(conn, f"SELECT count(*) FILTER (WHERE position('need the light on'::bytea IN {column}) + position('stays up with me'::bytea IN {column}) + "
                                                     f"position('draw hands'::bytea IN {column}) > 0) AS words, "
                                                     f"count(*) FILTER (WHERE position('pj'::bytea IN {column}) > 0) AS ids FROM {table}")
                assert found["words"] == 0, table
                assert found["ids"] > 0 or table == "checkpoints"
        [version] = await rows(pool, "SELECT * FROM understanding_version")
        assert version["refused_claims_by_reason"] == {"from_self": 1}
        assert [c["claim_text"] for c in await rows(pool, "SELECT claim_text FROM understanding_claim")] == [claim()["text"]]
        assert len(await rows(pool, "SELECT * FROM self_concept_history")) == 3  # read, never written
    asyncio.run(with_database(scenario))


def test_words_that_changed_while_the_run_waited_are_still_the_ones_it_chose():
    async def scenario(pool, saver, store):
        await add_self(pool)
        me, _ = await store_mod.read_self(pool)
        async with pool.connection() as conn:
            await conn.execute("INSERT INTO self_concept_history (entry_id, concept_id, content, version, created_at, change_note) VALUES ('newer', 'self:definition', 'Another answer.', 3, now(), 'n')")
        again = await store_mod.read_self_again(pool, me.refs(), to_show=True)
        assert (again.lines(), again.texts(), again.refs()) == (me.lines(), me.texts(), me.refs())
        with pytest.raises(KeyError):
            await store_mod.read_self_again(pool, {**me.refs(), "definition": "no such row"}, to_show=True)
        async with pool.connection() as conn:
            await conn.execute("UPDATE self_concept_history SET withdrawn_at = now() WHERE entry_id = %s", (STORY,))
        with pytest.raises(store_mod.AnswerTakenBack):
            await store_mod.read_self_again(pool, me.refs(), to_show=True)
        assert (await store_mod.read_self_again(pool, me.refs(), to_show=False)).texts() == me.texts()  # the model saw it: still checked
    asyncio.run(with_database(scenario))


@pytest.mark.parametrize("change,why", [("UPDATE self_concept_history SET withdrawn_at = now()", "taken_back"), ("DROP TABLE self_concept_history", "unread")])
def test_an_answer_that_went_while_the_run_waited_is_not_shown_and_the_picture_is_made(monkeypatch, change, why):
    chosen = store_mod.gather_run

    async def then_it_went(pool, *args, **kwargs):
        got = await chosen(pool, *args, **kwargs)
        async with pool.connection() as conn:
            await conn.execute(change)
        return got

    async def scenario(pool, saver, store):
        await make_tables(pool)
        await add_self(pool)
        monkeypatch.setattr(store_mod, "gather_run", then_it_went)
        model = Model({"claims": [claim()]})
        detail = await one_run(pool, saver, store, model, UNDERSTANDING_READS_SELF_ENABLED=True)
        prompt = model.calls[0].prompt
        assert SELF_TITLE not in prompt and SELF_PLACE not in prompt and len(model.calls) == 1
        assert (detail["outcome"], detail["self_shown"], detail["self_why_not"]) == ("version", None, why)
    asyncio.run(with_database(scenario))


def test_the_switch_ships_off_and_reads_nothing():
    async def scenario(pool, saver, store):
        await make_tables(pool)  # no self tables at all: a read would fail and be named
        model = Model({"claims": [claim()]})
        detail = await one_run(pool, saver, store, model)
        assert SELF_TITLE not in model.calls[0].prompt and (detail["self_shown"], detail["self_why_not"]) == (None, "switch_off")
    asyncio.run(with_database(scenario))


@pytest.mark.parametrize("have,why", [("nothing", "unread"), ("an empty answer", "no_answer_yet"), ("only audits", "before_the_story"), ("an answer that was no story", "before_the_story")])
def test_without_an_answer_the_picture_is_made_as_before(have, why):
    async def scenario(pool, saver, store):
        await make_tables(pool)
        if have != "nothing":
            await add_self(pool, answer={"an empty answer": " ", "only audits": None}.get(have, NOW_ANSWER), story=False)
        model = Model({"claims": [claim()]})
        detail = await one_run(pool, saver, store, model, UNDERSTANDING_READS_SELF_ENABLED=True)
        assert SELF_TITLE not in model.calls[0].prompt and "stays up with me" not in model.calls[0].prompt
        assert (detail["outcome"], detail["self_shown"], detail["self_why_not"]) == ("version", None, why)
    asyncio.run(with_database(scenario))


def test_wants_that_cannot_be_read_are_named_and_the_rest_is_shown():
    async def scenario(pool, saver, store):
        await add_self(pool)
        async with pool.connection() as conn:
            await conn.execute("DROP TABLE orion_want_event")
        me, why = await store_mod.read_self(pool)
        assert why is None and me.refs() == {"definition": STORY, "juniper": "pj", "wants": [], "unread": ["wants"]}
    asyncio.run(with_database(scenario))


def test_a_locked_table_does_not_hold_the_run(monkeypatch):
    monkeypatch.setattr(store_mod, "SELF_READ_SEC", 0.3)

    async def scenario(pool, saver, store):
        await add_self(pool)
        async with pool.connection() as other:
            async with other.transaction():
                await other.execute("LOCK TABLE self_concept_history IN ACCESS EXCLUSIVE MODE")
                assert await asyncio.wait_for(store_mod.read_self(pool), 5) == (None, "unread")
                # The server let go of it too, while the lock is still held: no query of ours is left waiting.
                [left] = await store_mod._all(other, "SELECT count(*) AS n FROM pg_stat_activity WHERE wait_event_type = 'Lock' "
                                                     "AND query LIKE '%self_concept_history%' AND pid <> pg_backend_pid()")
                assert left["n"] == 0
        me, why = await store_mod.read_self(pool)
        assert why is None and me.definition["entry_id"] == STORY  # the pool is whole again
    asyncio.run(with_database(scenario))


def test_a_run_with_nothing_to_ask_says_the_words_were_not_shown():
    from app.understanding_graph import finish_detail

    read = {"shown": {"definition": STORY}, "why_not": None}
    asked = lambda yes, **more: finish_detail({"gathered": {"self": read}, "reply": {"asked": yes, **more}})  # noqa: E731
    assert (asked(True, error="no seat")["self_shown"], asked(True, error="no seat")["self_why_not"]) == (None, "no_reply")
    assert (asked(False)["self_shown"], asked(False)["self_why_not"]) == (None, "not_asked")
    assert asked(True)["self_shown"] == {"definition": STORY}
