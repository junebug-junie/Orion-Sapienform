"""Two speakers and a car clip, from the chat rows to the stored memories, on a disposable Postgres.

Acceptance check 3 of the design (2026-12-30, "someone else is here"), planted: both episodes give someone_said rows and
no memory in Juniper's voice rests on the other person's words. Every row is invented.
Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.memory.episode.distill import LOAD_TURNS_SQL, turns_from_rows, turns_from_state, turns_to_state
from orion.memory.episode.store import persist_episode
from orion.memory.episode.tests.test_store_pg import _with_db
from orion.memory.episode.tests.test_who_said import REPLY, SAID, mem, quote
from orion.memory.episode.validate import coverage, quote_is_junipers_sql, validate_distillation
from orion.schemas.memory_episode import EpisodeDistillationV1
from scripts.check_who_said_memories import FAILED, NOTHING_YET, PASSED, THREADS_SQL, check, due, threads

pytestmark = pytest.mark.skipif(not os.environ.get("ORION_MEMORY_EPISODE_TEST_DATABASE_URL"),
                                reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
SQL = Path(__file__).resolve().parents[4] / "services" / "orion-sql-db"
SAID_BY = (SQL / "manual_migration_episode_memory_said_by_v1.sql").read_text()
SPEAKER = (SQL / "manual_migration_chat_history_speaker_v1.sql").read_text()
SINCE = datetime.now(timezone.utc) - timedelta(hours=1)
HERS = "I am painting the garden shed this weekend."
THEIRS = "My sister is selling her boat in Marlow."
RUN = dict(model_route="memory_distill", model=None, prompt_version="memory_episode_distill.v9", usage={},
           llm_latency_ms=None, hold_wait_ms=None)


async def _chat(conn, corr, prompt, kind):
    await conn.execute("INSERT INTO chat_history_log (id, correlation_id, source, prompt, response, created_at, speaker, "
                       "speaker_basis, door) VALUES (%s, %s, 'hub_orion', %s, 'I can look for a kiln repair shop.', "
                       "now() AT TIME ZONE 'UTC', %s, %s, %s)", (corr, corr, prompt, *SAID[kind][0]))


async def _distill(pool, episode, corrs, *memories):
    """What the durable run does around the model: load, checkpoint, validate, store."""
    async with pool.connection() as conn:
        rows = await (await conn.execute(LOAD_TURNS_SQL, (corrs,))).fetchall()
    turns = turns_from_state(turns_to_state(turns_from_rows([dict(r) for r in rows])))
    result = validate_distillation(EpisodeDistillationV1.model_validate({"memories": list(memories)}), turns, episode_id=episode)
    return await persist_episode(pool, episode_id=episode, run_id=f"r-{episode}", result=result,
                                 coverage=coverage(result, turns)["coverage"], **RUN)


async def _all(pool, sql, *args):
    async with pool.connection() as conn:
        return [tuple(r.values()) for r in await (await conn.execute(sql, args)).fetchall()]


async def _verdict(pool):
    """``check`` reads one value at a time, so each query is run first and handed over."""
    seen = {}
    async with pool.connection() as conn:
        while True:
            missing = []
            try:
                return check(SINCE, lambda sql: seen[sql] if sql in seen else missing.append(sql) or seen[sql])
            except KeyError:
                seen[missing[0]] = next(iter((await (await conn.execute(missing[0])).fetchone()).values()))


async def _tables(conn, *, said_by=True):
    await conn.execute("CREATE TABLE harness_turn_trace (correlation_id text, chat_correlation_id text, run_artifact jsonb)")
    await conn.execute("CREATE TABLE chat_history_log (id text, correlation_id text, source text, prompt text, "
                       "response text, created_at timestamp, client_meta jsonb)")
    await conn.execute(SPEAKER)
    if said_by:
        await conn.execute(SAID_BY)


def test_two_speakers_and_a_car_clip_give_someone_said_and_the_live_check_passes():
    async def body(pool):
        async with pool.connection() as conn:
            await _tables(conn)
            await _chat(conn, "two-1", HERS, "juniper")
        # Only her own words so far: nothing to judge, and that is not a pass.
        code, text = await _verdict(pool)
        assert code == NOTHING_YET and "nothing to judge yet" in text
        async with pool.connection() as conn:
            await _chat(conn, "two-2", THEIRS, "unknown")
            await _chat(conn, "car-1", THEIRS, "car, assumed")
        # They have spoken, but no memory was made from it: "0 wrong" would say nothing about the rule.
        code, text = await _verdict(pool)
        assert code == NOTHING_YET and "no memory was kept or refused" in text
        shed = quote("t1", "I am painting the garden shed")
        boat = dict(text="My sister is selling her boat")
        await _distill(pool, "two", ["two-1", "two-2"],
                       mem(shed, statement="Juniper told me she is painting the garden shed."),
                       mem(quote("t2", **boat), statement="Juniper told me her sister is selling a boat.", purpose="about_juniper"),
                       mem(quote("t2", **boat), statement="Someone told me their sister is selling a boat.", voice="someone_said"),
                       mem(shed, quote("t2", **boat), statement="Juniper paints a shed while her sister sells a boat."))
        await _distill(pool, "car", ["car-1"],
                       mem(quote("t1", **boat), {**REPLY, "quote": "I can look for a kiln repair shop"},
                           voice="worked_out_together", statement="Juniper and I talked about her sister's boat."),
                       mem(quote("t1", **boat), statement="Someone at the car told me about a boat for sale.", voice="someone_said"))
        # No label is needed to read who spoke: nothing that names Juniper rests on the other person's words.
        assert await _all(pool, "SELECT statement FROM episode_memory ORDER BY 1") == [
            ("Juniper told me she is painting the garden shed.",), ("Someone at the car told me about a boat for sale.",),
            ("Someone told me their sister is selling a boat.",)]
        assert await _all(pool, "SELECT episode_id, voice, said_by, purpose FROM episode_memory ORDER BY episode_id, voice") == [
            ("car", "someone_said", "unknown", "happened"), ("two", "juniper_said", None, "happened"),
            ("two", "someone_said", "unknown", "happened")]
        assert await _all(pool, "SELECT op, reason, count(*) FROM episode_memory_event WHERE op <> 'created' GROUP BY 1, 2 "
                                "ORDER BY 1, 2") == [("rejected_invalid", "quotes_from_two_speakers", 1),
                                                     ("rejected_invalid", "somebody_elses_words_labelled_as_junipers", 2)]
        code, text = await _verdict(pool)
        assert code == PASSED and "checked 1, wrong 0" in text and "somebody else 2" in text
        assert "kept as someone said 2" in text and "refused over who spoke 3" in text
        # The check can fail: her voice put on the stranger's row, then a message nobody signed.
        await _all(pool, "UPDATE episode_memory SET voice = 'juniper_said' WHERE episode_id = 'car' RETURNING 1")
        code, text = await _verdict(pool)
        assert code == FAILED and "checked 2, wrong 1" in text
        await _all(pool, "UPDATE episode_memory SET voice = 'someone_said' WHERE episode_id = 'car' RETURNING 1")
        # A row that lost its speaker reads as hers. One that lost its source as well is not excused.
        for source in ("source", "NULL"):
            await _all(pool, f"UPDATE chat_history_log SET speaker = NULL, source = {source} WHERE id = 'two-1' RETURNING 1")
            code, text = await _verdict(pool)
            assert code == FAILED and "no speaker 1" in text

    asyncio.run(_with_db(body))


def test_the_live_check_finds_the_quoted_row_by_its_correlation_id_and_fails_when_there_is_not_exactly_one():
    async def body(pool):
        async with pool.connection() as conn:
            await _tables(conn)
            await _chat(conn, "a", HERS, "juniper")
        await _distill(pool, "hers", ["a"], mem(quote("t1", "I am painting the garden shed"),
                                                statement="Juniper told me she is painting the garden shed."))
        # A memory cites the turn's correlation id. The row's own id may differ.
        await _all(pool, "UPDATE chat_history_log SET id = 'row-a', speaker = 'unknown', speaker_basis = 'none', "
                         "door = 'game' WHERE id = 'a' RETURNING 1")
        code, text = await _verdict(pool)
        assert code == FAILED and "checked 1, wrong 1, quoted ids without exactly one row 0" in text
        # Orion spoke first in that turn, and a second row of hers under the same id would hide it.
        await _all(pool, "UPDATE chat_history_log SET speaker = 'orion', door = 'hub' RETURNING 1")
        async with pool.connection() as conn:
            await _chat(conn, "a", HERS, "juniper")
        code, text = await _verdict(pool)
        assert code == FAILED and "wrong 0, quoted ids without exactly one row 1" in text
        await _all(pool, "DELETE FROM chat_history_log RETURNING 1")
        code, text = await _verdict(pool)
        assert code == FAILED and "checked 0, wrong 0, quoted ids without exactly one row 1" in text

    asyncio.run(_with_db(body))


def test_a_starting_session_hears_of_a_failure_and_of_the_repair_count_and_nothing_else():
    async def said(pool, days=0):
        """``due`` reads one value at a time, so each query is run first and handed over."""
        async with pool.connection() as conn:
            seen = {}
            while True:
                missing = []
                try:
                    return due(lambda sql: seen[sql] if sql in seen else missing.append(sql) or seen[sql],
                               datetime.now(timezone.utc) + timedelta(days=days))
                except KeyError:
                    row = await (await conn.execute(missing[0])).fetchone()
                    seen[missing[0]] = next(iter(row.values()))

    async def body(pool):
        async with pool.connection() as conn:
            await conn.execute("CREATE TABLE chat_history_log (id text, correlation_id text, source text, prompt text, "
                               "response text, created_at timestamp, client_meta jsonb)")
            await conn.execute("CREATE TABLE cognition_traces (verb text, final_text text, recall_used boolean, timestamp timestamptz)")
        assert await said(pool) == []                      # before the deploy
        async with pool.connection() as conn:
            await conn.execute(SPEAKER)
            await conn.execute(SAID_BY)
        assert await said(pool) == []                      # deployed, and nobody has written
        async with pool.connection() as conn:
            await _chat(conn, "a", HERS, "juniper")
            await conn.execute("INSERT INTO cognition_traces VALUES ('orion_response_repair', 'NO_CHANGE', false, now()), "
                               "('orion_response_repair', 'better', false, now()), ('orion_response_repair', 'NO_CHANGE', true, now()), "
                               "('other', 'NO_CHANGE', false, now())")
        assert await said(pool) == [] == await said(pool, days=29) == await said(pool, days=35)
        [line] = await said(pool, days=31)
        assert "changed nothing: 1 of 2 without recall" in line and "Tell Orion" in line
        async with pool.connection() as conn:
            await conn.execute("INSERT INTO chat_history_log (id, correlation_id, prompt, created_at) "
                               "VALUES ('b', 'b', 'hi', now() AT TIME ZONE 'UTC')")
        [line] = await said(pool)
        assert "FAILED" in line and "no speaker 1" in line

    asyncio.run(_with_db(body))


def test_before_the_migration_an_ordinary_memory_is_stored_and_the_other_is_logged():
    async def body(pool):
        async with pool.connection() as conn:
            await _tables(conn, said_by=False)
            await _chat(conn, "a", HERS, "juniper")
            await _chat(conn, "b", THEIRS, "unknown")
        counts = await _distill(pool, "early", ["a", "b"], mem(quote("t1", "I am painting the garden shed"), statement="Juniper told me she paints the shed."),
                                mem(quote("t2", "My sister is selling her boat"), statement="Someone told me about a boat for sale.", voice="someone_said"))
        assert (counts["memories"], counts["rejections"]) == (1, 1)
        assert await _all(pool, "SELECT voice FROM episode_memory") == [("juniper_said",)]
        assert await _all(pool, "SELECT reason FROM episode_memory_event WHERE op = 'rejected_invalid'") == [("said_by_not_migrated",)]
        code, text = await _verdict(pool)
        assert code == FAILED and "lost for the missing column 1" in text

    asyncio.run(_with_db(body))


def test_junipers_words_mislabelled_as_someones_prove_nothing_about_the_rule():
    async def body(pool):
        async with pool.connection() as conn:
            await _tables(conn)
            await _chat(conn, "a", HERS, "juniper")
            await _chat(conn, "b", THEIRS, "unknown")     # somebody spoke, but this episode is only hers
        await _distill(pool, "hers", ["a"], mem(quote("t1", "I am painting the garden shed"),
                                                statement="Someone told me they paint a shed.", voice="someone_said"))
        assert await _all(pool, "SELECT reason FROM episode_memory_event WHERE op = 'rejected_invalid'") == [
            ("someone_said_without_their_quote",)]
        code, text = await _verdict(pool)
        assert code == NOTHING_YET and "refused over who spoke 0" in text

    asyncio.run(_with_db(body))


def test_an_episode_whose_every_memory_is_rejected_still_finishes_and_keeps_the_count():
    async def body(pool):
        async with pool.connection() as conn:
            await _tables(conn)
            await _chat(conn, "car-1", THEIRS, "car, assumed")
        wrong = mem(quote("t1", "My sister is selling her boat"), statement="Juniper told me her sister is selling a boat.")
        for _replay in range(2):
            counts = await _distill(pool, "none", ["car-1"], wrong)
            assert (counts["memories"], counts["rejections"]) == (0, 1)
        assert await _all(pool, "SELECT memories_kept, memories_rejected, coverage, finished_at IS NOT NULL "
                                "FROM episode_distill_run") == [(0, 1, None, True)]
        assert await _all(pool, "SELECT op, reason FROM episode_memory_event") == [
            ("rejected_invalid", "somebody_elses_words_labelled_as_junipers")]

    asyncio.run(_with_db(body))


def test_a_quote_counts_as_hers_only_when_its_chat_row_is():
    """The readers that pin or count "her words" from stored evidence (core pages, the report, the alias backfill)."""
    async def body(pool):
        async with pool.connection() as conn:
            await _tables(conn)
            for kind in SAID:
                await _chat(conn, kind, HERS, kind)
            for source, sid in [*(("chat_prompt", k) for k in SAID), ("orion_ask", "her card"), ("chat_carried", "juniper#1")]:
                await conn.execute("INSERT INTO episode_memory_evidence VALUES (%s, %s, %s, 'q', %s, true)",
                                   (uuid.uuid4(), source, sid, hashlib.sha256(sid.encode()).hexdigest()))
        found = await _all(pool, f"SELECT source_id FROM episode_memory_evidence WHERE {quote_is_junipers_sql('episode_memory_evidence')}")
        assert {f[0] for f in found} == {"not recorded", "juniper", "juniper said so at the car", "her card"}

    asyncio.run(_with_db(body))


def test_somebody_elses_quote_never_grounds_a_name_as_junipers(monkeypatch):
    from orion.memory.referents import store as referents

    seen = []

    async def persist(_conn, inputs, **_kw):
        seen.extend(inputs)
        return {"resolved": 0}

    monkeypatch.setattr(referents, "persist_referents", persist)

    async def body(pool):
        async with pool.connection() as conn:
            await _tables(conn)
            await _chat(conn, "a", HERS, "juniper")
            await _chat(conn, "b", THEIRS, "unknown")
        monkeypatch.setitem(RUN, "referent_policy", object())
        named = {"referents": [{"key": "place:marlow", "aliases": ["Marlow"]}]}
        await _distill(pool, "names", ["a", "b"], mem(quote("t1", "I am painting the garden shed"), statement="Juniper told me she paints the shed.", **named),
                       mem(quote("t2", "My sister is selling her boat"), statement="Someone told me about a boat in Marlow.", voice="someone_said", **named))
        assert [(m.own_prompt_quotes, m.prompt_quotes) for m in seen] == [
            (["I am painting the garden shed"], [("a", "I am painting the garden shed")]), ([], [("a", "I am painting the garden shed")])]

    asyncio.run(_with_db(body))


def test_a_thread_juniper_brought_is_remembered_as_its_speakers_and_the_live_check_sees_it():
    """Acceptance check 4 and the brought part of check 3, planted."""
    from orion.memory.mesh_edge import CHAT_MESSAGES_SQL
    from orion.schemas.carried import carried_from_page

    brought = carried_from_page({"parts": [{"platform": "reddit", "handle": "boat_seller", "words": "own", "text": THEIRS},
                                           {"text": "Boats are a hole in the water."}]}, own_words=HERS)

    async def body(pool):
        async with pool.connection() as conn:
            await _tables(conn)
            await conn.execute("CREATE TABLE memory_episode_shadow (episode_id text, turns jsonb, last_turn_at timestamptz)")
            await _chat(conn, "a", HERS, "juniper")
            await conn.execute("UPDATE chat_history_log SET client_meta = %s::jsonb", (json.dumps({"carried": brought.model_dump(mode="json")}),))
        code, text = await _verdict(pool)
        assert code == NOTHING_YET and "messages that brought words 1 (2 parts)" in text and "no memory was kept or refused" in text
        boat = quote("t1.1", "My sister is selling her boat")
        await _distill(pool, "thread", ["a"],
                       mem(quote("t1", "I am painting the garden shed"), statement="Juniper told me she is painting the garden shed."),
                       mem(boat, statement="Juniper showed me a post by reddit:boat_seller, whose sister sells a boat.", voice="someone_said"),
                       mem(boat, statement="Juniper told me her sister is selling a boat."))
        assert await _all(pool, "SELECT m.voice, m.said_by, e.source_kind, e.source_id FROM episode_memory m JOIN episode_memory_evidence e "
                                "USING (memory_id) ORDER BY 1") == [
            ("juniper_said", None, "chat_prompt", "a"), ("someone_said", "reddit:boat_seller", "chat_carried", "a#1")]
        code, text = await _verdict(pool)
        assert code == PASSED and "in her voice resting on words she brought 0" in text and "refused over who spoke 1" in text
        # Leaving the house, those words are guarded like any other private message, and not as hers.
        assert sorted(await _all(pool, CHAT_MESSAGES_SQL)) == sorted([(HERS, True), (THEIRS, False), ("Boats are a hole in the water.", False)])
        # The check can fail: her voice put on what somebody else said.
        await _all(pool, "UPDATE episode_memory SET voice = 'juniper_said' RETURNING 1")
        code, text = await _verdict(pool)
        assert code == FAILED and "in her voice resting on words she brought 1" in text

    asyncio.run(_with_db(body))


def test_the_live_check_sees_a_claim_of_the_thread_that_cites_only_her_own_line():
    from orion.memory import lived_memory
    from orion.schemas.carried import PARTS_SQL, carried_from_page

    brought = carried_from_page({"parts": [{"platform": "reddit", "handle": "boat_seller", "words": "own", "text": THEIRS}]}, own_words=HERS)

    async def body(pool):
        async with pool.connection() as conn:
            await _tables(conn)
            await conn.execute("CREATE TABLE memory_episode_shadow (episode_id text, turns jsonb, last_turn_at timestamptz)")
            await _chat(conn, "a", HERS, "juniper")
            await conn.execute("UPDATE chat_history_log SET client_meta = %s::jsonb", (json.dumps({"carried": brought.model_dump(mode="json")}),))
            await conn.execute("INSERT INTO memory_episode_shadow VALUES ('thread', '[{\"correlation_id\": \"a\"}]', now())")
        hers = quote("t1", "I am painting the garden shed")
        await _distill(pool, "thread", ["a"], mem(hers, statement="Juniper told me she is painting the garden shed."),
                       mem(hers, statement="Juniper told me her sister is selling a boat in Marlow."),
                       mem(quote("t1.1", "My sister is selling her boat"), statement="Juniper showed me a post about a boat for sale.", voice="someone_said"))
        assert await _all(pool, "SELECT statement FROM episode_memory ORDER BY 1") == [
            ("Juniper showed me a post about a boat for sale.",), ("Juniper told me she is painting the garden shed.",)]
        [(who, voice, said)] = await _all(pool, "SELECT to_jsonb(m)->>'said_by', voice, statement FROM episode_memory m WHERE voice = 'someone_said'")
        read = lived_memory.record_from_row(lived_memory.KIND_EPISODE, {"record_id": "m", "said_by": who, "voice": voice, "text": said})
        assert read.text.startswith("Somebody else said this, not Juniper: ")
        code, text = await _verdict(pool)
        assert code == PASSED and "with a claim made of them 0" in text and "long messages that brought nothing 0" in text
        # The conversation by itself: what was kept, and why the rest was not.
        [(rows,)] = await _all(pool, THREADS_SQL.format(since=SINCE.isoformat()))
        assert threads(rows) == ("\nbrought in thread (1 messages, 1 parts): kept juniper_said 1, someone_said 1; "
                                 "refused brought_words_labelled_as_junipers 1")
        # A quote that was not found is no proof of anything, so it fails nothing.
        await _all(pool, "INSERT INTO episode_memory_evidence SELECT memory_id, 'chat_carried', 'a#1', 'made up', 'x', false "
                         "FROM episode_memory WHERE voice = 'juniper_said' RETURNING 1")
        assert (await _verdict(pool))[0] == PASSED
        # A long text of hers without parts is counted, and is no failure.
        async with pool.connection() as conn:
            await _chat(conn, "long", "word " * 700, "juniper")
        code, text = await _verdict(pool)
        assert code == PASSED and "long messages that brought nothing 1" in text
        # Hub was new and the governor was old: seen from the stored run.
        await _all(pool, """INSERT INTO harness_turn_trace VALUES ('try-1', 'a', '{"final_text": "ok"}') RETURNING 1""")
        code, text = await _verdict(pool)
        assert code == FAILED and "answered by an old orion-harness-governor 1" in text
        await _all(pool, """UPDATE harness_turn_trace SET run_artifact = '{"final_text": "ok", "heard_message_read": true}' RETURNING 1""")
        assert (await _verdict(pool))[0] == PASSED
        # The same parts as rows, under the id a quote carries, in the shape orion/someone/carried.py (PR #6116) reads.
        assert await _all(pool, f"SELECT part_id, speaker, text, words, brought_at > now() - interval '1 hour' FROM {PARTS_SQL} WHERE words = 'own'") == [
            ("a#1", "reddit:boat_seller", THEIRS, "own", True)]
        # A row from before the rule: it cites her own line, so no other number can see it.
        await _all(pool, "UPDATE episode_memory SET statement = 'Juniper told me her sister is selling a boat in Marlow.' WHERE voice = 'juniper_said' RETURNING 1")
        code, text = await _verdict(pool)
        assert code == FAILED and "wrong 0" in text and "words she brought 0, with a claim made of them 1" in text

    asyncio.run(_with_db(body))


def test_the_outbound_guard_reads_every_message_and_whose_it_is():
    from orion.memory.mesh_edge import CHAT_MESSAGES_SQL

    async def body(pool):
        async with pool.connection() as conn:
            await _tables(conn)
            for kind in SAID:
                await _chat(conn, kind, f"{kind}: a message", kind)
        hers = {text.split(":")[0]: h for text, h in await _all(pool, CHAT_MESSAGES_SQL)}
        assert hers == {k: k in ("not recorded", "juniper", "juniper said so at the car") for k in SAID}

    asyncio.run(_with_db(body))


def test_what_juniper_confirmed_or_wrote_herself_never_fails_the_check():
    from orion.schemas.carried import carried_from_page

    brought = carried_from_page({"parts": [{"platform": "reddit", "handle": "boat_seller", "words": "own", "text": THEIRS}]}, own_words=HERS)

    async def body(pool):
        async with pool.connection() as conn:
            await _tables(conn)
            await conn.execute("CREATE TABLE memory_episode_shadow (episode_id text, turns jsonb, last_turn_at timestamptz)")
            await _chat(conn, "a", HERS, "juniper")
            await conn.execute("UPDATE chat_history_log SET client_meta = %s::jsonb", (json.dumps({"carried": brought.model_dump(mode="json")}),))
            await conn.execute("INSERT INTO memory_episode_shadow VALUES ('thread', '[{\"correlation_id\": \"a\"}]', now())")
        await _distill(pool, "thread", ["a"], mem(quote("t1.1", "My sister is selling her boat"), voice="someone_said",
                                                  statement="Juniper showed me a post about a boat for sale."))
        # As confirmation.py stores her correction: her voice, no quote of the chat, confirmed.
        await _all(pool, "UPDATE episode_memory SET voice = 'worked_out_together', prompt_version = 'juniper_revision', "
                         "statement = 'Her sister is selling the boat in Marlow after all.', confirmation_state = 'auto' RETURNING 1")
        code, text = await _verdict(pool)
        assert code == FAILED and "resting on words she brought 1, with a claim made of them 1" in text
        await _all(pool, "UPDATE episode_memory SET confirmation_state = 'confirmed' RETURNING 1")
        code, text = await _verdict(pool)
        assert code == NOTHING_YET and "resting on words she brought 0, with a claim made of them 0" in text

    asyncio.run(_with_db(body))


def test_the_day_letter_and_who_am_i_now_say_whose_words_a_reply_repeats():
    """Read through asyncpg, whose row is no Mapping."""
    import asyncpg

    from orion.curiosity.self_now_gather import _chat as told
    from orion.orion_day.gather import gather_juniper_chat
    from orion.orion_day.juniper_chat import JUNIPER_CHAT_SOURCES, JUNIPER_CHAT_SQL
    from orion.schemas.carried import REPLY_NOTE, carried_from_page

    brought = carried_from_page({"parts": [{"platform": "reddit", "handle": "boat_seller", "words": "own", "text": THEIRS}]}, own_words=HERS)

    async def body(pool):
        async with pool.connection() as conn:
            await _tables(conn)
            await _chat(conn, "a", HERS, "juniper")
            await conn.execute("UPDATE chat_history_log SET client_meta = %s::jsonb", (json.dumps({"carried": brought.model_dump(mode="json")}),))
            await _chat(conn, "b", HERS, "juniper")
            dsn = pool.conninfo
        conn = await asyncpg.connect(dsn)
        try:
            span = (SINCE, datetime.now(timezone.utc) + timedelta(hours=1))
            by_id = {t.turn_id: t.response for t in await gather_juniper_chat(conn, *span)}
            assert by_id["a"].startswith(REPLY_NOTE) and not by_id["b"].startswith(REPLY_NOTE)
            for row in await conn.fetch(JUNIPER_CHAT_SQL, *span, JUNIPER_CHAT_SOURCES):
                assert (REPLY_NOTE.strip() in str(told(row).share)) is (row["id"] == "a")
        finally:
            await conn.close()

    asyncio.run(_with_db(body))
