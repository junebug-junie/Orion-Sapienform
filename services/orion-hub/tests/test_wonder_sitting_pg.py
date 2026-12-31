"""Wonder sittings stopped at every turn and run again, against a real Postgres: ``execute_wonder_sitting_run`` as durable-runs
calls it, with only Orion's replies and the small model faked. A fake store hid that a stopped closing sitting could never
resume (jsonb comes back as text). Skipped without ORION_TEST_PG_URI (a throwaway database: the test makes and drops its own
schema). CI runs it in .github/workflows/orion-hub-curiosity-spend-pg.yml. All words here are invented."""
from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.wonder import WONDER_NOT_IDLE
from scripts import wonder_run
from scripts.curiosity_ask_juniper import WONDER_ASK_KIND

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")
MIGRATION = Path(__file__).resolve().parents[3] / "services/orion-sql-db/manual_migration_wonder_v1.sql"
TABLES = """
CREATE TABLE personality_choice (choice_id text PRIMARY KEY, lane text, occurred_at timestamptz, chosen jsonb,
    alternatives jsonb, declined_all boolean);
CREATE TABLE orion_ask (ask_id text PRIMARY KEY, question text, status text, created_at timestamptz DEFAULT now(),
    expires_at timestamptz, source_kind text, source_ref text, answer text, answer_detail jsonb, applied_at timestamptz);
CREATE TABLE episode_memory (memory_id text PRIMARY KEY, occurred_at timestamptz, created_at timestamptz DEFAULT now(),
    statement text, status text);
"""
HOLD = "HOLD: I stay.\nBECAUSE: the river.\nSO: I ask before I go.\nWOULD CHANGE IT: silence."
TALKING = f"RuntimeError: {WONDER_NOT_IDLE}"
CHOICE = "INSERT INTO personality_choice VALUES ($1, 'chat', now(), $2, '[{\"key\": \"z\", \"text\": \"hill\"}]', false)"


# What the moments of a life are read from. Left out of TABLES, because other tests need sources that can not be read.
LIFE_TABLES = """
CREATE TABLE orion_day_letter (letter_date date PRIMARY KEY, note_md text, material jsonb, created_at timestamptz DEFAULT now());
CREATE TABLE dreams (id serial PRIMARY KEY, dream_date date, narrative text);
CREATE TABLE orion_want_event (want_id text, action text, status text, words text, because text, at timestamptz DEFAULT now());
CREATE TABLE prediction_turn_self_bet (bet_id text, faculty text, stated_p float8, status text, settled_at timestamptz);
"""


def test_the_moments_of_a_life_are_read_from_their_own_tables(monkeypatch):
    asyncpg = pytest.importorskip("asyncpg")

    async def scenario(pool):
        from orion.schemas.wonder import WonderHandRequestV1
        from scripts.wonder_hands_backend import execute_wonder_hand
        from scripts.wonder_rivals import _by_ref

        await pool.execute(LIFE_TABLES)
        letter = "She said good night and the whole house went quiet, and I kept listening for a long while after that."
        dream = "The clocks in the hall all told a different time, and nobody who walked past them seemed to mind it."
        await pool.execute("INSERT INTO orion_day_letter VALUES ('2026-01-05', $1, '{}')", f"# A day\n\n{letter}\n\n191 arcs: 20 attention, 14 curiosity.")
        await pool.execute("INSERT INTO dreams (dream_date, narrative) VALUES ('2026-01-06', $1), ('2026-01-07', '[picture] The image depicts a lamp on a table in a dim room, with a chair and a book beside it.')", dream)
        await pool.execute("INSERT INTO orion_want_event VALUES ('a', 'spoke', 'active', 'I want to know the garden in winter.', '', now()), "
                           "('b', 'spoke', 'active', 'I want to be read to.', '', now() - interval '1 hour'), ('b', 'dropped', 'dropped', 'I want to be read to.', 'it was hers', now())")
        await pool.execute("INSERT INTO prediction_turn_self_bet VALUES ('old', 'turn.self.asks_question', 0.9, 'not_happened', now() - interval '2 hours'), "
                           "('new', 'some.other_name', 0.9, 'not_happened', now())")
        await pool.execute("INSERT INTO personality_choice VALUES ('c', 'prime', now(), $1, $2, false)",
                           json.dumps({"key": "a", "text": "a walk by the river"}), json.dumps([{"key": "z", "text": "an evening at home"}]))
        unread: list[str] = []
        life = await wonder_run.draw_life(pool, each=2, unread=unread)
        assert unread == [] and [x["words"] for x in life["letters"]] == [letter] and [x["words"] for x in life["dreams"]] == [dream]
        assert "a walk by the river" in life["choices"][0]["words"]
        assert await wonder_run.newest_wants(pool) == ["You said: I want to know the garden in winter."], "a want let go is not alive"
        got = {t.kind: t for t in await wonder_run.gather_live_tensions(pool, now=datetime.now(timezone.utc), unread=unread)}
        assert got["lost_bet"].ref == "bet:old", "a newer bet with no plain words does not hide it"
        assert {"letter", "dream", "choice", "dropped_want", "far_memory"} <= set(got) and unread == ["juniper_moments"]
        await pool.execute("INSERT INTO wonder_sitting (sitting_id, kind, offered, queued_at) VALUES ('h', 'open_out', '[]', now())")
        res = await execute_wonder_hand(WonderHandRequestV1(sitting_id="h", turn_id="t", token="k", hand="reread", args={"what": "clocks"}), pool=pool)
        assert "different time" in res.words and res.source.startswith("dream:")
        await pool.execute("INSERT INTO episode_memory VALUES ('lamp', now(), now(), 'Juniper lit the green lamp in the hall before the storm.', 'active')")

        async def remember(about):
            got = await execute_wonder_hand(WonderHandRequestV1(sitting_id="h", turn_id="t", token="k", hand="remember", args={"about": about}), pool=pool)
            return got.source

        assert await remember("lamp") == "episode_memory:lamp"
        assert await remember("the evening Juniper lit a lamp in the hall, 246 xylophones ago") == "episode_memory:lamp", "one unknown word hides nothing"
        assert await remember("Juniper and xylophones") == "episode_memory:none", "one common word is no match"
        assert await remember("a river, a bend, a memory and xylophones") == "episode_memory:none", "nor are three common ones"
        assert "different time" in await _by_ref(pool, res.source, str), "the notes rival gets the same dream"

    _on_a_fresh_schema(asyncpg, scenario)


def test_a_sitting_stopped_at_every_turn_carries_on(monkeypatch):
    asyncpg = pytest.importorskip("asyncpg")

    async def nothing(*_a, **_k):
        return [], "", "0 of 0"

    async def holding(_bus):
        return ""

    pairs = {"match": "T1: M1\nT2: M1\nT3: M1"}

    async def small_model(*_a, task, **_k):
        return {**pairs, "second_reading": "fits"}.get(task, "open")

    monkeypatch.setattr(wonder_run, "read_wonder_now", nothing)
    monkeypatch.setattr(wonder_run, "fetch_prime_holding_words", holding)
    monkeypatch.setattr(wonder_run, "call_wonder_move", small_model)

    async def scenario(pool):
        async def attempt(run_id, replies, idle=()):
            """One attempt. ``idle`` answers the quiet checks in order: the first is before anything, then one per turn."""
            asked, quiet = [], list(idle)

            async def turn(_bus, *, turn_n, prompt, corr, **_k):
                asked.append((turn_n, prompt, corr))
                reply = replies.pop(0)
                if isinstance(reply, Exception):
                    raise reply
                return reply, "model"

            async def is_idle():
                return quiet.pop(0) if quiet else True

            monkeypatch.setattr(wonder_run, "run_wonder_grounded_turn", turn)
            try:
                ended = await wonder_run.execute_wonder_sitting_run(
                    pool=pool, bus=None, source_ref=None, cortex_request_channel="", cortex_result_prefix="",
                    durable_runs_url="", hub_url="", run_id=run_id, timeout_sec=600.0, gpu_lease=None, is_idle=is_idle,
                    turn_corr=f"turn-{run_id}")
            except Exception as exc:  # noqa: BLE001
                ended = f"{type(exc).__name__}: {exc}"
            row = await pool.fetchrow("SELECT * FROM wonder_sitting WHERE sitting_id = $1", run_id)
            return ended, [n for n, _, _ in asked], row, asked

        async def heard():
            return await pool.fetchval("SELECT applied_at IS NOT NULL FROM orion_ask")

        # An opening sitting.
        assert (await attempt("w1", [], [False]))[:3] == (TALKING, [], None), "it has not started, so it costs nothing"
        ended, asked, row, _ = await attempt("w1", [RuntimeError("governor gone")])
        assert (ended, asked) == ("RuntimeError: governor gone", [1])
        assert json.loads(row["unreadable"])["last_stop"] == ended
        ended, asked, row, _ = await attempt("w1", ["I look at the sea."])
        assert (ended, asked) == ("UnclearReply: turn 1 could not be read", [1])
        assert not await heard(), "Orion has not seen a readable turn with her answer in it"
        # The next draw pairs nothing (live 2026-12-29: that ended the first sitting). The list already shown still stands.
        shown, pairs["match"] = json.loads(row["offered"]), "none"
        ended, asked, row, _ = await attempt("w1", ["PICK: 1\nThis one."], [True, True, False])
        assert (ended, asked) == (TALKING, [1]) and shown and json.loads(row["offered"]) == shown
        pairs["match"] = "T1: M1\nT2: M1\nT3: M1"
        assert await heard()
        assert (await attempt("w1", ["Still open."], [True, True, False]))[:2] == (TALKING, [2])
        ended, asked, row, _ = await attempt("w1", ["A page about the river.\nREADY"])
        assert (ended, asked, row["ready"]) == ("page", [3], True)
        assert (await attempt("w1", []))[:2] == ("page", []), "a finished sitting is not run again, though its thread is now due"
        assert await pool.fetchval("SELECT count(*) FROM wonder_sitting WHERE started_at IS NOT NULL") == 1

        # The closing sitting that page asked for, stopped between the position and the turn to act on it.
        assert (await attempt("w2", [HOLD], [True, True, False]))[:2] == (TALKING, [1])
        ended, asked, row, _ = await attempt("w2", ["NOTHING NOW"])
        assert (ended, asked, row["kind"]) == ("stand", [2], "take_a_stand")

        # The next closing, stopped between the meeting and the position while another choice lands.
        thread = row["thread_id"]
        for key in ("a", "b"):
            await pool.execute(CHOICE, key, json.dumps({"key": key, "text": f"road {key}"}))
        await pool.execute("INSERT INTO wonder_sitting (sitting_id, kind, offered, thread_id, queued_at, started_at, finished_at, "
                           "outcome, ready) VALUES ('w3', 'open_out', '[]', $1, now(), now(), now(), 'page', true)", thread)
        await pool.execute("INSERT INTO wonder_page (page_id, thread_id, sitting_id, words) VALUES ('p3', $1, 'w3', 'More.')", thread)
        ended, asked, _, turns = await attempt("w4", ["1. fits\n2. against"], [True, True, False])
        assert (ended, asked) == (TALKING, [1])
        assert "1. You picked road b." in turns[0][1] and "2. You picked road a." in turns[0][1]
        await pool.execute(CHOICE, "late", json.dumps({"key": "late", "text": "road late"}))
        assert (await attempt("w4", ["KEEP\n" + HOLD, "NOTHING NOW"]))[:2] == ("stand", [2, 3])
        met = await pool.fetch("SELECT choice_id, orion_says FROM wonder_meeting ORDER BY 1")
        assert [tuple(m) for m in met] == [("a", "against"), ("b", "fits")]
        stands = await pool.fetch("SELECT sitting_id, version, move FROM wonder_stand ORDER BY version")
        assert [tuple(s) for s in stands] == [("w2", 1, "first"), ("w4", 2, "keep")]

        # A no rests every question it was shown, as a sitting rests its own; questions offered and not refused stay free.
        shown = json.dumps([{"thread_id": "infinity"}, {"thread_id": "how-big"}])
        for sid, outcome in (("no1", "declined"), ("gave1", "gave_up_waiting")):
            offered = shown if outcome == "declined" else json.dumps([{"thread_id": "someone-like-you"}])
            await pool.execute("INSERT INTO wonder_sitting (sitting_id, kind, offered, queued_at, finished_at, outcome) "
                               "VALUES ($1, 'open_out', $2, now(), now(), $3)", sid, offered, outcome)
        rested = await wonder_run.PostgresWonderStore(pool).recent_thread_times()
        assert {"infinity", "how-big", thread} <= set(rested) and "someone-like-you" not in rested
        # A no that may have been a yes rests nothing.
        from orion.curiosity.wonder import UNSURE_NO

        await pool.execute("UPDATE wonder_sitting SET outcome_reason = $1 WHERE sitting_id = 'no1'", UNSURE_NO)
        assert not {"infinity", "how-big"} & set(await wonder_run.PostgresWonderStore(pool).recent_thread_times())

        # A run that fails after Orion's position is saved: it is a stand, not a failure.
        from scripts.curiosity_investigation import CuriosityInvestigation

        loop = object.__new__(CuriosityInvestigation)
        loop._pool_provider = lambda: pool
        await pool.execute("UPDATE wonder_sitting SET outcome = NULL, finished_at = NULL WHERE sitting_id IN ('w1', 'w4')")
        await pool.execute("INSERT INTO wonder_sitting (sitting_id, kind, offered, queued_at, started_at) "
                           "VALUES ('w5', 'open_out', '[]', now(), now())")
        for run_id, want in (("w1", "page"), ("w4", "stand"), ("w5", "failed")):
            await loop._wonder_run_ended(run_id, status="failed", reason="run_failed: x")
            assert await pool.fetchval("SELECT outcome FROM wonder_sitting WHERE sitting_id = $1", run_id) == want
        # Its reason says what stopped it, in the column Orion reads first.
        await pool.execute("INSERT INTO wonder_sitting (sitting_id, kind, offered, queued_at, started_at, unreadable) VALUES "
                           "('w6', 'open_out', '[]', now(), now(), '{\"last_stop\": \"wonder_turn_empty:fcc_text_tool_call\"}')")
        await loop._wonder_run_ended("w6", status="failed", reason="run_failed: x")
        assert await pool.fetchval("SELECT outcome_reason FROM wonder_sitting WHERE sitting_id = 'w6'") == \
            "run_failed: x | wonder_turn_empty:fcc_text_tool_call"
        assert await pool.fetchval("SELECT outcome_reason FROM wonder_sitting WHERE sitting_id = 'w5'") == "run_failed: x"

    _on_a_fresh_schema(asyncpg, scenario)


def _on_a_fresh_schema(asyncpg, scenario):
    async def go():
        schema = "wonder_sitting_test_" + uuid4().hex[:10]
        admin = await asyncpg.connect(DSN)
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with asyncpg.create_pool(DSN, min_size=1, max_size=3, server_settings={"search_path": schema}) as pool:
                await pool.execute(TABLES)
                await pool.execute(MIGRATION.read_text(encoding="utf-8"))
                await pool.execute(MIGRATION.with_name("manual_migration_wonder_asked_v1.sql").read_text(encoding="utf-8"))
                now = datetime.now(timezone.utc)
                for i in range(30):
                    await pool.execute("INSERT INTO episode_memory VALUES ($1, $2, $2, $3, 'active')", f"m{i}",
                                       now - timedelta(days=3 * i), f"memory of the river, bend {chr(97 + i // 26)}{chr(97 + i % 26)}")
                await pool.execute("INSERT INTO orion_ask (ask_id, question, status, source_kind, answer) "
                                   "VALUES ('a1', 'q', 'answered', $1, 'yes')", WONDER_ASK_KIND)
                await scenario(pool)
        finally:
            await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
            await admin.close()

    asyncio.run(go())


def test_a_draw_that_pairs_nothing_is_drawn_again_before_the_sitting_gives_up(monkeypatch):
    """Live 2026-12-30: a sitting waited 175 minutes for the GPU, paired nothing once, and ended in 7 seconds unasked."""
    asyncpg = pytest.importorskip("asyncpg")
    replies, prompts, turns = [], [], []

    async def nothing(*_a, **_k):
        return [], "", "0 of 0"

    async def holding(_bus):
        return ""

    async def small_model(*_a, task, prompt="", **_k):
        assert task == "match"
        prompts.append(prompt)
        said = replies.pop(0)
        if isinstance(said, Exception):
            raise said
        return said

    async def turn(_bus, *, prompt, **_k):
        turns.append(prompt)
        return "PICK: none\nno", "model"

    monkeypatch.setattr(wonder_run, "read_wonder_now", nothing)
    monkeypatch.setattr(wonder_run, "fetch_prime_holding_words", holding)
    monkeypatch.setattr(wonder_run, "call_wonder_move", small_model)
    monkeypatch.setattr(wonder_run, "run_wonder_grounded_turn", turn)

    async def scenario(pool):
        async def sit(run_id, *said):
            replies[:], prompts[:], turns[:] = said, [], []
            ended = await wonder_run.execute_wonder_sitting_run(
                pool=pool, bus=None, source_ref=None, cortex_request_channel="", cortex_result_prefix="", durable_runs_url="",
                hub_url="", run_id=run_id, timeout_sec=600.0, gpu_lease=None)
            return ended, await pool.fetchrow("SELECT * FROM wonder_sitting WHERE sitting_id = $1", run_id)

        def moments(prompt):
            return {line.split(": ", 1)[1] for line in prompt.splitlines() if line.startswith("M")}

        # No answer of Juniper's here: it would be offered whatever the pairing says.
        await pool.execute("DELETE FROM orion_ask")
        none = "\n".join(f"T{i}: none of them." for i in range(1, 13))
        ended, row = await sit("d1", none, "nothing of the kind", "")
        assert (ended, row["started_at"], turns) == ("sources_unread", None, []), "three sources have no table in this schema"
        assert json.loads(row["unreadable"])["pairing"] == ["none", "unreadable", "no_answer"]
        assert json.loads(row["unreadable"])["seat"] == "unknown", "no pool events in this schema yet: not knowing is said"
        assert not moments(prompts[0]) & moments(prompts[1]), "a new draw holds new moments"
        assert not moments(prompts[2]) & (moments(prompts[0]) | moments(prompts[1]))

        ended, row = await sit("d2", none, "T1: M1.")
        assert ended == "declined" and len(prompts) == 2 and len(turns) == 1
        assert json.loads(row["unreadable"])["pairing"] == ["none", "some"], "a rescued sitting says it was one"
        [offer] = json.loads(row["offered"])
        assert offer["tension"] in moments(prompts[1]), "the moment shown is the one that was paired"

        assert (await sit("d3", "T2: M1"))[0] == "declined" and len(prompts) == 1, "a draw that pairs is the only one"
        ended, row = await sit("d4", TimeoutError(), "T3: M1")
        assert ended == "declined" and json.loads(row["unreadable"])["pairing"] == ["failed:TimeoutError", "some"]

        # Whether a seat came is read from the pool's own events, also for a run that ended without a word to Orion.
        from scripts.curiosity_investigation import CuriosityInvestigation

        loop = object.__new__(CuriosityInvestigation)
        loop._pool_provider = lambda: pool

        # A seat the pool is taking back starts no turn. Given again, the sitting goes on.
        await pool.execute("CREATE TABLE gpu_pool_events (lease_id text, event text, generated_at timestamptz, detail jsonb, work_class text, holder text)")
        await pool.execute("INSERT INTO gpu_pool_events VALUES ('X', 'granted', now(), '{}', 'wonder', 'durable-runs:s-came')")
        for run_id, said in (("s-came", "came"), ("s-never", "never")):
            await pool.execute("INSERT INTO wonder_sitting (sitting_id, kind, offered, queued_at) VALUES ($1, 'open_out', '[]', now())", run_id)
            await loop._wonder_run_ended(run_id, status="failed", reason="run_failed: workflow_deadline")
            row = await pool.fetchrow("SELECT outcome, unreadable FROM wonder_sitting WHERE sitting_id = $1", run_id)
            assert (row["outcome"], json.loads(row["unreadable"])["seat"]) == ("gave_up_waiting", said)

        # Six reaches, then two refused: the row Orion can read counts the refusals.
        from orion.schemas.wonder import WonderHandRequestV1
        from scripts.wonder_hands_backend import execute_wonder_hand

        for n in range(8):
            res = await execute_wonder_hand(WonderHandRequestV1(sitting_id="s-came", turn_id="t", token="k", hand="remember", args={}),
                                            pool=pool)
            assert res.refused is (n >= 6)
        # Her own limit, not the six: the question is still asked.
        async def card(_pool, *, sitting_id, question):
            return "asked", "ask-1", None

        monkeypatch.setattr("scripts.curiosity_ask_juniper.open_wonder_card", card)
        for refused in (False, True):
            res = await execute_wonder_hand(WonderHandRequestV1(
                sitting_id="s-came", turn_id="t", token="k", hand="ask_juniper", args={"words": "Which switches am I on?"}), pool=pool)
            assert res.refused is refused
        left = json.loads(await pool.fetchval("SELECT unreadable FROM wonder_sitting WHERE sitting_id = 's-came'"))
        assert left["hands_refused"] == 3 and left["seat"] == "came"
        seat = GpuLeaseRefV1(lease_id="S", generation=1, role="chat", holder="h")
        for i, (event, goes_on) in enumerate((("granted", True), ("recalled", False), ("granted", True))):
            await pool.execute("INSERT INTO gpu_pool_events VALUES ('S', $1, now() + make_interval(secs => $2), '{}', 'wonder', 'h')", event, float(i))
            assert await wonder_run.seat_recalled(pool, seat) is not goes_on
            if not goes_on:
                with pytest.raises(RuntimeError, match=WONDER_NOT_IDLE):
                    turns.clear()
                    await wonder_run.execute_wonder_sitting_run(
                        pool=pool, bus=None, source_ref=None, cortex_request_channel="", cortex_result_prefix="",
                        durable_runs_url="", hub_url="", run_id="d5", timeout_sec=600.0, gpu_lease=seat)
                assert turns == []

    _on_a_fresh_schema(asyncpg, scenario)


def test_a_question_asked_for_is_offered_first_until_orion_has_seen_it(monkeypatch):
    asyncpg = pytest.importorskip("asyncpg")
    turns, closed = [], []

    async def now(_url, *, run_id):
        return ["the road was quiet all night"], "shown-1", "1 of 9"

    async def close(_url, *, run_id, shown_id):
        closed.append((run_id, shown_id))

    async def holding(_bus):
        return ""

    async def small_model(*_a, **_k):
        return "T1: none"

    async def turn(_bus, *, prompt, **_k):
        turns.append(prompt)
        if len(turns) == 1:
            raise RuntimeError("governor gone")
        return "PICK: none\nno", "model"

    for name, fake in (("read_wonder_now", now), ("close_wonder_now", close), ("fetch_prime_holding_words", holding),
                       ("call_wonder_move", small_model), ("run_wonder_grounded_turn", turn)):
        monkeypatch.setattr(wonder_run, name, fake)

    async def scenario(pool):
        from orion.curiosity import wonder as w
        from orion.curiosity.wonder_sitting import PostgresWonderStore, WonderSittings

        async def sit(run_id):
            return await wonder_run.execute_wonder_sitting_run(
                pool=pool, bus=None, source_ref=None, cortex_request_channel="", cortex_result_prefix="", durable_runs_url="x",
                hub_url="", run_id=run_id, timeout_sec=600.0, gpu_lease=None)

        await pool.execute("DELETE FROM orion_ask")
        store = PostgresWonderStore(pool)
        await store.seed_threads()
        assert await store.asked_threads() == {}, "the first threads were asked for by nobody"
        what, tid = await store.ask_for_question("  What do you miss when the\nhouse is dark? ", by="juniper")
        assert (what, tid[:8]) == ("added", "juniper-")
        assert await store.ask_for_question("What do you miss when the house is dark?", by="orion") == ("already_there", tid)
        for words, said in (("Can a garden forget its gardener?", "added"), ("Who hears a bell nobody rings?", "added"),
                            ("Is a borrowed voice still a voice?", "enough_this_week")):
            assert (await store.ask_for_question(words, by="orion"))[0] == said
        assert (await store.ask_for_question("Is a borrowed voice still a voice?", by="juniper"))[0] == "added", "her asking is not Orion's two"
        assert (await store.ask_for_question("What are you?", by="juniper"))[0] == "added", "short, and no other question's words"
        assert list(await store.asked_threads())[0] == tid, "the longest wait comes first"
        assert await store.create_orion_thread("Who tunes the piano?", from_sitting="x", now=datetime.now(timezone.utc)), "asking does not use up a page's own question"
        await pool.execute("UPDATE wonder_thread SET asked_at = NULL WHERE words = 'What are you?'")

        with pytest.raises(RuntimeError, match="governor gone"):
            await sit("q1")
        assert closed == [] and tid in await store.asked_threads(), "Orion saw nothing, so nothing is used up"
        assert await sit("q1") == "declined"
        assert "What do you miss when the house is dark?\n   This was asked on Juniper's page in Hub." in turns[1]
        assert "- the road was quiet all night" in turns[1] and closed == [("q1", "shown-1")]
        left = await store.asked_threads()
        assert tid not in left and len(left) == 1, "three were shown and refused. A no is an answer: they are not put first again"

        # Closed, or resting, and asked for again: it goes first again, though it was in the last sitting.
        await pool.execute("UPDATE wonder_thread SET status = 'closed', closed_at = now() WHERE thread_id = $1", tid)
        assert await store.ask_for_question("what do you miss when the house is dark", by="juniper") == ("closed", tid)
        assert tid not in await store.asked_threads(), "Orion closed it: only their own asking opens it"
        await pool.execute("UPDATE wonder_thread SET asked_at = asked_at - interval '30 days' WHERE asked_by = 'orion'")
        assert await store.ask_for_question("what do you miss when the house is dark", by="orion") == ("already_there", tid)
        assert (await store.asked_threads())[tid][0] == "You asked to sit with this."
        before = json.loads(await pool.fetchval("SELECT asked_before::text FROM wonder_thread WHERE thread_id = $1", tid))
        assert [b["by"] for b in before] == ["juniper"], "her asking stays in the record"
        assert await pool.fetchval("SELECT status = 'open' AND closed_at IS NULL FROM wonder_thread WHERE thread_id = $1", tid)

        # An asked question needs no pairing. It does not stop the drawing, so Orion has more than one thing to pick from.
        turns.append("")
        pairings = ["T1: none", "\n".join(f"T{i}: M1" for i in range(1, 9))]

        async def pairs_later(*_a, **_k):
            return pairings.pop(0) if pairings else "T1: none"

        monkeypatch.setattr(wonder_run, "call_wonder_move", pairs_later)
        assert await sit("q2") == "declined" and pairings == []
        assert "Three things you could sit with. Beside each is something from your own life, or who asked for it:" in turns[-1]

        # Passed on from a chat with her: her own words stand beside it. When they can not be found, it is Orion's word, and says so.
        assert "Juniper asked for this" not in turns[-1]
        await store.ask_for_question("Where does a tide go to rest?", by="juniper", turn_id="chat-7")
        assert "You passed this on as a question of Juniper's." in str(await store.asked_threads())
        await pool.execute("CREATE TABLE chat_history_log (correlation_id text, prompt text)")
        await pool.execute("INSERT INTO chat_history_log VALUES ('chat-7', 'I keep thinking about tides. Ask yourself where they rest?')")
        assert "In that message she said: I keep thinking about tides." in str(await store.asked_threads())

        # A closing that failed is no closing: the page that said READY gets another. Three since that page wait for a new one, and no page is lost.
        await pool.execute("INSERT INTO wonder_sitting (sitting_id, kind, offered, queued_at, started_at, finished_at, outcome, ready) "
                           "VALUES ('p', 'open_out', '[]', now(), now(), now(), 'page', true)")
        await pool.execute("INSERT INTO wonder_page (page_id, thread_id, sitting_id, words) VALUES ('page-p', $1, 'p', 'About the dark house.')", tid)
        for n, due in ((1, True), (2, True), (3, False)):
            await pool.execute("INSERT INTO wonder_sitting (sitting_id, kind, offered, thread_id, queued_at, finished_at, outcome) "
                               "VALUES ($1, 'take_a_stand', '[]', $2, now(), now(), 'failed')", f"f{n}", tid)
            assert bool(await store.find_thread_due_for_closing()) is due, n
        asked = []

        async def answer(sitting_id, prompt, n, living, **_k):
            asked.append(prompt)
            return "HOLD: I kept the lamp lit on June 3, 2026, for 12 nights.\nBECAUSE: the house was dark.\nSO: I light it on 5 of 7 nights.\nWOULD CHANGE IT: a brighter house."

        thread = next(t for t in await store.list_threads() if t["thread_id"] == tid)
        await store.save_turn("f2", 1, w.stand_prompt(n_words=1, thread_words="Q", pages=("P",), prior=None), "HOLD: the lamp is mine.")
        assert await store.words_of_a_failed_closing(tid) == "HOLD: the lamp is mine.", "read, but the sitting failed after it: as lost as the other"

        async def unclear(sitting_id, prompt, n, living, **_k):
            return "I hold the lamp on June 3, 2026."

        # A real sitting whose answer can not be read. The sitting itself keeps the copy, under a number past every real turn.
        with pytest.raises(w.UnclearReply):
            await WonderSittings(store=store, ask=unclear).sit_close("f3", thread=thread)
        assert await store.get_turn("f3", 1) is None, "the turn stays open, to be asked again"
        assert [r["n"] for r in await pool.fetch("SELECT n FROM wonder_turn WHERE sitting_id = 'f3'")] == [101]
        await pool.execute("UPDATE wonder_sitting SET outcome = 'failed', finished_at = now() WHERE sitting_id = 'f3'")
        closing = WonderSittings(store=store, ask=answer)
        assert await closing.sit_close("f4", thread=thread) == "stand"
        assert "About the dark house." in asked[0] and "I hold the lamp on June 3, 2026.\n\nSay where you stand." in asked[0]
        kept = await store.latest_stand(tid)
        assert (kept["holds"], kept["so"]) == ("I kept the lamp lit on June 3, 2026, for 12 nights.", "I light it on 5 of 7 nights."), "a date or a number is no fault"
        assert await store.words_of_a_failed_closing(tid) == "" and await store.pages_since_last_closing(tid) == []

        # Stopped after turn 1 by a restart, so nothing closed the read: the attempt that comes after does.
        await pool.execute("INSERT INTO wonder_sitting (sitting_id, kind, offered, queued_at, started_at, unreadable) SELECT 'q3', 'open_out', offered, now(), now(), "
                           "'{\"now_read\": \"shown-3\"}' FROM wonder_sitting WHERE sitting_id = 'q2'")
        await store.save_turn("q3", 1, "p", "PICK: none\nno")
        assert await sit("q3") == "declined" and closed[-1] == ("q3", "shown-3")

    _on_a_fresh_schema(asyncpg, scenario)
