"""The rivals of wonders test 2, written at the end of real sittings against a real Postgres. Orion's replies and the model are
faked, with planted words that no rival may see. Skipped without ORION_TEST_PG_URI (a throwaway database: the test makes and drops
its own schema). CI runs it in .github/workflows/orion-hub-curiosity-spend-pg.yml. All words here are invented."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from orion.curiosity import wonder_mine
from orion.curiosity.wonder import WONDER_ASK_KIND
from scripts import wonder_run
from scripts.wonder_rivals import write_missing_rivals

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")
SQL = Path(__file__).resolve().parents[3] / "services/orion-sql-db"
TABLES = """
CREATE TABLE personality_choice (choice_id text PRIMARY KEY, lane text, occurred_at timestamptz, chosen jsonb,
    alternatives jsonb, declined_all boolean);
CREATE TABLE orion_ask (ask_id text PRIMARY KEY, question text, status text, created_at timestamptz DEFAULT now(),
    expires_at timestamptz, source_kind text, source_ref text, answer text, answer_detail jsonb, applied_at timestamptz);
CREATE TABLE episode_memory (memory_id text PRIMARY KEY, occurred_at timestamptz, created_at timestamptz DEFAULT now(),
    statement text, status text);
CREATE TABLE orion_day_letter (letter_date date PRIMARY KEY, note_md text, material jsonb, created_at timestamptz DEFAULT now());
CREATE TABLE dream_day (day date PRIMARY KEY, note text, day_text text, created_at timestamptz DEFAULT now());
CREATE TABLE journal_entries (entry_id text PRIMARY KEY, body text, created_at timestamptz DEFAULT now());
CREATE TABLE prime_gate_event (concern_id text, event_ref text);
CREATE TABLE gpu_pool_events (lease_id text, event text, generated_at timestamptz, detail jsonb);
CREATE TABLE temporal_self_event (event_id text PRIMARY KEY, source_kind text, occurred_at timestamptz, verdict text, payload_json jsonb);
"""
SEAT = SimpleNamespace(lease_id="SEAT")
ORIONS = ("PAGEWORD", "HOLDWORD", "WHYWORD", "SOWORD", "REPLYWORD", "THINKWORD", "QUESTIONWORD")
STAND = "HOLD: HOLDWORD I stay.\nBECAUSE: WHYWORD the river.\nSO: SOWORD I ask before I go.\nWOULD CHANGE IT: REPLYWORD."
RIVAL = "HOLD: RIVALWORD one.\nBECAUSE: RIVALWORD two.\nSO: RIVALWORD three."
OTHERS = ("personality_choice", "orion_ask", "episode_memory", "orion_day_letter", "wonder_thread", "wonder_sitting", "wonder_turn",
          "wonder_page", "wonder_stand", "wonder_meeting", "wonder_line_state")


@pytest.mark.parametrize("positions_open", [False, True])
def test_rivals_follow_the_sittings(monkeypatch, caplog, positions_open):
    asyncpg = pytest.importorskip("asyncpg")
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", positions_open)
    caplog.set_level(logging.DEBUG)
    asked: list[str] = []
    fail: set[str] = set()
    before: dict = {}

    async def empty(*_a, **_k):
        return [], "", "0 of 0"

    async def holding(_bus):
        return ""

    async def small_model(*_a, task, **_k):
        return {"match": "T1: M1\nT2: M1\nT3: M1", "second_reading": "fits"}.get(task, "open")

    monkeypatch.setattr(wonder_run, "read_wonder_now", empty)
    monkeypatch.setattr(wonder_run, "fetch_prime_holding_words", holding)
    monkeypatch.setattr(wonder_run, "call_wonder_move", small_model)

    async def gateway_ok(_url):
        return True

    monkeypatch.setattr(wonder_run, "gateway_does_not_embed_wonder", gateway_ok)

    async def scenario(pool):
        async def dump():
            return {t: sorted(str(tuple(r)) for r in await pool.fetch(f"SELECT * FROM {t}")) for t in OTHERS}

        async def rival(_bus, *, prompt, run_id, gpu_lease, **_k):
            assert gpu_lease is SEAT, "a rival uses the seat the sitting has"
            assert await pool.fetchval("SELECT outcome FROM wonder_sitting WHERE sitting_id = $1", run_id), "the sitting has ended first"
            if not before:
                before.update(await dump())
            asked.append(prompt)
            kind = "notes" if "Some things that happened" in prompt else "bare"
            if kind in fail:
                raise RuntimeError(f"RIVALWORD leaked by a fault {kind}")
            return RIVAL, "model-x"

        monkeypatch.setattr(wonder_run, "call_wonder_rival", rival)

        async def sit(run_id, replies):
            async def turn(_bus, *, prompt, **_k):
                return replies.pop(0), "model"

            asked.clear()
            before.clear()
            monkeypatch.setattr(wonder_run, "run_wonder_grounded_turn", turn)
            ended = await wonder_run.execute_wonder_sitting_run(
                pool=pool, bus=object(), source_ref=None, cortex_request_channel="", cortex_result_prefix="", durable_runs_url="",
                hub_url="", run_id=run_id, timeout_sec=600.0, gpu_lease=SEAT)
            if before:
                assert await dump() == before, "a rival changes nothing but its own table"
            return ended

        async def rivals():
            return [tuple(r) for r in await pool.fetch("SELECT version, rival, holds, served_model FROM wonder_rival ORDER BY 1, 2")]

        async def hand(run_id, name, source):
            await pool.execute("UPDATE wonder_sitting SET hands = hands || $2::jsonb WHERE sitting_id = $1", run_id,
                               json.dumps([{"hand": name, "day": "2026-01-01", "source": source}]))

        await pool.execute("INSERT INTO gpu_pool_events VALUES ('SEAT', 'granted', now(), $1)",
                           json.dumps({"grant": {"model_file": "seat-file.gguf"}}))

        # An opening sitting takes no position, so nothing is asked.
        assert await sit("w1", ["PICK: 1\nTHINKWORD", "REPLYWORD", "PAGEWORD about the river.\nREADY"]) == "page"
        assert asked == [] and await rivals() == []
        surprise = await pool.fetchval("SELECT surprise_ref FROM wonder_sitting WHERE sitting_id = 'w1'")
        assert surprise.startswith("episode_memory:")
        await pool.execute("INSERT INTO personality_choice VALUES ('c1', 'prime', now(), $1, '[{\"key\": \"z\", \"text\": \"hill\"}]', false)",
                           json.dumps({"key": "a", "text": "CHOSENROAD"}))
        for name, source in (("remember", "episode_memory:hand"), ("reread", "day_letter:2026-01-05"), ("what_i_chose", "choices:c1"),
                             ("reread", "wonder_page:page-w1"), ("ask_juniper", "orion_ask:mine"), ("feel", "ev1"), ("see", "camera:cam0:x.jpg")):
            await hand("w1", name, source)

        # The closing one takes a position. The call for `notes` fails: the sitting is a stand all the same.
        fail.add("notes")
        assert await sit("w2", [STAND, "NOTHING NOW"]) == "stand"
        assert await rivals() == [(1, "bare", "RIVALWORD one.", "seat-file.gguf")]
        assert len(asked) == 2
        # The position and its rival are named by one source, the seat, though the two calls named their model differently.
        assert await pool.fetchval("SELECT served_model FROM wonder_sitting WHERE sitting_id = 'w2'") == "seat-file.gguf"
        thread = await pool.fetchval("SELECT thread_id FROM wonder_sitting WHERE sitting_id = 'w2'")
        question = await pool.fetchval("SELECT words FROM wonder_thread WHERE thread_id = $1", thread)
        bare, notes = asked
        assert question in bare and question in notes
        for words in ("memory of the hand", "LETTERWORD", "CHOSENROAD", "ANSWERWORD", "because of a fan"):
            assert words in notes and words not in bare
        assert "memory " in notes and not any(x in bare + notes for x in ORIONS)

        # The next sitting's seat writes the one that is missing, and the one that is there stays as it was.
        fail.clear()
        # The seat was given again with another model since: each side keeps the name it had when it was written.
        await pool.execute("INSERT INTO gpu_pool_events VALUES ('SEAT', 'granted', now() + interval '1 second', $1)",
                           json.dumps({"grant": {"model_file": "other-file.gguf"}}))
        first = await pool.fetchval("SELECT created_at FROM wonder_rival WHERE rival = 'bare'")
        assert await sit("w3", ["PICK: none\nno"]) == "declined"
        assert [r[:2] for r in await rivals()] == [(1, "bare"), (1, "notes")] and len(asked) == 1
        assert await pool.fetchval("SELECT created_at FROM wonder_rival WHERE rival = 'bare'") == first
        assert [r[3] for r in await rivals()] == ["seat-file.gguf", "other-file.gguf"]
        assert await pool.fetchval("SELECT served_model FROM wonder_sitting WHERE sitting_id = 'w2'") == "seat-file.gguf"
        refs = json.loads(await pool.fetchval("SELECT material FROM wonder_rival WHERE rival = 'notes'"))
        assert {"wonder_page:page-w1", "orion_ask:mine", "camera:cam0:x.jpg"} <= set(refs["left_out"])

        async def close(run_id, reply):
            await pool.execute("INSERT INTO wonder_sitting (sitting_id, kind, offered, thread_id, queued_at, started_at, finished_at, "
                               "outcome, ready) VALUES ($2, 'open_out', '[]', $1, now(), now(), now(), 'page', true)", thread, f"p-{run_id}")
            await pool.execute("INSERT INTO wonder_page (page_id, thread_id, sitting_id, words) VALUES ($2, $1, $2, 'PAGEWORD')", thread, f"p-{run_id}")
            return await sit(run_id, ["1. fits"] * bool(await pool.fetchval(
                "SELECT count(*) FROM personality_choice WHERE occurred_at > (SELECT max(created_at) FROM wonder_stand)")) + [reply, "NOTHING NOW"])

        # A kept position keeps its rivals. A changed one gets its own. A position let go gets none.
        assert await close("w4", "KEEP\n" + STAND) == "stand" and asked == [] and len(await rivals()) == 2
        assert await close("w5", "CHANGE: it grew.\n" + STAND) == "stand"
        assert [r[:2] for r in await rivals()] == [(1, "bare"), (1, "notes"), (3, "bare"), (3, "notes")]
        assert not any(x in p for p in asked for x in ORIONS)
        assert await close("w6", "LET GO: it does not hold.") == "stand" and asked == [] and len(await rivals()) == 4

        # Positions whose rivals fail every time do not keep an older one from its turn.
        for i in range(5):
            await pool.execute("INSERT INTO wonder_thread SELECT (jsonb_populate_record(t, jsonb_build_object('thread_id', $2::text, 'words', "
                               "$3::text))).* FROM wonder_thread t WHERE thread_id = $1", thread, f"x{i}", f"question {i}")
            await pool.execute("INSERT INTO wonder_stand (stand_id, version, thread_id, sitting_id, move, holds, created_at) "
                               "VALUES ($1, 1, $1, 'w1', 'first', 'x', now() - make_interval(days => $2))", f"x{i}", 10 + i)

        async def only_the_oldest(prompt):
            if "question 4" not in prompt:
                raise RuntimeError("no")
            return "HOLD: RIVALWORD.", "m"

        async def yes():
            return True

        async def no():
            return False

        # Only `bare` can be written: no sitting on these threads left any material.
        rows = "SELECT count(*) FROM wonder_rival WHERE stand_id = 'x4'"
        assert await write_missing_rivals(pool, ask=only_the_oldest, may_ask=no) == 0
        for _ in range(60):
            if await pool.fetchval(rows) == 1:
                break
            await write_missing_rivals(pool, ask=only_the_oldest, may_ask=yes)
        assert await pool.fetchval(rows) == 1
        await pool.execute("DELETE FROM wonder_rival WHERE stand_id LIKE 'x%'")
        await pool.execute("DELETE FROM wonder_stand WHERE stand_id LIKE 'x%'")

        # What the scorer reads is there under the names it uses.
        monkeypatch.syspath_prepend(str(SQL.parents[1] / "scripts/analysis"))
        import replay_was_that_me as scorer
        got = {name: await pool.fetch(sql) for name, sql in scorer.WONDER_SQL.items()}
        assert [(r["version"], r["move"]) for r in got["stands"]] == [(1, "first"), (2, "keep"), (3, "change"), (4, "let_go")]
        after_two, after_five = got["stands"][1]["created_at"], got["stands"][3]["created_at"] + timedelta(days=1)
        assert scorer.standing(got["stands"], got["rivals"], after_two + timedelta(microseconds=1))["bare"][0].startswith("RIVALWORD one.")
        assert scorer.standing(got["stands"], got["rivals"], after_five) == {}

    async def go():
        schema = "wonder_rivals_test_" + uuid4().hex[:10]
        admin = await asyncpg.connect(DSN)
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with asyncpg.create_pool(DSN, min_size=1, max_size=3, server_settings={"search_path": schema}) as pool:
                await pool.execute(TABLES)
                for name in ("manual_migration_wonder_v1.sql", "manual_migration_wonder_rival_v1.sql"):
                    await pool.execute((SQL / name).read_text(encoding="utf-8"))
                now = datetime.now(timezone.utc)
                for i in range(30):
                    await pool.execute("INSERT INTO episode_memory VALUES ($1, $2, $2, $3, 'active')", f"m{i}",
                                       now - timedelta(days=3 * i), f"memory of the river, bend {chr(97 + i // 26)}{chr(97 + i % 26)}")
                await pool.execute("INSERT INTO episode_memory VALUES ('hand', now(), now(), 'memory of the hand', 'retired')")
                await pool.execute("INSERT INTO orion_day_letter VALUES ('2026-01-05', 'LETTERWORD', '{}')")
                await pool.execute("INSERT INTO temporal_self_event VALUES ('ev1', 'arousal_transition', now(), 'up', "
                                   "'{\"to\": \"up\", \"causes\": [\"a_fan\"]}')")
                await pool.execute("INSERT INTO orion_ask (ask_id, question, status, source_kind, answer) "
                                   "VALUES ('a1', 'QUESTIONWORD', 'answered', $1, 'ANSWERWORD')", WONDER_ASK_KIND)
                await scenario(pool)
        finally:
            await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
            await admin.close()

    asyncio.run(go())
    logged = "\n".join(r.getMessage() + str(r.exc_info or "") for r in caplog.records)
    assert "wonder_rival_not_written" in logged and "rival=notes" in logged
    assert not any(x in logged for x in ("RIVALWORD", *ORIONS))
