"""Expecting and reply outcomes inside mind.understanding, through the real AdmissionRuntime: real checkpoints, GPU pool and tables. Faked:
the model, Prime's saved state, and orion-prediction's two answers (its side: services/orion-prediction/tests/test_mind_expectations.py).
Needs ORION_ADMISSION_TEST_DSN (a disposable database; CI has one)."""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from psycopg.types.json import Jsonb
from test_admission_runtime_postgres import DSN, InProcessPool, runtime, with_database
from test_durable_run_resume_trace_postgres import _kill, _state_rows
from test_harness_smoke_postgres import drive_until_terminal
from test_understanding_poll_postgres import World
from test_understanding_run_postgres import request
from understanding_world import MINUTE, ROOT, Model, add_turn, brief, bus, claim, counts, make_tables, now_utc, rows

from app.settings import Settings
from app.understanding_expect import UnderstandingExpect
from app.understanding_replies import COLUMNS, UnderstandingReplies
from app.understanding_shadow import UnderstandingShadow
from app.understanding_store import gather_run, read_picture
from orion.schemas.expecting import ExpectationItemV1, ExpectationMenuV1, ExpectationPlacedV1, UnderstandingMissAnswerV1
from orion.schemas.understanding import UnderstandingRunBriefV1

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
SQL = ROOT / "services/orion-sql-db"
HOUR = timedelta(hours=1)
TEXT = claim()["text"]
ON = {"UNDERSTANDING_EXPECTING_ENABLED": True}
ANSWERS = {**ON, "UNDERSTANDING_MISS_ANSWERS_ENABLED": True}
REPLIES = {"UNDERSTANDING_REPLY_OUTCOMES_ENABLED": True}


async def new_tables(pool):
    async with pool.connection() as conn:
        for name in ("manual_migration_mind_expectation_v1.sql", "manual_migration_understanding_answers_v1.sql"):
            await conn.execute((SQL / name).read_text(), prepare=False)


class Prediction:
    """orion-prediction: one thing on the menu, and what was placed. A second place for a run changes nothing, as there."""

    def __init__(self, error=None, items=1):
        self.error, self.items, self.placed, self.asked = error, items, {}, []

    async def menu(self, req):
        self.asked.append(req)
        if self.error:
            raise self.error
        now = now_utc()
        items = [ExpectationItemV1(key="juniper_3h", family="juniper_message", text="Juniper writes to me within 3 hours", usual=0.5, usual_n=28,
                                   deadline=now + 3 * HOUR)][:self.items]
        return ExpectationMenuV1(at=now, already_placed=len(self.placed.get(req.run_id, ())), items=items)

    async def place(self, req):
        self.placed.setdefault(req.run_id, req.pairs)
        return ExpectationPlacedV1(expectation_ids=["mx_1"])


def guess(word, *claims):
    return {"guesses": [{"thing": "X1", "word": word, "claims": list(claims), "why": "She said so."}]}


def boot(pool, saver, store, gpu, model, prediction=None, **switches):
    rt = runtime(pool, saver, store, gpu=gpu, **switches)
    rt.runner._bus = bus()
    rt.runner._call_verb_reply = model
    if rt.understanding_expect is not None:
        rt.understanding_expect.client = prediction or Prediction()
    return rt


async def run(rt, store, run_id, ref, at):
    await rt.submit(request(run_id, ref, at))
    return (await drive_until_terminal(rt, store, run_id))["terminal"]


async def add_guess(pool, name, *, claim_id, root=None, weight=-0.9, stated=0.8, result="did_not_happen", at=None):
    at = at or now_utc()
    await rows(pool, "INSERT INTO mind_expectation VALUES (%s, %s, 'r', 'v', true, 'k', 'f', 'Juniper writes to me within 3 hours', NULL, false, 0.5, 28, "
                     "'much more', %s, 'x', %s, 'm', %s, %s) RETURNING expectation_id",
               (name, name, stated, Jsonb([{"claim_id": claim_id, "root_claim_id": root or claim_id}]), at - 3 * HOUR, at - MINUTE))
    await rows(pool, "INSERT INTO mind_expectation_result VALUES (%s, %s, NULL, NULL, 1.6, %s, %s) RETURNING expectation_id", (name, result, weight, at))


def test_all_three_are_built_switched_off_and_the_switch_says_the_replay_said_no():
    names = ("understanding_expecting_enabled", "understanding_miss_answers_enabled", "understanding_reply_outcomes_enabled")
    env = (ROOT / "services/orion-durable-runs/.env_example").read_text()
    for name in names:
        assert Settings.model_fields[name].default is False and f"\n{name.upper()}=false\n" in env
    assert "said NO" in env.split("UNDERSTANDING_EXPECTING_ENABLED=")[0][-900:]
    assert UnderstandingExpect(None, None, None, guesses_on=False, answers_on=True, now=now_utc).answers_on is False, "no guess, no miss to answer"


def test_with_the_switches_off_a_run_is_what_it_was_and_needs_none_of_the_new_tables():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 30 * MINUTE)
        model = Model({"claims": [claim()]})
        rt = boot(pool, saver, store, gpu, model)
        assert rt.understanding_expect is None and rt.understanding_replies is None
        assert await run(rt, store, "mind-understanding-1", first, t) == "completed" and len(model.calls) == 1
        got = await gather_run(pool, bus().redis.get, UnderstandingRunBriefV1.model_validate(brief(first, t)), "x", now=now_utc())
        assert set(got) == {"as_of", "since", "parent_version_id", "parent_model_id", "prime_state_ref", "previous", "concerns", "events_shown", "shown",
                            "label_lost_by_kind", "counts"}
        done = (await _state_rows(rt, "mind-understanding-1"))[-1]
        assert set(done.detail) >= {"outcome", "version_id"} and not {"expecting", "miss_answers"} & set(done.detail)
        nodes = [next(iter(s.next), None) async for s in rt._graph_for("mind.understanding").aget_state_history(rt.config("mind-understanding-1"))][::-1]
        assert [n for n in nodes if n and n != "__start__"] == ["gather", "resource_request", "resource_wait", "synthesize", "verify_and_persist",
                                                                 "schedule_grade", "finish"]
        assert not [r for r in await rows(pool, "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()")
                    if r["tablename"] in ("mind_expectation", "understanding_miss_answer", "understanding_reply")]
        await rt.close()
    asyncio.run(with_database(scenario))


def test_a_new_picture_makes_guesses_under_the_runs_own_seat():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t)
        model, prediction = Model({"claims": [claim()]}, guess("more", "P1"), guess("as usual")), Prediction()
        rt = boot(pool, saver, store, gpu, model, prediction, **ON)
        assert await run(rt, store, "mind-understanding-1", first, t) == "completed"
        [hold] = gpu.leases(holder="durable-runs:mind-understanding-1", kind="hold")
        assert {c.gpu_lease.lease_id for c in model.calls} == {hold["lease_id"]} and len(model.calls) == 3
        assert (await gpu.lease(hold["lease_id"]))["status"] == "released"
        shown, plain = model.calls[1].prompt, model.calls[2].prompt
        assert TEXT in shown and TEXT not in plain and "Juniper writes to me within 3 hours (usual: 50 in 100)" in plain
        [stored] = await rows(pool, "SELECT claim_id FROM understanding_claim")
        [pair] = prediction.placed["mind-understanding-1"]
        assert (pair.with_picture.word, pair.without_picture.word) == ("more", "none")
        assert [c.root_claim_id for c in pair.with_picture.claims] == [stored["claim_id"]] and TEXT in prediction.asked[0].picture_words
        done = (await _state_rows(rt, "mind-understanding-1"))[-1]
        assert done.detail["expecting"]["placed"] == 1 and TEXT not in json.dumps(done.detail)
        assert (await counts(pool))["temporal_self_event"] == 1 and rt.understanding_expect.health()["last"]["placed"] == 1
        await rt.close()
    asyncio.run(with_database(scenario))


@pytest.mark.parametrize("fault", ["prediction", "model", "unreadable", "nothing"])
def test_a_guess_that_can_not_be_made_leaves_the_picture_and_says_why(fault):
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t)
        answers = {"prediction": [], "model": [guess("more"), RuntimeError("the gateway fell over")], "unreadable": ["no idea", guess("less")], "nothing": []}
        prediction = Prediction(RuntimeError("orion-prediction is away") if fault == "prediction" else None, items=0 if fault == "nothing" else 1)
        rt = boot(pool, saver, store, gpu, Model({"claims": [claim()]}, *answers[fault]), prediction, **ON)
        assert await run(rt, store, "mind-understanding-1", first, t) == "completed"
        why = {"prediction": "orion-prediction is away", "model": "the gateway fell over", "unreadable": "not JSON", "nothing": "nothing to guess about"}
        done = (await _state_rows(rt, "mind-understanding-1"))[-1]
        assert done.detail["outcome"] == "version" and done.detail["expecting"]["placed"] == 0 and why[fault] in done.detail["expecting"]["why"]
        assert prediction.placed == {} and (await counts(pool))["understanding_version"] == 1
        [hold] = gpu.leases(holder="durable-runs:mind-understanding-1", kind="hold")
        assert (await gpu.lease(hold["lease_id"]))["status"] == "released"
        await rt.close()
    asyncio.run(with_database(scenario))


def test_killed_between_the_picture_and_the_guesses_it_never_leaves_two_sets():
    """The restarted worker has given the seat back. The run ends, says why, and does not wait for a new seat."""
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t)
        there, prediction = asyncio.Event(), Prediction()

        class Stuck(Model):
            async def __call__(self, *args, **kwargs):
                if len(self.calls) == 1:
                    there.set()
                    await asyncio.Event().wait()
                return await super().__call__(*args, **kwargs)

        dead = boot(pool, saver, store, gpu, Stuck({"claims": [claim()]}), prediction, **ON)
        await dead.submit(request("mind-understanding-1", first, t))
        driver = asyncio.create_task(drive_until_terminal(dead, store, "mind-understanding-1"))
        await asyncio.wait_for(there.wait(), 20)
        await _kill(dead, driver)
        alive = boot(pool, saver, store, gpu, Model(), prediction, **ON)
        assert (await drive_until_terminal(alive, store, "mind-understanding-1"))["terminal"] == "completed"
        done = (await _state_rows(alive, "mind-understanding-1"))[-1]
        assert done.detail["expecting"] == {"placed": 0, "why": "the run has no seat"}
        assert prediction.placed == {} and (await counts(pool))["understanding_version"] == 1
        await alive.close()
    asyncio.run(with_database(scenario))


def test_a_miss_comes_back_once_with_its_answer_and_the_claim_is_dropped():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        await new_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 30 * MINUTE)
        prediction = Prediction(items=0)
        model = Model({"claims": [claim()]})
        rt = boot(pool, saver, store, gpu, model, prediction, **ANSWERS)
        assert await run(rt, store, "mind-understanding-1", first, t - 30 * MINUTE) == "completed"
        assert "Claims whose guesses went wrong" not in model.calls[0].prompt
        [stored] = await rows(pool, "SELECT claim_id FROM understanding_claim")
        await add_guess(pool, "mx_a", claim_id=stored["claim_id"])

        # No new event: the miss alone is a reason to ask.
        model.answers = [{"misses": [{"miss": "M1", "answer": "dropped", "why": "She did not write."}]}]
        assert await run(rt, store, "mind-understanding-2", "expectation_miss:mx_a", now_utc()) == "completed"
        prompt = model.calls[-1].prompt
        assert prompt.count("M1 about P1") == 1 and "usual 50 in 100, I expected 80, and it did not happen" in prompt
        [answer] = await rows(pool, "SELECT * FROM understanding_miss_answer")
        assert (answer["answer"], answer["reason"], answer["closed"], answer["root_claim_id"]) == ("dropped", "She did not write.", True, stored["claim_id"])
        assert answer["expectation_ids"] == ["mx_a"] and answer["record_before"] == pytest.approx(-0.9) and set(answer) == set(UnderstandingMissAnswerV1.model_fields)
        [miss] = await rows(pool, "SELECT * FROM understanding_miss")
        assert [d["reason"] for d in miss["dropped_claims"]] == ["contradicted"]
        done = (await _state_rows(rt, "mind-understanding-2"))[-1]
        assert done.detail["miss_answers"] == {"dropped": 1}

        # The same words again are the same record: writing them once more does not start a new one, and the answered miss stays answered.
        second = await add_turn(pool, "t2", at=now_utc(), message="The fan again.")
        model.answers = [{"claims": [claim()]}]
        assert await run(rt, store, "mind-understanding-3", second, now_utc()) == "completed"
        async with pool.connection() as conn:
            _, claims = await read_picture(conn)
        assert claims[0].claim_id != stored["claim_id"] and await rt.understanding_expect.due(claims) == []
        await add_guess(pool, "mx_b", claim_id=claims[0].claim_id, root=stored["claim_id"])
        [back] = await rt.understanding_expect.due(claims)
        assert back.expectation_ids == ["mx_b"] and back.record == pytest.approx(-1.8)
        await rt.close()
    asyncio.run(with_database(scenario))


def test_a_miss_nobody_answers_is_shown_twice_and_then_closed():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        await new_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 30 * MINUTE)
        model = Model({"claims": [claim()]})
        rt = boot(pool, saver, store, gpu, model, Prediction(items=0), **ANSWERS)
        await run(rt, store, "mind-understanding-1", first, t - 30 * MINUTE)
        [stored] = await rows(pool, "SELECT claim_id FROM understanding_claim")
        await add_guess(pool, "mx_a", claim_id=stored["claim_id"])
        model.answers = [{"nothing_changed": True}, {"nothing_changed": True}]
        for i in (2, 3):
            assert await run(rt, store, f"mind-understanding-{i}", "expectation_miss:mx_a", now_utc()) == "completed"
        got = await rows(pool, "SELECT answer, closed FROM understanding_miss_answer ORDER BY created_at")
        assert [tuple(r.values()) for r in got] == [("not_answered", False), ("not_answered", True)]
        assert await run(rt, store, "mind-understanding-4", "away:x", now_utc()) == "completed" and len(model.calls) == 3, "it does not come back a third time"
        await rt.close()
    asyncio.run(with_database(scenario))


def test_a_missing_table_costs_the_miss_and_not_the_picture():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 30 * MINUTE)
        model = Model({"claims": [claim()]}, {"nothing_changed": True})
        rt = boot(pool, saver, store, gpu, model, Prediction(items=0), **ANSWERS, **REPLIES)
        assert await run(rt, store, "mind-understanding-1", first, t - 30 * MINUTE) == "completed"
        second = await add_turn(pool, "t2", at=now_utc())
        assert await run(rt, store, "mind-understanding-2", second, now_utc()) == "completed"
        assert "mind_expectation" in rt.understanding_expect.last_error and "understanding_reply" in rt.understanding_replies.last_error
        assert await rt.understanding_expect.big_miss() is None and (await counts(pool))["understanding_version"] == 1
        await rt.close()
    asyncio.run(with_database(scenario))


def test_only_a_big_miss_of_a_standing_claim_starts_a_run_once_and_inside_the_caps():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        await new_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 30 * MINUTE)
        rt = boot(pool, saver, store, gpu, Model({"claims": [claim()]}), Prediction(items=0), **ANSWERS)
        await run(rt, store, "mind-understanding-1", first, t - 30 * MINUTE)
        [stored] = await rows(pool, "SELECT claim_id FROM understanding_claim")
        w = World(pool)
        w.poller.big_miss = rt.understanding_expect.big_miss
        await add_guess(pool, "mx_small", claim_id=stored["claim_id"], stated=0.67, weight=-0.41)
        assert await w.tick() == "nothing_new"
        await add_guess(pool, "mx_big", claim_id=stored["claim_id"])
        assert await w.tick() == "submitted" and w.sent[-1].brief.trigger_ref == "expectation_miss:mx_big"
        assert w.sent[-1].brief.trigger_kind == "expectation_miss"
        assert await w.tick() == "in_flight"
        await w.ends("completed")
        assert await w.tick() == "nothing_new", "one run for one miss"
        w.poller.big_miss = None
        await add_guess(pool, "mx_big2", claim_id=stored["claim_id"])
        assert await w.tick() == "nothing_new", "switched off, a miss starts nothing"
        await rt.close()
    asyncio.run(with_database(scenario))


ACTS = """CREATE TABLE grammar_acts (act_id text PRIMARY KEY, actor text, signal_id text, correlation_id text, opened_at timestamptz, closed_at timestamptz,
  horizon_sec float8, outcome_value float8, outcome_source text, outcome_note text)"""


async def add_reply(pool, name, *, at, value, source="resolver", closed=None):
    await rows(pool, "INSERT INTO grammar_acts VALUES (%s, 'hub.chat_reply', 'juniper_replied', %s, %s, %s, 1800, %s, %s, NULL) RETURNING act_id",
               (name, "corr-" + name, at, closed or at + 30 * MINUTE, value, source))


def test_a_reply_is_read_against_her_usual_rate_and_the_next_picture_is_told():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        await new_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        async with pool.connection() as conn:
            await conn.execute(ACTS)
            for column in ("created_at timestamp", "source text", "client_meta jsonb", "session_id text", "user_id text", "speaker text", "spark_meta jsonb"):
                await conn.execute(f"ALTER TABLE chat_history_log ADD COLUMN {column}")
        first = await add_turn(pool, "t1", at=t - 5 * HOUR)
        at = t - 2 * HOUR
        for k in range(1, 29):  # she writes in this half hour on every second day
            when = at - timedelta(days=k) + (10 * MINUTE if k % 2 else 3 * HOUR)
            await rows(pool, "INSERT INTO chat_history_log (id, prompt, response, created_at) VALUES (%s, 'hello', 'hi', %s::timestamptz AT TIME ZONE "
                             "current_setting('TimeZone')) RETURNING id", (f"h{k}", when))
        model = Model({"claims": [claim()]}, {"nothing_changed": True})
        rt = boot(pool, saver, store, gpu, model, **REPLIES)
        assert rt.understanding_expect is None
        assert await run(rt, store, "mind-understanding-1", first, t - 5 * HOUR) == "completed"
        [version] = await rows(pool, "UPDATE understanding_version SET created_at = %s RETURNING version_id", (t - 4 * HOUR,))
        await add_reply(pool, "early", at=t - 6 * HOUR, value=1.0)
        await add_reply(pool, "wrote", at=at, value=1.0)
        await add_reply(pool, "silent", at=at + MINUTE, value=0.0)
        await add_reply(pool, "lost", at=at, value=0.0, source="expired")
        await rows(pool, "INSERT INTO grammar_acts VALUES ('open', 'hub.chat_reply', 'juniper_replied', 'c', %s, NULL, 1800, NULL, NULL, NULL) RETURNING act_id", (at,))
        part = rt.understanding_replies
        assert await part.tick() == 4 and await part.tick() == 0
        got = {r["act_id"]: r for r in await rows(pool, "SELECT * FROM understanding_reply")}
        assert set(got["wrote"]) == set(COLUMNS) and set(got) == {"early", "wrote", "silent", "lost"}
        assert got["early"]["version_id"] is None and got["wrote"]["version_id"] == version["version_id"]
        assert got["wrote"]["usual"] == pytest.approx(14.5 / 28) and got["wrote"]["usual_n"] == 27
        assert got["wrote"]["gap"] == pytest.approx(13.5 / 28) and got["silent"]["gap"] == pytest.approx(-14.5 / 28)
        assert (got["lost"]["result"], got["lost"]["gap"]) == ("unknown", None) and "expired" in got["lost"]["unknown_why"]
        report = {r["result"]: r for r in (await part.report(14))["by_result"]}
        assert report["wrote"]["n"] == 2 and report["wrote"]["with_a_picture"] == 1 and report["wrote"]["looked_after"] == 1

        second = await add_turn(pool, "t2", at=now_utc())
        assert await run(rt, store, "mind-understanding-2", second, now_utc()) == "completed"
        line = ("Since the last picture, Juniper wrote again within half an hour after 1 of 2 of Orion's chat replies. At those times of day she writes in "
                "such a half hour about 1.0 times in 2 anyway.")
        assert "How things stand now (context only, not evidence):\n" + line in model.calls[-1].prompt
        assert "How things stand now (context only, not evidence):\nnone" in model.calls[0].prompt
        await rt.close()
    asyncio.run(with_database(scenario))


def test_the_shadow_runs_the_new_parts_only_when_they_are_given():
    common = dict(pool=None, redis_getter=lambda: None, submit=None, judge=None, notify=None)
    plain = UnderstandingShadow(**common)
    assert plain.poller.big_miss is None and set(plain.loops()) == {"running", "poller", "grader", "health_error"}
    part = UnderstandingExpect(None, None, None, guesses_on=True, answers_on=False, now=now_utc)
    more = UnderstandingShadow(**common, expect=part, replies=UnderstandingReplies(None))
    assert more.poller.big_miss is None and {"expecting", "replies"} <= set(more.loops())
