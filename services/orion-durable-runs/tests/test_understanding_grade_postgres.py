"""The grader's loop on the real five tables. Only the judge model and Prime's saved state are faked.
Needs ORION_ADMISSION_TEST_DSN (a disposable database; CI has one)."""
from __future__ import annotations

import asyncio
import json
import re
import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, with_database
from understanding_world import MINUTE, add_event, add_turn, bus, counts, make_tables, now_utc, rows

from app.understanding_grade import GRADE_ROUTE, MAX_ASKS, RETRY_AFTER, UnderstandingGrader
from app.understanding_store import persist, version_id_for
from orion.schemas.understanding import UnderstandingCitationV1, UnderstandingClaimV1, UnderstandingVersionV1

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
HOUR = timedelta(hours=1)
CLAIM = "Juniper asked me to listen for the fan, and I have not done it yet."


class Judge:
    def __init__(self, verdict="not_supported", model="strata", **reply):
        self.verdict, self.model, self.reply, self.calls = verdict, model, reply, []

    async def __call__(self, verb, metadata, route, **kwargs):
        prompt = metadata["understanding_grade_prompt"]
        self.calls.append((route, prompt, kwargs))
        n = len(re.findall(r"^Pair \d+$", prompt, re.M))
        return {"ok": True, "metadata": {"model": self.model},
                "final_text": json.dumps({"verdicts": {str(i): self.verdict for i in range(1, n + 1)}}), **self.reply}


async def world(pool, runs=1):
    """Versions that each cite one turn, a turn 30 h before it (hard) and thoughts 3 days before (easy)."""
    await make_tables(pool)
    t = now_utc() - 5 * MINUTE
    cited = await add_turn(pool, "now", at=t)
    await add_turn(pool, "before", at=t - 30 * HOUR, message="Is the soup recipe saved?", reply="It is.")
    for i in range(3):
        await add_event(pool, f"prime_thought:{i}", label=f"I wondered about {['rain', 'chess', 'ants'][i]}", at=t - 72 * HOUR)
    # Repeated words, and one within 24 h: neither may be a wrong pair.
    await add_event(pool, "prime_thought:r1", label="the same words", at=t - 80 * HOUR)
    await add_event(pool, "prime_thought:r2", label="the same words", at=t - 90 * HOUR)
    await add_event(pool, "prime_thought:near", label="something close by", at=t - 2 * HOUR)
    parent = None
    for i in range(runs):
        cite = UnderstandingCitationV1(event_id=cited, source_kind="chat_turn", occurred_at=t, label="words")
        version = UnderstandingVersionV1(
            version_id=version_id_for(f"r{i}"), parent_version_id=parent, created_at=t + i * MINUTE / 10, trigger_kind="chat_turn",
            trigger_ref=cited, model_id="qwen-9b", route="metacog_background", elapsed_ms=1.0,
            claims=[UnderstandingClaimV1(claim_id=f"c{i}", claim_text=CLAIM, citations=[cite])])
        await persist(pool, f"r{i}", version)
        parent = version.version_id
    return cited


def grader(pool, judge, **kwargs):
    return UnderstandingGrader(pool, lambda: bus().redis, judge, **kwargs)


def go(scenario):
    asyncio.run(with_database(lambda pool, saver, store: scenario(pool)))


def test_a_version_is_graded_once_with_two_easy_and_one_hard_wrong_pair():
    async def scenario(pool):
        cited = await world(pool)
        before, judge = await counts(pool), Judge()
        g = grader(pool, judge)
        assert await g.look() == 1 and await g.look() == 0
        [(route, prompt, kwargs)] = judge.calls
        assert route == GRADE_ROUTE and "gpu_lease" not in kwargs and prompt.count("Claim: ") == 4
        checks = await rows(pool, "SELECT * FROM understanding_grader_check ORDER BY pair_tier, wrong_event_id")
        assert [c["pair_tier"] for c in checks] == ["easy", "easy", "hard"]
        assert {c["wrong_event_id"] for c in checks[:2]} < {f"prime_thought:{i}" for i in range(3)}
        assert checks[2]["wrong_event_id"] == "chat_turn:before" and checks[2]["same_kind"] and checks[2]["hours_to_nearest_citation"] == 30.0
        assert cited not in {c["wrong_event_id"] for c in checks}
        [grade] = await rows(pool, "SELECT * FROM understanding_version_grade")
        assert (grade["grade_status"], grade["judge_model_id"], grade["producer_model_id"]) == ("graded", "strata", "qwen-9b")
        assert grade["grade_summary"]["claims"]["c0"]["verdict"] == "not_supported"
        assert await counts(pool) == before, "grading adds no version, claim, miss or event"
    go(scenario)


def test_the_producers_own_model_is_no_judge():
    async def scenario(pool):
        await world(pool)
        assert await grader(pool, Judge(model="qwen-9b")).look() == 0
        assert {r["judge_verdict"] for r in await rows(pool, "SELECT judge_verdict FROM understanding_grader_check")} == {"same_model_skipped"}
        [lag] = await rows(pool, "SELECT * FROM understanding_version_grade")
        assert (lag["grade_status"], lag["lag_reason"]) == ("not_checked_yet", "same_model_skipped")
        # A later judge still scores the same pairs.
        assert await grader(pool, Judge()).look() == 1
    go(scenario)


def gateway(error, reason):
    return {"ok": False, "status": "fail", "steps": [{"result": {"LLMGatewayService": {
        "raw": {"error": error, "details": {"reason": reason}}}}}]}


@pytest.mark.parametrize("reply,reason", [
    (gateway("gpu_pool_unavailable", "shed:cabinet_hot"), "heat_shed"), (gateway("gpu_pool_unavailable", "queue_timeout"), "no_seat"),
    ({"ok": False, "status": "fail"}, "judge_error"), ({"final_text": "I think they are fine."}, "judge_error"),
    ({"final_text": json.dumps({"verdicts": {"1": "supported"}})}, "judge_error")])
def test_a_grade_that_did_not_happen_says_why_once(reply, reason):
    async def scenario(pool):
        await world(pool)
        clock = [now_utc()]
        g = grader(pool, Judge(**reply), now=lambda: clock[0])
        await g.look()
        await g.look()
        assert len(g.call.calls) == 1, "not asked again before its time"
        clock[0] += RETRY_AFTER + MINUTE
        await g.look()
        assert len(g.call.calls) == 2
        # Every used call is on record, so the day's count survives a restart. A refusal used none.
        assert [r["lag_reason"] for r in await rows(pool, "SELECT * FROM understanding_version_grade")] == [reason] * (2 if reason == "judge_error" else 1)
        assert await rows(pool, "SELECT * FROM understanding_grader_check") == []
    go(scenario)


def test_a_judge_that_keeps_answering_badly_is_left_alone():
    async def scenario(pool):
        await world(pool)
        clock = [now_utc()]
        g = grader(pool, Judge(final_text="fine"), now=lambda: clock[0])
        for _ in range(200):
            await g.look()
            clock[0] += MINUTE
        assert len(g.call.calls) == MAX_ASKS and g.health()["given_up"] == 1
    go(scenario)


def test_the_judge_is_asked_at_most_so_often_a_day(monkeypatch):
    monkeypatch.setattr("app.understanding_grade.MAX_CALLS_PER_DAY", 1)

    async def scenario(pool):
        await world(pool, runs=2)
        clock = [now_utc()]
        g = grader(pool, Judge(), now=lambda: clock[0])
        assert await g.look() == 1 and await g.look() == 0 and len(g.call.calls) == 1
        assert "day_cap" in {r["lag_reason"] for r in await rows(pool, "SELECT * FROM understanding_version_grade")}
        restarted = grader(pool, Judge(), now=lambda: clock[0])
        assert await restarted.look() == 0 and restarted.call.calls == [], "a restart does not start the day again"
        clock[0] += 25 * HOUR
        assert await g.look() == 1
    go(scenario)


def test_only_the_versions_of_the_judge_that_says_yes_are_thrown_out():
    async def scenario(pool):
        await world(pool, runs=12)
        good = grader(pool, Judge(model="careful"))
        await rows(pool, "UPDATE understanding_version SET created_at = created_at - interval '1 hour' WHERE version_id = %s RETURNING version_id",
                   (version_id_for("r0"),))
        assert await good.look() == 4
        # Skipped by its own model: no verdict, so nothing to throw out.
        await grader(pool, Judge("supported", model="qwen-9b")).look()
        g = grader(pool, Judge("supported"))
        while await g.look():
            pass
        # 8 versions are 16 easy pairs: too few to say anything about this judge.
        assert await rows(pool, "SELECT * FROM understanding_version_grade WHERE thrown_out") == []
        await rows(pool, "UPDATE understanding_grader_check SET judge_model_id = 'strata' WHERE check_id IN (SELECT check_id FROM "
                         "understanding_grader_check WHERE judge_model_id = 'careful' AND pair_tier = 'easy' LIMIT 4) RETURNING check_id")
        await g._throw_out(now_utc())
        thrown = await rows(pool, "SELECT * FROM understanding_version_grade WHERE thrown_out")
        graded = await rows(pool, "SELECT version_id FROM understanding_version_grade WHERE judge_model_id = 'strata'")
        assert {r["version_id"] for r in thrown} == {r["version_id"] for r in graded} and len(thrown) == 8
    go(scenario)


def test_it_waits_while_juniper_waits_for_a_turn():
    async def scenario(pool):
        await world(pool)
        await rows(pool, "INSERT INTO durable_admission_runs (run_id, request, created_at, updated_at) VALUES "
                         "('t', '{\"workflow\": \"chat.orion_turn\"}', now(), now()) RETURNING run_id")
        judge = Judge()
        assert await grader(pool, judge).look() == 0 and judge.calls == []
        assert [r["lag_reason"] for r in await rows(pool, "SELECT * FROM understanding_version_grade")] == ["turn_active"]
    go(scenario)


@pytest.mark.parametrize("priority,work_class,status,ago,waits", [
    ("interactive", "chat", "granted", 5, True), ("interactive", "fast", "released", 1, True), ("interactive", "chat", "released", 5, False),
    ("system", "judge", "queued", 5, True), ("system", "agent", "granted", 1, False), ("interactive", "chat", "granted", 180, False),
    ("interactive", "chat", "backlogged", 5, True), ("interactive", "chat", "recalling", 5, True), ("interactive", "chat", "retry_wait", 5, True)])
def test_it_waits_for_the_calls_of_a_turn_and_for_a_turns_own_judge(priority, work_class, status, ago, waits):
    """Hub starts no durable chat run yet, so the pool's own leases are what shows that a turn is running."""
    async def scenario(pool):
        await world(pool)
        at = now_utc() - ago * MINUTE
        await rows(pool, "INSERT INTO gpu_pool_leases (lease_id, request_id, holder, work_class, priority, kind, status, created_at, updated_at) "
                         "VALUES ('l', 'r', 'cortex-exec', %s, %s, 'request', %s, %s, %s) RETURNING lease_id", (work_class, priority, status, at, at))
        judge = Judge()
        assert await grader(pool, judge).look() == (0 if waits else 1) and len(judge.calls) == (0 if waits else 1)
    go(scenario)


async def add_lease(pool, name, priority, work_class, status, *, began, ended, turn=None):
    await rows(pool, "INSERT INTO gpu_pool_leases (lease_id, request_id, holder, work_class, priority, kind, status, created_at, updated_at, "
                     "turn_correlation_id) VALUES (%s, %s, 'cortex-exec', %s, %s, 'request', %s, %s, %s, %s) RETURNING lease_id",
               (name, name, work_class, priority, status, began, ended, turn))


@pytest.mark.parametrize("turn_of_the_agent_call,graded", [("t1", 0), ("t2", 1), (None, 1)])
def test_it_waits_for_a_turns_later_calls_on_the_agent_lane(turn_of_the_agent_call, graded):
    """Live 2026-12-22 21:00: a turn's interactive call ended, and its main call then ran on gpu1 as agent / system."""
    async def scenario(pool):
        await world(pool)
        now = now_utc()
        await add_lease(pool, "first", "interactive", "fast", "released", began=now - 5 * MINUTE, ended=now - 4 * MINUTE, turn="t1")
        await add_lease(pool, "main", "system", "agent", "granted", began=now - MINUTE, ended=now - MINUTE, turn=turn_of_the_agent_call)
        assert await grader(pool, Judge()).look() == graded
    go(scenario)


def test_each_version_of_a_look_reads_the_clock_again():
    async def scenario(pool):
        await world(pool, runs=2)
        clock = [now_utc()]
        judge = Judge()

        async def slow(*args, **kwargs):
            if not judge.calls:  # a turn's call ends just after this look began, and the grade takes 5 minutes
                await add_lease(pool, "l", "interactive", "chat", "released", began=clock[0], ended=clock[0])
                clock[0] += 5 * MINUTE
            return await judge(*args, **kwargs)
        assert await grader(pool, slow, now=lambda: clock[0]).look() == 2
    go(scenario)


def test_a_judge_that_says_yes_to_everything_throws_every_version_out():
    async def scenario(pool):
        await world(pool, runs=10)
        g = grader(pool, Judge("supported"))
        while await g.look():
            pass
        thrown = await rows(pool, "SELECT * FROM understanding_version_grade WHERE thrown_out")
        assert len(thrown) == 10 and "20 of 20 wrong pairs" in thrown[0]["thrown_out_reason"]
        assert (await counts(pool))["understanding_version"] == 10, "the versions themselves are never changed"
    go(scenario)


def test_an_outage_before_the_judge_is_asked_costs_no_try():
    async def scenario(pool):
        await world(pool)
        clock, up = [now_utc()], [False]

        def redis():
            if not up[0]:
                raise ConnectionError("Redis is away")
            return bus().redis
        judge = Judge()
        g = UnderstandingGrader(pool, redis, judge, now=lambda: clock[0])
        for _ in range(120):
            await g.look()
            clock[0] += MINUTE
        assert judge.calls == [] and (g.health()["calls_24h"], g.health()["given_up"]) == (0, 0)
        assert [r["lag_reason"] for r in await rows(pool, "SELECT * FROM understanding_version_grade")] == ["read_failed"]
        up[0] = True
        clock[0] += RETRY_AFTER
        assert await g.look() == 1 and len(judge.calls) == 1
    go(scenario)


def test_a_judge_call_that_breaks_costs_a_try():
    async def scenario(pool):
        await world(pool)
        clock, calls = [now_utc()], []

        async def broken(*args, **kwargs):
            calls.append(args)
            raise TimeoutError("no reply")
        g = grader(pool, broken, now=lambda: clock[0])
        for _ in range(200):
            await g.look()
            clock[0] += MINUTE
        assert len(calls) == MAX_ASKS == g.health()["calls_24h"] and g.health()["given_up"] == 1
    go(scenario)
