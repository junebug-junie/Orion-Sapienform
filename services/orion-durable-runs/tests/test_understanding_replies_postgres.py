"""Reply outcomes (mind design step 4) through the real AdmissionRuntime, tables and act rows. Only the model and Prime's state are faked.
Needs ORION_ADMISSION_TEST_DSN (a disposable database; CI has one)."""
from __future__ import annotations

import asyncio
import re
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, InProcessPool, runtime, with_database
from test_expecting_postgres import Prediction, guesses, went_wrong
from test_harness_smoke_postgres import drive_until_terminal
from test_understanding_run_postgres import request
from understanding_world import MINUTE, ROOT, Model, add_turn, brief, bus, claim, counts, make_tables, now_utc, rows

from app.settings import Settings
from app.understanding_replies import COLUMNS, USUAL_RULE, UnderstandingReplies, read_result
from app.understanding_shadow import UnderstandingShadow, build_understanding_router
from app.understanding_store import gather_run, record_skip
from orion.schemas.understanding import UnderstandingDroppedClaimV1, UnderstandingMissV1, UnderstandingRunBriefV1

postgres = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
MIGRATION = ROOT / "services/orion-sql-db/manual_migration_understanding_reply_v1.sql"
GRANT = ROOT / "scripts/sql/2026-12-25_grant_orion_readonly_understanding_reply.sql"
HOUR = timedelta(hours=1)
ON = {"UNDERSTANDING_REPLY_OUTCOMES_ENABLED": True}
ACTS = """CREATE TABLE grammar_acts (act_id text PRIMARY KEY, actor text, signal_id text, correlation_id text, opened_at timestamptz, closed_at timestamptz,
  horizon_sec float8, outcome_value float8, outcome_source text, outcome_note text, predicted float8, predicted_n int)"""
CONTEXT = "How things stand now (context only, not evidence):\n"


async def new_tables(pool):
    async with pool.connection() as conn:
        await conn.execute(MIGRATION.read_text(), prepare=False)
        await conn.execute(ACTS)


async def add_reply(pool, name, *, at, value, source="resolver", note=None, actor="hub.chat_reply", closed=30 * MINUTE, predicted=0.6):
    await rows(pool, "INSERT INTO grammar_acts VALUES (%s, %s, 'juniper_replied', %s, %s, %s, 1800, %s, %s, %s, %s, 40) RETURNING act_id",
               (name, actor, "corr-" + name, at, at + closed if closed else None, value, source, note, predicted))


def boot(pool, saver, store, gpu, model, **switches):
    rt = runtime(pool, saver, store, gpu=gpu, **switches)
    rt.runner._bus = bus()
    rt.runner._call_verb_reply = model
    return rt


async def run(rt, store, run_id, ref, at):
    await rt.submit(request(run_id, ref, at))
    return (await drive_until_terminal(rt, store, run_id))["terminal"]


def shadow(replies=None):
    return UnderstandingShadow(pool=None, redis_getter=lambda: None, submit=None, judge=None, notify=None, replies=replies)


def test_it_is_built_switched_off_and_the_switch_is_in_compose():
    env = (ROOT / "services/orion-durable-runs/.env_example").read_text()
    compose = (ROOT / "services/orion-durable-runs/docker-compose.yml").read_text()
    assert Settings.model_fields["understanding_reply_outcomes_enabled"].default is False
    assert "\nUNDERSTANDING_REPLY_OUTCOMES_ENABLED=false\n" in env
    assert "UNDERSTANDING_REPLY_OUTCOMES_ENABLED=${UNDERSTANDING_REPLY_OUTCOMES_ENABLED:-false}" in compose


def test_expired_and_void_are_unknown_and_never_a_miss():
    act = {"outcome_source": "resolver", "outcome_note": None, "outcome_value": 0.0}
    assert read_result(act) == ("silent", None) and read_result({**act, "outcome_value": 1.0}) == ("wrote", None)
    for changed in ({"outcome_source": "expired"}, {"outcome_note": "void: the hub was down"}, {"outcome_value": None}):
        result, why = read_result({**act, **changed})
        assert result == "unknown" and why


def test_the_code_the_table_and_orions_grant_name_the_same_columns():
    body = re.search(r"understanding_reply \((.*?)\n\);", MIGRATION.read_text(), re.S).group(1)
    grant = "\n".join(line for line in GRANT.read_text().splitlines() if not line.startswith("--"))
    [granted] = re.findall(r"GRANT SELECT \(([^)]*)\) ON public\.understanding_reply TO orion_readonly;", grant)
    assert tuple(re.findall(r"^    ([a-z_]+) ", body, re.M)) == COLUMNS == tuple(c.strip() for c in granted.split(","))
    assert len(re.findall(r"^GRANT", grant, re.M)) == 1


def test_the_loop_the_health_and_the_route_are_there_only_when_it_is_on():
    assert set(shadow().loops()) == {"running", "poller", "grader", "health_error"}
    assert "replies" in shadow(UnderstandingReplies(None)).loops()
    app = FastAPI()
    app.include_router(build_understanding_router(lambda: shadow()))
    got = TestClient(app).get("/understanding/replies")
    assert got.status_code == 503 and "UNDERSTANDING_REPLY_OUTCOMES_ENABLED" in got.json()["detail"]


@postgres
def test_switched_off_a_run_is_what_it_was_and_needs_no_new_table():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 30 * MINUTE)
        run_brief = UnderstandingRunBriefV1.model_validate(brief(first, t))
        now = now_utc()
        # FEELING_UNDERSTANDING_ENABLED ships on, so a run also says its half and what its window held.
        plain = await gather_run(pool, bus().redis.get, run_brief, "mind-understanding-1", now=now, feeling_transitions=True)
        model = Model({"claims": [claim()]})
        rt = boot(pool, saver, store, gpu, model)
        assert rt.understanding_replies is None
        deps = rt._understanding_deps(rt.runner)
        clock, rt.now = rt.now, lambda: now
        assert await deps.gather(run_brief, "mind-understanding-1") == plain and CONTEXT + "none" in plain["shown"]["prompt"]
        rt.now = clock
        assert await run(rt, store, "mind-understanding-1", first, t) == "completed" and len(model.calls) == 1
        assert CONTEXT + "none" in model.calls[0].prompt
        assert await rows(pool, "SELECT to_regclass('understanding_reply') AS t") == [{"t": None}]
        await rt.close()
    asyncio.run(with_database(scenario))


@postgres
def test_a_reply_is_read_against_the_ledgers_own_chance_and_the_next_picture_is_told():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        await new_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 5 * HOUR)
        at = t - 2 * HOUR
        model = Model({"claims": [claim()]}, {"nothing_changed": True})
        rt = boot(pool, saver, store, gpu, model, **ON)
        assert await run(rt, store, "mind-understanding-1", first, t - 5 * HOUR) == "completed" and CONTEXT + "none" in model.calls[0].prompt
        [version] = await rows(pool, "UPDATE understanding_version SET created_at = %s RETURNING version_id", (t - 3 * HOUR,))
        await add_reply(pool, "early", at=t - 6 * HOUR, value=1.0)
        await add_reply(pool, "wrote", at=at, value=1.0)
        await add_reply(pool, "silent", at=at + MINUTE, value=0.0)
        await add_reply(pool, "no-chance", at=at + 2 * MINUTE, value=1.0, predicted=None)
        await add_reply(pool, "too-old", at=t - 72 * HOUR, value=1.0)
        await add_reply(pool, "lost", at=at, value=0.0, source="expired")
        await add_reply(pool, "open", at=at, value=None, closed=None)
        await add_reply(pool, "outreach", at=at, value=1.0, actor="hub.outreach")
        before = await rows(pool, "SELECT * FROM grammar_acts ORDER BY act_id")
        part = rt.understanding_replies
        part.now = lambda: now_utc() - 2 * MINUTE  # a run reads what was written a minute ago or more
        assert await part.tick() == 5 and await part.tick() == 0
        got = {r["act_id"]: r for r in await rows(pool, "SELECT * FROM understanding_reply")}
        assert set(got["wrote"]) == set(COLUMNS) and set(got) == {"early", "wrote", "silent", "lost", "no-chance"}
        assert got["early"]["version_id"] is None and got["wrote"]["version_id"] == version["version_id"]
        assert got["wrote"]["picture_age_sec"] == pytest.approx(3600) and got["wrote"]["usual_rule"] == USUAL_RULE
        assert got["wrote"]["usual"] == 0.6 and got["wrote"]["usual_n"] == 40
        assert got["wrote"]["gap"] == pytest.approx(0.4) and got["silent"]["gap"] == pytest.approx(-0.6)
        assert got["no-chance"]["result"] == "wrote" and {got["no-chance"][c] for c in ("usual", "usual_n", "usual_rule", "gap")} == {None}
        assert (got["lost"]["result"], got["lost"]["gap"]) == ("unknown", None) and "expired" in got["lost"]["unknown_why"]
        assert await rows(pool, "SELECT * FROM grammar_acts ORDER BY act_id") == before, "the ledger is only read"

        assert await part.lines(t - 3 * HOUR, now_utc()) == [], "two replies are too few to say anything"
        await add_reply(pool, "third", at=at + 3 * MINUTE, value=1.0)
        assert await part.tick() == 1
        second = await add_turn(pool, "t2", at=now_utc())
        assert await run(rt, store, "mind-understanding-2", second, now_utc()) == "completed"
        line = ("Recorded since the last picture: 3 of Orion's chat replies. Juniper wrote again within half an hour after 2 of them. After Orion's earlier replies she "
                "did so about 1.8 times in 3.")
        assert CONTEXT + line in model.calls[-1].prompt
        assert (await counts(pool))["temporal_self_event"] == 2, "only the two turns: no row of its own reaches the chronicle"

        app = FastAPI()
        app.include_router(build_understanding_router(lambda: shadow(part)))
        report = await part.report(14)
        by = {r["result"]: r for r in report["by_result"] if r["usual_rule"]}
        assert (by["wrote"]["n"], by["wrote"]["with_a_picture"]) == (3, 2) and by["silent"]["gap"] == pytest.approx(-0.6)
        assert len(report["recent"]) == 6 and by["unknown"]["gap"] is None
        assert report["closed_without_a_row"] == 1, "one closed before the loop looks back: a hole, not quiet"
        await rt.close()
    asyncio.run(with_database(scenario))


@postgres
def test_a_closed_reply_with_no_row_is_counted_until_it_leaves_the_reports_window():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        await new_tables(pool)
        t, part = now_utc(), UnderstandingReplies(pool)
        await add_reply(pool, "backlog", at=t - 72 * HOUR, value=1.0)  # closed more than LOOK_BACK before the first pass
        await add_reply(pool, "recent", at=t - 5 * HOUR, value=1.0)
        await add_reply(pool, "open", at=t, value=None, closed=None)
        assert (await part.report(14))["closed_without_a_row"] == 2, "both closed ones before the first pass"
        assert await part.tick() == 1 and (await part.report(14))["closed_without_a_row"] == 1, "the backlog gets no row"
        part.now = lambda: t + timedelta(days=10)
        assert await part.tick() == 0 and (await part.report(14))["closed_without_a_row"] == 1, "still in the window"
        part.now = lambda: t + timedelta(days=12)
        assert (await part.report(14))["closed_without_a_row"] == 0, "it left the window"
    asyncio.run(with_database(scenario))


@postgres
def test_a_missing_table_costs_the_line_and_not_the_picture():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 30 * MINUTE)
        rt = boot(pool, saver, store, gpu, Model({"claims": [claim()]}), **ON)
        assert await run(rt, store, "mind-understanding-1", first, t) == "completed" and (await counts(pool))["understanding_version"] == 1
        part, stop = rt.understanding_replies, asyncio.Event()
        assert "understanding_reply" in part.health()["last_line_error"]
        loop = asyncio.create_task(part.run_forever(stop))
        await asyncio.sleep(0.2)
        assert not loop.done() and "grammar_acts" in part.last_error
        stop.set()
        await asyncio.wait_for(loop, 5)
        await new_tables(pool)
        assert await part.tick() == 0
        assert part.last_error is None and "understanding_reply" in part.last_line_error, "a good pass of the loop does not hide it"
        await rt.close()
    asyncio.run(with_database(scenario))


@postgres
def test_a_reply_after_a_look_that_ended_every_claim_had_no_picture():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        await new_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 5 * HOUR)
        rt = boot(pool, saver, store, gpu, Model({"claims": [claim()]}), **ON)
        assert await run(rt, store, "mind-understanding-1", first, t) == "completed"
        [version] = await rows(pool, "UPDATE understanding_version SET created_at = %s RETURNING version_id", (t - 4 * HOUR,))
        [stored] = await rows(pool, "SELECT claim_id FROM understanding_claim")
        await record_skip(pool, UnderstandingMissV1(
            miss_id="um_1", created_at=t - 2 * HOUR, trigger_kind="chat_turn", trigger_ref=first, outcome="no_valid_claims", claims_before=1,
            dropped_claims=[UnderstandingDroppedClaimV1(claim_id=stored["claim_id"], reason="resolved")]))
        await add_reply(pool, "before", at=t - 3 * HOUR, value=1.0)
        await add_reply(pool, "after", at=t - HOUR, value=1.0)
        await rt.understanding_replies.tick()
        got = {r["act_id"]: (r["version_id"], r["picture_age_sec"]) for r in await rows(pool, "SELECT * FROM understanding_reply")}
        assert got["before"][0] == version["version_id"] and got["after"] == (None, None)
        await rt.close()
    asyncio.run(with_database(scenario))


@postgres
def test_a_picture_did_not_stand_before_its_run_had_begun_and_the_model_had_answered():
    async def scenario(pool, saver, store):
        await make_tables(pool)
        await new_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 5 * HOUR)
        rt = boot(pool, saver, store, gpu, Model({"claims": [claim()]}), **ON)
        assert await run(rt, store, "mind-understanding-1", first, t) == "completed"
        await rows(pool, "UPDATE understanding_version SET created_at = %s, elapsed_ms = 30000 RETURNING version_id", (t - 4 * HOUR,))
        await add_reply(pool, "during", at=t - 4 * HOUR + timedelta(seconds=80), value=1.0)
        await add_reply(pool, "after", at=t - 4 * HOUR + timedelta(seconds=100), value=1.0)
        await rt.understanding_replies.tick()
        got = {r["act_id"]: r["version_id"] for r in await rows(pool, "SELECT * FROM understanding_reply")}
        assert got["during"] is None and got["after"]
        await rt.close()
    asyncio.run(with_database(scenario))


@postgres
@pytest.mark.parametrize("on", [True, False])
def test_the_line_and_a_guess_that_went_wrong_stand_apart_and_no_guess_is_told_the_line(on):
    """Expecting is on in both. The reply line is context for the picture only."""
    async def scenario(pool, saver, store):
        await make_tables(pool)
        await new_tables(pool)
        gpu, t = await InProcessPool().boot(), now_utc()
        first = await add_turn(pool, "t1", at=t - 5 * HOUR)
        model = Model({"claims": [claim()]})
        rt = boot(pool, saver, store, gpu, model, **(ON if on else {}))
        assert await run(rt, store, "mind-understanding-1", first, t - 5 * HOUR) == "completed"
        await rows(pool, "UPDATE understanding_version SET created_at = %s RETURNING version_id", (t - 3 * HOUR,))
        [old] = await rows(pool, "SELECT claim_id FROM understanding_claim")
        await went_wrong(pool, "exp_a", old["claim_id"])
        for i in range(3):
            await add_reply(pool, f"r{i}", at=t - 2 * HOUR + i * MINUTE, value=1.0)
        part = UnderstandingReplies(pool, now=lambda: now_utc() - 2 * MINUTE)
        assert await part.tick() == 3
        second = await add_turn(pool, "t2", at=now_utc())
        model.answers = [{"claims": [claim("Juniper asked about the fan a second time.")], "answers": [{"miss": "M1", "why": "The wind held.", "answer": "bad_luck"}]},
                         guesses("more", "as usual", claims=()), guesses("as usual", "as usual", claims=())]
        rt.expecting_client = Prediction(pool)
        assert await run(rt, store, "mind-understanding-2", second, now_utc()) == "completed"
        picture, *guessing = model.calls[1:]
        said = "Recorded since the last picture: 3 of Orion's chat replies."
        now_part, wrong_part = (picture.prompt.split(title + ":\n")[1].split("\n\n")[0] for title in (CONTEXT[:-2], "Guesses that went wrong"))
        assert now_part.startswith(said) if on else now_part == "none"
        assert wrong_part.startswith("M1 (from P1)") and said not in wrong_part and picture.prompt.count(said) == int(on)
        assert len(guessing) == 2 and all("Recorded since the last picture" not in c.prompt for c in guessing)
        assert await rows(pool, "SELECT expectation_id, answer FROM understanding_miss_answer") == [{"expectation_id": "exp_a", "answer": "bad_luck"}]
        assert await rows(pool, "SELECT count(*) AS n FROM mind_expectation WHERE with_picture AND expectation_id <> 'exp_a'") == [{"n": 1}]
        await rt.close()
    asyncio.run(with_database(scenario))
