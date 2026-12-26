"""An investigation and a replicant's review, end to end (issue #5159, step 7b): Prime asks, cortex carries it, a durable run does it, orion-explorer
opens the records and keeps the row, and the answer starts one thought.

Real code: orion-mind's loop, agenda and routes; orion-cortex-exec's bus listener and verb; orion-durable-runs' routes, admission, checkpoints and the
run; orion-explorer's coordinator, routes, reads and grants; every schema between them; Postgres. Not real: both models (scripted), Redis (fakeredis),
the sockets (each app is called in this process), the body's market (it says yes), Hub's list of curiosity runs, and the call counter (in memory; its SQL has its own tests).

The world is the one of tests/test_prime_closed_loop_postgres.py. Needs PRIME_LOOP_TEST_DSN, as there.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import re
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tests.test_prime_closed_loop_postgres import (DSN, DURABLE, ENV, EXPLORER, EXEC_CHANNEL, MIND, REPO, Loop, _apps, _in, _is, databases, explore, load,
                                                   rows, until, wires)  # noqa: F401 -- databases and wires are fixtures

pytestmark = pytest.mark.skipif(not DSN, reason="PRIME_LOOP_TEST_DSN is not set")

SWITCHED_ON = {"EXPLORER_INVESTIGATIONS_ENABLED": "true", "PRIME_INVESTIGATIONS_ENABLED": "true", "PRIME_REVIEW_REQUESTS_ENABLED": "true",
               "COMMISSION_WORK_RUNS_URL": DURABLE,
               # Prime counts as away after three ticks without a save, and this test saves only when it ticks by hand. On a very slow database the
               # explorers' first looks took longer than the 45 s of the live pace, and then nothing more was looked at.
               "PRIME_TICK_SEC": "120"}
LOOKED = {"claim": "The two share one record.", "would_be_false_if": "that record is older than both", "open": ["O1"]}
ENOUGH = {**LOOKED, "open": []}
ANSWER = {"verdict": "not_connected", "claim": "[R1] says nothing of the other.", "for": [], "against": ["R1"], "still_open": ["who was there"],
          "question_for_curiosity": "Who was on that walk?"}
STANCE = {"stance": "challenge", "reason": "the two dates are weeks apart"}


def _tests_of_runs() -> list[str]:
    """What was imported from orion-durable-runs' own tests. They hold on to the ``app`` they were imported with."""
    root = str(REPO / "services/orion-durable-runs/tests")
    return [n for n, m in list(sys.modules.items()) if str(getattr(m, "__file__", None) or "").startswith(root)]


@pytest.fixture
def services():
    """New for every test: a cortex-exec that was stopped does not listen again, and the runs' test module must meet this test's ``app``."""
    import types

    from orion.core.verbs.registry import registry

    before, env = {m: sys.modules[m] for m in _apps()}, pytest.MonkeyPatch()
    env.setattr(registry, "_verbs", {})        # cortex-exec may have been imported before, by the other closed loop's test
    for k, v in {**ENV, **SWITCHED_ON}.items():
        env.setenv(k, v)
    try:
        importlib.import_module("spacy")
    except ImportError:
        env.setitem(sys.modules, "spacy", types.SimpleNamespace(load=lambda name: None))
        env.setitem(sys.modules, "spacy.language", types.SimpleNamespace(Language=object))
    durable_tests = str(REPO / "services/orion-durable-runs/tests")
    path = list(sys.path)
    for name in _tests_of_runs():
        del sys.modules[name]
    try:
        sv = SimpleNamespace(explorer=load("orion-explorer", "main", "settings"), mind=load("orion-mind", "main", "prime_loop", "process_reads", "settings"),
                             durable=load("orion-durable-runs", "main", "experience_graph", "commissions"))
        # The runtime its own tests build, while ``app`` is orion-durable-runs'.
        sys.path[:0] = [str(REPO / "services/orion-durable-runs"), durable_tests]
        sv.runs = importlib.import_module("test_commission_run_postgres")
        sys.path[:] = path
        sv.app_of_runs = {m: sys.modules[m] for m in _apps()}
        sv.cortex = load("orion-cortex-exec", "main")
        yield sv
    finally:
        sys.path[:] = path
        for m in (*_tests_of_runs(), *_apps()):
            del sys.modules[m]
        sys.modules.update(before)
        env.undo()


def test_prime_asks_and_the_answer_comes_back_across_a_restart(services, databases, wires, monkeypatch):  # noqa: F811
    asyncio.run(_loop(services, databases, wires, monkeypatch))


# The same test once more in one process. Until 2026-12-25 the second one failed before it asked for anything (NameError in LangGraph): the runs'
# test module was still the one of the first ``app``. A glob that named this file twice was enough.
def test_it_comes_back_a_second_time_in_the_same_process(services, databases, wires, monkeypatch):  # noqa: F811
    asyncio.run(_loop(services, databases, wires, monkeypatch))


@contextmanager
def runs_app(sv):
    """``app`` is orion-durable-runs' while a run is built or driven: LangGraph looks its types up by module name. cortex-exec is idle then."""
    held = {m: sys.modules.pop(m) for m in _apps()}
    sys.modules.update(sv.app_of_runs)
    try:
        yield
    finally:
        for m in _apps():
            del sys.modules[m]
        sys.modules.update(held)


def durable_side(sv, monkeypatch, pool, saver, store, gpu, world):
    """The run's own reads go to orion-explorer's app; only its market, its counter and its model are the test's."""
    import httpx

    class Hub:
        async def __call__(self, scope, receive, send):
            body = json.dumps({"runs": [{"run_id": "c1", "started_at": 1, "outcome_kind": "completed", "finding_text": "the walk was in March"}]}).encode()
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": body})
    mounts = {EXPLORER: httpx.ASGITransport(app=sv.explorer.main.app), "http://hub.test": httpx.ASGITransport(app=Hub())}
    monkeypatch.setattr(sv.durable.commissions, "httpx", SimpleNamespace(HTTPError=httpx.HTTPError, AsyncClient=lambda **kw: httpx.AsyncClient(
        mounts=mounts, transport=httpx.MockTransport(lambda r: httpx.Response(599)), **kw)))
    real = {n: getattr(sv.durable.commissions.CommissionReads, n) for n in ("open_work", "step", "end_work", "evidence", "curiosity_runs", "want_since")}
    with runs_app(sv):
        rt = sv.runs.boot(pool, saver, store, gpu, world, EXPLORATION_EXPLORER_URL=EXPLORER, EXPLORATION_HUB_URL="http://hub.test")
    for name, fn in real.items():       # boot put the test's own explorer there
        setattr(rt._commission_reads, name, fn.__get__(rt._commission_reads))
        setattr(rt.commission_deps, name, getattr(rt._commission_reads, name))
    sv.durable.main.commissions = rt.commissions()
    return rt


async def _loop(sv, dbs, wires, monkeypatch) -> None:  # noqa: F811
    import redis.asyncio as aioredis

    from orion.core.bus.async_service import OrionBusAsync

    net = wires(asyncio.get_running_loop())
    bus, redis = OrionBusAsync(ENV["ORION_BUS_URL"]), aioredis.from_url(ENV["ORION_BUS_URL"], decode_responses=True)
    await bus.connect()
    lp = Loop(sv, bus, redis, net, _in(dbs[0]))
    prime, svc = await lp.prime(), sv.cortex.main.svc
    hear = asyncio.create_task(lp.hear_acts())
    await svc.start_background()

    async def listening() -> bool:
        return all(n for _, n in await bus.redis.pubsub_numsub(EXEC_CHANNEL, "orion:grammar:event"))
    monkeypatch.setattr(sys.modules[sv.runs.with_database.__module__], "DSN", _in(dbs[0]))     # one database for all of them, as it is live

    async def run(pool, saver, store):
        gpu = await sv.runs.InProcessPool().boot()
        async with lp.pools(dbs[0]) as (explorers, owner, _):
            await _asked_done_and_seen(lp, prime, explorers, owner, lambda world: durable_side(sv, monkeypatch, pool, saver, store, gpu, world), store)
    try:
        await until(listening, "nobody listens on the bus")
        await sv.runs.with_database(run)
    finally:
        hear.cancel()
        await asyncio.gather(hear, return_exceptions=True)
        await svc.stop()
        await bus.close()


async def day_record(owner, acts):
    from datetime import datetime, timedelta, timezone

    from orion.orion_day.whole_self import PRIME_DAY_SQL, build_prime_day

    kept = {}
    for kind, a in acts:
        row = kept.setdefault(a["act_id"], {**{k: a.get(k) for k in ("act_id", "actor", "verb", "object_ref", "goal_ref", "parent_act_id")},
                                            "opened_at": a["heard_at"], "closed_at": None, "outcome_note": None})
        if kind == "act_closed":
            row |= {"closed_at": a["heard_at"], "outcome_note": a["outcome"]["note"]}
    now = datetime.now(timezone.utc)
    async with owner.connection() as conn:
        await conn.execute("CREATE TEMP TABLE grammar_acts (act_id text, actor text, verb text, object_ref text, goal_ref text, parent_act_id text, "
                           "opened_at timestamptz, closed_at timestamptz, outcome_note text)")
        for row in kept.values():
            await conn.execute("INSERT INTO grammar_acts VALUES (%(act_id)s, %(actor)s, %(verb)s, %(object_ref)s, %(goal_ref)s, %(parent_act_id)s, %(opened_at)s, "
                               "%(closed_at)s, %(outcome_note)s)", row)
        # asyncpg's $1 and $2, as psycopg writes them.
        sql = PRIME_DAY_SQL.replace("%", "%%").replace("$1", "%(start)s").replace("$2", "%(end)s")
        found = await (await conn.execute(sql, {"start": now - timedelta(hours=1), "end": now})).fetchall()
        await conn.execute("DROP TABLE pg_temp.grammar_acts")
    assert {r["verb"] for r in found} == {"infer", "look"}
    return build_prime_day(found, [])


async def _asked_done_and_seen(lp, prime, explorers, owner, durable, store) -> None:
    from orion.schemas.exploration_commission import commission_run_id

    main = lp.sv.explorer.main
    main.investigations = main.Investigations(main.Store(explorers.store.pool), explorers.readers)      # as its lifespan does
    world = lp.sv.runs.World(LOOKED, ENOUGH, ANSWER, STANCE)
    rt = durable(world)
    await lp.tick()

    async def followed() -> bool:
        work = await rows(owner, "SELECT state FROM exploration_work")
        return len(work) > 4 and not any(w["state"] in ("admitted", "running") for w in work)
    await explore(explorers, followed, "the explorers did not finish their first looks")

    # 1. Prime sees the thread and asks for an investigation of it.
    def section() -> str:
        return lp.model.calls[-1]["user_prompt"].split("WHAT YOUR PROCESSES ARE DOING", 1)[1]

    def investigate() -> dict:
        thread = re.search(r"- thread_id (\S+) \(", section()).group(1)
        return {"reading": "one thing or two", "concerns": {}, "move": {"kind": "investigate", "thread_id": thread, "question": "Are these one matter?"}}
    lp.model.answer = investigate
    prime._findings_nudged = True
    await lp.tick()
    [work] = (await lp.saved()).work
    assert (work.state, work.ask) == ("asked", "investigate") and 1 < len(work.finding_ids) <= 4, prime.state.recent_outcomes
    run_id = commission_run_id(work.request_id)
    assert (await store.get_run(run_id))["terminal"] is None and lp.net.calls.count(("POST", f"{DURABLE}/exploration/commissions")) == 1

    # 2. The run opens the records with the explorer's reads, and code checked its answer against what it opened.

    async def drive(run_id: str) -> str:
        with runs_app(lp.sv):
            return (await lp.sv.runs.drive_until_terminal(rt, store, run_id))["terminal"]
    assert await drive(run_id) == "completed", (await rt.commissions().reports([work.request_id])).reports
    [row] = await rows(owner, "SELECT * FROM exploration_work WHERE kind = 'investigator'")
    opened = [s["ref"] for s in row["steps_json"]]
    assert row["state"] == "done" and 2 < len(opened) <= 12
    assert [v for v, _ in world.prompts] == ["investigate_thread"] * 3 and "Are these one matter?" in world.prompts[0][1]
    assert not await rows(owner, "SELECT 1 FROM exploration_finding WHERE work_id = %(w)s", w=row["work_id"])       # it changes nothing else

    # 3. orion-mind comes back from a restart. The end is on the agenda, the thread is ripe, and it starts one thought that is told the answer.
    prime = await lp.prime()

    def review() -> dict:
        thread, item = re.search(r"- thread_id (\S+) \(.*its investigation is over", section()).group(1), re.search(r"item_id (\S+): ", section()).group(1)
        return {"reading": "not one matter", "concerns": {}, "move": {"kind": "request_review", "thread_id": thread, "item_id": item, "question": "Does this hold?"}}
    lp.model.answer = review
    await lp.tick()
    agenda = await lp.saved()
    done, asked = agenda.work
    assert (done.state, done.outcome, done.refs_against) == ("done", "not_connected", [opened[0]]) and done.seen_at and len(lp.model.calls) == 2
    assert "WHAT YOU ASKED ABOUT A THREAD" in section() and "not connected. It says:" in section() and "Who was on that walk?" in section()
    assert next(t for t in agenda.threads if t.thread_id == done.thread_id).state == "taken_up"
    assert len(await rows(owner, "SELECT 1 FROM exploration_work WHERE kind = 'investigator'")) == 1

    # 4. The review: one more run, one stance, no record of its own, and it wakes nobody.
    assert (asked.ask, asked.state) == ("review", "asked"), prime.state.recent_outcomes
    assert await drive(commission_run_id(asked.request_id)) == "completed", (await rt.commissions().reports([asked.request_id])).reports
    assert "the walk was in March" in world.prompts[-1][1]
    prime = await lp.prime()
    await lp.tick()
    reviewed = (await lp.saved()).work[-1]
    assert (reviewed.state, reviewed.outcome, reviewed.words, reviewed.seen_at) == ("done", "challenge", STANCE["reason"], None) and len(lp.model.calls) == 2

    # 5. Both acts closed on the answer that came.
    async def closed() -> bool:
        return sum(k == "act_closed" and a["verb"] == "look" and a["outcome"]["value"] == 1.0 for k, a in lp.acts) >= 2
    await until(closed, f"the acts did not close: {[(k, a['verb']) for k, a in lp.acts]}")

    # 6. The day record says both were asked for: its own query over these acts, stored as orion-sql-writer keeps them.
    day = await day_record(owner, lp.acts)
    assert [t.did for t in day.thoughts] == ["I asked for one of my threads to be investigated.", "I asked my replicant to review a finding."] and day.events == []
    await rt.close()
