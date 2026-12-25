"""Stage D's closed loop, end to end (issue #5158): an explorer finds something, Prime answers, and the next look goes another way.

Real code: orion-explorer's coordinator, reads, routes and grants; orion-mind's loop, agenda and routes; orion-cortex-exec's bus listener, plan
runner and verb; orion-durable-runs' working context, recorder and chronicle; every schema, channel and migration between them; Postgres.

Not real: the model (one scripted answer), Redis (fakeredis, behind the real bus client with the channel catalog enforced), the sockets (each
service's HTTP app is called in this process), the market's answer to Prime's bid (it says yes), and the clock of the chronicle (it waits 5
minutes before it reads).

The four services each call their package ``app``, so each is imported with the others' ``app`` out of the way.

PRIME_LOOP_TEST_DSN: a throw-away server, as its owner. The name must hold "test". The test makes two databases of its own there. CI sets
it, and without it the test fails in CI instead of being skipped.
"""

from __future__ import annotations

import asyncio
import importlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import types
import urllib.error
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from uuid import uuid4

import pytest

from orion.prime.agenda_view import named_in, words_of, words_sql
from orion.prime.wake import split_wake

REPO = Path(__file__).resolve().parents[1]
DSN = os.environ.get("PRIME_LOOP_TEST_DSN", "")
if not DSN and os.environ.get("CI"):
    pytest.fail("PRIME_LOOP_TEST_DSN is not set: the closed loop would not be tested", pytrace=False)
pytestmark = pytest.mark.skipif(not DSN, reason="PRIME_LOOP_TEST_DSN is not set")

BUS = "redis://prime-loop.test:6379/0"
EXPLORER, MIND, DURABLE = "http://explorer.test", "http://mind.test", "http://durable-runs.test"
EXEC_CHANNEL = "orion:cortex:exec:request:background"
EXPLORER_PASSWORD = "ab" * 24
EXPLORER_LOGIN = {"user": "orion_explorer", "password": EXPLORER_PASSWORD}
# Every table the three services read and the chronicle's fixture does not make, then the three of this stage.
OLDER = ("episode_memory_v1", "episode_memory_temporal_v1", "referent_alias_v1", "reverie_question", "reverie_question_threads", "orion_want_v1",
         "orion_project_v1", "orion_project_v2", "rhythm_clock_measure_v1")
MIGRATIONS = ("exploration_v1", "scout_look_v1", "prime_agenda_v1")
GRANTS = ("grant_orion_readonly_scouts", "grant_orion_readonly_exploration", "grant_orion_readonly_prime_agenda",
          "grant_orion_durable_runs_prime_agenda")

ENV = {
    "ORION_BUS_URL": BUS, "ORION_BUS_ENABLED": "true", "ORION_BUS_ENFORCE_CATALOG": "true", "NODE_NAME": "test",
    "POSTGRES_URI": "postgresql://unused", "EXPLORER_LOOK_STEPS": "3", "EXPLORER_DB_SECONDS_PER_DAY": "86400", "EXPLORER_CANDIDATES_ENABLED": "false",
    "CHANNEL_EXEC_REQUEST": EXEC_CHANNEL, "EXEC_LANE": "background", "COMMISSION_LOOK_MIND_URL": MIND,
    "PRIME_EXPLORER_URL": EXPLORER, "PRIME_DURABLE_RUNS_URL": DURABLE, "PRIME_HUB_URL": "http://hub.test", "PRIME_PREDICTION_URL": "http://prediction.test",
    "PRIME_PRESENCE_ENABLED": "true", "PRIME_HUNGER_NEEDS_ENABLED": "true", "PRIME_TICK_SEC": "15", "ORION_PHYSIOLOGY_BID_URL": f"{DURABLE}/physiology/bid",
}

# --- the records the explorers read. One link joins two of them, or a record and what it is about.
WALK, HEAT, TALK = "embodied_action:walk", "prior:heat", "chat_turn:talk"
FANS, NIGHT = "prior:fans", "prior:night"
RUNS = [f"curiosity_run:run{n}" for n in (4, 5, 6, 7)]
OLD = "office_session:old"          # joined to nothing: the organ look that is due goes there
LINKS = [(WALK, HEAT), (TALK, HEAT), (TALK, FANS), (RUNS[0], FANS), (RUNS[1], FANS), (WALK, NIGHT), (RUNS[2], NIGHT), (RUNS[3], NIGHT)]


# --- four services in one process ------------------------------------------------------------------------------------------------


def _apps() -> list[str]:
    return [m for m in sys.modules if m == "app" or m.startswith("app.")]


def load(service: str, *names: str) -> SimpleNamespace:
    """Import these modules of a service's ``app``. The last service loaded keeps the name: cortex-exec imports parts of itself while it runs."""
    root = str(REPO / "services" / service)
    for m in _apps():
        del sys.modules[m]
    sys.path.insert(0, root)
    try:
        return SimpleNamespace(**{n: importlib.import_module(f"app.{n}") for n in names})
    finally:
        sys.path.remove(root)


@pytest.fixture
def services():
    from orion.core.verbs.registry import registry

    before, env = {m: sys.modules[m] for m in _apps()}, pytest.MonkeyPatch()
    env.setattr(registry, "_verbs", {})        # cortex-exec may have been imported before, by a test in the same process
    for k, v in ENV.items():
        env.setenv(k, v)
    try:
        importlib.import_module("spacy")
    except ImportError:     # cortex-exec imports it at the top of a module this test does not use
        env.setitem(sys.modules, "spacy", types.SimpleNamespace(load=lambda name: None))
        env.setitem(sys.modules, "spacy.language", types.SimpleNamespace(Language=object))
    try:
        yield SimpleNamespace(
            explorer=load("orion-explorer", "main", "settings"), mind=load("orion-mind", "main", "prime_loop", "process_reads", "settings"),
            durable=load("orion-durable-runs", "main", "experience_graph", "prime_agenda", "temporal_self_chronicle", "temporal_self_sources",
                         "temporal_self_store"),
            cortex=load("orion-cortex-exec", "main"))
    finally:
        for m in _apps():
            del sys.modules[m]
        sys.modules.update(before)
        env.undo()


class Net:
    """``urlopen`` for every service: the request goes to the other service's app in this process. A host that is not here refuses."""

    def __init__(self, loop, apps) -> None:
        self.loop, self.apps, self.calls = loop, apps, []

    def __call__(self, req, data=None, timeout=10, **_):
        import httpx

        req = req if isinstance(req, urllib.request.Request) else urllib.request.Request(req, data=data)
        url, method = req.full_url, req.get_method()
        at = urllib.parse.urlsplit(url)
        self.calls.append((method, f"{at.scheme}://{at.netloc}{at.path}"))
        if at.path.startswith("/physiology/bid"):
            want = {} if at.path.endswith("/release") else json.loads(req.data)
            return _Answer(200, json.dumps({"released": 1} if not want else _funded(want)).encode())
        app = self.apps.get(f"{at.scheme}://{at.netloc}")
        if app is None:
            raise urllib.error.URLError(f"{at.netloc} is not in this test")

        async def ask():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False)) as client:
                return await client.request(method, url, content=req.data, headers=dict(req.header_items()))
        got = asyncio.run_coroutine_threadsafe(ask(), self.loop).result(timeout)
        if got.status_code >= 400:
            raise urllib.error.HTTPError(url, got.status_code, got.text[:200], {}, io.BytesIO(got.content))
        return _Answer(got.status_code, got.content)


class _Answer(io.BytesIO):
    def __init__(self, status: int, body: bytes) -> None:
        super().__init__(body)
        self.status = status


def _funded(want: dict) -> dict:
    return {**{k: want[k] for k in ("want_id", "family", "producer", "verb", "tier")}, "want": want, "decision_id": want["want_id"] + "@now", "outcome": "funded",
            "reason": "net_positive", "decided_at": datetime.now(timezone.utc).isoformat()}


class Model:
    """It is asked as the real one is, and answers with ``answer``."""

    def __init__(self) -> None:
        self.calls, self.answer = [], lambda: {"reading": "quiet", "concerns": {}}

    def request_json(self, **kw):
        self.calls.append(kw)
        return self.answer(), None, {}


# --- the database ---------------------------------------------------------------------------------------------------------------------


def _in(name: str, **login) -> str:
    from psycopg.conninfo import make_conninfo

    return make_conninfo(DSN, dbname=name, **login)


def _psql(dsn: str, sql: str) -> None:
    got = subprocess.run(["psql", dsn, "-v", "ON_ERROR_STOP=1", "-q"], input=sql, capture_output=True, text=True)
    assert got.returncode == 0, got.stderr


@pytest.fixture
def databases():
    """Two new databases, the second still to be copied from the first. The roles and grants are the files that go live."""
    import psycopg

    assert shutil.which("psql"), "psql is needed: the role file is written for it"
    name = f"prime_loop_test_{uuid4().hex[:8]}"
    made = [name, name + "_copy"]
    sys.path.insert(0, str(REPO / "services/orion-durable-runs/evals"))
    try:
        import temporal_self_fixture_db as fdb
    finally:
        sys.path.pop(0)
    with psycopg.connect(DSN, autocommit=True) as admin, psycopg.connect(_in("postgres"), autocommit=True) as turn:
        assert "test" in admin.info.dbname, "refused: this server may hold something"
        # Roles belong to the whole server, and Postgres refuses two changes of one role at once: copies of this test take turns here.
        turn.execute("SELECT pg_advisory_lock(hashtext('prime_loop_test_roles'))")
        admin.execute(f'CREATE DATABASE "{made[0]}"')
        try:
            with psycopg.connect(_in(made[0]), autocommit=True) as conn:
                for role in ("orion_readonly", "orion_durable_runs", "orion_prediction"):
                    conn.execute(f"DO $$ BEGIN CREATE ROLE {role} NOLOGIN; EXCEPTION WHEN duplicate_object THEN NULL; END $$")

                def apply(names):
                    for name in names:
                        _psql(_in(made[0]), (REPO / f"services/orion-sql-db/manual_migration_{name}.sql").read_text())

                async def fixture():
                    async with await psycopg.AsyncConnection.connect(_in(made[0]), autocommit=True) as c:
                        await fdb.create_schema(c)
                apply(OLDER)
                asyncio.run(fixture())
                # orion-sql-writer makes this one at boot (app/models/orion_energy_attribution_hourly.py): the columns the explorers read.
                conn.execute("CREATE TABLE orion_energy_attribution_hourly (host text, hour_start timestamptz, rest_wh float8, above_rest_wh float8)")
                # The acts ledger is orion-sql-writer's too: the fixture leaves out two columns that the explorers read.
                conn.execute("ALTER TABLE grammar_acts ADD COLUMN goal_ref text, ADD COLUMN parent_act_id text")
                # What the two roles have today. What this stage adds for them comes from its own files, below.
                conn.execute("GRANT USAGE ON SCHEMA public TO orion_readonly, orion_durable_runs")
                conn.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO orion_readonly")
                conn.execute("GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO orion_durable_runs")
                apply(MIGRATIONS)
                verifier = subprocess.run([sys.executable, str(REPO / "scripts/pg_scram_verifier.py")], input=EXPLORER_PASSWORD, capture_output=True,
                                          text=True, check=True).stdout.strip()
                role = (REPO / "scripts/sql/2026-12-16_create_role_orion_explorer.sql").read_text()
                _psql(_in(made[0]), f"\\set pw {verifier}\n" + role.replace("DATABASE conjourney", f'DATABASE "{made[0]}"'))
                for name in GRANTS:
                    _psql(_in(made[0]), (REPO / f"scripts/sql/2026-12-16_{name}.sql").read_text())
                _records(conn)
            turn.execute("SELECT pg_advisory_unlock_all()")
            yield made
        finally:
            for name in reversed(made):
                admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def _records(conn) -> None:
    now = datetime.now(timezone.utc)
    refs = [WALK, TALK, *RUNS]
    for n, ref in enumerate([OLD, *refs]):
        at = now - (timedelta(days=20) if ref == OLD else timedelta(minutes=5) if ref == TALK else timedelta(days=6, hours=-5 * n))
        conn.execute("INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, label) VALUES (%s, %s, %s, %s, %s)",
                     (ref, at.date().isoformat(), at, ref.split(":")[0], f"the record {ref}"))
    for a, b in LINKS:
        conn.execute("INSERT INTO experience_edge (from_ref, to_ref, kind, weight, evidence_ref, written_by, origin, observed_at)"
                     " VALUES (%s, %s, 'about', 1, %s, 'curiosity', 'earned', %s)", (a, b, f"row:{a}", now - timedelta(days=3)))
    # The newest turn is what Orion holds now.
    conn.execute("INSERT INTO chat_history_log (id, source, prompt, created_at) VALUES ('talk', 'hub_orion', 'is it warm in there?', %s)",
                 ((now - timedelta(minutes=5)).replace(tzinfo=None),))


@asynccontextmanager
async def pool_as(dsn: str, **kw):
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    async with AsyncConnectionPool(dsn, min_size=1, max_size=4, open=False, kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row, **kw}) as pool:
        yield pool


async def rows(pool, sql: str, **args) -> list[dict]:
    async with pool.connection() as conn:
        return await (await conn.execute(sql, args)).fetchall()


# --- the loop -----------------------------------------------------------------------------------------------------------------------------


class Loop:
    """The services, started by hand, so that each step can be asked what it stored."""

    def __init__(self, services, bus, redis, net: Net, db: str) -> None:
        self.sv, self.bus, self.redis, self.net, self.db, self.model, self.acts, self.supports_before = services, bus, redis, net, db, Model(), [], 0

    async def calm(self) -> None:
        from orion.schemas.regulation import ArousalReadingV1, RegulationStateV1

        now = datetime.now(timezone.utc)
        calm = RegulationStateV1(generated_at=now, arousal=ArousalReadingV1(arousal_level="idle", since=now, observed_at=now))
        await self.redis.set("orion:regulation:latest", calm.model_dump_json())

    def explorer(self, pool, agenda=None):
        """As its lifespan builds it: its own login, orion_readonly for every read, presence and the agenda from Redis."""
        import random

        main = self.sv.explorer.main
        s = self.sv.explorer.settings.get_settings()
        made = main.build(s, pool, main.Presence(self.redis), agenda or main.Agenda(self.redis))
        made.tell, made.rng = main.teller(s, self.bus), random.Random(0)
        return made

    async def prime(self):
        from orion.prime.state import PrimeStateV1

        mind = self.sv.mind
        s = mind.settings.settings.model_copy(update={"PRIME_ATTENTION_SCHEMA_PG_DSN": self.db})
        # It has thought before, so "first wake" is not what starts a thought here.
        before = PrimeStateV1(last_thought_at=datetime.now(timezone.utc) - timedelta(hours=1), seen_binding=[])
        await self.redis.set(mind.prime_loop.STATE_KEY, before.model_dump_json())
        rt = mind.prime_loop.PrimeRuntime(settings=s, bus=self.bus, llm=self.model)
        mind.main.prime_runtime = rt
        await rt.load()
        return rt

    async def tick(self) -> None:
        await self.calm()
        await self.sv.mind.main.prime_runtime.tick()

    @asynccontextmanager
    async def pools(self, db: str):
        """(the explorers, the database as its owner, as orion-durable-runs). Each service reads and writes with the login it has live."""
        durable = self.sv.durable
        async with pool_as(_in(db, **EXPLORER_LOGIN)) as explorers, pool_as(_in(db)) as owner, \
                pool_as(_in(db), options="-c role=orion_durable_runs") as runs:
            self.sv.explorer.main.coordinator = self.explorer(explorers)
            durable.main.experience_graph = durable.experience_graph.ExperienceGraphLoop(runs, lambda: self.bus.redis)
            yield self.sv.explorer.main.coordinator, owner, runs

    def cortex_calls(self) -> int:
        return sum(call == ("POST", f"{MIND}/agenda/looks") for call in self.net.calls)

    def chronicle(self, pool):
        from orion.temporal_self.arcs import ReducerConfig

        durable, tz = self.sv.durable, "America/Denver"

        async def run() -> None:
            now = datetime.now(timezone.utc) + timedelta(minutes=10)    # it reads 5 minutes behind
            made = durable.temporal_self_chronicle.Chronicler(
                store=durable.temporal_self_store.ChronicleStore(pool), reader=durable.temporal_self_sources.SourceReader(pool, tz), now=lambda: now,
                cfg=durable.temporal_self_chronicle.ChronicleConfig(reducer=ReducerConfig(tz_name=tz), read_lag_sec=300.0, backfill_days=1))
            while made.watermark is None or made.watermark < now - timedelta(minutes=5):
                assert (error := (await made.step())["error"]) is None, f"j: the chronicle stopped: {error}"
        return run

    async def saved(self):
        from orion.schemas.agenda import PRIME_AGENDA_KEY, PrimeAgendaV1

        return PrimeAgendaV1.model_validate_json(await self.redis.get(PRIME_AGENDA_KEY))

    async def hear_acts(self) -> None:
        async with self.bus.subscribe("orion:grammar:event") as sub:
            async for msg in self.bus.iter_messages(sub):
                said = self.bus.codec.decode(msg["data"]).envelope
                if said is not None and said.payload.get("act"):
                    self.acts.append((said.payload["event_kind"], {**said.payload["act"], "heard_at": datetime.now(timezone.utc)}))


async def until(what, why: str, sec: float = 30.0) -> None:
    """Wait for ``what``. The limit is far above what it takes, so that a slow machine is not told as a fault: at 5 s, a process that
    was frozen for 4 s at a time failed here before the services were up (PR #5927). What never comes still fails."""
    end = asyncio.get_running_loop().time() + sec
    while not await what():
        assert asyncio.get_running_loop().time() < end, why
        await asyncio.sleep(0.02)


async def explore(c, done, why: str, passes: int = 25) -> None:
    for _ in range(passes):
        if await done():
            return
        await c.one_pass()
        await c.settle()
    raise AssertionError(f"{why} (health: {c.health()})")


def steps(work: dict) -> list[str]:
    return [s["ref"] for s in work["steps_json"]]


async def look_asked(pool, request_id: str) -> Optional[dict]:
    got = await rows(pool, "SELECT w.*, c.started_by_prime FROM exploration_work w JOIN work_chain c USING (chain_id)"
                           " WHERE w.asked_by = %(by)s AND w.parent_id IS NULL", by=f"prime_request:{request_id}")
    return got[0] if got else None


@pytest.fixture
def wires(services, monkeypatch):
    """Redis and HTTP between the services. Nothing in this test can reach anything else."""
    import fakeredis
    import redis.asyncio

    server = fakeredis.FakeServer()
    monkeypatch.setattr(redis.asyncio, "from_url",
                        lambda url, **kw: fakeredis.FakeAsyncRedis(server=server, decode_responses=kw.get("decode_responses", False)))

    def wire(loop):
        net = Net(loop, {EXPLORER: services.explorer.main.app, MIND: services.mind.main.app, DURABLE: services.durable.main.app})
        monkeypatch.setattr(urllib.request, "urlopen", net)
        return net
    return wire


def test_what_prime_answers_changes_where_the_next_look_goes(services, databases, wires):
    asyncio.run(_closed_loop(services, databases, wires))


async def _closed_loop(sv, dbs, wires) -> None:
    import redis.asyncio as aioredis

    from orion.core.bus.async_service import OrionBusAsync

    net = wires(asyncio.get_running_loop())
    bus, redis = OrionBusAsync(BUS), aioredis.from_url(BUS, decode_responses=True)
    await bus.connect()
    lp = Loop(sv, bus, redis, net, _in(dbs[0]))
    prime = await lp.prime()
    svc = sv.cortex.main.svc
    heard = [asyncio.create_task(prime._listen_findings()), asyncio.create_task(lp.hear_acts())]
    await svc.start_background()

    async def listening() -> bool:
        return all(n for _, n in await bus.redis.pubsub_numsub(EXEC_CHANNEL, "orion:exploration:finding", "orion:grammar:event"))
    try:
        await until(listening, "nobody listens on the bus")
        async with lp.pools(dbs[0]) as (explorers, owner, _):
            await _found_and_answered(lp, prime, explorers, owner)
        await _copy(dbs)
        async with lp.pools(dbs[0]) as (explorers, owner, durable), pool_as(_in(dbs[1], **EXPLORER_LOGIN)) as copy:
            await _obeyed_and_remembered(lp, prime, explorers, owner, durable, copy)
            await _memories_in_words(lp, owner, _in(dbs[0]))
    finally:
        for task in heard:
            task.cancel()
        await asyncio.gather(*heard, return_exceptions=True)
        await svc.stop()
        await bus.close()


async def _copy(dbs) -> None:
    import psycopg

    async with await psycopg.AsyncConnection.connect(DSN, autocommit=True) as admin:
        await admin.execute(f'CREATE DATABASE "{dbs[1]}" TEMPLATE "{dbs[0]}"')


async def _found_and_answered(lp, prime, explorers, owner) -> None:
    await lp.tick()     # Prime is present, and its agenda is empty
    first = {}

    async def followed() -> bool:
        work = await rows(owner, "SELECT * FROM exploration_work ORDER BY requested_at")
        first.update({w["work_id"]: w for w in work})
        return len(work) > 4 and not any(w["state"] in ("admitted", "running") for w in work)
    await explore(explorers, followed, "a: the explorers did not finish their first looks")

    # a. An explorer finds something.
    found = await rows(owner, "SELECT * FROM exploration_finding ORDER BY found_at")
    assert found and found[0]["things"] == [TALK, HEAT, WALK], "a: the first look found nothing"
    assert first[found[0]["work_id"]]["parent_id"] is None and not (await rows(owner, "SELECT 1 FROM work_chain WHERE started_by_prime"))

    # b. Another look follows it, and finds something of its own.
    follows = [w for w in first.values() if w["asked_by"] == f"finding:{found[0]['finding_id']}" and w["parent_id"] == found[0]["work_id"]]
    assert {w["start_ref"] for w in follows if w["state"] == "done"} == {FANS, NIGHT}, "b: no look followed the finding"
    second = next((f for f in found if f["work_id"] in {w["work_id"] for w in follows}), None)
    assert second is not None, "b: the look that followed found nothing"
    await until(_is(lambda: prime._findings_nudged), "b: orion-mind was not told that findings were stored")

    # d, first half: what Prime will answer when it is asked. It can name only what the frame printed.
    said = {}

    def answer() -> dict:
        section = lp.model.calls[-1]["user_prompt"].split("WHAT YOUR PROCESSES ARE DOING", 1)[1]
        said["thread"] = re.search(r"- thread_id (\S+) \(", section).group(1)
        return {"reading": "the same heat twice", "concerns": {},
                "threads": [{"thread_id": said["thread"], "action": "keep", "avoid_refs": [HEAT], "reason": "the heat is known by now"}],
                "move": {"kind": "commission_look", "start_ref": WALK, "why": "what else belongs to that walk", "thread_id": said["thread"]}}
    lp.model.answer = answer
    await lp.tick()
    agenda = await lp.saved()

    # c. Their findings form one thread, through GET /exploration/findings.
    page = await asyncio.to_thread(lp.sv.mind.prime_loop._get_json, f"{EXPLORER}/exploration/findings?" + urllib.parse.urlencode(
        {"since": (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()}))
    assert {f["finding_id"] for f in page["findings"]} == {f["finding_id"] for f in found}, "c: the route does not give what was stored"
    homes = {i.finding_id: i.thread_id for i in agenda.items if i.kind == "finding"}
    assert len(agenda.threads) == 1 and homes == {f["finding_id"]: agenda.threads[0].thread_id for f in found}, "c: they are not one thread"
    [thread] = agenda.threads

    # d. The thread was ripe and started one thought, with its wake data, on the agenda's list of 8 and not on hunger's 24.
    assert len(lp.model.calls) == 1 and thread.support_count >= 2, "d: the thread did not start a thought"
    state = json.loads(await lp.redis.get(lp.sv.mind.prime_loop.STATE_KEY))
    assert (len(state.get("agenda_thoughts_at", [])), state.get("needs", {}).get("thoughts_at", [])) == (1, []), "d: the thought is on the wrong list"

    async def closed() -> bool:
        return any(kind == "act_closed" and act["verb"] == "infer" for kind, act in lp.acts)
    await until(closed, "d: the thought's act was never closed")
    note = next(act["outcome"]["note"] for kind, act in lp.acts if kind == "act_closed" and act["verb"] == "infer")
    wake = split_wake(note)[1]
    assert (wake["wake_road"], wake["wake_reason"], wake["wake_ref"]) == ("agenda", "thread:support", f"thread:{thread.thread_id}"), \
        f"d: the thought does not say what woke it: {wake}"

    # e. The frame showed the thread.
    section = lp.model.calls[0]["user_prompt"].split("WHAT YOUR PROCESSES ARE DOING", 1)[1]
    assert re.search(rf"- thread_id {thread.thread_id} \(ready for you.*it started this thought", section), "e: the frame does not show the thread"
    newest = next(i for i in agenda.items if i.finding_id == found[-1]["finding_id"])
    told = next((x for x in section.splitlines() if f"item_id {newest.item_id}: " in x), None)
    assert told is not None, "e: its newest finding is not in the frame"
    assert named_in(newest.label) and not any(r in told for r in named_in(newest.label)), f"e: the finding is told in bare ids: {told}"

    # f. Prime's answer is on the agenda: the thread kept, one thing to avoid, one look asked for.
    kept = {i.item_id for i in agenda.items if i.outcome == "kept"}
    assert thread.state == "taken_up" and thread.kept_at and kept == {i.item_id for i in agenda.items if i.item_id in section}, \
        f"f: the thread was not kept ({prime.state.recent_outcomes})"
    assert [(k.start_ref, k.thread_id, k.state) for k in agenda.looks] == [(WALK, thread.thread_id, "asked")], \
        f"f: the look was not asked for ({prime.state.recent_outcomes})"
    assert [(d.by, d.avoid_refs) for d in agenda.directions] == [("prime", [HEAT])], "f: what to avoid was not stored"
    assert f"prime_request:{agenda.looks[0].request_id}" in agenda.directions[0].applies_to, "f: what to avoid does not reach the look"
    lp.supports_before = thread.support_count


async def _obeyed_and_remembered(lp, prime, explorers, owner, durable, copy) -> None:
    look = (await lp.saved()).looks[0]
    recorder = lp.sv.durable.prime_agenda.AgendaRecorder(durable, lambda: lp.bus.redis)
    await recorder.look()       # once now and once at the end, so that a change of an item is stored as well as the item

    async def ended(pool) -> bool:
        work = await look_asked(pool, look.request_id)
        return work is not None and work["state"] in ("done", "failed", "stopped", "refused")

    # h, the control: the same look, the same records, the same past. Only what Prime said to avoid is not there.
    agenda = await lp.saved()
    silent = agenda.model_copy(update={"directions": []}).model_dump_json()

    async def without_the_answer():
        return silent, None
    other = lp.explorer(copy, without_the_answer)
    other.tell = None
    await explore(other, lambda: ended(copy), "h: the control run did not end")
    control = await look_asked(copy, look.request_id)

    # g. The verb ran, and the look was admitted as Prime's, before anything else in line.
    assert lp.cortex_calls() == 1, "g: the verb did not bring the look to orion-mind"
    await explorers.one_pass()
    await explorers.settle()
    work = await look_asked(owner, look.request_id)
    assert work is not None and work["state"] == "done" and work["started_by_prime"], f"g: the look was not taken as Prime's ({explorers.health()})"
    # h. It went another way than the same look without the answer.
    assert control["start_ref"] == work["start_ref"] == WALK and steps(control)[:2] == [WALK, HEAT], f"h: the control run went {steps(control)}"
    assert HEAT not in steps(work) and steps(work)[:2] == [WALK, NIGHT], f"h: the answer changed nothing: {steps(work)}"

    # g, the rest: what it found carries the request_id.
    mine = await rows(owner, "SELECT * FROM exploration_finding WHERE work_id = %(w)s", w=work["work_id"])
    page = await asyncio.to_thread(lp.sv.mind.prime_loop._get_json, f"{EXPLORER}/exploration/findings?" + urllib.parse.urlencode(
        {"since": (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()}))
    asked = {f["finding_id"]: f["request_id"] for f in page["findings"] if f["request_id"]}
    assert mine and asked == {f["finding_id"]: look.request_id for f in mine}, "g: its finding does not carry the request_id"

    # i. Its finding came back as the answer, on the same thread, and supports nothing: Prime started it.
    await until(_is(lambda: prime._findings_nudged), "i: orion-mind was not told about the finding")
    await lp.tick()
    agenda = await lp.saved()
    [thread] = agenda.threads
    [back] = [i for i in agenda.items if i.kind == "finding" and i.request_id == look.request_id]
    [support] = [s for s in thread.supports if s.finding_id == back.finding_id]
    assert back.finding_id == mine[0]["finding_id"] and back.thread_id == thread.thread_id, "i: the finding did not come back"
    assert (support.no_support, thread.support_count) == ("started_by_prime", lp.supports_before), "i: what Prime started supported itself"
    [asked_for] = agenda.looks
    assert (asked_for.state, asked_for.work_id) == ("done", work["work_id"]), "i: the look is not known to be over"
    assert len(lp.model.calls) == 1, "i: the answer to its own look woke Prime"

    # j. The recorder stores each item, and the chronicle makes one episode of each finding.
    await recorder.look()
    stored = {r["item_id"]: r for r in await rows(owner, "SELECT * FROM prime_agenda_item")}
    assert {i.item_id: (i.rev, i.state) for i in agenda.items} == {k: (r["rev"], r["state"]) for k, r in stored.items()}, \
        f"j: the items were not stored ({recorder.health()})"
    await _ledger(lp, owner)
    chronicle = lp.chronicle(durable)
    for _ in range(2):      # a second one, that starts from nothing, adds none
        await chronicle()
        episodes = await rows(owner, "SELECT event_id, label FROM temporal_self_event WHERE source_kind = 'exploration_finding' ORDER BY 1")
        assert [e["event_id"] for e in episodes] == sorted(f"exploration_finding:{i.finding_id}" for i in agenda.items if i.kind == "finding"), \
            "j: not one episode for each finding"
    assert {e["label"] for e in episodes} == {i.label for i in agenda.items if i.kind == "finding"}
    # The daily limit can be recounted from the stored thought.
    [thought] = await rows(owner, "SELECT payload_json FROM temporal_self_event WHERE source_kind = 'prime_thought'")
    assert thought["payload_json"]["wake_road"] == "agenda", "j: the stored thought does not say that the agenda woke it"


async def _memories_in_words(lp, owner, dsn: str) -> None:
    """The two reads that put a memory in words: Prime's frame, and the Hub's and dig's. One that Orion no longer holds says so."""
    told = {}
    async with owner.connection() as conn:
        for status in ("active", "rejected", "superseded"):
            ref = f"memory_episode:{uuid4()}"
            await conn.execute("INSERT INTO episode_memory (memory_id, purpose, voice, channel, statement, stakes, confirmation_state, strength, last_reinforced_at, status)"
                               " VALUES (%s, 'happened', 'orion_thought', 'test', 'the dock was moved', 'low', 'none', 1, now(), %s)", (ref.split(":")[1], status))
            told[ref] = {"active": "", "rejected": "(rejected) ", "superseded": "(replaced) "}[status] + "the dock was moved"
        # The chronicle's own label of the same memory does not win.
        await conn.execute("INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, label) VALUES (%s, '2026-12-17', now(), 'memory', 'its older label')",
                           (next(iter(told)),))
    read = lp.sv.mind.process_reads
    got = await asyncio.to_thread(read.rows, dsn, read.LABELS_SQL, {"refs": list(told)})
    assert {r["ref"]: r["label"] for r in got} == told and len(got) == 3
    assert words_of(await asyncio.to_thread(read.rows, dsn, words_sql(told).replace("%", "%%"), {})) == told


async def _ledger(lp, owner) -> None:
    """orion-sql-writer's part, which is not in this test: the thought's act as a row."""
    [opened] = [a for k, a in lp.acts if k == "act_opened" and a["verb"] == "infer"]
    [closed] = [a for k, a in lp.acts if k == "act_closed" and a["verb"] == "infer"]
    async with owner.connection() as conn:
        await conn.execute("INSERT INTO grammar_acts (act_id, actor, verb, object_ref, opened_at, closed_at, outcome_value, outcome_note)"
                           " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                           (opened["act_id"], opened["actor"], opened["verb"], opened["object_ref"], opened["heard_at"], closed["heard_at"],
                            closed["outcome"]["value"], closed["outcome"]["note"]))


def _is(what):
    async def ask() -> bool:
        return bool(what())
    return ask
