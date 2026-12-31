"""A curiosity run Prime asks for now, against a REAL Postgres and the real curiosity loop (scripts/prime_gate_run_now.py;
docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md, acceptance 7 to 12). Only cortex, notify and orion-durable-runs
are stand-ins. ``ORION_TEST_PG_URI`` must be a throwaway database, as in test_prime_gate_pg.py: tables are dropped.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import pytest_asyncio
from pydantic import ValidationError

from orion.curiosity import focus as cf
from orion.prime import gate as rules
from orion.prime import run_now as now_rules
from orion.schemas.prime_gate import PrimeGateQuestionV1, PrimeGateRequestV1
from scripts.curiosity_investigation import CarriedRunResult
from scripts.prime_gate_run_now import JOINED_SQL
from test_curiosity_carried_question import HOLDS, _carrying_loop, _spent
from test_curiosity_investigation import _CortexBus
from test_prime_gate_pg import OFFLINE, PG, REPO, SQL, World, plain, w as _world  # noqa: F401 -- the fixture it is built on

pytestmark = [pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)"), pytest.mark.asyncio]
Q = "What made the cabinet warmer than the closet?"
WHY = "two records disagree"
GRANT = REPO / "scripts/sql/2026-12-24_grant_orion_readonly_prime_gate.sql"


class Now(World):
    """The gate with the real curiosity loop behind it: at its daily cap, inside its cooldown, kicked off through cortex."""

    def __init__(self, base, loop):
        self.pool, self.notify, self.durable, self.outreach, self.loop = base.pool, base.notify, base.durable, base.outreach, loop
        self.now = datetime.now(timezone.utc)  # curiosity and Postgres use the real clock
        self.new()

    def new(self, **kw):
        return super().new(**{"curiosity_provider": lambda: self.loop, **kw})

    async def wants(self, n=1, *, question=Q, words=None, settle=True, **kw):
        res = await self.gate.ask(PrimeGateRequestV1(**{**dict(
            gate_id=f"act_{n:06d}", act_id=f"act_{n:06d}", what="start", kind="curiosity_now", thought_id=f"thought_{n}", at=self.now, why=WHY,
            to_juniper=words, curiosity=PrimeGateQuestionV1(question=question, why=WHY)), **kw}))
        if settle:
            await self.gate.settle()
        return res

    async def takes_back(self, n=1):
        res = await self.gate.ask(PrimeGateRequestV1(gate_id=f"act_{n:06d}", what="ended", kind="curiosity_now", thought_id=f"thought_{n}",
                                                     let_go=True, reason="I asked another way", at=self.now))
        await self.gate.settle()
        return res

    async def sweeps(self):
        await self.gate.sweep()
        await self.gate.settle()

    @property
    def sent_runs(self):
        return [c[1].payload["context"]["metadata"]["durable_run"]["run_id"] for c in self.loop._bus.rpc_calls]

    async def finishes(self, run_id, text="I looked and it is the fan.", *, status="completed", listen=True, **detail):
        detail = {"finding_text": text, "turn_correlation_id": "turn-9", **detail} if status == "completed" else detail
        self.durable.runs[run_id] = {"run_id": run_id, "status": status}
        async with self.pool.acquire() as conn:
            await conn.execute("INSERT INTO substrate_durable_run_state (entry_id, generated_at, run_id, workflow, status, detail) VALUES "
                               "($1, now(), $2, 'curiosity.investigate', $3, $4)", uuid.uuid4().hex, run_id, status, json.dumps(detail))
            if status == "completed":
                await conn.execute("UPDATE curiosity_focus_request SET status = 'ran', disposition = 'explored' WHERE offered_run_id = $1", run_id)
        if listen:
            await self.gate.on_run_state(SimpleNamespace(workflow="curiosity.investigate", status=status, run_id=run_id, detail={}))
            await self.gate.settle()

    async def focus(self, question=Q):
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM curiosity_focus_request WHERE question = $1", question)
            return dict(row) if row else None

    async def lost_for(self, minutes):
        async with self.pool.acquire() as conn:
            await conn.execute("UPDATE curiosity_focus_request SET created_at = created_at - make_interval(mins => $1), offered_at = "
                               "offered_at - make_interval(mins => $1), expires_at = expires_at - make_interval(mins => $1)", minutes)


@pytest_asyncio.fixture
async def n(_world, monkeypatch):  # noqa: F811
    async with _world.pool.acquire() as conn:
        await conn.execute("DROP TABLE IF EXISTS durable_admission_runs, curiosity_focus_request, substrate_durable_run_state, journal_entries CASCADE")
        for name in ("curiosity_focus_request_v1", "curiosity_focus_request_refused_v1", "curiosity_focus_request_refs_v1", "prime_gate_v2_run_now",
                     "prime_gate_v2_run_now", "prime_gate_v3_found_and_gpu"):
            await conn.execute((SQL / f"manual_migration_{name}.sql").read_text())
        await conn.execute("CREATE TABLE substrate_durable_run_state (entry_id varchar PRIMARY KEY, created_at timestamptz DEFAULT now(), generated_at "
                           "timestamptz, run_id varchar, workflow varchar, status varchar, detail json)")
        await conn.execute("CREATE TABLE durable_admission_runs (run_id text PRIMARY KEY)")
        await conn.execute("CREATE TABLE journal_entries (entry_id varchar PRIMARY KEY, body text, source_ref varchar)")
    loop, _table, _fake = _carrying_loop(monkeypatch, bus=_CortexBus())
    loop.kickoff_via_cortex = loop.durable_admission_enabled = True
    names = type(loop).tick.__globals__
    for name, real in inspect.getmembers(cf, inspect.iscoroutinefunction):
        if name in names and next(iter(inspect.signature(real).parameters), "") == "pool":
            monkeypatch.setitem(names, name, (lambda f: lambda _p, *a, **k: f(_world.pool, *a, **k))(real))
    return Now(_world, loop)


# --- it starts ------------------------------------------------------------------------------------------------------------

async def test_a_free_moment_starts_one_run_past_curiositys_own_cap_with_one_record_and_one_email(n):
    before = _spent(n.loop)[1]
    got = await n.wants(words={"subject": "the cabinet", "text": "I want to know today."})
    assert got.status == "stored" and got.state == "waiting" and got.to_juniper_chars == len("I want to know today.")
    row, [run_id], focus = await n.row("act_000001"), n.sent_runs, await n.focus()
    assert (row["state"], row["run_id"], row["kind"], row["question"]) == ("starting", run_id, "curiosity_now", Q)
    assert row["focus_id"] == focus["focus_id"] and focus["offered_run_id"] == run_id and row["started_at"] and row["ended_at"] is None
    assert _spent(n.loop)[1] == str(int(before) + 1)
    [mail] = n.notify.got
    assert mail.title == "Orion (queued): the cabinet" and f"> {Q}" in mail.body_text
    assert "a curiosity run" in mail.body_text and "/prime/gate/act_000001" in mail.body_text
    await n.sweeps()
    assert len(n.sent_runs) == 1 and len(n.notify.got) == 1


async def test_the_answer_does_not_wait_for_curiosity(n, monkeypatch):
    go = asyncio.Event()
    real = n.loop.tick

    async def slow(**kw):
        await go.wait()
        return await real(**kw)

    monkeypatch.setattr(n.loop, "tick", slow)
    got = await asyncio.wait_for(n.wants(settle=False), 5)
    assert got.status == "stored" and n.notify.got == []
    go.set()
    await n.gate.settle()
    assert (await n.row("act_000001"))["state"] == "starting"


async def test_the_same_ask_twice_at_once_is_one_run_and_one_email(n):
    await asyncio.gather(*(n.wants() for _ in range(4)))
    await n.wants()
    assert len(n.sent_runs) == 1 and len(n.notify.got) == 1


async def test_only_pacing_is_skipped(n, monkeypatch):
    seen = []
    real = n.loop.tick

    async def tick(**kw):
        seen.append(kw)
        return await real(**kw)

    monkeypatch.setattr(n.loop, "tick", tick)
    await n.wants()
    [kw] = seen
    assert kw["skip"] == {"cooldown", "daily_cap"} and set(kw) == {"carry", "skip", "claimed"} and kw["carry"].correlation_id == "prime:thought_1"


# --- the body decides -----------------------------------------------------------------------------------------------------

def _free(loop):
    loop.enabled, loop.rest_drive_reader, loop.arousal_reader, loop.energy_stakes_enabled = True, None, None, False
    loop.window_start_hour = loop.window_end_hour = -1


@pytest.mark.parametrize("hold", HOLDS)
async def test_each_hold_makes_it_wait_and_is_told_in_plain_words_with_the_cap_already_reached(n, hold, monkeypatch):
    real = HOLDS[hold]
    if hold == "host_resting":  # its helper runs a loop of its own
        async def resting(_get):
            return {"circe"}
        monkeypatch.setattr(n.loop._rest, "refresh", resting)
    else:
        real(n.loop)
    before = _spent(n.loop)
    await n.wants()
    row = await n.row("act_000001")
    words = now_rules.hold_words(hold)
    assert (row["state"], row["reason"], row["run_id"], row["started_at"]) == ("waiting", words, None, None)
    assert hold not in words and n.sent_runs == [] and await n.focus() is None and _spent(n.loop) == before
    [mail] = n.notify.got
    assert mail.title.startswith("Orion (waiting") and words in mail.body_text
    await n.sweeps()
    assert len(n.notify.got) == 1, "the same wait is told once"
    if hold in ("outside_window", "rest_drive_cooldown", "arousal_engaged_cooldown", "held_off:energy_stakes"):
        _free(n.loop)
        await n.sweeps()
        assert len(n.sent_runs) == 1 and [m.title.split(":")[0] for m in n.notify.got][1] == "Orion (queued)"


async def test_a_run_going_on_in_hub_holds_it(n):
    await n.loop._run_lock.acquire()
    await n.wants()
    assert (await n.row("act_000001"))["reason"] == now_rules.hold_words("already_running")
    n.loop._run_lock.release()


async def test_the_third_one_waits_and_starts_the_next_denver_day_even_with_curiosity_free(n):
    n.now = rules.day_start(n.now) + timedelta(hours=10)
    for i in (1, 2, 3):
        await n.wants(i, question=f"{Q} ({i})")
    third = await n.row("act_000003")
    assert len(n.sent_runs) == 2 and (third["state"], third["reason"]) == ("waiting", "2 of 2 curiosity runs used today")
    view = await n.gate.run_now.view()
    assert (view.enabled, view.per_day, view.started_today) == (True, 2, 2) and {a.gate_id: a.reason for a in view.asks}["act_000003"] == third["reason"]
    n.now += timedelta(hours=13, minutes=50)   # 23:50
    await n.sweeps()
    assert len(n.sent_runs) == 2
    n.now += timedelta(minutes=20)
    await n.sweeps()
    assert len(n.sent_runs) == 3 and (await n.row("act_000003"))["state"] == "starting"


async def test_three_at_once_do_not_pass_the_count(n, monkeypatch):
    started = []

    async def tick(*, carry, skip, claimed):   # curiosity's own lock would hide a missing one here
        await asyncio.sleep(0.05)
        started.append(carry.question)
        return CarriedRunResult(state="started", run_id=f"run{len(started)}")

    monkeypatch.setattr(n.loop, "tick", tick)
    await asyncio.gather(*(n.wants(i, question=f"{Q} ({i})") for i in (1, 2, 3)))
    assert len(started) == 2


async def test_a_wait_ends_after_two_days_and_says_it_never_started(n):
    HOLDS["rest_drive_cooldown"](n.loop)
    await n.wants()
    n.now += timedelta(hours=47)
    await n.sweeps()
    assert (await n.row("act_000001"))["state"] == "waiting"
    n.now += timedelta(hours=2)
    await n.sweeps()
    row = await n.row("act_000001")
    assert row["state"] == "did_not_work" and row["reason"] == "it never started: " + now_rules.hold_words("rest_drive_cooldown")
    assert n.sent_runs == [] and "did not work" in n.notify.got[-1].title


# --- a waiting question ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("origin", ["juniper", "self"])
async def test_a_question_that_waits_is_left_whole_where_it_is(n, origin):
    waiting = (await cf.queue_focus(n.pool, question="What is the closet doing at night?", why="asked", origin=origin, chat_correlation_id="chat-1")).focus
    before = await n.focus(waiting.question)
    await n.wants()
    [(_, envelope, _reply)] = n.loop._bus.rpc_calls
    sent = json.dumps(envelope.payload, default=str)
    assert Q in sent and waiting.question not in sent
    assert await n.focus(waiting.question) == before and before["status"] == "pending"
    mail = n.notify.got[0]
    assert waiting.question not in mail.body_text


# --- a run with no receipt ------------------------------------------------------------------------------------------------

async def test_with_no_receipt_it_is_said_to_be_maybe_running_and_is_never_started_twice(n):
    n.loop._bus.raise_on_rpc = True
    await n.wants()
    row, [run_id] = await n.row("act_000001"), n.sent_runs
    assert (row["state"], row["run_id"], row["started_at"]) == ("starting", run_id, None)
    [mail] = n.notify.got
    text = plain(mail)
    assert "may already be on its way" in text and "did not start" not in text and "order is sent again" not in text
    assert (await n.gate.run_now.view()).started_today == 1, "it may be running, so it counts"
    n.loop._bus.raise_on_rpc = False
    await n.sweeps()
    assert len(n.sent_runs) == 1 and (await n.row("act_000001"))["run_id"] == run_id
    n.durable.runs[run_id] = {"run_id": run_id, "status": "running"}
    await n.sweeps()
    row = await n.row("act_000001")
    assert row["started_at"] is not None and row["state"] == "starting" and len(n.sent_runs) == 1 and len(n.notify.got) == 1


async def test_a_run_that_surely_never_arrived_is_started_again(n):
    n.loop._bus.raise_on_rpc = True
    await n.wants()
    n.loop._bus.raise_on_rpc = False
    await n.lost_for(11)
    await n.sweeps()
    row = await n.row("act_000001")
    assert len(n.sent_runs) == 2 and row["run_id"] == n.sent_runs[1] == (await n.focus())["offered_run_id"] and row["started_at"]


def _titles(n):
    return [m.title.split(":")[0] for m in n.notify.got]


async def _lost_again(n):
    await n.lost_for(11)
    n.now += timedelta(minutes=11)
    await n.sweeps()


async def test_a_run_that_keeps_getting_lost_ends_after_two_days_and_costs_no_daily_run(n):
    before = _spent(n.loop)[1]
    n.loop._bus.raise_on_rpc = True
    await n.wants()
    for _ in range(3):
        await _lost_again(n)
    assert len(n.sent_runs) == 4 and _spent(n.loop)[1] == str(int(before) + 1), "only the last one may still be on its way"
    assert _titles(n) == ["Orion (queued)"], "a try with no receipt is told once"
    for _ in range(2):
        n.now += timedelta(hours=23)
        await _lost_again(n)
    assert len(n.sent_runs) == 6
    n.now += timedelta(hours=1, minutes=30)   # an hour and a half after that try, and two days after the thought
    await _lost_again(n)
    row = await n.row("act_000001")
    assert row["state"] == "lost" and "no record of it" in row["reason"] and len(n.sent_runs) == 6
    assert _titles(n) == ["Orion (queued)", "Orion (lost track)"]


async def test_the_regular_tick_gives_a_lost_runs_day_back_once(n):
    before = _spent(n.loop)[1]
    n.loop._bus.raise_on_rpc = True
    await n.wants()
    assert _spent(n.loop)[1] == str(int(before) + 1)
    await n.lost_for(11)
    for _ in range(2):
        await n.loop.tick()
        assert _spent(n.loop)[1] == before


async def test_after_a_lost_run_she_hears_that_it_waits_and_then_that_it_starts_and_each_once(n):
    n.loop._bus.raise_on_rpc = True
    await n.wants()
    n.loop._bus.raise_on_rpc = False
    HOLDS["rest_drive_cooldown"](n.loop)
    for _ in range(2):
        await _lost_again(n)
    assert _titles(n) == ["Orion (queued)", "Orion (waiting)"]
    text = plain(n.notify.got[1])
    assert "never arrived" in text and now_rules.hold_words("rest_drive_cooldown") in text
    _free(n.loop)
    for _ in range(2):
        n.now += timedelta(minutes=5)
        await n.sweeps()
    assert _titles(n) == ["Orion (queued)", "Orion (waiting)", "Orion (queued)"]
    assert "accepted" in plain(n.notify.got[2]) and (await n.row("act_000001"))["started_at"]


async def test_a_wait_told_before_a_lost_run_is_told_again_after_it(n):
    HOLDS["rest_drive_cooldown"](n.loop)
    await n.wants()
    _free(n.loop)
    n.loop._bus.raise_on_rpc = True
    n.now += timedelta(minutes=5)
    await n.sweeps()
    HOLDS["rest_drive_cooldown"](n.loop)
    for _ in range(3):
        await _lost_again(n)
    assert _titles(n) == ["Orion (waiting)", "Orion (queued)", "Orion (waiting)"]


async def test_a_start_that_was_never_sent_is_not_sent_after_the_wait_that_followed_it(n):
    n.loop._bus.raise_on_rpc, n.notify.say = True, OFFLINE
    await n.wants()
    HOLDS["rest_drive_cooldown"](n.loop)
    n.notify.got.clear()
    n.notify.say = "sent"
    await n.lost_for(11)
    n.now += timedelta(minutes=11)
    await n.gate.run_now.attempt("act_000001")
    n.now += timedelta(hours=2)
    await n.sweeps()
    assert _titles(n) == ["Orion (waiting)"]


async def test_a_run_lost_and_started_again_at_once_is_told_as_really_starting(n):
    n.loop._bus.raise_on_rpc = True
    await n.wants()
    n.loop._bus.raise_on_rpc = False
    await _lost_again(n)
    await n.sweeps()
    assert _titles(n) == ["Orion (queued)"] * 2 and "accepted" in plain(n.notify.got[1])


async def test_a_run_cancelled_elsewhere_before_its_record_is_not_started_again(n, monkeypatch):
    run_id = await _started_and_not_written_down(n, monkeypatch)
    n.durable.runs[run_id]["status"] = "cancelled"
    await cf.release_focus(n.pool, run_id=run_id)
    assert (await n.focus())["offered_run_id"] is None
    await n.sweeps()
    row = await n.row("act_000001")
    assert n.sent_runs == [run_id] and (row["state"], row["run_id"]) == ("stopped", run_id)


async def test_a_run_whose_id_can_not_be_written_down_does_not_start(n, monkeypatch):
    before = _spent(n.loop)

    async def fails(*a):
        raise ConnectionError("gone")

    monkeypatch.setattr(n.gate.run_now, "_claimed", fails)
    await n.wants()
    row = await n.row("act_000001")
    assert n.sent_runs == [] and row["state"] == "waiting" and row["reason"] == now_rules.hold_words("question_not_recorded")
    assert _spent(n.loop) == before and (await n.focus())["offered_run_id"] is None


async def test_a_run_curiosity_can_not_free_ends_as_lost_and_not_as_never_started(n):
    n.loop._bus.raise_on_rpc = True
    await n.wants()
    async with n.pool.acquire() as conn:
        await conn.execute("DROP TABLE durable_admission_runs")
    await n.lost_for(11)
    for hours in (0, 23):
        n.now += timedelta(hours=hours)
        await n.sweeps()
        assert (await n.row("act_000001"))["state"] == "starting" and len(n.sent_runs) == 1
    n.now += timedelta(hours=2)
    await n.sweeps()
    row = await n.row("act_000001")
    assert row["state"] == "lost" and "never started" not in row["reason"] and len(n.sent_runs) == 1


async def test_while_the_runs_can_not_be_read_nothing_is_started_again(n):
    n.loop._bus.raise_on_rpc = True
    await n.wants()
    await n.lost_for(11)
    n.durable.away = True
    await n.sweeps()
    assert len(n.sent_runs) == 1 and (await n.row("act_000001"))["state"] == "starting"


@pytest.mark.parametrize("known", [True, False])
async def test_hub_killed_between_the_start_and_its_record_finds_the_run_again(n, monkeypatch, known):
    async def dies(*a, **kw):
        raise asyncio.CancelledError

    monkeypatch.setattr(n.gate.run_now, "_started", dies)
    await n.wants(settle=False)
    await asyncio.gather(*list(n.gate._background), return_exceptions=True)
    row = await n.row("act_000001")
    assert (row["state"], row["run_id"]) == ("waiting", n.sent_runs[0]) and len(n.sent_runs) == 1
    if known:
        n.durable.runs[n.sent_runs[0]] = {"run_id": n.sent_runs[0], "status": "running"}
    n.new()
    await n.sweeps()
    row = await n.row("act_000001")
    assert row["run_id"] == n.sent_runs[0] and len(n.sent_runs) == 1 and len(n.notify.got) == 1 and (row["started_at"] is not None) is known


async def test_a_run_found_again_after_it_failed_is_one_email_also_when_the_run_is_read_slowly(n, monkeypatch):
    async def dies(*a, **kw):
        raise asyncio.CancelledError

    monkeypatch.setattr(n.gate.run_now, "_started", dies)
    await n.wants(settle=False)
    await asyncio.gather(*list(n.gate._background), return_exceptions=True)
    await n.finishes(n.sent_runs[0], status="failed", error="x", listen=False)
    read = n.durable.get_run

    async def slow(run_id):
        await asyncio.sleep(0.3)
        return await read(run_id)

    n.durable.get_run = slow
    n.new()
    await n.sweeps()
    assert await n.states() == {"starting": "already_told", "did_not_work": "sent"} and _titles(n) == ["Orion (did not work)"]


async def test_an_error_before_the_hand_over_is_a_wait_and_not_a_loss(n, monkeypatch):
    real = n.loop._run_brief

    def broken(**kw):
        raise ValueError("brief")

    n.loop._run_brief = broken
    await n.wants()
    row = await n.row("act_000001")
    assert row["state"] == "waiting" and "ValueError" in row["reason"] and row["run_id"] is None
    n.loop._run_brief = real
    await n.sweeps()
    assert (await n.row("act_000001"))["state"] == "starting" and len(n.sent_runs) == 1


# --- the join Orion asked for ---------------------------------------------------------------------------------------------

async def test_one_read_joins_the_thought_the_question_the_run_and_what_it_did(n):
    await n.wants()
    [run_id] = n.sent_runs
    await n.finishes(run_id)
    async with n.pool.acquire() as conn, conn.transaction():
        if not await conn.fetchval("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'"):
            await conn.execute("CREATE ROLE orion_readonly")
        grant = GRANT.read_text()
        await conn.execute(grant.split("BEGIN;", 1)[1].split("COMMIT;", 1)[0].replace("SET LOCAL lock_timeout = '10s';", ""))
        await conn.execute("GRANT SELECT ON curiosity_focus_request TO orion_readonly; GRANT USAGE ON SCHEMA public TO orion_readonly; SET LOCAL ROLE orion_readonly")
        row = dict(await conn.fetchrow(JOINED_SQL, "act_000001"))
    assert (row["thought_id"], row["question"], row["run_id"], row["offered_run_id"], row["disposition"]) == ("thought_1", Q, run_id, run_id, "explored")
    assert str(row["focus_id"]) == str(cf.focus_id_for(Q, WHY, "self", "prime:thought_1"))
    assert (await n.gate.record("act_000001"))["asked"]["disposition"] == "explored"


async def test_a_question_with_spaces_at_its_ends_keeps_the_id_prime_gave_it(n):
    q = f"  {Q} "
    await n.wants(question=q)
    row = await n.row("act_000001")
    assert row["focus_id"] == cf.focus_id_for(q, WHY, "self", "prime:thought_1") == (await n.focus(q))["focus_id"]


# --- its end --------------------------------------------------------------------------------------------------------------

async def test_a_run_of_its_own_is_told_as_starting_once_it_has_the_gpu(n):
    await n.wants()
    n.durable.runs[n.sent_runs[0]] = {"run_id": n.sent_runs[0], "status": "running", "history": [
        {"event": "run.resource_granted", "generated_at": n.now.isoformat()}]}
    for _ in range(3):
        await n.gate.look()
        await n.gate.settle()
    assert _titles(n) == ["Orion (queued)", "Orion (starting)"] and (await n.row("act_000001"))["gpu_at"] is not None


async def test_a_good_end_is_told_once(n):
    await n.wants()
    await n.finishes(n.sent_runs[0])
    row = await n.row("act_000001")
    assert row["state"] == "done" and row["ended_at"] and _titles(n) == ["Orion (queued)", "Orion (done)"] and row["found"]


async def test_a_failure_is_told_once_with_its_error(n):
    await n.wants()
    for _ in range(2):
        await n.finishes(n.sent_runs[0], status="failed", error="HarnessStepFailed: no final frame")
    await n.sweeps()
    row = await n.row("act_000001")
    assert row["state"] == "did_not_work" and "no final frame" in row["reason"] and len(n.notify.got) == 2 and "did not work" in n.notify.got[1].title


async def test_an_end_hub_did_not_hear_is_found_by_the_sweep_after_a_restart(n):
    await n.wants()
    await n.finishes(n.sent_runs[0], status="failed", error="x", listen=False)
    n.new()
    await n.sweeps()
    assert (await n.row("act_000001"))["state"] == "did_not_work"


async def test_a_run_nobody_knows_is_lost_after_its_deadline(n):
    await n.wants()
    n.now += timedelta(hours=24)
    await n.sweeps()
    assert (await n.row("act_000001"))["ended_at"] is None
    n.now += timedelta(hours=2)
    await n.sweeps()
    assert (await n.row("act_000001"))["state"] == "lost" and len(n.notify.got) == 2


async def test_a_need_is_told_with_what_the_door_refused(n):
    await n.wants()
    async with n.pool.acquire() as conn:
        await conn.execute("INSERT INTO orion_docker_call VALUES ('c', 'POST', '/containers', 'refuse', 'not named', 'turn-9')")
    await n.finishes(n.sent_runs[0], "I looked.\nNEEDS_JUNIPER: a look at the sensor cable")
    row = await n.row("act_000001")
    assert row["state"] == "needs_juniper" and row["ask"] == "a look at the sensor cable" and "1 refused call" in row["door_fact"]
    assert "needs" in n.notify.got[1].title.lower()


async def test_a_need_past_what_the_run_record_keeps_is_read_from_the_journal(n):
    await n.wants()
    head = "x" * now_rules.KEPT_REPLY_CHARS
    async with n.pool.acquire() as conn:
        await conn.execute("INSERT INTO journal_entries VALUES ('j1', $1, 'curiosity:x')", f"I was curious.\n{head} more\nNEEDS_JUNIPER: a cable")
    await n.finishes(n.sent_runs[0], head, journal_entry_id="j1")
    assert (await n.row("act_000001"))["ask"] == "a cable"


async def test_a_finished_run_whose_text_has_not_arrived_is_never_told_as_a_failure(n):
    await n.wants()
    n.durable.runs[n.sent_runs[0]] = {"run_id": n.sent_runs[0], "status": "completed"}
    await n.sweeps()
    assert (await n.row("act_000001"))["ended_at"] is None
    n.now += timedelta(hours=26)
    await n.sweeps()
    assert (await n.row("act_000001"))["state"] == "done" and _titles(n) == ["Orion (queued)", "Orion (done)"]
    assert "left no finding" in n.notify.got[1].body_text


# --- the stop, and taking it back -----------------------------------------------------------------------------------------

async def test_the_stop_cancels_the_run(n):
    await n.wants()
    n.durable.runs[n.sent_runs[0]] = {"run_id": n.sent_runs[0], "status": "running"}
    assert (await n.gate.stop("act_000001"))[0] == "stopped"
    assert n.durable.cancelled == n.sent_runs and (await n.row("act_000001"))["state"] == "stopped"
    await n.sweeps()
    assert len(n.sent_runs) == 1 and len(n.notify.got) == 1


async def test_a_stop_on_a_waiting_one_means_it_never_starts(n):
    HOLDS["rest_drive_cooldown"](n.loop)
    await n.wants()
    await n.gate.stop("act_000001")
    _free(n.loop)
    await n.sweeps()
    assert n.sent_runs == [] and (await n.row("act_000001"))["state"] == "stopped"


@pytest.mark.parametrize("by", ["juniper", "orion"])
async def test_a_stop_while_curiosity_is_being_asked_reaches_the_run(n, monkeypatch, by):
    at, go, real = asyncio.Event(), asyncio.Event(), n.loop.tick

    async def slow(**kw):
        at.set()
        out = await real(**kw)
        await go.wait()
        return out

    monkeypatch.setattr(n.loop, "tick", slow)
    await n.wants(settle=False)
    await at.wait()
    if by == "juniper":
        await n.gate.stop("act_000001")
    else:
        got = await n.gate.ask(PrimeGateRequestV1(gate_id="act_000001", what="ended", kind="curiosity_now", thought_id="t", let_go=True, at=n.now))
        assert got.state == "waiting", "Hub is trying to start it, and Prime is not told that its run is starting"
    while not n.sent_runs:
        await asyncio.sleep(0.01)
    n.durable.runs[n.sent_runs[0]] = {"run_id": n.sent_runs[0], "status": "running"}
    go.set()
    await n.gate.settle()
    row = await n.row("act_000001")
    if by == "juniper":
        assert n.durable.cancelled == n.sent_runs and row["state"] == "stopped" and row["run_id"] == n.sent_runs[0] and n.notify.got == []
    else:
        assert n.durable.cancelled == [] and row["state"] == "starting"


async def _started_and_not_written_down(n, monkeypatch):
    """Hub died, or its database did, between the hand-over and the record."""
    async def dies(*a, **kw):
        raise ConnectionError("gone")

    with monkeypatch.context() as m:
        m.setattr(n.gate.run_now, "_started", dies)
        await n.wants()
    [run_id] = n.sent_runs
    n.durable.runs[run_id] = {"run_id": run_id, "status": "running"}
    assert (await n.row("act_000001"))["state"] == "waiting"
    return run_id


async def test_a_stop_cancels_a_run_that_is_not_on_the_record_at_once(n, monkeypatch):
    run_id = await _started_and_not_written_down(n, monkeypatch)
    assert (await n.gate.stop("act_000001"))[0] == "stopped" and n.durable.cancelled == [run_id]
    assert (await n.row("act_000001"))["run_id"] == run_id


async def test_a_stop_that_can_not_reach_it_is_asked_again(n, monkeypatch):
    run_id = await _started_and_not_written_down(n, monkeypatch)
    n.durable.away = True
    await n.gate.stop("act_000001")
    n.durable.away = False
    await n.sweeps()
    assert n.durable.cancelled[0] == run_id and (await n.row("act_000001"))["state"] == "stopped" and len(n.sent_runs) == 1


async def test_a_stop_before_a_crash_reaches_the_run_the_crash_left(n, monkeypatch):
    at, real = asyncio.Event(), n.loop.tick

    async def tick(**kw):
        await n.gate.stop("act_000001")
        out = await real(**kw)
        at.set()
        await asyncio.sleep(3600)
        return out

    monkeypatch.setattr(n.loop, "tick", tick)
    await n.wants(settle=False)
    await at.wait()
    for task in list(n.gate._background):
        task.cancel()
    await asyncio.gather(*list(n.gate._background), return_exceptions=True)
    [run_id] = n.sent_runs
    row = await n.row("act_000001")
    assert row["state"] == "stopped" and row["run_id"] is None and n.durable.cancelled == []
    n.new()
    await n.sweeps()          # the run has not reached orion-durable-runs yet, and then it has
    n.durable.runs[run_id] = {"run_id": run_id, "status": "running"}
    n.now += timedelta(hours=2)   # longer than a stop with a known run is repeated
    await n.sweeps()
    assert run_id in n.durable.cancelled and n.durable.runs[run_id]["status"] == "cancelled"


async def test_a_run_that_is_not_on_the_record_is_not_taken_back(n, monkeypatch):
    run_id = await _started_and_not_written_down(n, monkeypatch)
    assert (await n.takes_back()).state == "waiting"
    row = await n.row("act_000001")
    assert row["state"] == "starting" and row["run_id"] == run_id and row["started_at"] and row["ended_at"] is None


async def test_the_wait_is_two_days_from_the_thought_whatever_happens_between(n):
    n.now -= timedelta(hours=5)
    at = n.now
    n.now += timedelta(hours=5)   # Hub had no room for five hours
    n.loop._bus.raise_on_rpc = True
    await n.wants(at=at)
    await n.lost_for(11)
    HOLDS["rest_drive_cooldown"](n.loop)
    await n.sweeps()
    row = await n.row("act_000001")
    assert row["state"] == "waiting" and row["deadline_at"] == at + timedelta(hours=48)


async def test_a_long_reply_waits_for_its_journal_entry(n):
    await n.wants()
    head = "\n" + "x" * (now_rules.KEPT_REPLY_CHARS - 1)
    await n.finishes(n.sent_runs[0], head, journal_entry_id="j1")
    assert (await n.row("act_000001"))["ended_at"] is None
    async with n.pool.acquire() as conn:
        await conn.execute("INSERT INTO journal_entries VALUES ('j1', $1, 'curiosity:x')", f"I was curious.\n{head.strip()} more\nNEEDS_JUNIPER: a cable")
    await n.sweeps()
    assert (await n.row("act_000001"))["ask"] == "a cable"


async def test_a_waiting_one_can_be_taken_back_and_a_late_ask_finds_that_out(n):
    HOLDS["rest_drive_cooldown"](n.loop)
    await n.wants()
    assert (await n.takes_back()).state == "stopped"
    assert (await n.takes_back(2)).state == "stopped"   # Hub never had this one
    _free(n.loop)
    assert (await n.wants(2)).state == "stopped"
    await n.sweeps()
    assert n.sent_runs == [] and len(n.notify.got) == 1


async def test_a_started_one_is_not_taken_back(n):
    await n.wants()
    assert (await n.takes_back()).state == "starting" and (await n.row("act_000001"))["ended_at"] is None


# --- what Prime is told ---------------------------------------------------------------------------------------------------

async def test_the_view_says_what_would_hold_one_and_starts_nothing(n):
    before = _spent(n.loop)
    assert (await n.gate.run_now.view()).hold is None
    HOLDS["rest_drive_cooldown"](n.loop)
    assert (await n.gate.run_now.view()).hold == now_rules.hold_words("rest_drive_cooldown")
    assert _spent(n.loop) == before and n.sent_runs == []


@pytest.mark.parametrize("breaks", ["none", "disabled", "no_cortex", "no_focus"])
async def test_the_view_says_why_none_can_be_asked_for(n, breaks):
    if breaks == "none":
        n.loop = None
    elif breaks == "disabled":
        n.loop.enabled = False
    elif breaks == "no_cortex":
        n.loop.kickoff_via_cortex = False
    else:
        n.loop.focus_enabled = False
    view = await n.gate.run_now.view()
    assert not view.enabled and view.why_not and view.hold is None


async def test_before_the_migration_take_ons_work_and_a_run_now_is_not_open(n):
    async with n.pool.acquire() as conn:
        await conn.execute("ALTER TABLE prime_gate_event DROP COLUMN focus_id, DROP COLUMN question, DROP COLUMN refs")
    await n.take_on()
    assert (await n.row("act_000001"))["state"] == "starting" and (await n.gate.record("act_000001"))["emails"]
    with pytest.raises(Exception):
        await n.gate.run_now.view()
    assert (await n.wants(5)).status == "unavailable" and n.sent_runs == []


async def test_an_ask_an_older_hub_could_not_read_carries_the_new_field_and_no_other_request_does():
    ask = PrimeGateRequestV1(gate_id="tell_000001", what="start", kind="tell_juniper", thought_id="t", at=datetime.now(timezone.utc))
    assert "curiosity" not in ask.model_dump(mode="json", exclude_none=True)
    with pytest.raises(ValidationError):
        PrimeGateQuestionV1(question="", why="x")
