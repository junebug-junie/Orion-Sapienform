"""Durable-runs' shared connection pool must not run dry because runs are being driven.

Live 2026-12-08 13:00-18:00Z: 7-9 admitted runs were active at once. Each run's claim (a session
advisory lock) kept one of the shared pool's 8 connections for its whole drive, a model turn of
minutes. Checkpoint writes and store reads then waited 30 s and 150 runs failed with
"PoolTimeout: couldn't get a connection after 30.00 sec" (85 reading.turn, 44 session_roundup).

Two fixes, both tested here: claims draw from their own pool, and a PoolTimeout inside a
duplicate-safe step waits and replays instead of failing the run.
"""
from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from psycopg_pool import PoolTimeout

from test_admitted_graph import CFG, World
from test_listener_wait import ParkingWorld, deps, reading_state, reading_turn
from app.admission_runtime import AdmissionRuntime
from app.admitted_graph import LISTENER_WAIT_HOLD_KEY, POOL_TIMEOUT, listener_absence, listener_wait
from app.reading_graph import build_reading_graph
from app.settings import Settings

POOL_ERR = "couldn't get a connection after 30.00 sec"


# --- classification -----------------------------------------------------------------------------
def test_pool_timeout_is_its_own_case_even_when_wrapped():
    assert listener_absence(PoolTimeout(POOL_ERR))[0] == POOL_TIMEOUT
    try:
        try:
            raise PoolTimeout(POOL_ERR)
        except PoolTimeout as inner:
            raise RuntimeError("store read failed") from inner
    except RuntimeError as outer:
        assert listener_absence(outer)[0] == POOL_TIMEOUT
    assert listener_absence(TimeoutError("slow")) is None


# --- retry ----------------------------------------------------------------------------------------
def test_reading_turn_pool_timeout_waits_and_completes_without_spending_an_attempt():
    async def run():
        world, saver = ParkingWorld(), InMemorySaver()
        turn, calls = reading_turn([PoolTimeout(POOL_ERR)])
        graph = build_reading_graph(turn, deps(world), saver)
        await graph.ainvoke(reading_state(), CFG)
        world.grant()
        parked = await graph.ainvoke(Command(resume=True), CFG)

        assert parked["status"] == "waiting_resource", "not failed: the pool frees up"
        assert parked.get("attempt", 0) == 0
        assert parked["hold"]["case"] == POOL_TIMEOUT
        assert parked["hold"][LISTENER_WAIT_HOLD_KEY] == 1
        assert parked["listener_in_flight_resends"] == 1, "shares the duplicate-safe replay cap"
        assert parked["last_error"].startswith("pool_wait:1/2: ")
        assert ("run.listener_wait", {"waits": 1, "case": POOL_TIMEOUT, "retry_at": parked["hold"]["retry_at"],
                                      "error": POOL_ERR, "attempts_spent": 0}) in world.events

        world.now += timedelta(seconds=61)
        world.pool_status = "queued"
        await graph.ainvoke(Command(resume=True), CFG)
        world.grant()
        done = await graph.ainvoke(Command(resume=True), CFG)
        assert done["status"] == "completed" and len(calls) == 2

    asyncio.run(run())


def test_reading_pool_timeouts_are_bounded_then_fail_as_before():
    async def run():
        world = World()
        world.grant()
        turn, calls = reading_turn([PoolTimeout(POOL_ERR)])
        state = {**reading_state(), "listener_in_flight_resends": 2}
        result = await build_reading_graph(turn, deps(world), InMemorySaver()).ainvoke(state, CFG)
        assert result["status"] == "failed" and len(calls) == 1
        assert result["last_error"].startswith("turn_exception:PoolTimeout: ")

    asyncio.run(run())


def test_a_workflow_that_did_not_declare_its_step_duplicate_safe_does_not_replay_a_pool_timeout():
    async def run():
        world = World()
        parked = await listener_wait(deps(world), reading_state(), PoolTimeout(POOL_ERR),
                                     waiting={"status": "waiting_resource"}, in_flight_resends=0)
        assert parked is None, "its normal attempt path runs (a model turn may already have run)"

    asyncio.run(run())


# --- claim pool ---------------------------------------------------------------------------------
class FakeConn:
    def __init__(self, log):
        self.log = log

    async def execute(self, sql, params=None):
        self.log.append(sql.split("(")[0])
        return SimpleNamespace(fetchone=_async({"acquired": True}))


def _async(value):
    async def f():
        return value
    return f


class FakePool:
    """A pool with `size` connections; connection() raises PoolTimeout when none is free."""

    def __init__(self, size):
        self.size, self.out, self.log, self.timeouts = size, 0, [], []

    @asynccontextmanager
    async def connection(self, timeout=None):
        self.timeouts.append(timeout)
        if self.out >= self.size:
            raise PoolTimeout(POOL_ERR)
        self.out += 1
        try:
            yield FakeConn(self.log)
        finally:
            self.out -= 1


class NoPool:
    @asynccontextmanager
    async def connection(self, timeout=None):
        raise AssertionError("a claim must not draw from the shared pool")
        yield  # pragma: no cover


def runtime(lock_pool, shared=None):
    rt = AdmissionRuntime.__new__(AdmissionRuntime)
    rt.settings = SimpleNamespace(claim_lock_wait_sec=5.0)
    rt.pool, rt.lock_pool = shared or NoPool(), lock_pool
    return rt


def test_held_claims_never_touch_the_shared_pool():
    """Nine runs driven at once (the 12-08 peak) hold nine lock connections; the shared pool is untouched."""
    async def run():
        lock = FakePool(32)
        rt = runtime(lock)
        release = asyncio.Event()
        got = []

        async def drive(i):
            async with rt.claim(f"run-{i}") as acquired:
                got.append(acquired)
                await release.wait()   # the model turn

        tasks = [asyncio.create_task(drive(i)) for i in range(9)]
        while len(got) < 9:
            if any(t.done() for t in tasks):   # a claim raised: surface it instead of spinning
                release.set()
                await asyncio.gather(*tasks)
                raise AssertionError("a drive ended before all nine claims were held")
            await asyncio.sleep(0)
        assert lock.out == 9 and all(got)
        release.set()
        await asyncio.gather(*tasks)
        assert lock.out == 0
        assert lock.log.count("SELECT pg_advisory_unlock") == 9
        assert set(lock.timeouts) == {5.0}

    asyncio.run(run())


def test_an_exhausted_claim_pool_skips_the_run_this_tick_instead_of_failing_it():
    async def run():
        rt = runtime(FakePool(0))
        async with rt.claim("run-x") as acquired:
            assert acquired is False

    asyncio.run(run())


def test_without_a_lock_pool_claims_fall_back_to_the_shared_pool():
    async def run():
        shared = FakePool(1)
        rt = runtime(None, shared=shared)
        async with rt.claim("run-y") as acquired:
            assert acquired is True and shared.out == 1
        assert shared.out == 0

    asyncio.run(run())


def test_pool_settings_default_above_the_live_peak():
    s = Settings(_env_file=None, POSTGRES_URI="postgresql://unused", ORION_BUS_ENABLED=False)
    assert s.checkpoint_pool_max == 16
    assert s.claim_lock_pool_max == 32, "the 12-08 peak was 9 runs driven at once"
    assert s.claim_lock_wait_sec == 5.0
