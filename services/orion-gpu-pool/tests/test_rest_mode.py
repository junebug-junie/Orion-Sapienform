"""Rest mode through the real runtime (orion/rest_mode, rule R1)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from orion.rest_mode.state import set_status
from orion.schemas.gpu_pool import GpuPoolStateV1
from orion.schemas.rest_mode import RestModeStateV1

from tests.test_runtime import LIVE, FakeBus, acq, acq_r, boot, make, run


class RestingBus(FakeBus):
    """A bus whose Redis holds the rest record."""

    def __init__(self, state):
        super().__init__()
        raw = state.model_dump_json().encode() if state else None
        self.redis = SimpleNamespace(get=lambda key: asyncio.sleep(0, raw))


def rested(clock_at, *hosts, quiet=False):
    state = RestModeStateV1()
    for h in hosts:
        state = set_status(state, h, "resting", now=clock_at, by="juniper", quiet_at=clock_at if quiet else None)
    return state


def pool(hosts, down=()):
    from tests.test_runtime import Clock

    clock = Clock()
    return make(down=down, clock=clock, bus=RestingBus(rested(clock(), *hosts)))


def test_a_chat_call_is_refused_as_resting_and_the_state_says_so():
    async def go():
        rt, _ = pool(["circe", "hecate"], down=tuple(LIVE))
        await boot(rt)
        r = await rt.acquire(acq("chat", priority="interactive"))
        await rt.tick()
        row = await rt.store.lease(r.lease_id)
        assert (row["status"], row["reason"]) == ("unavailable", "shed:host_resting") or r.reason == "shed:host_resting"
        waits = await rt.acquire(acq_r("metacog", priority="background"))
        assert waits.status in ("queued", "backlogged")
        state = await rt.snapshot()
        GpuPoolStateV1.model_validate(state.model_dump(mode="json"))
        assert {d.role: d.status for d in state.roles}["chat"] == "resting"
        assert {"chat", "fast", "metacog", "agent"} <= set(state.shed["resting_classes"])
    run(go())


def test_marking_a_host_that_still_answers_cuts_nothing_off():
    async def go():
        rt, _ = pool(["circe", "hecate"])
        await boot(rt)
        assert (await rt.acquire(acq("chat", priority="interactive"))).status == "granted"
        assert "chat" not in (await rt.snapshot()).shed["resting_classes"]
    run(go())


def test_an_unmarked_dead_host_still_reads_as_down():
    async def go():
        rt, _ = pool([], down=tuple(LIVE))
        await boot(rt)
        state = await rt.snapshot()
        assert "resting" not in {d.status for d in state.roles} and state.shed["resting_classes"] == []
    run(go())


@pytest.mark.parametrize("quiet", [True, False])
def test_a_transition_cut_off_by_the_shutdown_ends_idle_with_no_fault_or_failure(quiet):
    """Only once the host has stopped: one that is marked but still up may be finishing the load."""
    from tests.test_holds_and_actuation import SEAT, actuations, boot as hboot, demand_gpu2, make as hmake, step

    async def go():
        rt, clock = hmake()
        await hboot(rt)
        home, _ = await demand_gpu2(rt, clock)
        assert actuations(rt) and rt.cards["gpu2"].swap_state == "loading"
        rt._world.up.clear()
        rt.bus.redis = RestingBus(rested(clock(), "circe", quiet=quiet)).redis
        rt._rest._tried_at = None
        sent = len(actuations(rt))
        await step(rt, clock, 5, beat=[home.lease_id], every=5)
        assert rt.cards["gpu2"].swap_state == ("idle" if quiet else "loading")
        if not quiet:
            return
        await step(rt, clock, 3600, beat=[home.lease_id], every=300)
        assert rt.cards["gpu2"].swap_state == "idle" and rt.bus.events("swap_failed") == []
        assert len(actuations(rt)) == sent and SEAT not in rt.cards["gpu2"].swapped_in
    run(go())
