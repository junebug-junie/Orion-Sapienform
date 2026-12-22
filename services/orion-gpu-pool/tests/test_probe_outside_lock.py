"""Issue #4267: a host that is off must delay nobody. The probe goes out without the runtime lock."""
from __future__ import annotations

import asyncio

from orion.schemas.gpu_pool import GpuPoolControlV1

from tests.test_holds_and_actuation import (
    SEAT, actuations, announce as hannounce, boot as hboot, demand_gpu2, make as hmake, result,
)
from tests.test_runtime import CFG, acq, boot, make, run


def hold_probes(rt, only=None):
    """Every probe (or only role ``only``) waits for ``release``, but answers what it saw when it was asked."""
    real, asked, release = rt.prober, [], asyncio.Event()

    async def prober(role, *args):
        seen = await real(role, *args)
        asked.append(role)
        if only in (None, role):
            await release.wait()
        return seen

    rt.prober = prober
    return asked, release


async def until(cond):
    async with asyncio.timeout(2):
        while not cond():
            await asyncio.sleep(0)


def test_lease_calls_do_not_wait_for_a_probe_and_every_role_is_asked_at_once():
    async def go():
        rt, _ = make()
        await boot(rt)
        held = await rt.acquire(acq("chat", priority="interactive"))
        asked, release = hold_probes(rt)
        ticking = asyncio.create_task(rt.tick())
        await until(lambda: len(asked) == len(CFG.roles))   # one after another would stop at the first
        async with asyncio.timeout(2):
            assert (await rt.heartbeat(held.lease_id)).status == "granted"
            assert (await rt.acquire(acq("fast"))).status == "granted"
            assert (await rt.release(held.lease_id)).status == "ok"
        assert not ticking.done()
        release.set()
        await ticking
    run(go())


def test_one_dead_host_hides_no_other_role_and_is_stored_as_down():
    async def go():
        rt, _ = make(down=("chat",))
        await boot(rt)
        status = {d.role: d.status for d in (await rt.snapshot()).roles}
        assert status["chat"] == "down" and status["fast"] == "confirmed"

        real = rt.prober

        async def raises(role, *args):
            if role == "fast":
                raise RuntimeError("boom")
            return await real(role, *args)

        rt.prober = raises
        await rt.tick()
        assert rt.probes["fast"].error == "RuntimeError: boom" and rt.probes["agent"].ok
    run(go())


def test_a_probe_asked_before_a_fault_does_not_clear_it():
    """The answer "diffusion is up" left before the load failed and took diffusion down. Believing it would free
    the card, and the pool would grant work on it."""
    async def go():
        rt, clock = hmake()
        await hboot(rt)
        await demand_gpu2(rt, clock)
        [msg] = actuations(rt)
        await result(rt, msg, "accepted")
        await hannounce(rt)
        asked, release = hold_probes(rt)
        ticking = asyncio.create_task(rt.tick())
        await until(lambda: len(asked) == len(CFG.roles))
        clock.advance(1)
        rt._world.up.discard("diffusion")
        await result(rt, msg, "failed", restored=False, reason="rollback_failed")
        release.set()
        await ticking
        assert rt.cards["gpu2"].swap_state == "fault" and rt.cards["gpu2"].swap_role == SEAT
        rt._world.up.add("diffusion")                    # a probe asked after the fault still clears it
        clock.advance(1)
        await rt.tick()
        assert rt.cards["gpu2"].swap_state == "idle"
    run(go())


def test_a_second_fault_is_not_cleared_by_a_probe_asked_between_the_two():
    """An operator's clear_fault keeps the alert clock running, so "since the first fault" proves nothing here."""
    async def go():
        rt, clock = hmake()
        await hboot(rt)
        await demand_gpu2(rt, clock)
        [msg] = actuations(rt)
        await result(rt, msg, "accepted")
        rt._world.up.discard("diffusion")
        await result(rt, msg, "failed", restored=False, reason="rollback_failed")
        clock.advance(1)
        assert (await rt.control(GpuPoolControlV1(verb="clear_fault", card="gpu2", actor="juniper"))).ok
        assert rt.cards["gpu2"].swap_state == "loading"
        rt._world.up.add("diffusion")
        clock.advance(1)
        await hannounce(rt)
        await rt.tick()                                  # this round sees diffusion up
        clock.advance(1)
        rt._world.up.discard("diffusion")
        rt.probe_interval_sec = 15                       # the next tick reuses it
        status = actuations(rt)[-1]
        await result(rt, status, "failed", reason="rollback_failed")
        assert rt.cards["gpu2"].swap_state == "fault"
        await rt.tick()
        assert rt.cards["gpu2"].swap_state == "fault"
    run(go())


def test_a_restored_fault_with_no_end_time_is_not_cleared_by_an_older_probe():
    """A row without finished_at falls back to the alert clock, which a restart sets to the boot time."""
    async def go():
        rt, clock = hmake()
        await hboot(rt)
        await hannounce(rt)
        await rt.tick()                                  # diffusion up, seat down: would clear the fault
        clock.advance(1)
        card = rt.cards["gpu2"]
        card.swap_state, card.swap_role, card.swap_action = "fault", SEAT, {}
        rt._fault_since["gpu2"] = clock()
        rt.probe_interval_sec = 15
        await rt.tick()
        assert card.swap_state == "fault"
        clock.advance(15)
        await rt.tick()                                  # asked after it: clears
        assert card.swap_state == "idle"
    run(go())


def test_the_probe_deadline_follows_the_configured_http_timeout():
    """A vLLM role is asked three times, each allowed the HTTP timeout. A longer timeout must not cut its probe short."""
    import inspect

    from app import main
    from app.runtime import PROBE_REQUESTS, probe_deadline

    assert inspect.getsource(main._probe).split('if kind == "llm":')[0].count("client.get(") == PROBE_REQUESTS
    assert all(probe_deadline(sec) > 3 * sec for sec in (0.5, 3.0, 4.0, 30.0))
    assert "probe_timeout_sec=_settings.probe_timeout_sec" in inspect.getsource(main.lifespan)


def test_a_port_that_never_finishes_answering_cannot_stop_the_tick():
    async def go():
        rt, _ = make()
        await boot(rt)
        rt.probe_deadline_sec = 0.01
        hold_probes(rt, only="agent-deep")
        async with asyncio.timeout(2):
            await rt.tick()
        assert not rt.probes["agent-deep"].ok and rt.probes["fast"].ok
    run(go())


def test_lease_calls_do_not_wait_for_a_slow_rest_record():
    async def go():
        rt, _ = make()
        await boot(rt)
        reading, release = asyncio.Event(), asyncio.Event()

        async def refresh(redis_of):
            reading.set()
            await release.wait()
            return frozenset({"hecate"})

        rt._rest.refresh = refresh
        ticking = asyncio.create_task(rt.tick())
        async with asyncio.timeout(2):
            await reading.wait()
            assert (await rt.acquire(acq("fast"))).status == "granted"
        release.set()
        await ticking
        assert rt.resting_hosts == {"hecate"}
    run(go())
