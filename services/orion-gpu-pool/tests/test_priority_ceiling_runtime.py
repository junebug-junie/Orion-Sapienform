"""Priority ceiling through the pool's verbs (#4217, orion/gpu_pool/priority_ceiling.py).

Live 7 days to 12-02: 9,937 calls of background-held turns were admitted at `system` (route
`agent`), and the finalize 5b judge of a gpu2-seat turn left its background hold on route
`judge` at system. This is the gate: for every route a call can name and every hold priority, the
call's row never ranks above the hold it works for."""
from __future__ import annotations

import pytest

from orion.schemas.gpu_pool import GpuLeaseRequestV1
from tests.test_holds_and_actuation import attach, boot, make
from tests.test_runtime import CFG, acq, run

P = list(CFG.priorities)


def _hold(rid, priority, turn=None):
    return GpuLeaseRequestV1(verb="acquire", work_class="agent", holder=f"durable-runs:{rid}", request_id=rid,
                             kind="hold", priority=priority, retryable=True, turn_correlation_id=turn)


@pytest.mark.parametrize("hold_priority", ["background", "system", "urgent"])
def test_no_child_ranks_above_its_hold_for_any_route(hold_priority):
    async def go():
        rt, _ = make()
        await boot(rt)
        h = await rt.acquire(_hold("run1", hold_priority))
        assert h.status == "granted"
        checked = 0
        for i, (name, spec) in enumerate(sorted(CFG.routes.items())):
            c = await rt.attach(GpuLeaseRequestV1(
                verb="attach", work_class=spec.work_class, holder="orion-llm-gateway", request_id=f"c-{i}",
                hold_lease_id=h.lease_id, hold_generation=h.grant.generation, priority=spec.priority,
                turn_correlation_id="turn-1"))
            if c.lease_id is None:
                continue   # refused (e.g. a class the hold cannot serve): nothing was admitted
            row = await rt.store.lease(c.lease_id)
            assert P.index(row["priority"]) >= P.index(hold_priority), (name, row["priority"])
            assert P.index(row["priority"]) >= P.index(spec.priority), "never raised"
            checked += 1
            await rt.release(c.lease_id, "ok")
        assert checked == len(CFG.routes)   # every route was admitted and checked, none skipped
    run(go())


def test_a_background_turns_agent_call_is_recorded_background():
    async def go():
        rt, _ = make()
        await boot(rt)
        h = await rt.acquire(_hold("reading-1", "background"))
        c = await rt.attach(attach(h, "call-1", priority="system", turn_correlation_id="turn-r"))
        assert c.status == "granted" and c.grant.role == "agent"   # placement unchanged (H2)
        assert (await rt.store.lease(c.lease_id))["priority"] == "background"
    run(go())


def test_a_call_that_leaves_the_hold_for_the_same_turn_is_capped():
    # A metacog call of a held turn: no hold ref, system route, same turn id as the children.
    async def go():
        rt, _ = make()
        await boot(rt)
        h = await rt.acquire(_hold("cur-1", "background"))
        c = await rt.attach(attach(h, "call-1", priority="system", turn_correlation_id="turn-c"))
        await rt.release(c.lease_id, "ok")
        off = await rt.acquire(acq("metacog", "off-1", priority="system", turn_correlation_id="turn-c"))
        assert (await rt.store.lease(off.lease_id))["priority"] == "background"
        # the 5b judge is exempt: capped, it starves on gpu1's one slot behind any hold there
        judge = await rt.acquire(acq("judge", "judge-1", priority="system", turn_correlation_id="turn-c"))
        assert (await rt.store.lease(judge.lease_id))["priority"] == "system"
        # another turn, Juniper's, is untouched
        mine = await rt.acquire(acq("chat", "juniper-1", priority="interactive", turn_correlation_id="turn-j"))
        assert (await rt.store.lease(mine.lease_id))["priority"] == "interactive"
        # a call with no turn id is untouched
        bare = await rt.acquire(acq("metacog", "bare-1", priority="system"))
        assert (await rt.store.lease(bare.lease_id))["priority"] == "system"
    run(go())


def test_the_holds_own_turn_id_counts_too():
    async def go():
        rt, _ = make()
        await boot(rt)
        await rt.acquire(_hold("run-own", "background", turn="run-corr"))
        r = await rt.acquire(acq("metacog", "m-1", priority="system", turn_correlation_id="run-corr"))
        assert (await rt.store.lease(r.lease_id))["priority"] == "background"
    run(go())


def test_a_system_hold_keeps_system_and_a_released_hold_caps_nothing():
    async def go():
        rt, _ = make()
        await boot(rt)
        roundup = await rt.acquire(_hold("session-roundup-1", "system"))
        c = await rt.attach(attach(roundup, "rc-1", priority="system", turn_correlation_id="turn-s"))
        assert (await rt.store.lease(c.lease_id))["priority"] == "system"
        await rt.release(c.lease_id, "ok")
        await rt.release(roundup.lease_id, "ok")   # one hold per role here (H1)
        bg = await rt.acquire(_hold("bg-1", "background"))
        c2 = await rt.attach(attach(bg, "bc-1", priority="system", turn_correlation_id="turn-b"))
        await rt.release(c2.lease_id, "ok")
        await rt.release(bg.lease_id, "ok")
        late = await rt.acquire(acq("judge", "late-1", priority="system", turn_correlation_id="turn-b"))
        assert (await rt.store.lease(late.lease_id))["priority"] == "system"   # the run is over
    run(go())


@pytest.mark.parametrize("protected", ["interactive", "perception", "urgent", "starved"])
def test_the_turn_path_never_lowers_a_protected_priority(protected):
    # Review 12-02: a caller could reuse a held run's correlation id. Only `system` is capped on this path.
    async def go():
        rt, _ = make()
        await boot(rt)
        h = await rt.acquire(_hold("bg-p", "background", turn="shared-turn"))
        c = await rt.attach(attach(h, "pc-1", priority="system", turn_correlation_id="shared-turn"))
        await rt.release(c.lease_id, "ok")
        cls = {"perception": "metacog", "starved": "chat"}.get(protected, "chat")
        r = await rt.acquire(acq(cls, f"p-{protected}", priority=protected, turn_correlation_id="shared-turn"))
        assert (await rt.store.lease(r.lease_id))["priority"] == protected
    run(go())


def test_a_restarted_pool_still_caps_a_held_turns_off_hold_call():
    # The turn index is in memory: boot rebuilds it from live leases, and a hold replay re-teaches it.
    async def go():
        rt, _ = make()
        await boot(rt)
        h = await rt.acquire(_hold("cur-r", "background", turn="run-r"))
        rt2, _ = make(store=rt.store)   # same store, fresh process: empty index until boot
        assert rt2._turn_holds.get("run-r") is None
        await boot(rt2)
        off = await rt2.acquire(acq("metacog", "j-r", priority="system", turn_correlation_id="run-r"))
        assert (await rt2.store.lease(off.lease_id))["priority"] == "background"
        rt3, _ = make(store=rt.store)
        again = await rt3.acquire(_hold("cur-r", "background", turn="run-r"))   # replay of the same request
        assert again.lease_id == h.lease_id and rt3._turn_holds.get("run-r") == h.lease_id
    run(go())
