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
        judge = await rt.acquire(acq("judge", "judge-1", priority="system", turn_correlation_id="turn-c",
                                     route="judge"))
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


def test_a_capped_off_hold_call_still_gets_a_seat_while_its_hold_idles():
    # Orion's review of #4265, Q1: capped to background, the call can no longer use its own hold's idle
    # gap (H3 needs strictly higher). It must still be granted: a metacog call goes home to `fast`, where
    # no hold of its turn sits. Live 7 days to 12-02: 455 such calls, all granted on fast, max wait 1.9 s.
    async def go():
        rt, _ = make()
        await boot(rt)
        h = await rt.acquire(_hold("read-q1", "background", turn="turn-q1"))
        assert h.status == "granted" and h.grant.role == "agent"   # hold idle: no child in flight
        off = await rt.acquire(acq("metacog", "draft-q1", priority="system", turn_correlation_id="turn-q1"))
        row = await rt.store.lease(off.lease_id)
        assert row["priority"] == "background"
        assert off.status == "granted" and off.grant.role == "fast"
    run(go())


@pytest.mark.parametrize("work_class,priority,route,expected", [
    ("judge", "system", "judge", "system"),            # the exemption: a pool route that maps to class judge
    ("judge", "system", None, "background"),           # r3 Q1: class judge with no route is capped
    ("judge", "system", "agent", "background"),        # r3 Q1: a route of another class is capped
    ("judge", "system", "no-such-route", "background"),  # r3 Q1: a route the pool does not know is capped
    ("metacog", "system", "judge", "background"),      # a judge route does not exempt another class
    ("judge", "background", "judge", "background"),   # a judge already at background stays there (never raised)
    ("judge", "interactive", None, "interactive"),     # a protected priority is never touched on the turn path
    ("metacog", "system", "metacog", "background"),    # any other class at system is capped
    ("agent", "system", "agent", "background"),
])
def test_the_turn_path_when_class_route_and_priority_disagree(work_class, priority, route, expected):
    # Orion's review of #4265, round 3, Q1: the exemption is not taken on the caller's word. The pool looks the
    # named route up in its own routes table (config/gpu_pool.yaml); only a route of class judge, for a call of
    # class judge, escapes the cap. The turn path only ever lowers `system`.
    assert "judge" in CFG.routes and CFG.routes["judge"].work_class == "judge"   # the real table, not a stub

    async def go():
        rt, _ = make()
        await boot(rt)
        await rt.acquire(_hold("read-q4", "background", turn="turn-q4"))
        r = await rt.acquire(acq(work_class, f"q4-{work_class}-{priority}", priority=priority,
                                 turn_correlation_id="turn-q4", route=route))
        assert (await rt.store.lease(r.lease_id))["priority"] == expected
    run(go())


def test_every_use_of_the_judge_exemption_is_logged(caplog):
    # Q4: the alarm. A judge of a held background turn kept at system leaves one countable line.
    import logging

    from app import runtime as runtime_mod

    async def go():
        rt, _ = make()
        await boot(rt)
        await rt.acquire(_hold("read-q4l", "background", turn="turn-q4l"))
        with caplog.at_level(logging.INFO, logger=runtime_mod.logger.name):
            await rt.acquire(acq("judge", "judge-q4l", priority="system", turn_correlation_id="turn-q4l",
                                 route="judge"))
            await rt.acquire(acq("judge", "judge-free", priority="system", turn_correlation_id="no-hold-turn",
                                 route="judge"))
            await rt.acquire(acq("judge", "judge-forged", priority="system", turn_correlation_id="turn-q4l"))
        msgs = [r.getMessage() for r in caplog.records]
        lines = [m for m in msgs if m.startswith("gpu_pool_priority_cap_exempt ")]
        assert len(lines) == 1 and "turn=turn-q4l" in lines[0] and "kept=system" in lines[0]
        assert "holder=test" in lines[0] and "route=judge" in lines[0]   # r3 Q2: countable by holder
        refused = [m for m in msgs if m.startswith("gpu_pool_priority_cap_exempt_refused ")]
        assert len(refused) == 1 and "route=-" in refused[0]
    run(go())


def test_admitted_events_tie_a_call_to_its_hold_without_the_leases_table():
    """Orion's review of #4265, round 2, Q7: gpu_pool_events is all Orion can read. Each call's
    "admitted" event now names the hold it works for: `hold_lease_id` for a call made inside the hold,
    `turn_hold_lease_id` for a call that left it for the same turn (capped or the exempt judge). So
    "system grants of a background-held turn = 0" is one query over gpu_pool_events."""
    async def go():
        rt, _ = make()
        await boot(rt)
        h = await rt.acquire(_hold("cur-9", "background"))
        c = await rt.attach(attach(h, "call-9", priority="system", turn_correlation_id="turn-9"))
        off = await rt.acquire(acq("metacog", "off-9", priority="system", turn_correlation_id="turn-9"))
        judge = await rt.acquire(acq("judge", "judge-9", priority="system", turn_correlation_id="turn-9",
                                     route="judge"))
        forged = await rt.acquire(acq("judge", "forged-9", priority="system", turn_correlation_id="turn-9"))
        bare = await rt.acquire(acq("metacog", "bare-9", priority="system"))
        admitted = {e["lease_id"]: e for e in rt.bus.events("admitted")}
        assert admitted[c.lease_id]["detail"] == {"hold_lease_id": h.lease_id}
        assert admitted[off.lease_id]["detail"] == {"turn_hold_lease_id": h.lease_id}
        assert admitted[off.lease_id]["priority"] == "background"
        # r3 Q2: the exemption is countable without trusting work_class -- the event says it was used.
        assert admitted[judge.lease_id]["detail"] == {"turn_hold_lease_id": h.lease_id, "cap_exempt_route": "judge"}
        assert admitted[judge.lease_id]["priority"] == "system"       # the exemption, visible as such
        assert admitted[forged.lease_id]["detail"] == {"turn_hold_lease_id": h.lease_id, "cap_exempt_refused": "-"}
        assert admitted[forged.lease_id]["priority"] == "background"  # r3 Q1: class judge alone earns nothing
        assert admitted[bare.lease_id]["detail"] == {} and admitted[h.lease_id]["detail"] == {}
        assert rt._admit_detail == {}                                  # popped by its one event
    run(go())


def test_one_shot_calls_sharing_an_act_id_never_enter_the_turn_index():
    # Issue #4740 / PR #4757 (Orion's review, Q1): a topic-foundry run's ~200 calls and a leisure session's
    # planner calls now share their act's id as turn_correlation_id. They take no hold, so the pool's turn
    # index never learns that id and no call of theirs is capped, however many share it. Only holds and
    # their children write the index (app/runtime.py), so this holds while those families take no hold;
    # live 2026-12-08 no act id of theirs was any lease's turn id before PR #4757.
    async def go():
        rt, _ = make()
        await boot(rt)
        for i in range(5):
            c = await rt.acquire(acq("metacog", f"tf-{i}", priority="system",
                                     turn_correlation_id="retro_self_start:0f8fad5b-d9cb-469f-a165-70867728950e"))
            assert (await rt.store.lease(c.lease_id))["priority"] == "system"
            await rt.release(c.lease_id, "ok")
        assert len(rt._turn_holds) == 0
    run(go())
