"""The gated debug lane (scheduler rules G1-G4), on the real config/gpu_pool.yaml."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.gpu_pool.config import load_pool_config
from orion.gpu_pool.scheduler import (
    DEBUG_CLOSED, DEBUG_SESSION, Abort, CardLive, Grant, LeaseView, Recall, Reordered, RoleLive, Unavailable, schedule,
)
from orion.gpu_pool.value_order import ValueOrderConfig

CFG = load_pool_config()
NOW = datetime(2026, 12, 24, 20, 0, tzinfo=timezone.utc)
SID = "s1"
LANES = {"agent": "operator_agent", "agent-deep": "operator_agent_deep"}


def lease(lid, wc, *, status="queued", role=None, priority="system", age=100, **kw):
    at = NOW - timedelta(seconds=age)
    return LeaseView(lid, wc, priority, status, at, role=role, queued_since=at,
                     granted_at=at if status in ("granted", "recalling") else None, **kw)


def debug_hold(lid="d", role="agent", **kw):
    return lease(lid, LANES[role], priority="background", kind="hold", debug_session=SID, **kw)


def run(leases, *, debug, lent=(), roles=None, **kw):
    cards = {c: CardLive(c, lent=c in lent) for c in CFG.cards}
    live = {r: RoleLive(r, True, 1, 131072) for r in CFG.roles}
    live.update(roles or {})
    return schedule(CFG, live, cards, leases, NOW, debug=debug, **kw)


def grants(ds):
    return {d.lease_id: d.role for d in ds if isinstance(d, Grant)}


def recalls(ds):
    return {d.lease_id: d for d in ds if isinstance(d, Recall)}


@pytest.mark.parametrize("wc", sorted(set(CFG.classes) - {"experiment"}))
@pytest.mark.parametrize("role", sorted(LANES))
@pytest.mark.parametrize("priority", ["urgent", "interactive", "system", "background"])
def test_no_class_without_the_session_ever_lands_on_an_open_debug_role(wc, role, priority):
    """Every class, every priority, card lent or not. This is the gate."""
    for lent in ((), tuple(CFG.cards)):
        ds = run([lease("x", wc, priority=priority)], debug={role: SID}, lent=lent)
        assert role not in grants(ds).values()


@pytest.mark.parametrize("role", sorted(LANES))
def test_a_debug_hold_gets_its_role_with_owners_waiting_and_cards_not_lent(role):
    owner = CFG.roles[role].owner[0]
    ds = run([lease("o", owner, age=5000), debug_hold(role=role)], debug={role: SID})
    assert grants(ds)["d"] == role
    assert grants(ds).get("o") != role


def test_a_debug_lease_runs_nowhere_else_and_is_refused_once_its_session_is_over():
    ds = run([debug_hold()], debug={})
    assert not grants(ds)
    assert [(d.lease_id, d.reason) for d in ds if isinstance(d, Unavailable)] == [("d", DEBUG_CLOSED)]
    assert not grants(run([debug_hold()], debug={"agent": "another-session"}))


def test_open_recalls_what_runs_there_and_waits_for_it_to_leave():
    running = lease("o", "agent", status="granted", role="agent", kind="hold", retryable=True)
    two = {"agent": RoleLive("agent", True, 2, 131072)}
    ds = run([running, debug_hold()], debug={"agent": SID}, roles=two)
    assert recalls(ds)["o"].reason == DEBUG_SESSION
    assert not grants(ds)   # a slot is free, but a test does not share the card with Orion's run


def test_a_run_cut_short_by_a_debug_lane_says_so_in_its_record():
    """Orion, PR #5894: past its grace it read recall_grace_exceeded, as if the run had been slow."""
    late = lease("o", "agent", status="recalling", role="agent", kind="hold", retryable=True, reason=DEBUG_SESSION,
                 recall_by=NOW - timedelta(seconds=1))
    assert [d for d in run([late], debug={"agent": SID}) if isinstance(d, Abort)] == [Abort("o", DEBUG_SESSION)]


def test_a_debug_seat_waits_for_borrowed_work_to_leave_too():
    """An owner's run would hold the seat back anyway (``owner_active``). A borrower's is held back only by G2."""
    assert not CFG.owns("agent", "agent-deep")
    two = {"agent-deep": RoleLive("agent-deep", True, 2, 131072)}
    for status in ("granted", "recalling"):
        running = lease("o", "agent", status=status, role="agent-deep", kind="hold", retryable=True,
                        recall_by=NOW + timedelta(seconds=60) if status == "recalling" else None)
        assert not grants(run([running, debug_hold(role="agent-deep")], debug={"agent-deep": SID}, roles=two))
    assert grants(run([debug_hold(role="agent-deep")], debug={"agent-deep": SID}, roles=two)) == {"d": "agent-deep"}


def test_no_owner_unlend_clock_car_session_or_urgent_work_recalls_a_debug_hold():
    hold = debug_hold(role="agent-deep", status="granted", age=40000)
    hold = LeaseView(**{**hold.__dict__, "role": "agent-deep"})
    waiting = [lease("o", "agent-deep", age=5000), lease("u", "agent", priority="urgent", kind="hold")]
    assert "d" not in recalls(run([hold, *waiting], debug={"agent-deep": SID}, body_session=True))


def test_close_recalls_the_hold_and_its_running_call_with_the_short_grace():
    hold = LeaseView(**{**debug_hold(status="granted").__dict__, "role": "agent"})
    call = lease("c", "operator_agent", status="granted", role="agent", priority="background", hold_lease_id="d",
                 debug_session=SID)
    for debug in ({}, {"agent": f"closed:{SID}"}):
        got = recalls(run([hold, call, lease("o", "memory_distill")], debug=debug))
        assert {k: v.reason for k, v in got.items()} == {"d": DEBUG_CLOSED, "c": DEBUG_CLOSED}
        assert got["d"].recall_by == NOW + timedelta(seconds=CFG.defaults.clawback_grace_sec)


def test_a_closed_lane_stays_shut_until_the_runtime_says_the_normal_model_is_back():
    work = [lease("o", "memory_distill")]
    assert not grants(run(work, debug={"agent": f"closed:{SID}"}))
    assert grants(run(work, debug={})) == {"o": "agent"}


def test_a_small_test_engine_does_not_refuse_orions_big_prompts():
    small = {"agent": RoleLive("agent", True, 1, 8192)}
    work = [lease("o", "memory_distill", min_ctx_tokens=60000)]
    ds = run(work, debug={"agent": SID}, roles=small, seen_ctx={"agent": 131072})
    assert not [d for d in ds if isinstance(d, Unavailable)]
    # without the lane the same small engine is a real refusal
    assert [d for d in run(work, debug={}, roles=small) if isinstance(d, Unavailable)]


def test_a_debug_hold_runs_its_own_calls():
    hold = LeaseView(**{**debug_hold(status="granted").__dict__, "role": "agent"})
    call = lease("c", "operator_agent", priority="background", hold_lease_id="d", debug_session=SID)
    assert grants(run([hold, call], debug={"agent": SID})) == {"c": "agent"}


def test_a_two_slot_lane_runs_two_debug_seats():
    """max_holds is about Orion's runs; a test may fill the lane it has to itself."""
    one = LeaseView(**{**debug_hold(status="granted").__dict__, "role": "agent"})
    two = {"agent": RoleLive("agent", True, 2, 131072)}
    assert CFG.roles["agent"].max_holds == 1
    assert grants(run([one, debug_hold("e")], debug={"agent": SID}, roles=two)) == {"e": "agent"}


def test_the_value_order_report_knows_the_lane_is_closed():
    """The report schedules the tick a second time in arrival order. Without the lane it would see a seat that is not
    there, and miss that the later want took the only one."""
    others = {r: RoleLive(r, False, 0) for r in CFG.classes["agent"].roles if r != "agent-deep"}
    others["agent"] = RoleLive("agent", True, 1, 131072)
    early, late = (lease(i, "agent", priority="background", age=age, kind="hold", want_net=net, want_family=fam)
                   for i, age, net, fam in (("early", 600, 0.2, "reading"), ("late", 60, 0.9, "curiosity")))
    ds = run([early, late], debug={"agent": SID}, roles=others, value=ValueOrderConfig(), lent=tuple(CFG.cards))
    assert grants(ds) == {"late": "agent-deep"}
    assert [(d.lease_id, d.jumped_lease_id) for d in ds if isinstance(d, Reordered)] == [("late", "early")]
