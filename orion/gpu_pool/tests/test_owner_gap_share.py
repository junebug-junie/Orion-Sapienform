"""H7 (orion/gpu_pool/scheduler.py): the owner of a borrowed role shares the borrowing hold's gap.

Live 2026-12-07..12-08 (gpu_pool_events): session-roundup durable-run holds (class agent, system) on
the lent chat card were recalled owner_waiting 22 times in 24 h, often seconds after their grant, by
~10 s orion-mind calls (class chat, system) that H3 kept out of the hold's gap (equal priority).
Now such owner one-off calls run in the gap and do not recall the hold, unless one has waited
defaults.owner_gap_wait_sec (the valve that keeps Juniper's chat from starving)."""
from __future__ import annotations

from datetime import timedelta

import pytest

from orion.gpu_pool.scheduler import CardLive, Recall, RoleLive
from orion.gpu_pool.tests.test_scheduler import CFG, T0, cards, grants, lease, live, of, run

LENT = cards(gpu0=CardLive("gpu0", lent=True))
WAIT = CFG.defaults.owner_gap_wait_sec


def roundup(status="granted", role="chat", **kw):
    """A session-roundup durable-run hold borrowing chat."""
    return lease("agent", status, role, priority="system", kind="hold", retryable=True, lease_id="h",
                 granted_at=T0 - timedelta(seconds=60), **kw)


def busy_child():
    return lease("agent", "granted", "chat", priority="system", hold_lease_id="h", lease_id="c")


def mind(age=0, **kw):
    """An orion-mind call: chat class (owns chat), system priority, a one-off request."""
    return lease("chat", priority="system", lease_id="m", age=age, **kw)


def recalls(decisions):
    return [(r.lease_id, r.reason) for r in of(Recall, decisions)]


def with_wait(value):
    return CFG.model_copy(update={"defaults": CFG.defaults.model_copy(update={"owner_gap_wait_sec": value})})


def test_default_valve_is_thirty_seconds():
    assert WAIT == 30


# (a) the live case
def test_owner_system_call_uses_the_borrowed_holds_gap_and_does_not_recall_it():
    d = run([roundup(), mind()], crds=LENT)
    assert grants(d) == {"m": "chat"}
    assert recalls(d) == []


def test_owner_call_running_in_the_gap_is_not_demand():
    running = lease("chat", "granted", "chat", priority="system", lease_id="m")
    assert recalls(run([roundup(), running], crds=LENT)) == []


def test_owner_call_waiting_for_the_runs_call_in_flight_does_not_recall_yet():
    d = run([roundup(), busy_child(), mind(age=WAIT - 1)], crds=LENT)
    assert grants(d) == {}
    assert recalls(d) == []


def test_owner_call_takes_the_gap_before_the_runs_next_call():
    """Otherwise a chain of the run's calls (children jump the queue, H2) keeps the owner waiting."""
    nxt = lease("agent", priority="system", hold_lease_id="h", lease_id="c2")
    assert grants(run([roundup(), nxt, mind()], crds=LENT)) == {"m": "chat"}
    assert grants(run([roundup(), nxt, mind()], crds=LENT, cfg=with_wait(0))) == {"c2": "chat"}


# (b) the valve
def test_owner_call_waiting_past_the_valve_recalls_as_before():
    d = run([roundup(), busy_child(), mind(age=WAIT + 1)], crds=LENT)
    [r] = of(Recall, d)
    assert (r.lease_id, r.reason) == ("h", "owner_waiting")
    assert r.recall_by == T0 + timedelta(seconds=CFG.defaults.hold_clawback_grace_sec)


def test_the_valve_counts_from_queued_since_when_set():
    requeued = mind(age=600, queued_since=T0 - timedelta(seconds=5))
    assert recalls(run([roundup(), busy_child(), requeued], crds=LENT)) == []


def test_interactive_chat_waiting_past_the_valve_recalls():
    juniper = lease("chat", priority="interactive", lease_id="j", age=WAIT + 1)
    assert recalls(run([roundup(), busy_child(), juniper], crds=LENT)) == [("h", "owner_waiting")]


# (c) owner holds, unlending, urgent and operator holds keep the old rule
def test_owner_hold_still_recalls():
    owner_hold = lease("chat", priority="system", kind="hold", lease_id="oh")
    assert recalls(run([roundup(), owner_hold], crds=LENT)) == [("h", "owner_waiting")]


def test_unlent_card_still_recalls():
    assert ("h", "card_unlent") in recalls(run([roundup(), mind()], crds=cards()))


def test_urgent_borrowing_hold_is_still_recalled_by_an_owner_in_its_gap():
    u = lease("agent", "granted", "chat", priority="urgent", kind="hold", retryable=True, lease_id="u")
    d = run([lease("agent", "granted", "agent"), u, mind()], crds=LENT)
    assert grants(d) == {"m": "chat"}
    assert recalls(d) == [("u", "owner_waiting")]


def test_operator_hold_keeps_the_old_rule():
    op = lease("operator_chat", "granted", "chat", priority="background", kind="hold", lease_id="op")
    d = run([op, mind()], crds=LENT)
    assert grants(d) == {"m": "chat"}           # strictly higher priority: H3, as before
    assert recalls(d) == [("op", "owner_waiting")]


# (d) rollback
@pytest.mark.parametrize("off", [0, None])
def test_rollback_restores_the_old_rule(off):
    cfg = with_wait(off)
    d = run([roundup(), mind()], crds=LENT, cfg=cfg)
    assert grants(d) == {}                       # H3: equal priority may not use the gap
    assert recalls(d) == [("h", "owner_waiting")]
    running = lease("chat", "granted", "chat", priority="interactive", lease_id="j")
    assert recalls(run([roundup(), running], crds=LENT, cfg=cfg)) == [("h", "owner_waiting")]


# (e) non-owners keep H3
def _agent_busy():
    return lease("agent", "granted", "agent", lease_id="busy")


def test_non_owner_equal_priority_still_cannot_use_the_gap():
    other = lease("judge", priority="system", lease_id="x")   # judge borrows chat; its home (agent) is busy
    d = run([_agent_busy(), roundup(), other], crds=LENT)
    assert "x" not in grants(d)
    assert recalls(d) == []


def test_non_owner_strictly_higher_priority_still_can():
    other = lease("judge", priority="interactive", lease_id="x")
    assert grants(run([_agent_busy(), roundup(), other], crds=LENT)).get("x") == "chat"


# Review findings: multi-slot roles, run fairness, mixed borrowers
TWO = live(chat=RoleLive("chat", True, 2, 65536, True))


def _hold(cls, lid, age=60):
    return lease(cls, "granted", "chat", priority="system", kind="hold", retryable=True, lease_id=lid,
                 granted_at=T0 - timedelta(seconds=age))


def _call(cls, hold_id, lid, age=0):
    return lease(cls, priority="system", hold_lease_id=hold_id, lease_id=lid, age=age)


def test_owner_call_in_a_gap_is_charged_to_the_borrowing_hold_not_the_owners_own_run():
    own, borrow = _hold("chat", "O", age=10), _hold("agent", "B")
    running = lease("chat", "granted", "chat", priority="system", lease_id="m")
    d = run([own, borrow, running, _call("chat", "O", "oc"), _call("agent", "B", "bc")], roles=TWO, crds=LENT)
    assert grants(d) == {"oc": "chat"}


def test_one_waiting_owner_call_holds_back_one_runs_call_not_every_run():
    b1, b2 = _hold("agent", "B1"), _hold("agent", "B2", age=50)
    d = run([b1, b2, _call("agent", "B1", "c1"), _call("agent", "B2", "c2"), mind()], roles=TWO, crds=LENT)
    got = grants(d)
    assert got["m"] == "chat" and len(got) == 2


def test_a_runs_call_that_waited_past_the_valve_goes_before_the_owner():
    late = lease("agent", priority="system", hold_lease_id="h", lease_id="c2", age=WAIT + 1)
    assert grants(run([roundup(), late, mind()], crds=LENT)) == {"c2": "chat"}


def test_a_borrowing_one_off_on_the_role_keeps_the_old_rule():
    borrow = _hold("agent", "B")
    one_off = lease("judge", "granted", "chat", priority="interactive", lease_id="j")
    waiting = mind()
    d = run([borrow, one_off, waiting], roles=TWO, crds=LENT)
    assert ("B", "owner_waiting") in recalls(d) or ("j", "owner_waiting") in recalls(d)
