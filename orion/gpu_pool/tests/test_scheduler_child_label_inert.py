"""Since #4217 a hold's own calls (children) carry the hold's priority: a background run's calls read
'background', not their route's 'system'. Orion's review of #4265 (round 2, Q3) asked whether the
scheduler's label rules (H3 idle gaps, H5 background drain grace, U4 shed) now treat them differently.
They cannot: a child is placed by H2 in arrival order, kept out of the H5 demand list, skipped by
the H3 gap rule (that rule needs hold_lease_id None), and never shed (U4 needs hold_lease_id None).
This gate runs the real scheduler on mixed queues with every child labelled 'system' and again
labelled 'background', with and without a background shed, and requires the same decisions."""
from __future__ import annotations

import dataclasses

import pytest

from orion.gpu_pool.scheduler import CardLive, schedule
from orion.gpu_pool.tests.test_scheduler import CFG, T0, cards, lease, live


def _hold(lid, status="granted", role="agent", priority="background", **kw):
    return lease("agent", status, role, priority=priority, kind="hold", retryable=True, lease_id=lid, **kw)


def _child(hold_id, lid, status="queued", role=None, work_class="agent", age=0):
    return lease(work_class, status, role, priority="system", hold_lease_id=hold_id, lease_id=lid, age=age)


SCENARIOS = {
    "idle_hold_child_and_one_shots": lambda: [
        _hold("h"), _child("h", "c", age=1),
        lease("agent", priority="background", lease_id="bg", age=5),
        lease("agent", priority="interactive", lease_id="i", age=3)],
    "busy_hold_second_child_waits": lambda: [
        _hold("h"), _child("h", "c1", "granted", "agent"), _child("h", "c2", age=2),
        lease("agent", priority="system", lease_id="s", age=4)],
    "two_holds_children_on_both": lambda: [
        _hold("h1"), _hold("h2", role="agent-gpu2"), _child("h1", "a"), _child("h2", "b"),
        lease("metacog", priority="background", lease_id="m"), lease("fast", priority="system", lease_id="f")],
    "swap_seat_with_background_owner_waiting": lambda: [
        _hold("h", role="agent-gpu2"), _child("h", "c"),
        lease("diffusion", priority="background", lease_id="d", age=30)],
    "recalling_hold_still_finishes_its_node": lambda: [
        _hold("h", status="recalling", recall_by=T0), _child("h", "c"),
        lease("agent", priority="interactive", lease_id="i")],
}


def _relabel(leases, priority):
    return [dataclasses.replace(l, priority=priority) if l.hold_lease_id else l for l in leases]


@pytest.mark.parametrize("shed", [None, {"background": "shed:orion_self_shed"}])
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_a_childs_label_never_changes_a_decision(name, shed):
    leases = SCENARIOS[name]()
    crds = cards(gpu2=CardLive("gpu2", swapped_in={"agent-gpu2"}))

    def decide(ls):
        return [repr(d) for d in schedule(CFG, live(), crds, ls, T0, shed=shed)]

    before = decide(_relabel(leases, "system"))
    after = decide(_relabel(leases, "background"))
    assert before == after, name
    assert any(l.hold_lease_id for l in leases)
