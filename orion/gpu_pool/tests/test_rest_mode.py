"""Rule R1 (orion/gpu_pool/scheduler.py): work only a host powered down on purpose could serve is shed as
``shed:host_resting``, never timed out, aged out or counted as load."""
from __future__ import annotations

from datetime import timedelta

import pytest

from orion.gpu_pool.discovery import Probe, resolve_roles
from orion.gpu_pool.route_view import build_route_view
from orion.gpu_pool.scheduler import CardLive, DeadLetter, Recall, RoleLive, Shed, SwapLoad, Unavailable, schedule
from orion.gpu_pool.shed import REFLEX_REASONS, deferrable_queued, shed_held_queue, shed_reason_from_error
from orion.gpu_pool.tests.test_scheduler import CFG, T0, cards, grants, lease, live, of
from orion.gpu_pool.tests.test_scheduler_urgent import hold

CIRCE = frozenset(r for r in CFG.roles if CFG.role_host(r) == "circe")
HECATE = frozenset(CFG.roles) - CIRCE
BOTH = CIRCE | HECATE
LONG_AGO = CFG.defaults.backlog_max_age_sec + 60


LENT = cards(**{c: CardLive(c, lent=True) for c in CFG.lendable_cards("agent-deep")})


def run(leases, resting, crds=None):
    roles = live(**{r: RoleLive(r, False, 0) for r in resting})
    return schedule(CFG, roles, crds or cards(), leases, T0, resting=resting)


@pytest.mark.parametrize("priority", ["interactive", "urgent", "system", "background"])
def test_a_one_shot_request_is_refused_at_once_whatever_its_priority(priority):
    d = run([lease("chat", priority=priority, lease_id="q", deadline_at=T0 + timedelta(seconds=600))], BOTH)
    assert of(Unavailable, d) == [Unavailable("q", "shed:host_resting")] and grants(d) == {}


@pytest.mark.parametrize("status", ["queued", "retry_wait"])
def test_a_passed_deadline_names_the_rest_and_not_the_deadline(status):
    d = run([lease("chat", status, lease_id="q", deadline_at=T0 - timedelta(seconds=1))], BOTH)
    assert of(Unavailable, d) == [Unavailable("q", "shed:host_resting")]


def test_work_someone_comes_back_for_keeps_its_place_and_does_not_age_out():
    old = lease("agent", "backlogged", priority="background", lease_id="b", retryable=True, age=LONG_AGO)
    d = run([hold(lease_id="h"), old], BOTH)
    assert Shed("h", "shed:host_resting") in of(Shed, d)
    assert of(Unavailable, d) == [] and of(DeadLetter, d) == []
    # The same lease with nobody resting is dead-lettered: the rest is what keeps it.
    roles = live(**{r: RoleLive(r, False, 0) for r in BOTH})
    assert [x.lease_id for x in of(DeadLetter, schedule(CFG, roles, cards(), [old], T0))] == ["b"]


def test_a_class_with_a_role_on_an_awake_host_is_still_served():
    assert grants(run([lease("agent", lease_id="q")], CIRCE, LENT)) == {"q": "agent-deep"}
    # hecate is up but its cards are not lent: agent work may not go there, so it too waits on circe.
    assert of(Unavailable, run([lease("agent", lease_id="q")], CIRCE)) == [Unavailable("q", "shed:host_resting")]
    d = run([lease("agent-deep", lease_id="q"), lease("chat", lease_id="c")], HECATE)
    assert of(Unavailable, d) == [Unavailable("q", "shed:host_resting")] and grants(d) == {"c": "chat"}


def test_an_awake_host_that_is_simply_off_does_not_keep_work_waiting():
    """circe marked as resting, hecate off and not marked, its cards lent: nothing can serve agent work."""
    roles = live(**{r: RoleLive(r, False, 0) for r in BOTH})
    q = [lease("agent", lease_id="q"), lease("agent", "backlogged", lease_id="b", retryable=True, age=LONG_AGO)]
    d = schedule(CFG, roles, LENT, q, T0, resting=CIRCE)
    assert of(Unavailable, d) == [Unavailable("q", "shed:host_resting")] and of(DeadLetter, d) == []


def test_what_the_awake_host_cannot_do_waits_on_the_rest():
    d = run([lease("agent", lease_id="q", needs_vision=True)], CIRCE, LENT)
    seen = CFG.classes["agent"].roles
    assert "agent-deep" in seen and grants(d) == {} and of(Unavailable, d) == [Unavailable("q", "shed:host_resting")]


def test_a_run_whose_host_went_to_rest_gives_its_seat_back_and_its_own_call_says_why():
    h = hold("granted", "agent", lease_id="h")
    child = lease("agent", lease_id="c", hold_lease_id="h", deadline_at=T0 + timedelta(seconds=600))
    d = run([h, child], BOTH)
    assert of(Unavailable, d) == [Unavailable("c", "shed:host_resting")]
    assert [(r.lease_id, r.reason) for r in of(Recall, d)] == [("h", "host_resting")]
    assert of(Recall, schedule(CFG, live(), cards(), [h], T0)) == []


def test_no_seat_is_loaded_on_a_resting_host():
    waiting = [hold(lease_id=f"h{i}", age=LONG_AGO) for i in range(3)]
    assert of(SwapLoad, run(waiting, BOTH)) == []


def test_nobody_resting_changes_nothing():
    q = [lease("chat", lease_id="q"), hold(lease_id="h")]
    assert schedule(CFG, live(), cards(), q, T0) == schedule(CFG, live(), cards(), q, T0, resting=frozenset())


def test_discovery_and_the_route_view_say_resting_only_for_a_role_that_stopped_answering():
    probes = {"fast": Probe(True, {}, checked_at=T0)}
    rows, roles, _ = resolve_roles(CFG, {}, {}, probes, cards(), T0, 90, resting_hosts={"circe"})
    status = {r.role: r.status for r in rows}
    assert status["chat"] == "resting" and roles["chat"].healthy is False
    assert status["fast"] != "resting" and status["agent-deep"] != "resting"
    state = {"generated_at": T0.isoformat(), "cards": [], "roles": [r.model_dump(mode="json") for r in rows],
             "config": CFG.model_dump(mode="json", by_alias=True, exclude={"digest"})}
    routes = {r["id"]: r["status"] for r in build_route_view(state)["routes"]}
    assert routes["chat"] == "resting" and routes["agent-deep"] == "down"


def test_the_waiting_queue_is_held_not_load():
    """Arousal's S2 reads queue minus held: a night of rest must not read as strain."""
    rows = [{"lease_id": "a", "status": "queued", "work_class": "chat", "priority": "interactive"},
            {"lease_id": "b", "status": "queued", "work_class": "agent", "priority": "background", "kind": "hold"}]
    held, reason = shed_held_queue(rows, {}, reasons=REFLEX_REASONS, resting_classes=["chat"])
    assert (held, reason) == ({"chat": 1}, "host_resting")
    assert "chat" not in deferrable_queued(rows, {}, reasons=REFLEX_REASONS, resting_classes=["chat"])
    assert shed_held_queue(rows, {}, reasons=REFLEX_REASONS) == ({}, None)


def test_callers_read_the_refusal_as_on_purpose():
    assert shed_reason_from_error("gpu_pool_unavailable:shed:host_resting") == "host_resting"
