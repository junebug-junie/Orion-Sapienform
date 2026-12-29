"""What a short Fluid call waits behind on Orion's main model. The real pool file, the real scheduler, one slot.

The deeper turn behind a short reply runs on the same model. It holds nothing for the length of the turn: each of its model
calls takes its own lease (``lease_scope="call"``, orion/hub/durable_chat_submit.py).
"""
from __future__ import annotations

from datetime import timedelta

import pytest

from orion.gpu_pool.config import load_pool_config
from orion.gpu_pool.scheduler import Recall
from orion.gpu_pool.tests.test_scheduler import T0, cards, grants, lease, live, of, run
from orion.gpu_pool.scheduler import CardLive

CFG = load_pool_config()


def _call(route: str, *, age: float = 0, **kw):
    spec = CFG.routes[route]
    return lease(spec.work_class, priority=spec.priority, age=age, **kw)


def _on_card(route: str, **kw):
    return _call(route, status="granted", role="chat", granted_at=T0, **kw)


@pytest.mark.parametrize("running", ["harness", "chat", "prime", "thin_turn"])
def test_a_short_call_waits_for_the_call_in_flight_whoever_made_it(running):
    """Priority orders the queue. It does not cut a running call short: not a step of the deeper turn, not Prime's thought."""
    out = run([_on_card(running, lease_id="now"), _call("thin_turn", lease_id="short", age=600)])
    assert grants(out) == {} and of(Recall, out) == []


def test_after_it_the_short_call_goes_before_the_deeper_turns_next_call_and_before_prime():
    # The deeper turn asks for its next call only after the last one ended, so it is always the younger of the two.
    waiting = [_call("harness", lease_id="deep", age=0), _call("prime", lease_id="prime", age=30),
               _call("prime_starved", lease_id="starved", age=90), _call("thin_turn", lease_id="short", age=2)]
    assert grants(run(waiting)) == {"short": "chat"}


def test_a_deeper_turns_call_that_waited_longer_goes_first():
    """Same priority: the older one. So at worst a short call waits for one call in flight and one of the deeper turn's."""
    assert grants(run([_call("harness", lease_id="deep", age=5), _call("thin_turn", lease_id="short", age=2)])) == {"deep": "chat"}


def test_a_background_run_that_borrows_the_card_lets_the_short_call_into_its_gap():
    hold = lease("agent", "granted", "chat", priority="background", kind="hold", lease_id="run", granted_at=T0 - timedelta(seconds=60))
    out = run([hold, _call("thin_turn", lease_id="short", age=1)], crds=cards(gpu0=CardLive("gpu0", lent=True)))
    assert grants(out) == {"short": "chat"} and of(Recall, out) == []


def test_the_main_model_has_one_slot():
    assert live()["chat"].slots == 1    # what every test here rests on; the live pool says the same (/v1/pool)
