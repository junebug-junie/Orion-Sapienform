"""One counted call of a commissioned run: every gate, and what each no costs (app/commission_calls.py)."""
from __future__ import annotations

import asyncio
import sys
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_call_budget_sweeper import counter_db, needs_postgres  # noqa: E402
from test_exploration_pick import ASK, FUNDED, T0, Rig as PickRig, reply  # noqa: E402

from app.commission_calls import FAMILY, LANES, PRODUCER, ROUTE, CommissionCalls, Lost, Wait, lane_full  # noqa: E402
from orion.core.bus.async_service import RpcNoListener, RpcPublishedToNobody  # noqa: E402
from orion.exploration.call_budget import InMemoryCallBudget  # noqa: E402
from orion.exploration.lane_rule import lane_rule  # noqa: E402
from orion.gpu_pool.config import load_pool_config  # noqa: E402
from orion.physiology.binding import BINDING_PRODUCERS  # noqa: E402

RUN = "exploration-commission-r1"


class Rig:
    def __init__(self, *, share=80, decision=FUNDED, answer=None, market=True, prime=None, lane=None):
        self.at, self.bids, self.calls, self.released, self.budget = T0, [], [], [], None
        self.decision, self.answer, self.prime, self.lane = decision, answer if answer is not None else reply("{}"), prime, lane

        def budget(conn, config):
            self.budget = self.budget or InMemoryCallBudget(config)
            return self.budget

        async def prime_no():
            return self.prime
        self.it = CommissionCalls(lambda: "dsn", share, market=lambda: self if market else None, call=self.call, prime_no=prime_no,
                                  connect=lambda dsn: nullcontext(SimpleNamespace(execute=lambda sql: None)), budget=budget,
                                  lane=lambda conn: self.lane, now=lambda: self.at)

    async def bid(self, want):
        self.bids.append(want)
        return self.decision

    def release(self, want_id):
        self.released.append(want_id)

    async def call(self, verb, metadata, route, **kw):
        self.calls.append((verb, metadata, route, kw))
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer

    def plan(self, n=4):
        asyncio.run(self.it.plan(RUN, "investigation", n))

    def ask(self):
        return asyncio.run(self.it.ask(RUN, "investigation", "investigate_thread", "commission_prompt", "the prompt", want_since=self.at,
                                       object_ref="prime_thought:t"))

    def used(self):
        s = self.budget.snapshot(self.at)
        return s.total_used_24h

    def waiting(self):
        return len(self.budget.planned_calls(RUN)[1])


def test_the_calls_are_planned_once_and_each_one_sent_is_billed_once():
    rig = Rig(answer=reply('{"a": 1}'))
    rig.plan()
    rig.plan()                                  # a restart plans again and finds the plan
    assert (rig.used(), rig.waiting()) == (4, 4)
    got = rig.ask()
    assert (got.text, got.served_by) == ('{"a": 1}', "fast-1") and (rig.used(), rig.waiting()) == (4, 3)
    [(verb, metadata, route, kw)] = rig.calls
    assert (verb, metadata, route) == ("investigate_thread", {"commission_prompt": "the prompt"}, ROUTE)
    [want] = rig.bids
    assert (want.family, want.producer) == (FAMILY, PRODUCER) and PRODUCER in BINDING_PRODUCERS and rig.released == [RUN]
    assert asyncio.run(rig.it.give_back(RUN)) == 3 and (rig.used(), rig.waiting()) == (1, 0)
    assert rig.ask().text and rig.used() == 2    # with no planned call left it takes one more, inside the share


def test_no_share_plans_nothing():
    rig = Rig(share=0)
    with pytest.raises(Wait, match="exploration_share"):
        rig.plan()
    assert rig.used() == 0 and rig.calls == []


@pytest.mark.parametrize("kw,why", [
    ({"prime": "prime: body strained"}, "prime: body strained"), ({"lane": "lane_full: a agent request has waited 700 s"}, "lane_full"),
    ({"decision": None}, "body: no_answer"), ({"decision": SimpleNamespace(outcome="deferred", reason="lane_full", net=0.1)}, "body: lane_full"),
    ({"market": False}, "body_market_off"), ({"answer": RpcPublishedToNobody("nobody")}, "not_sent"),
    ({"answer": reply(raw={"error": "gpu_pool_unavailable"}, ok=False, served_by=None)}, "no_model"),
])
def test_a_no_costs_nothing_and_says_which_gate(kw, why):
    rig = Rig(**kw)
    rig.plan()
    with pytest.raises(Wait, match=why):
        rig.ask()
    sent = "answer" in kw
    assert len(rig.calls) == int(sent)
    assert rig.used() == rig.waiting() and rig.waiting() in (3, 4)      # what is held is only what was never sent
    if "prime" in kw or "lane" in kw:
        assert rig.bids == [] and rig.waiting() == 4


@pytest.mark.parametrize("step", ["planned_calls", "claim_hourly_slot", "mark_dispatched", "bid"])
def test_a_counter_or_a_market_that_breaks_before_the_call_makes_it_wait(step):
    rig = Rig()
    rig.plan()

    def broken(*_, **__):
        raise ConnectionError("gone")
    setattr(rig if step == "bid" else rig.budget, step, broken)
    with pytest.raises(Wait, match="body: no_answer .ConnectionError" if step == "bid" else "counter_unavailable: ConnectionError"):
        rig.ask()
    assert rig.calls == []


def test_a_bill_that_can_not_be_settled_does_not_lose_the_reply():
    rig = Rig(answer=reply('{"a": 1}'))
    rig.plan()

    def broken(*_, **__):
        raise ConnectionError("gone")
    rig.budget.mark_consumed = tried = Mock(side_effect=broken)
    assert rig.ask().text == '{"a": 1}' and len(rig.calls) == 1 and rig.used() == 4        # still counted
    assert tried.called


def test_a_full_hour_keeps_the_planned_call_and_waits():
    rig = Rig()
    rig.at = T0 + timedelta(hours=15)           # daytime in Denver
    rig.plan()
    for i in range(rig.budget.config.daytime_hourly_limit):     # the hour is full of other work
        assert rig.budget.reserve_call("replicant", 0, rig.at, caller_ref=f"other:{i}").allowed
    with pytest.raises(Wait, match="hourly"):
        rig.ask()
    assert rig.waiting() == 4 and rig.calls == [] and rig.bids == []


@pytest.mark.parametrize("answer", [TimeoutError(), RpcNoListener("late"), reply("", ok=True), reply("x", ok=False)])
def test_a_call_that_may_have_run_is_billed_and_lost(answer):
    rig = Rig(answer=answer)
    rig.plan()
    with pytest.raises(Lost):
        rig.ask()
    assert (rig.used(), rig.waiting()) == (4, 3) and rig.released == [RUN]


def test_a_run_that_is_stopped_in_its_call_still_bills_it():
    rig = Rig(answer=asyncio.CancelledError())
    rig.plan()
    with pytest.raises(asyncio.CancelledError):
        rig.ask()
    assert (rig.used(), rig.waiting()) == (4, 3)


def test_the_pool_may_place_a_call_only_where_its_bid_says():
    cfg = load_pool_config(Path(__file__).resolve().parents[3] / "config/gpu_pool.yaml")
    assert cfg.classes[cfg.routes[ROUTE].work_class].roles == LANES and "chat" not in LANES


def test_an_unread_pool_is_not_a_free_lane():
    def gone(*_):
        raise ConnectionError("no")
    assert lane_full(SimpleNamespace(execute=gone), lane_rule(ROUTE)) == "lane_unread: ConnectionError"


def test_the_explorers_pick_reads_the_lane_only_when_it_is_told_to():
    rig = PickRig()
    assert rig.picker._lane_full is None and rig.pick().outcome == "picked"
    held = PickRig()
    held.picker._lane_full = lambda conn: "lane_full: a fast request has waited 700 s"
    got = held.pick()
    assert (got.outcome, got.reason) == ("refused", "lane_full: a fast request has waited 700 s")
    assert held.bids == [] and held.calls == [] and held.used() == 0 and ASK.pick_id


@needs_postgres
def test_the_plan_is_found_again_in_the_real_table():
    from orion.exploration.call_budget import CallBudgetConfig, PostgresCallBudget

    with counter_db() as (conn, _):
        budget = PostgresCallBudget(conn, CallBudgetConfig(exploration_share=80))
        assert budget.planned_calls(RUN) == (False, [])
        ids = budget.reserve_planned_calls("investigation", 3, 3, T0, caller_ref=f"commission:{RUN}", plan_batch_id=RUN).call_ids
        assert budget.planned_calls(RUN) == (True, list(ids))
        assert budget.claim_hourly_slot(ids[0], T0).allowed and budget.mark_dispatched(ids[0], T0)
        assert budget.planned_calls(RUN) == (True, list(ids[1:]))
