"""The picker's order and its bill (issue #5619): counter, body, cortex, and a place given back when no model ran."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app.exploration_pick import ExplorationPicker
from orion.exploration.call_budget import InMemoryCallBudget
from orion.physiology.binding import BINDING_PRODUCERS
from orion.schemas.exploration import ExplorationPickRequestV1

T0 = datetime(2026, 12, 22, 3, tzinfo=timezone.utc)
ASK = ExplorationPickRequestV1(pick_id="a" * 32, start={"ref": "memory_episode:s", "kind": "memory", "label": "start"},
                               options=[{"ref": f"memory_episode:{x}", "kind": "memory", "label": f"about {x}"} for x in "abc"])
FUNDED = SimpleNamespace(outcome="funded", reason="net_positive", net=0.4)


def reply(text='{"choice": 2}', *, ok=True, raw=None, served_by="fast-1"):
    return {"ok": ok, "status": "success" if ok else "fail", "final_text": text,
            "steps": [{"result": {"LLMGatewayService": {"raw": raw if raw is not None else {"choices": [1]}, "meta": {"served_by": served_by}}}}]}


class Rig:
    def __init__(self, *, share=80, decision=FUNDED, answer=None, market=True):
        self.at, self.bids, self.calls, self.released = T0, [], [], []
        self.budget = None
        self.decision, self.answer = decision, answer if answer is not None else reply()

        def budget(conn, config):
            self.budget = self.budget or InMemoryCallBudget(config)
            return self.budget
        self.picker = ExplorationPicker("dsn", share, market=lambda: self if market else None, call=self.call,
                                        connect=lambda dsn: nullcontext(SimpleNamespace(execute=lambda sql: None)), budget=budget,
                                        now=lambda: self.at)
        self.at = T0 + timedelta(hours=1)

    async def bid(self, want):
        self.bids.append(want)
        return self.decision

    def release(self, want_id):
        self.released.append(want_id)

    async def call(self, verb, metadata, route, **kw):
        self.calls.append((verb, metadata, route, kw))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def pick(self):
        return asyncio.run(self.picker.pick(ASK))

    def used(self):
        return self.budget.snapshot(self.at).explorer_used_24h


def test_a_pick_is_counted_once_and_the_next_one_waits_its_turn():
    rig = Rig()
    got = rig.pick()
    assert (got.outcome, got.ref, got.served_by) == ("picked", "memory_episode:b", "fast-1")
    assert rig.used() == 1 and rig.released == [ASK.pick_id] and rig.bids[0].producer in BINDING_PRODUCERS
    assert rig.bids[0].opened_at == T0          # the want is as old as the wait, or it would rank 0 for ever
    verb, metadata, route, kw = rig.calls[0]
    assert (verb, route) == ("explore_next_step", "quick_background") and "ref" not in metadata["options"][0]
    rig.at += timedelta(minutes=17)
    assert rig.pick().reason == "paced" and len(rig.calls) == 1
    rig.at += timedelta(minutes=2)
    assert rig.pick().outcome == "picked" and rig.used() == 2


def test_a_share_of_zero_touches_nothing():
    rig = Rig(share=0)
    assert rig.pick().reason == "exploration_share_zero" and rig.budget is None and not rig.bids and not rig.calls


@pytest.mark.parametrize("decision", [None, SimpleNamespace(outcome="deferred", reason="price", net=-0.1),
                                      SimpleNamespace(outcome="deferred", reason="physiology_unavailable", net=None)])
def test_a_no_from_the_body_gives_the_place_back_and_sends_nothing(decision):
    rig = Rig(decision=decision)
    assert rig.pick().reason.startswith("body: ") and not rig.calls and rig.used() == 0
    assert rig.pick().reason == "paced"         # not asked again at once
    rig.at += timedelta(minutes=3)
    rig.decision = FUNDED
    assert rig.pick().outcome == "picked"       # the refusal did not restart the 18 minutes


def test_no_card_is_given_back_and_an_unknown_end_is_counted():
    rig = Rig(answer=reply(ok=False, raw={"error": "gpu_pool_unavailable"}, served_by=None))
    assert rig.pick().reason.startswith("no_model") and rig.used() == 0
    rig = Rig(answer=TimeoutError("no reply"))
    assert rig.pick().reason.startswith("failed: TimeoutError") and rig.used() == 1 and rig.released


@pytest.mark.parametrize("text", ["", "b", '{"choice": 4}', '{"choice": true}', "[]"])
def test_an_unusable_answer_is_a_counted_refusal(text):
    rig = Rig(answer=reply(text))
    assert rig.pick().reason.startswith("unusable_answer") and rig.used() == 1


def test_zero_is_stop():
    assert Rig(answer=reply('{"choice": 0}')).pick().outcome == "stopped"
