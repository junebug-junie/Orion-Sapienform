"""A concern no adapter claims, and a promise made outside a chat, taken on in the resident loop: offered -> taken on ->
ordered -> delivered -> the act closes 1. Fake bus, model, Hub and durable-runs. Hub's side of the same path:
services/orion-hub/tests/test_intention_order.py."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace

import pytest

from orion.prime.state import PrimeConcernV1, PrimeStateV1
from orion.schemas.intention import IntentionOrderV1, intention_run_id
from test_prime_attention_win_loop import make_acts, think
from test_prime_loop import T0, runtime

A, B = "e474869546ec4641", "a1b2c3d4e5f60718"
TURN = "turn:11111111-2222-4333-8444-555555555555"


def concern(cid, ref, text="the closet fan sounds different", **kw):
    return PrimeConcernV1(concern_id=cid, text=text, event_ref=ref, opened_at=T0, last_evidence_at=T0, **kw)


def take(cid, **move):
    return {"reading": "it still matters", "concerns": {"keep": [cid]},
            "move": {"kind": "take_on", "concern_id": cid, "why": "it still matters", **move}}


def rt_with(*concerns, answer, source, run="running"):
    pages = {f"http://dr:8121/runs/{intention_run_id(A)}": {"status": run}}
    rt = runtime(answer=answer, extra_pages=pages, pending={"origin": "self", "question": "something else"})
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True})
    rt.pages, plain = pages, rt.get_json
    rt.get_json = lambda url: pages[url] if url in pages else plain(url)
    rt.state = PrimeStateV1(concerns=list(concerns), pending_changes=["something changed"])
    rt.orders, rt.deliveries = [], []

    def post_json(url, body):
        if url.endswith("/api/intention/run"):
            rt.orders.append(IntentionOrderV1.model_validate(body))
            return {"concern_id": body["concern_id"], "run_id": body["run_id"], "status": "submitted", "source": source,
                    "route": "next_letter", "horizon_at": (rt.clock_box["now"] + timedelta(hours=24)).isoformat()}
        if url.endswith("/api/intention/deliver"):
            rt.deliveries.append(body)
            return {"concern_id": body["concern_id"], "status": "already_delivered", "stored": True, "reply_chars": 9}
        raise AssertionError(url)

    rt.post_json = post_json
    return rt


@pytest.mark.parametrize("ref,who,source", [
    ("orion_day_letter:2026-12-19#thread1", None, "own_choice"), ("dream_day:2026-12-19#new0", None, "own_choice"),
    (None, None, "own_choice"), (TURN, "consult", "turn_promise")])
def test_from_the_offer_to_the_closed_act(ref, who, source):
    rt = rt_with(concern(A, ref, turn_who=who), answer=take(A), source=source)
    asyncio.run(rt.tick())
    frame = rt.llm.calls[0]["user_prompt"]
    assert any(A in x and "you can take this on" in x for x in frame.splitlines())
    assert "You cannot send a question now" in frame and "can be taken on instead" in frame   # the slot is full
    [order] = rt.orders
    assert order.event_ref == (ref or f"prime_concern:{A}") and order.why == "it still matters"
    # The words travel only for the general take-on: a promise's come from Hub's own read, and an older Hub refuses the key.
    assert order.concern_text == ("the closet fan sounds different" if source == "own_choice" else None)
    [op] = rt.intentions.open
    assert op.source == source and op.route == "next_letter"
    assert "closet fan" not in rt.intentions.model_dump_json()
    rt.pages[f"http://dr:8121/runs/{intention_run_id(A)}"] = {"status": "completed"}
    rt.clock_box["now"] = T0 + timedelta(minutes=20)
    asyncio.run(rt.tick())
    assert rt.deliveries[-1]["route"] == "next_letter"
    [done] = rt.intentions.done
    assert done.outcome == "carried" and "next daily letter" in done.note
    [closed] = [a for k, a in make_acts(rt) if k == "act_closed"]
    assert closed["object_ref"] == f"intention:{A}" and closed["outcome"]["value"] == 1.0
    assert next(c for c in rt.state.concerns if c.concern_id == A).graded == "settled"


def test_a_second_general_take_on_waits_and_a_not_before_past_a_day_is_refused():
    rt = rt_with(concern(A, "orion_day_letter:2026-12-19#thread1"), concern(B, "dream_day:2026-12-19#new0"),
                 answer=take(A), source="own_choice")
    asyncio.run(rt.tick())
    think(rt, T0 + timedelta(minutes=10), take(B))
    assert [o.concern_id for o in rt.orders] == [A] and any("one at a time" in x for x in rt.state.recent_outcomes)
    late = rt_with(concern(A, None), answer=take(A, not_before=(T0 + timedelta(days=5)).isoformat()), source="own_choice")
    asyncio.run(late.tick())
    assert late.orders == [] and make_acts(late) == [] and any("too close" in x for x in late.state.recent_outcomes)
