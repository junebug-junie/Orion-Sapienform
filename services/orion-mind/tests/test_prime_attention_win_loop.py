"""An attention win taken on, in the resident loop: one at a time, and the three ways the slot frees (acceptance checks 1, 5
and 5b of docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md). Fake bus, model, Hub and durable-runs."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace

from orion.attention.win_offers import offer_ref, win_id_for
from orion.prime import intention as it
from orion.prime.state import PrimeConcernV1, PrimeStateV1
from orion.prime.wake import PrimeChangeV1
from orion.schemas.intention import intention_run_id
from test_prime_loop import T0, runtime

A, B, C = "a" * 16, "b" * 16, "c" * 16
PROMISE = "d" * 16
HOUR = timedelta(hours=1)
WON = {A: T0, B: T0 + HOUR, C: T0 + 4 * HOUR}


def win(cid):
    return PrimeConcernV1(concern_id=cid, text="what woke me", event_ref=offer_ref(win_id_for("node:office_env", WON[cid])),
                          opened_at=WON[cid], last_evidence_at=WON[cid])


def promise():
    return PrimeConcernV1(concern_id=PROMISE, text="a thread I opened in a chat with Juniper",
                          event_ref="turn:a129b72f-e698-425a-a435-3388cd7cd759", opened_at=T0, last_evidence_at=T0)


def take(cid):
    return {"reading": "it woke me", "concerns": {"keep": [cid]},
            "move": {"kind": "take_on", "concern_id": cid, "why": "it woke me"}}


def rt_with(*concerns, run="running", refuse=None):
    pages = {f"http://dr:8121/runs/{intention_run_id(A)}": {"status": run}}
    rt = runtime(answer=take(A), extra_pages=pages)
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_INTENTION_TAKE_ON_ENABLED": True})
    rt.pages = pages
    plain = rt.get_json
    rt.get_json = lambda url: pages[url] if url in pages else plain(url)
    rt.state = PrimeStateV1(concerns=list(concerns), pending_changes=["something won my attention"])
    rt.orders, rt.deliveries, rt.cancels = [], [], []

    def post_json(url, body):
        if url.endswith("/api/intention/run"):
            rt.orders.append(body["concern_id"])
            if refuse:
                return {"concern_id": body["concern_id"], "status": "refused", "detail": refuse}
            return {"concern_id": body["concern_id"], "run_id": body["run_id"], "status": "submitted",
                    "source": "attention_win", "route": "next_letter",
                    "horizon_at": (rt.clock_box["now"] + 24 * HOUR).isoformat()}
        if url.endswith("/api/intention/deliver?reads=found"):
            rt.deliveries.append(body)
            return {"concern_id": body["concern_id"], "status": "already_delivered", "stored": True, "reply_chars": 9}
        if url.endswith("/cancel"):
            rt.cancels.append(url)
            return {"status": "cancelled"}
        raise AssertionError(url)

    rt.post_json = post_json
    return rt


def think(rt, when, answer):
    rt.llm.answer = answer
    rt.state = rt.state.model_copy(update={"pending_changes": [PrimeChangeV1(text="something changed")]})
    rt.clock_box["now"] = when
    asyncio.run(rt.tick())


def refusal(rt, cid, when):
    return it.take_on_refusal(cid, rt.state, rt.intentions, when, enabled=True)


def make_acts(rt):
    return [(k, a) for k, a in rt.bus.acts() if a["verb"] == "make"]


def test_a_stored_reply_closes_the_first_and_the_second_can_go():
    rt = rt_with(win(A), win(B), promise())
    asyncio.run(rt.tick())
    assert rt.orders == [A] and [o.source for o in rt.intentions.open] == ["attention_win"]
    think(rt, T0 + timedelta(minutes=10), take(B))
    # Refused before any act: no order, no act, and the concern is held and not spent.
    assert rt.orders == [A] and len(make_acts(rt)) == 1
    assert B in {c.concern_id for c in rt.state.concerns} and B not in {d.concern_id for d in rt.intentions.done}
    assert any("one at a time" in line for line in rt.state.recent_outcomes)
    rt.pages[f"http://dr:8121/runs/{intention_run_id(A)}"] = {"status": "completed"}
    rt.clock_box["now"] = T0 + timedelta(minutes=20)
    asyncio.run(rt.tick())
    assert rt.deliveries[-1]["route"] == "next_letter" and rt.deliveries[-1]["route_target"] is None
    assert rt.intentions.done[-1].outcome == "carried" and "next daily letter" in rt.intentions.done[-1].note
    assert "None" not in rt.intentions.done[-1].note
    [closed] = [a for k, a in make_acts(rt) if k == "act_closed"]
    assert closed["object_ref"] == f"intention:{A}" and closed["outcome"]["value"] == 1.0
    if rt.orders == [A]:   # the tick that closed the first may already have thought again and taken the second
        think(rt, T0 + timedelta(minutes=60), take(B))
    assert rt.orders == [A, B]


def test_a_stalled_run_holds_the_slot_until_its_horizon_then_only_a_late_enough_win_goes():
    async def scenario():
        rt = rt_with(win(A), win(B), win(C))
        await rt.tick()
        end = T0 + 24 * HOUR + timedelta(seconds=it.ACT_GRACE_SEC)
        before = end - timedelta(seconds=1)
        await rt._intention_step(rt.intentions.open[0], before)
        assert "one at a time" in refusal(rt, C, before)
        await rt._intention_step(rt.intentions.open[0], end)
        assert rt.intentions.open == [] and rt.intentions.done[-1].outcome == "expired"
        assert make_acts(rt)[-1][1]["outcome"]["value"] == 0.0
        assert refusal(rt, C, end) is None                       # won 4 h after the first
        aged = it.age_out(rt.state, rt.intentions, end)          # won 1 h after it: too late, and not a graded 0
        assert B not in {c.concern_id for c in aged.concerns}
        assert [d.concern_id for d in rt.intentions.done] == [A]
    asyncio.run(scenario())


def test_letting_the_stalled_one_go_cancels_its_run_and_frees_the_slot():
    rt = rt_with(win(A), win(B))
    asyncio.run(rt.tick())
    assert refusal(rt, B, T0 + timedelta(minutes=9)) is not None
    think(rt, T0 + timedelta(minutes=10), {"reading": "enough", "concerns": {"keep": [B],
                                           "drop": [{"concern_id": A, "why": "it stalled"}]}})
    assert rt.intentions.done[-1].outcome == "let_go" and len(rt.cancels) == 1
    assert refusal(rt, B, T0 + timedelta(minutes=11)) is None


def test_the_live_frame_stops_offering_a_second_win_and_still_offers_a_promise():
    rt = rt_with(win(A), win(B), promise())
    asyncio.run(rt.tick())
    think(rt, T0 + timedelta(minutes=10), {"reading": "r", "concerns": {"keep": [A, B, PROMISE]}})
    lines = [x for x in rt.llm.calls[-1]["user_prompt"].splitlines() if "you can take this on" in x]
    assert any(PROMISE in x for x in lines) and not any(B in x for x in lines)


def test_hub_refusing_a_win_with_no_offered_row_closes_zero_and_spends_the_concern():
    rt = rt_with(win(A), refuse="no offered win")
    asyncio.run(rt.tick())
    assert make_acts(rt)[-1][1]["outcome"]["value"] == 0.0
    assert [d.concern_id for d in rt.intentions.done] == [A] and "no offered win" in rt.intentions.done[-1].note
