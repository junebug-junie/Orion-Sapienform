"""An offer of a want Orion holds, in the resident loop: it wakes Prime, becomes a concern, is taken on, and the act names the want.
Fake bus, model, Hub and durable-runs. The parts: orion/prime/tests/test_prime_wants.py."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace

from orion.schemas.intention import intention_run_id
from test_prime_attention_win_loop import make_acts, think
from test_prime_loop import T0
from test_prime_own_choice_loop import A, LETTER, concern, rt_with, take

WANT = "want_0123456789ab"
OFFER = f"want:{WANT}:wantoffer_0123456789ab"


def channels(rt):
    return [channel for channel, _ in [*rt.bus.published, *rt.bus.rpcs]]


def test_the_act_names_the_want_when_it_opens_and_when_it_closes_and_nothing_says_met():
    rt = rt_with(concern(A, OFFER), answer=take(A), source="own_choice")
    asyncio.run(rt.tick())
    [order] = rt.orders
    assert order.event_ref == OFFER
    call = rt.llm.calls[0]
    assert "is a want you said, with what touched it" in " ".join(str(v) for v in call.values())
    rt.pages[f"http://dr:8121/runs/{intention_run_id(A)}"] = {"status": "completed"}
    rt.clock_box["now"] = T0 + timedelta(minutes=20)
    asyncio.run(rt.tick())
    acts = make_acts(rt)
    assert [k for k, _ in acts] == ["act_opened", "act_closed"] and {a["goal_ref"] for _, a in acts} == {f"want:{WANT}"}
    assert rt.intentions.done[0].outcome == "carried"
    # Prime has no road to the want itself: only a turn's own dig want says met.
    assert channels(rt) and not any(c.startswith("orion:dig:want") for c in channels(rt))


def test_a_take_on_about_anything_else_names_no_goal():
    rt = rt_with(concern(A, LETTER), answer=take(A), source="own_choice")
    asyncio.run(rt.tick())
    [(_, act)] = make_acts(rt)
    assert act.get("goal_ref") is None
    assert "is a want you said, with what touched it" not in " ".join(str(v) for v in rt.llm.calls[0].values())


def test_an_undecided_want_leaves_the_list_and_nothing_is_written_about_the_want():
    rt = rt_with(concern(A, OFFER), answer={"reading": "r", "concerns": {"keep": [A]}}, source="own_choice")
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_CONCERN_DECIDE_ENABLED": True, "PRIME_CONCERN_DECIDE_HOURS": 2.0})
    think(rt, T0 + timedelta(minutes=40), {"reading": "r", "concerns": {"keep": [A]}})
    asked = next(x for x in rt.llm.calls[-1]["user_prompt"].splitlines() if "DECIDE IN THIS THOUGHT" in x)
    assert "wait: take it on" in asked and "The want stays as it is" in asked
    rt.clock_box["now"] = T0 + timedelta(minutes=121)
    asyncio.run(rt.tick())
    assert [c.concern_id for c in rt.state.concerns] == [] and rt.state.concern_record[-1].end == "faded"
    assert rt.orders == [] and make_acts(rt) == [] and channels(rt)
    assert not any(c.startswith("orion:dig:want") for c in channels(rt))
