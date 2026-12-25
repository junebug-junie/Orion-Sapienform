"""A need that reaches for a want, in the resident loop (orion/prime/wants.py; ORION_NEED_REACH_ENABLED). Off, Prime is given the same words to
the letter, whatever orion-durable-runs offers. Fake bus, model, Hub and durable-runs."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path

import pytest

from app.settings import Settings
from orion.prime.state import PrimeStateV1
from orion.schemas.orion_want import need_reach_id
from test_prime_attention_win_loop import make_acts
from test_prime_hunger_loop import EVENTS_URL, HUNGER_URL, IDLE, closed_note, hungry, surprise_page
from test_prime_loop import T0, runtime
from test_prime_own_choice_loop import A, concern, rt_with, take

WANT = "want_0123456789ab"
NEED_REF = "experience:prediction_surprise:x"  # surprise_page's
REACH = need_reach_id("surprise", NEED_REF, WANT)
BROUGHT = f"want:{WANT}:wantoffer_{REACH.removeprefix('needreach_')}"
OPEN = f"need:surprise:{need_reach_id('surprise', NEED_REF)}"
SAYS = {BROUGHT: ("want.touched", "a town to help define | for a need: prediction: the forecast missed"),
        OPEN: ("need.open", "prediction: the forecast missed | no want you hold is for this")}


def event(ref, family, label, **kw):
    return {"want_id": ref, "family": family, "event_ref": ref, "salience": 0.5, "net": 0.4, "value_rank": 0.4, "label": label,
            "decided_at": T0.isoformat(), "expires_at": (T0 + timedelta(hours=24)).isoformat(), "care_promoted": False, **kw}


OTHER = event("want:want_ba9876543210:wantoffer_000000000001", "want.touched", "a garden | touched by a talk")


def menu(*refs):
    listed = [OTHER, *(event(ref, *SAYS[ref]) for ref in refs)]
    return {"schema_version": "physiology.funded_event_wants.v1", "as_of": T0.isoformat(), "considered": 5, "funded_open": len(listed) + 1, "wants": listed}


def thinking(on, *refs, change=False, answer=IDLE, page=None):
    rt = hungry(runtime(answer=answer, extra_pages={HUNGER_URL: surprise_page(), EVENTS_URL: menu(*refs) if page is None else page}),
                PRIME_CONCERNS_FROM_EVENT_WANTS=True, PRIME_EVENT_WANTS_HOURS=24.0, PRIME_EVENT_WANTS_LIMIT=8, PRIME_INTENTION_TAKE_ON_ENABLED=True, **({} if on is None else {"ORION_NEED_REACH_ENABLED": on}))
    rt.state = PrimeStateV1(last_thought_at=T0 - timedelta(hours=1), seen_binding=[], pending_changes=["something changed"] if change else [])
    return rt


def tick(rt, minutes=0):
    rt.clock_box["now"] = T0 + timedelta(minutes=minutes)
    asyncio.run(rt.tick())
    return rt


@pytest.mark.parametrize("change", [False, True])
def test_switched_off_prime_is_given_the_same_words_to_the_letter(change):
    """None: a setting from before the switch. Neither it nor false lets a word of a need's offer through, nor delays a need's own wake."""
    [today] = tick(thinking(None, change=change)).llm.calls
    [off] = tick(thinking(False, BROUGHT, OPEN, change=change)).llm.calls
    assert off["system_prompt"].encode() == today["system_prompt"].encode() and off["user_prompt"].encode() == today["user_prompt"].encode()
    assert "want_ba9876543210" in off["user_prompt"] and "need:surprise:" not in off["user_prompt"]   # the ordinary offer stays
    on = tick(thinking(True, BROUGHT, OPEN, change=True)).llm.calls[0]
    assert BROUGHT in on["user_prompt"] and OPEN in on["user_prompt"] and on["system_prompt"] != off["system_prompt"]


def test_the_switch_ships_off_and_is_in_every_place_a_setting_must_be():
    service = Path(__file__).resolve().parents[1]
    assert Settings.model_fields["ORION_NEED_REACH_ENABLED"].default is False
    assert "\nORION_NEED_REACH_ENABLED=false\n" in (service / ".env_example").read_text()
    assert "ORION_NEED_REACH_ENABLED: ${ORION_NEED_REACH_ENABLED:-false}" in (service / "docker-compose.yml").read_text()


@pytest.mark.parametrize("ref", [BROUGHT, OPEN])
def test_switched_on_the_offer_wakes_prime_once_and_the_need_itself_does_not(ref):
    only = {**menu(ref), "wants": [event(ref, *SAYS[ref])]}
    rt = tick(thinking(True, page=only))
    [call] = rt.llm.calls
    assert closed_note(rt).startswith(f"woke: need:horizon {ref} |")
    assert NEED_REF in call["user_prompt"] and ref in call["user_prompt"]          # the need is shown beside what it brought
    assert {f"horizon:{ref}", f"surprise:{NEED_REF}"} <= set(rt.state.needs.fired)
    for minutes in (10, 60):
        tick(rt, minutes)
    rt.get_json = (lambda plain: lambda url: {**only, "wants": []} if url == EVENTS_URL else plain(url))(rt.get_json)
    assert len(tick(rt, 90).llm.calls) == 1                                        # nor when the offer is gone


def test_switched_on_a_need_with_no_offer_wakes_prime_after_a_few_minutes():
    none = {**menu(), "wants": []}
    rt = tick(thinking(True, page=none))
    assert rt.llm.calls == [] and tick(rt, 5).llm.calls == []
    assert closed_note(tick(rt, 7)).startswith(f"woke: need:surprise {NEED_REF}")
    assert len(tick(thinking(False, page=none)).llm.calls) == 1                    # off: at once, as today


def test_an_open_need_is_taken_on_through_the_general_road_and_the_act_names_no_goal():
    rt = rt_with(concern(A, OPEN), answer=take(A), source="own_choice")
    asyncio.run(rt.tick())
    [order] = rt.orders
    assert order.event_ref == OPEN and order.concern_text
    [(_, act)] = make_acts(rt)
    assert act.get("goal_ref") is None
    assert "hold one for this need, say a new one, or say that nothing is" in " ".join(rt.llm.calls[0]["system_prompt"].split())
