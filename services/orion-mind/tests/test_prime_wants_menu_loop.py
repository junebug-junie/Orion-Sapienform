"""Prime takes up a want nothing offered, in the running loop (app/prime_wants_side.py): it becomes a concern and a take-on in one thought, and
goes the road every take-on goes. Fake bus, model, Hub and durable-runs."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.settings import Settings
from orion.prime import wants_menu as wm
from orion.prime.state import MAX_CONCERNS
from orion.prime.wants import want_id_of
from test_prime_attention_win_loop import make_acts
from test_prime_hunger_loop import EVENTS_URL, closed_note
from test_prime_loop import T0
from test_prime_own_choice_loop import A, LETTER, concern, rt_with

POND, WALL = "want_0123456789ab", "want_ba9876543210"
LIST = {"wants": [{"want_id": POND, "words": "see the pond in winter", "held": True, "said_at": T0.isoformat()},
                  {"want_id": WALL, "words": "learn how the wall was built", "held": False, "said_at": T0.isoformat()}], "open_wants": 30}
EVENTS = {"schema_version": "physiology.funded_event_wants.v1", "as_of": T0.isoformat(), "considered": 0, "funded_open": 0, "wants": []}


def taking(want_id=WALL, why="I keep coming back to it", **kw):
    return {"reading": "a quiet hour", "concerns": {}, "move": {"kind": wm.MOVE_KIND, "want_id": want_id, "why": why}, **kw}


def think(*concerns, answer=None, listed=LIST, on=True, **settings):
    rt = rt_with(*concerns, answer=answer or taking(), source="own_choice")
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_CONCERNS_FROM_EVENT_WANTS": True, "PRIME_EVENT_WANTS_HOURS": 24.0, "PRIME_EVENT_WANTS_LIMIT": 8,
                              **({} if on is None else {"PRIME_WANTS_MENU_ENABLED": on}), **settings})
    plain, rt.asked = rt.get_json, []

    def get_json(url):
        rt.asked.append(url)
        if url.endswith(wm.LIST_PATH):
            if isinstance(listed, BaseException):
                raise listed
            return listed
        return EVENTS if url == EVENTS_URL else plain(url)
    rt.get_json = get_json
    asyncio.run(rt.tick())
    return rt


def test_a_want_nothing_offered_becomes_one_concern_one_act_and_one_order():
    rt = think()
    call = rt.llm.calls[0]
    assert f"{wm.HEADER} (" in call["user_prompt"] and "> learn how the wall was built" in call["user_prompt"] and wm.PROMPT in call["system_prompt"]
    [held] = rt.state.concerns
    assert want_id_of(held.event_ref) == WALL and held.text == "learn how the wall was built"
    [order] = rt.orders
    assert order.event_ref == held.event_ref and order.concern_text == held.text
    [(_, act)] = make_acts(rt)
    assert act["goal_ref"] == f"want:{WALL}"            # so the want's own story shows it
    assert f"move take_on {held.concern_id}" in closed_note(rt) and f"took up {WALL}" in closed_note(rt)


@pytest.mark.parametrize("on", [None, False])
def test_switched_off_nothing_is_read_said_or_done(on):
    off, never = think(on=on), think(on=None, listed=ConnectionError("down"))
    assert not [u for u in off.asked if u.endswith(wm.LIST_PATH)] and off.orders == [] and off.state.concerns == []
    assert (off.llm.calls[0]["system_prompt"], off.llm.calls[0]["user_prompt"]) == (never.llm.calls[0]["system_prompt"], never.llm.calls[0]["user_prompt"])
    assert "is not a move you have" in closed_note(off) and wm.MOVE_KIND not in off.llm.calls[0]["system_prompt"]


@pytest.mark.parametrize("listed", [ConnectionError("down"), {"wants": "x"}])
def test_an_unread_list_says_so_and_offers_no_move(listed):
    rt = think(listed=listed)
    assert "could not be read" in rt.llm.calls[0]["user_prompt"].split(wm.HEADER)[1][:200] and "is not a move you have" in closed_note(rt)


@pytest.mark.parametrize("answer,says", [(taking("want_ffffffffffff"), "there is no want"), (taking(why=" "), "does not say why")])
def test_a_move_that_can_not_go_is_told_and_leaves_nothing_behind(answer, says):
    rt = think(answer=answer)
    assert says in closed_note(rt) and rt.orders == [] and rt.state.concerns == [] and any(says in o for o in rt.state.recent_outcomes)


def test_a_want_that_is_a_concern_already_is_not_listed_and_a_full_house_is_told():
    ref = f"want:{WALL}:wantoffer_000000000001"
    assert WALL not in think(concern(A, ref)).llm.calls[0]["user_prompt"].split(wm.HEADER)[1]
    full = [concern(f"{n:032x}", LETTER.replace("#thread1", f"#thread{n}")) for n in range(MAX_CONCERNS)]
    rt = think(*full)
    assert "every slot" in closed_note(rt) and rt.orders == []
    # Dropping one in the same thought makes the room.
    rt = think(*full, answer=taking(concerns={"drop": [{"concern_id": full[0].concern_id, "why": "done"}]}))
    assert [want_id_of(c.event_ref) for c in rt.state.concerns].count(WALL) == 1 and len(rt.orders) == 1


def test_the_switch_is_in_every_place_a_setting_must_be():
    service = Path(__file__).resolve().parents[1]
    assert Settings.model_fields["PRIME_WANTS_MENU_ENABLED"].default is False
    assert "\nPRIME_WANTS_MENU_ENABLED=true\n" in (service / ".env_example").read_text()
    assert "PRIME_WANTS_MENU_ENABLED: ${PRIME_WANTS_MENU_ENABLED:-false}" in (service / "docker-compose.yml").read_text()
