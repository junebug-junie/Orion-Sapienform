"""Prime takes up a want nothing offered, in the running loop (app/prime_wants_side.py): it becomes a concern and a take-on in one thought, and
goes the road every take-on goes. Fake bus, model, Hub and durable-runs."""
from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.settings import Settings
from orion.prime import wants_menu as wm
from orion.prime.intention import INTENTION_COMPONENT, PrimeIntentionDoneV1, PrimeIntentionsStateV1
from orion.prime.readings import PRIME_READINGS_KEY, parse_readings
from orion.prime.state import MAX_CONCERNS
from orion.prime.wants import want_id_of
from test_prime_attention_win_loop import make_acts
from test_prime_hunger_loop import EVENTS_URL, closed_note
from test_prime_loop import T0
from test_prime_own_choice_loop import A, LETTER, concern, rt_with

POND, WALL = "want_0123456789ab", "want_ba9876543210"
LIST = {"wants": [{"want_id": POND, "words": "see the pond in winter", "held": True, "said_at": T0.isoformat()},
                  {"want_id": WALL, "words": "learn how the wall was built", "held": False, "said_at": T0.isoformat()}], "open_wants": 30,
        "drawn_from": (T0 - timedelta(hours=2)).isoformat(), "named": 4, "names_read": True}
EVENTS = {"schema_version": "physiology.funded_event_wants.v1", "as_of": T0.isoformat(), "considered": 0, "funded_open": 0, "wants": []}


def taking(want_id=WALL, why="I keep coming back to it", **kw):
    return {"reading": "a quiet hour", "concerns": {}, "move": {"kind": wm.MOVE_KIND, "want_id": want_id, "why": why}, **kw}


def think(*concerns, answer=None, listed=LIST, on=True, prepare=lambda rt: None, **settings):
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
    prepare(rt)
    asyncio.run(rt.tick())
    return rt


def test_a_want_nothing_offered_becomes_one_concern_one_act_and_one_order():
    rt = think()
    call = rt.llm.calls[0]
    assert f"{wm.HEADER} (" in call["user_prompt"] and "> learn how the wall was built" in call["user_prompt"] and wm.PROMPT in call["system_prompt"]
    assert "These changed 2 hours ago" in call["user_prompt"] and "4 more are never shown here" in call["user_prompt"]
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
    assert "is not a move you have" in closed_note(off)
    assert not [x for x in (wm.MOVE_KIND, wm.HEADER) if x in off.llm.calls[0]["system_prompt"] + off.llm.calls[0]["user_prompt"]]


@pytest.mark.parametrize("listed", [ConnectionError("down"), {"wants": "x"}])
def test_an_unread_list_says_so_and_offers_no_move(listed):
    rt = think(listed=listed)
    assert "could not be read" in rt.llm.calls[0]["user_prompt"].split(wm.HEADER)[1][:200] and "is not a move you have" in closed_note(rt)


def test_names_that_could_not_be_read_leave_the_held_want_and_say_so():
    rt = think(listed={**LIST, "wants": LIST["wants"][:1], "names_read": False}, answer=taking(POND))
    assert "see the pond in winter" in rt.llm.calls[0]["user_prompt"] and "names of the people you know could not be read" in rt.llm.calls[0]["user_prompt"]
    assert [want_id_of(c.event_ref) for c in rt.state.concerns] == [POND]


def test_the_list_of_an_older_durable_runs_which_checks_no_names_is_not_shown():
    old = {k: LIST[k] for k in ("wants", "open_wants")}
    rt = think(listed=old)
    prompt = rt.llm.calls[0]["user_prompt"]
    assert "(could not be read: ValidationError)" in prompt and "see the pond" not in prompt and "learn how the wall" not in prompt
    assert rt.state.concerns == []


@pytest.mark.parametrize("answer,says", [(taking("want_ffffffffffff"), "there is no want"), (taking(why=" "), "does not say why")])
def test_a_move_that_can_not_go_is_told_and_leaves_nothing_behind(answer, says):
    rt = think(answer=answer)
    assert says in closed_note(rt) and rt.orders == [] and rt.state.concerns == [] and any(says in o for o in rt.state.recent_outcomes)


def test_the_thoughts_record_keeps_which_wants_it_was_shown():
    def recorded(*concerns, **kw):
        kept = []

        def watch(rt):
            plain = rt._post_thought_attention

            async def post():
                kept.append(dict(rt._thought_attention))
                await plain()
            rt._post_thought_attention = post
        think(*concerns, prepare=watch, **kw)
        return kept[0]["wants_listed"]
    assert recorded() == [POND, WALL] and recorded(concern(A, f"want:{WALL}:wantoffer_000000000001")) == [POND]
    assert recorded(on=False) is None is recorded(listed=ConnectionError("down"))       # not the same as an empty list
    assert recorded(listed={**LIST, "wants": [], "open_wants": 0}) == []


def test_a_want_that_is_a_concern_already_is_not_listed_and_a_full_house_is_told():
    ref = f"want:{WALL}:wantoffer_000000000001"
    assert WALL not in think(concern(A, ref)).llm.calls[0]["user_prompt"].split(wm.HEADER)[1]
    full = [concern(f"{n:032x}", LETTER.replace("#thread1", f"#thread{n}")) for n in range(MAX_CONCERNS)]
    rt = think(*full)
    assert "every slot" in closed_note(rt) and rt.orders == []
    # Dropping one in the same thought makes the room.
    rt = think(*full, answer=taking(concerns={"drop": [{"concern_id": full[0].concern_id, "why": "done"}]}))
    assert [want_id_of(c.event_ref) for c in rt.state.concerns].count(WALL) == 1 and len(rt.orders) == 1


def refuse_at_the_gate(rt):
    async def no(*_a, **_k):
        return "the gate said no"
    rt._move_refusal = no


def lose_the_act(rt):
    plain = rt._open

    async def lost(act, component, **kw):
        return False if component == INTENTION_COMPONENT else await plain(act, component, **kw)
    rt._open = lost


@pytest.mark.parametrize("prepare,says", [(refuse_at_the_gate, "the gate said no"), (lose_the_act, "was not recorded")])
def test_a_take_up_that_is_refused_late_leaves_no_concern_and_says_nothing_was_taken_up(prepare, says):
    rt = think(prepare=prepare)
    assert rt.orders == [] and rt.state.concerns == [] == rt.state.waiting and any(says in line for line in rt.state.recent_outcomes)
    assert "took up" not in closed_note(rt)
    [reading], _ = parse_readings(rt.bus.redis.kv[PRIME_READINGS_KEY])
    assert reading.took_up == [] == reading.still_held
    [taken], _ = parse_readings(think().bus.redis.kv[PRIME_READINGS_KEY])
    assert [h.text for h in taken.took_up] == ["learn how the wall was built"]


def told_to_the_gate(prepare=lambda rt: None, **kw):
    told = []

    def ready(rt):
        async def keep(request):
            told.append(request)
        prepare(rt)
        rt._tell_gate = keep
    rt = think(prepare=ready, PRIME_GATE_ENABLED=True, **kw)
    return rt, [r for r in told if r.what == "refused"]


def switched_off(rt):
    rt._take_on_check = lambda now: lambda move, state: "one is running already"


@pytest.mark.parametrize("prepare,says", [(switched_off, "one is running already"), (refuse_at_the_gate, "the gate said no"), (lose_the_act, "was not recorded")])
def test_a_refused_take_up_reaches_hubs_gate_record_with_the_want_it_was_about(prepare, says):
    rt, [got] = told_to_the_gate(prepare)
    assert rt.orders == [] and rt.state.concerns == []
    assert (got.kind, got.why, got.concern_id, got.concern_name) == (wm.MOVE_KIND, "I keep coming back to it", None, "learn how the wall was built")
    assert want_id_of(got.event_ref) == WALL and says in got.reason


def test_a_take_up_that_went_and_one_that_can_not_be_read_are_no_refusal_in_the_record():
    assert told_to_the_gate()[1] == [] == told_to_the_gate(answer=taking("want_ffffffffffff"))[1] == told_to_the_gate(answer=taking(why=" "))[1]


def test_a_want_that_was_just_carried_is_not_listed_until_its_wait_is_over():
    def ended(hours, outcome="carried"):
        at = T0 - timedelta(hours=hours)
        done = PrimeIntentionDoneV1(concern_id=A, source="own_choice", outcome=outcome, taken_at=at, closed_at=at, act_id="a1",
                                    carry_ref=wm.offer_ref(WALL, "an-earlier-thought"))
        return lambda rt: setattr(rt, "intentions", PrimeIntentionsStateV1(done=[done]))
    menu = lambda rt: rt.llm.calls[0]["user_prompt"].split(wm.HEADER)[1]  # noqa: E731
    rt = think(prepare=ended(3))
    assert WALL not in menu(rt) and POND in menu(rt) and rt.orders == [] and "there is no want" in closed_note(rt)
    assert WALL in menu(think(prepare=ended(25))) and WALL in menu(think(prepare=ended(3, "not_carried")))


def test_a_waiting_promise_gets_the_slot_a_drop_frees_and_not_the_want():
    full = [concern(f"{n:032x}", LETTER.replace("#thread1", f"#thread{n}")) for n in range(MAX_CONCERNS)]
    promise = concern("f" * 32, "chat_promise:x").model_copy(update={"promise_text": "I will send the poem"})

    def waits(rt):
        rt.state = rt.state.model_copy(update={"waiting": [promise]})
    rt = think(*full, prepare=waits, answer=taking(concerns={"drop": [{"concern_id": full[0].concern_id, "why": "done"}]}))
    assert "a promise waits for a slot" in closed_note(rt) and rt.orders == []


def test_an_add_that_will_be_refused_takes_no_slot_from_the_want():
    nearly = [concern(f"{n:032x}", LETTER.replace("#thread1", f"#thread{n}")) for n in range(MAX_CONCERNS - 1)]
    rt = think(*nearly, answer=taking(concerns={"add": [{"text": "the wall", "event_id": WALL}]}))
    assert [want_id_of(c.event_ref) for c in rt.state.concerns].count(WALL) == 1 and len(rt.orders) == 1


def test_the_switch_is_in_every_place_a_setting_must_be():
    service = Path(__file__).resolve().parents[1]
    assert Settings.model_fields["PRIME_WANTS_MENU_ENABLED"].default is False
    assert "\nPRIME_WANTS_MENU_ENABLED=true\n" in (service / ".env_example").read_text()
    assert "PRIME_WANTS_MENU_ENABLED: ${PRIME_WANTS_MENU_ENABLED:-false}" in (service / "docker-compose.yml").read_text()
