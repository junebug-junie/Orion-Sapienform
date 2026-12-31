"""A need that reaches for a want, in the resident loop (orion/prime/wants.py; ORION_NEED_REACH_ENABLED). Off, Prime is given the same words to
the letter, whatever orion-durable-runs offers. Fake bus, model, Hub and durable-runs."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from app.settings import Settings
from orion.prime.hunger import connection_drive
from orion.prime.state import NEED_REACH_KEY, PrimeNeedReachV1, PrimeStateV1
from orion.schemas.orion_want import need_reach_id
from orion.wants.needs import due_reach, reach_label, risen
from orion.wants.story import HeldWant
from test_prime_attention_win_loop import make_acts, think
from test_prime_gate_loop import WORDS, world
from test_prime_hunger_loop import EVENTS_URL, HUNGER_URL, IDLE, closed_note, hungry, surprise_page
from test_prime_loop import T0, runtime
from test_prime_own_choice_loop import A, B, LETTER, concern, drop, rt_with, take

WANT = "want_0123456789ab"
NEED_REF = "experience:prediction_surprise:x"  # surprise_page's
REACH = need_reach_id("surprise", NEED_REF, WANT)
BROUGHT = f"want:{WANT}:wantoffer_{REACH.removeprefix('needreach_')}"
OPEN = f"need:surprise:{need_reach_id('surprise', NEED_REF)}"
SAYS = {BROUGHT: ("want.touched", "a town to help define | for a need: surprise. prediction: the forecast missed"),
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
    # From while it was on: a start with it off removes what was remembered.
    was_on = thinking(False, BROUGHT, OPEN, change=change)
    was_on.bus.redis.kv[NEED_REACH_KEY] = PrimeNeedReachV1(reached={"surprise:x": T0}, silence_offers={BROUGHT: T0}).model_dump_json()
    asyncio.run(was_on._load_reach())
    assert tick(was_on).llm.calls == [off] and NEED_REACH_KEY not in was_on.bus.redis.kv and was_on.state.needs.reached == {}
    assert "want_ba9876543210" in off["user_prompt"] and "need:surprise:" not in off["user_prompt"]   # the ordinary offer stays
    on = tick(thinking(True, BROUGHT, OPEN, change=True)).llm.calls[0]
    assert BROUGHT in on["user_prompt"] and OPEN in on["user_prompt"] and on["system_prompt"] != off["system_prompt"]


def test_the_example_says_on_a_host_without_the_line_stays_off_and_it_is_in_every_place_a_setting_must_be():
    service = Path(__file__).resolve().parents[1]
    assert Settings.model_fields["ORION_NEED_REACH_ENABLED"].default is False
    assert "\nORION_NEED_REACH_ENABLED=true\n" in (service / ".env_example").read_text()
    assert "ORION_NEED_REACH_ENABLED: ${ORION_NEED_REACH_ENABLED:-false}" in (service / "docker-compose.yml").read_text()


@pytest.mark.parametrize("ref", [BROUGHT, OPEN])
def test_switched_on_the_offer_wakes_prime_once_and_the_need_itself_does_not(ref):
    only = {**menu(ref), "wants": [event(ref, *SAYS[ref])]}
    rt = tick(thinking(True, page=only))
    [call] = rt.llm.calls
    assert closed_note(rt).startswith(f"woke: need:horizon {ref} |")
    assert NEED_REF in call["user_prompt"] and ref in call["user_prompt"]          # the need is shown beside what it brought
    assert {f"horizon:{ref}", f"surprise:{NEED_REF}"} <= set(rt.state.needs.fired) and set(rt.state.needs.reached) == {f"horizon:{ref}", f"surprise:{NEED_REF}"}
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


# --- one silence, one thought ------------------------------------------------------------------------------------------------

# Her gaps between conversations are 5 to 44 hours: the drive of a silence is 0.5 after 24 hours and 1.0 after 44.
GAPS = [timedelta(hours=5 + (7 * k) % 40) for k in range(40)]
MINE = HeldWant(want_id=WANT, node_ref="n", words="a town to help define", about=(), held_at=T0 - timedelta(days=9), serves=("connection",))


def silent():
    """What GET /temporal-self/hunger says while Juniper, who last wrote at T0, writes nothing."""
    times = [T0]
    for gap in GAPS:
        times.append(times[-1] - gap)
    return {"organ": "prime", "surprises": [], "juniper": {"message_times": [t.isoformat() for t in times], "last_chat_id": "m1", "last_prompt": "p"}}


def restarted(rt, begin):
    """``begin(state)`` as orion-mind starts: from what the old one saved, in the two keys."""
    kv = rt.bus.redis.kv
    new = begin(PrimeStateV1.model_validate_json(rt.state.model_dump_json()))
    if NEED_REACH_KEY in kv:
        new.bus.redis.kv[NEED_REACH_KEY] = kv[NEED_REACH_KEY]
    asyncio.run(new._load_reach())
    return new


def test_what_other_services_read_holds_nothing_new_and_an_unread_memory_is_not_written_over():
    """Orion's second review of PR #5972: an older orion-hub or orion-durable-runs refuses a saved state with a key it does not know."""
    only = {**menu(BROUGHT), "wants": [event(BROUGHT, *SAYS[BROUGHT])]}
    rt = tick(thinking(True, page=only))
    kv = rt.bus.redis.kv
    assert rt.state.needs.reached and set(json.loads(kv["orion:prime:state"])["needs"]) == {"damp", "fired", "thoughts_at"}
    assert PrimeNeedReachV1.model_validate_json(kv[NEED_REACH_KEY]).reached == rt.state.needs.reached
    before = kv[NEED_REACH_KEY]
    again = thinking(True, page={**only, "wants": []})
    again.bus.redis.kv[NEED_REACH_KEY] = before
    get = again.bus.redis.get

    async def down(key):
        if key == NEED_REACH_KEY:
            raise OSError("down")
        return await get(key)
    again.bus.redis.get = down
    asyncio.run(again._load_reach())
    asyncio.run(again.save())
    assert again.bus.redis.kv[NEED_REACH_KEY] == before and again.state.needs.reached == {}
    again.bus.redis.get = get
    assert tick(again, 10).llm.calls == [] and set(again.state.needs.reached) == set(rt.state.needs.reached)      # read on the next tick


def forget_the_short_gaps(page, now):
    """The read holds only so many days. The older half of her gaps leaves it 30 hours into the silence, and what stays is 42 hours each: the need
    goes to nothing and comes back at 1.0 after 42 hours, and she has not written."""
    left = [T0 - timedelta(hours=42 * k) for k in range(21)]
    old = [left[-1] - timedelta(hours=5 * k) for k in range(1, 21)]
    page["juniper"]["message_times"] = [t.isoformat() for t in (left if now >= T0 + timedelta(hours=30) else left + old)]


def a_whole_silence(*, late=0, answered=False, restart=False, change=False, unread=False, moving=False, blind=()):
    """Prime's own loop over 56 hours of silence, a tick each 10 minutes, with the offer orion-durable-runs' own rule makes. Its thoughts:
    [(hours of silence, note)]."""
    page, offered, thoughts = silent(), [], []
    page["as_of"], times = T0.isoformat(), [T0 - sum(GAPS[:k], timedelta()) for k in range(len(GAPS) + 1)]
    assert (connection_drive(times, T0 + timedelta(hours=25)), connection_drive(times, T0 + timedelta(hours=45))) == (0.5, 1.0)

    def begin(state=None):
        rt = thinking(True, page={**menu(), "wants": []})
        plain = rt.get_json

        def get_json(url):
            now = rt.clock_box["now"]
            if url == HUNGER_URL:
                if blind and T0 + timedelta(hours=blind[0]) <= now < T0 + timedelta(hours=blind[1]):
                    raise OSError("the read froze")
                return page
            if url == EVENTS_URL:
                if unread and thoughts and now < T0 + timedelta(hours=54):
                    raise OSError("the list froze")
                over = answered and thoughts or offered and now.isoformat() >= offered[0]["expires_at"]
                return {**menu(), "wants": [] if over else offered}
            return plain(url)
        rt.get_json = get_json
        rt.state = state or PrimeStateV1(last_thought_at=T0 - timedelta(hours=1), seen_binding=[])
        return rt

    rt, passed = begin(), None
    for k in range(6 * 20, 6 * 56):
        now = T0 + timedelta(minutes=10 * k)
        if moving:
            forget_the_short_gaps(page, now)
        rose = risen(page, None, now)
        passed = passed or (now if rose else None)
        if passed and not offered and now >= passed + timedelta(minutes=late):
            r = due_reach(rose, held=[MINE], reaches=[], now=now)
            offered.append(event(r.event_ref, r.family, reach_label(r, MINE.words, now), decided_at=now.isoformat(),
                                 expires_at=(now + timedelta(hours=24)).isoformat()))
            if change:
                rt.state = PrimeStateV1.model_validate({**rt.state.model_dump(), "pending_changes": ["something changed"]})
        before = len(rt.llm.calls)
        tick(rt, 10 * k)
        if len(rt.llm.calls) > before:
            thoughts.append((k / 6, rt.llm.calls[-1]["user_prompt"]))
        if restart and k % 12 == 5:
            rt = restarted(rt, begin)
    return thoughts, offered[0]["event_ref"]


@pytest.mark.parametrize("case", [{}, {"answered": True}, {"restart": True}, {"answered": True, "restart": True}, {"change": True},
                                  {"change": True, "answered": True, "restart": True}, {"unread": True}, {"late": 60}, {"late": 60, "restart": True}], ids=str)
def test_one_silence_from_the_bar_to_the_top_is_one_thought(case):
    """The offer ignored or answered, a restart every two hours, a change that woke the thought, a list that went unread, an offer that came
    after the need had woken Prime by itself."""
    thoughts, ref = a_whole_silence(**case)
    assert len(thoughts) == 1, [h for h, _ in thoughts]
    assert 24 < thoughts[0][0] < 25 and (ref in thoughts[0][1]) is ("late" not in case)


@pytest.mark.parametrize("case", [{}, {"answered": True}, {"answered": True, "restart": True}, {"late": 60, "answered": True, "blind": (26, 29), "restart": True},
                                  {"answered": True, "blind": (29, 43)}, {"late": 60, "blind": (29, 43), "restart": True, "unread": True}], ids=str)
def test_a_silence_that_falls_to_nothing_and_rises_again_is_still_one(case):
    """Her usual gap moves under the silence, while the offer comes late, the need goes unread for a while and Prime restarts (Orion's review of
    PR #5972, question 3)."""
    page = silent()
    drives = []
    for h in (21, 29, 31, 41, 43):
        forget_the_short_gaps(page, T0 + timedelta(hours=h))
        drives.append(connection_drive([datetime.fromisoformat(t) for t in page["juniper"]["message_times"]], T0 + timedelta(hours=h)))
    assert drives == [0.5, 0.5, 0.0, 0.0, 1.0]
    thoughts, _ = a_whole_silence(moving=True, **case)
    assert len(thoughts) == 1, [h for h, _ in thoughts]


def test_a_list_that_goes_unread_before_the_thought_leaves_the_known_offer_standing():
    rt = thinking(True, page={**menu(BROUGHT), "wants": [event(BROUGHT, *SAYS[BROUGHT])]})
    may, rt._wants_to_think = rt._wants_to_think, lambda now: False                                  # it rests while the offer comes
    tick(rt)
    rt._wants_to_think, listed = may, rt.get_json

    def frozen(url):
        if url == EVENTS_URL:
            raise OSError("the list froze")
        return listed(url)
    rt.get_json = frozen
    assert tick(rt, 10).llm.calls == [] and rt._need_offers == {f"surprise:{NEED_REF}": BROUGHT}      # not by itself, and not forgotten
    rt.get_json = listed
    [call] = tick(rt, 20).llm.calls
    assert BROUGHT in call["user_prompt"] and closed_note(rt).startswith("woke: need:horizon")


# --- one silence, one message ------------------------------------------------------------------------------------------------

QUIET = need_reach_id("connection", "chat_history_log:m1", WANT)
SILENCE = f"want:{WANT}:wantoffer_{QUIET.removeprefix('needreach_')}"
SILENCE_SAYS = "a town to help define | for a need: connection. As of 2026-10-30 10:00Z, Juniper last wrote 13 h ago"
OPEN_SILENCE = f"need:connection:{need_reach_id('connection', 'chat_history_log:m2')}"


def speaking(*concerns, answer, reach=True):
    rt = world(*concerns, answer=answer)
    hungry(rt, ORION_NEED_REACH_ENABLED=reach, PRIME_CONCERNS_FROM_EVENT_WANTS=True, PRIME_EVENT_WANTS_HOURS=24.0, PRIME_EVENT_WANTS_LIMIT=8)
    rt.pages[EVENTS_URL] = {**menu(), "wants": [event(SILENCE, "want.touched", SILENCE_SAYS)]}
    writes(rt, "m1")
    return rt


def writes(rt, chat_id):
    """Her last message, as the next hunger read has it."""
    rt.pages[HUNGER_URL] = {**surprise_page(), "surprises": [], "juniper": {"message_times": [rt.clock_box["now"].isoformat()], "last_chat_id": chat_id}}


def sent(rt):
    return [r.to_juniper.text for r in rt.hub.asked if r.to_juniper] + [o.gate.to_juniper.text for o in rt.hub.orders if o.gate and o.gate.to_juniper]


def say(text, **answer):
    return {"reading": "r", "to_juniper": {"subject": "s", "text": text}, **answer}


def test_one_silence_gets_one_message_and_prime_is_told_that_the_second_was_not_sent():
    rt = speaking(concern(A, SILENCE), concern(B, LETTER), answer=say("first", pick=A, concerns={"keep": [A, B]}))
    tick(rt)
    assert sent(rt) == ["first"] and rt.state.needs.silence_offers == {SILENCE: T0}
    rt = restarted(rt, lambda state: setattr(rt, "state", state) or rt)                           # and it outlives a restart
    think(rt, T0 + timedelta(minutes=30), {**take(A), "to_juniper": {"subject": "s", "text": "second"}})
    [order] = rt.hub.orders
    assert sent(rt) == ["first"] and order.gate.to_juniper is None and order.for_need == "connection"   # the take-on itself went
    think(rt, T0 + timedelta(minutes=60), say("about a letter", pick=B, concerns={"keep": [A, B]}))      # every other word goes
    assert "my words to Juniper were not sent: one silence of hers" in rt.llm.calls[-1]["user_prompt"]
    assert "One silence of hers gets at most one" in rt.llm.calls[-1]["system_prompt"]
    writes(rt, "m2")
    rt.pages[EVENTS_URL]["wants"].append(event(OPEN_SILENCE, "need.open", "As of now, quiet | no want you hold is for this"))
    think(rt, T0 + timedelta(minutes=90), say("the next silence", concerns={"keep": [B], "add": [{"text": "quiet", "event_id": OPEN_SILENCE}]}))
    [new] = [c.concern_id for c in rt.state.concerns if c.event_ref == OPEN_SILENCE]
    think(rt, T0 + timedelta(minutes=120), say("again", concerns={"keep": [B], "drop": [{"concern_id": new, "why": "w"}]}))
    assert sent(rt) == ["first", "about a letter", "the next silence"]


@pytest.mark.parametrize("read", ["m2", None])
def test_once_she_has_written_an_answer_to_her_goes_also_before_the_next_read_and_when_that_read_fails(read):
    rt = speaking(concern(A, SILENCE), answer=say("first", pick=A, concerns={"keep": [A]}))
    tick(rt)
    if read:
        writes(rt, read)
    else:
        rt.pages.pop(HUNGER_URL)
        plain = rt.get_json
        rt.get_json = lambda url: (_ for _ in ()).throw(OSError("down")) if url == HUNGER_URL else plain(url)
    think(rt, T0 + timedelta(minutes=2), say("an answer to her", pick=A, concerns={"keep": [A]}))      # the planned read is 3 minutes away
    assert sent(rt) == ["first", "an answer to her"] and "not sent" not in " ".join(rt.state.recent_outcomes)


def test_words_about_another_concern_go_and_leave_the_silence_its_message():
    """The same answer only puts the silence down, or takes it up."""
    drops = {"keep": [B], "drop": [{"concern_id": A, "why": "done"}]}
    rt = speaking(concern(A, SILENCE), concern(B, LETTER), answer=say("about a letter", pick=B, concerns=drops))
    tick(rt)
    assert sent(rt) == ["about a letter"] and rt.state.needs.silence_offers == {SILENCE: None}                # not counted
    rt = speaking(concern(A, SILENCE), concern(B, LETTER), answer=say("first", pick=A, concerns={"keep": [A, B]}))
    tick(rt)
    think(rt, T0 + timedelta(minutes=30), say("about a letter", pick=B, concerns=drops))
    assert sent(rt) == ["first", "about a letter"]                                                           # nor left out


@pytest.mark.parametrize("gone", ["she writes", "unread"])
def test_a_late_offer_wakes_nobody_after_its_need_is_gone(gone):
    """The need woke Prime by itself. Its offer came later, or while the need could not be read, and is still listed for a while."""
    quiet = {**silent(), "as_of": T0.isoformat()}
    now, page = T0 + timedelta(hours=26), {"hunger": quiet, "wants": []}
    rt = thinking(True)
    plain = rt.get_json

    def get_json(url):
        if url == HUNGER_URL:
            if page["hunger"] is None:
                raise OSError("down")
            return page["hunger"]
        return {**menu(), "wants": page["wants"]} if url == EVENTS_URL else plain(url)
    rt.get_json = get_json
    at = 26 * 60
    tick(rt, at)
    assert len(tick(rt, at + 7).llm.calls) == 1 and closed_note(rt).startswith("woke: need:connection")
    if gone == "unread":
        page["hunger"] = None
        for m in (15, 21, 27):
            tick(rt, at + m)
        assert rt._hunger_inputs is None
    r = due_reach(risen(quiet, None, now), held=[MINE], reaches=[], now=now)
    page["wants"] = [event(r.event_ref, r.family, reach_label(r, MINE.words, now), expires_at=(now + timedelta(hours=24)).isoformat())]
    tick(rt, at + 33)
    if gone == "she writes":
        page["hunger"] = {**quiet, "juniper": {**quiet["juniper"], "message_times": [(now + timedelta(minutes=34)).isoformat(), *quiet["juniper"]["message_times"]],
                                               "last_chat_id": "m2"}}
    for m in (45, 60, 90, 600):
        tick(rt, at + m)
    assert len(rt.llm.calls) == 1 and f"horizon:{r.event_ref}" in rt.state.needs.reached


def test_the_thought_the_offer_woke_uses_up_the_one_message_and_with_the_switch_off_there_is_no_limit():
    rt = speaking(answer=say("first", pick="none"))
    rt.state = PrimeStateV1(last_thought_at=T0 - timedelta(hours=1), seen_binding=[])
    tick(rt)
    assert closed_note(rt).startswith("woke: need:horizon") and sent(rt) == ["first"]
    assert rt.state.needs.silence_offers == {SILENCE: T0}
    think(rt, T0 + timedelta(minutes=30), say("second", pick="none"))                             # woken by a change, about something else
    assert sent(rt) == ["first", "second"]
    off = speaking(concern(A, SILENCE), answer=say("first", pick=A, concerns={"keep": [A]}), reach=False)
    tick(off)
    think(off, T0 + timedelta(minutes=30), {**take(A), "to_juniper": {"subject": "s", "text": "second"}})
    assert sent(off) == ["first", "second"] and off.hub.orders[0].for_need is None
