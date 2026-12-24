"""What Prime holds is decided in about 2 hours, in the resident loop (app/prime_decide_side.py; design
2026-12-24-prime-two-hour-rule-design.md). Fake bus, model, Hub and durable-runs. The rules alone: orion/prime/tests/test_prime_decide.py.
Hub's side of the promise notice: services/orion-hub/tests/test_prime_gate_pg.py."""

from __future__ import annotations

import asyncio
import json
import urllib.error
from datetime import timedelta
from types import SimpleNamespace

import pytest

from app.prime_loop import STATE_KEY
from orion.prime import decide, gate
from orion.prime import intention as it
from orion.prime.state import PrimeStateV1
from orion.prime.wake import PrimeChangeV1
from test_prime_attention_win_loop import A as W1, B as W2, win
from test_prime_gate_loop import PENDING_FOCUS_PATH, WORDS, world
from test_prime_loop import T0
from test_prime_own_choice_loop import A, B, DREAM, LETTER, TURN, concern, off

C, D = "c" * 16, "d" * 16
IDLE = {"reading": "nothing new", "concerns": {"keep": [A]}}
SAID = 'a promise I made to Juniper in chat: "I will look at it"'


def chat_promise(cid=A, **kw):
    return concern(cid, TURN, turn_who="chat_juniper", promise_text=SAID, **kw)


def rule(*concerns, answer=IDLE, on=True, gated=True, bus=None, **kw):
    """No question waits for curiosity, so one can be asked. Nothing woke Prime yet."""
    rt = world(*concerns, answer=answer, on=gated, **kw)
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_CONCERN_DECIDE_ENABLED": on, "PRIME_CONCERN_DECIDE_HOURS": 2.0,
                              "PRIME_CONCERN_EVIDENCE_CLOCK_ENABLED": True, "PRIME_CONCERN_CONTEST_ENABLED": True})
    rt.get_json = lambda url, plain=rt.get_json: {"available": True, "focus": None, "enabled": True} if url.endswith(PENDING_FOCUS_PATH) else plain(url)
    rt.state = rt.state.model_copy(update={"pending_changes": [], "last_thought_at": T0 - timedelta(minutes=30)})
    if bus is not None:
        rt.bus = bus
    return rt


def run(rt, *minutes):
    async def ticks():
        for m in minutes:
            rt.clock_box["now"] = T0 + timedelta(minutes=m)
            await rt.tick()
    asyncio.run(ticks())


def ids(rt):
    return [c.concern_id for c in rt.state.concerns]


def left(rt):
    return {k: v for k, v in decide.day_facts(rt.decisions.days["2026-10-30"]).items() if v and k != "decision_wakes"} if rt.decisions.days else {}


def test_seven_old_things_make_one_wake_and_one_thought_and_what_stays_undecided_leaves_with_no_email():
    held = [concern(f"{i:016d}", LETTER.replace("thread1", f"thread{i}")) for i in range(7)]
    rt = rule(*held, answer={"reading": "I am not sure about any of these"})
    rt.s.PRIME_HUNGER_NEEDS_ENABLED = True
    run(rt, *range(0, 60, 5))
    assert rt.llm.calls == []
    run(rt, *range(60, 120, 5))
    [call] = rt.llm.calls
    assert call["user_prompt"].count("DECIDE IN THIS THOUGHT") == 7 and "7 things I hold wait for my decision" in call["user_prompt"]
    assert rt.state.needs.thoughts_at == [] and len(ids(rt)) == 7   # not one of the 24
    run(rt, 120, 121, 125)
    assert ids(rt) == [] and len(rt.llm.calls) == 1 and rt.state.pending_changes == []
    assert [(r.what, r.kind) for r in rt.hub.asked] == [("refused", "undecided")] * 7 and len({r.gate_id for r in rt.hub.asked}) == 7
    assert left(rt) == {"left": 7, "undecided": 7} and decide.day_facts(rt.decisions.days["2026-10-30"])["carried_share"] == 0.0


def test_a_thought_that_a_need_or_another_change_woke_still_counts_on_the_limit():
    rt = rule(concern(A, LETTER))
    rt.s.PRIME_HUNGER_NEEDS_ENABLED = True
    rt.state = rt.state.model_copy(update={"pending_changes": [PrimeChangeV1(text="something changed")]})
    run(rt, 60)
    assert len(rt.llm.calls) == 1 and len(rt.state.needs.thoughts_at) == 1


def test_one_answer_carries_three_take_ons_two_drops_a_question_and_words():
    held = [concern(A, LETTER), concern(B, DREAM), chat_promise(C), concern(D, "orion_day_letter:2026-12-18#thread1", text="d"),
            concern("e" * 16, "dream_day:2026-12-18#new0", text="e"), concern("f" * 16, "dream_day:2026-12-17#new0", text="f")]
    answer = {"reading": "I decided", "pick": A, "to_juniper": WORDS,
              "concerns": {"drop": [{"concern_id": D, "why": "it does not matter to me"}, {"concern_id": "e" * 16, "why": "it was answered"}]},
              "take_on": [{"concern_id": A, "why": "I want to know"}, {"concern_id": B, "why": "it stays with me"},
                          {"concern_id": C, "why": "I said so", "not_before": (T0 + timedelta(hours=9)).isoformat()}],
              "move": {"kind": "curiosity_focus", "question": "What makes the fan loud?", "why": "it changed", "concern_id": "f" * 16}}
    rt = rule(*held, answer=answer)
    run(rt, 60)
    assert [o.concern_id for o in rt.intentions.open] == [A, B, C] and len(rt.bus.rpcs) == 1
    first, second = rt.hub.orders
    assert (first.concern_id, first.gate.waits_for, second.concern_id) == (A, None, B) and A in second.gate.waits_for   # one of a kind at a time
    assert ids(rt) == [A, B, C, "f" * 16]
    assert [(r.what, r.kind) for r in rt.hub.asked if r.kind == "tell_juniper"] == [("start", "tell_juniper")]
    assert all(o.gate.to_juniper is None for o in rt.hub.orders)    # the words are about all of it, so they go once and alone
    note = next(a["outcome"]["note"] for k, a in rt.bus.acts() if k == "act_closed" and a["verb"] == "infer")
    assert all(f"move take_on {cid}" in note for cid in (A, B, C)) and "move curiosity_focus" in note
    run(rt, 200)
    assert ids(rt) == [A, B, C, "f" * 16]                          # all four stand still
    assert left(rt) == {"left": 2, "let_go": 2, "median_min": 60.0, "p90_min": 60.0}


def test_each_take_on_of_a_list_is_checked_against_the_one_before_it():
    rt = rule(win(W1), win(W2),
              answer={"reading": "both", "take_on": [{"concern_id": W1, "why": "a"}, {"concern_id": W2, "why": "b"}, {"concern_id": "nothing", "why": "x"}]})
    run(rt, 60)
    assert [o.concern_id for o in rt.intentions.open] == [W1] and ids(rt) == [W1, W2]
    refused = [r for r in rt.hub.asked if r.what == "refused"]
    assert [(r.kind, r.concern_id) for r in refused] == [("take_on", W2)] and "already carrying" in refused[0].reason
    assert any(f"I did not take on concern {W2}" in x for x in rt.state.recent_outcomes)
    assert "held back by what you took on" in decide.frame_lines(rt.state, rt.intentions, decide.Rule.of(2), T0 + timedelta(minutes=95))[W2]


def test_a_drop_with_no_why_is_not_done_and_prime_is_asked_once_more():
    rt = rule(concern(A, LETTER), answer={"reading": "gone", "concerns": {"drop": [A]}})
    run(rt, 60, 66, 75)
    assert ids(rt) == [A] and len(rt.llm.calls) == 2 and "a drop needs its why" in rt.llm.calls[1]["user_prompt"]
    run(rt, 121)
    assert ids(rt) == []


def test_taking_on_and_dropping_the_same_thing_is_taking_it_on():
    rt = rule(concern(A, LETTER), answer={"reading": "mine", "take_on": [{"concern_id": A, "why": "yes"}], "concerns": {"drop": [{"concern_id": A, "why": "taken"}]}})
    run(rt, 60)
    assert ids(rt) == [A] and [o.concern_id for o in rt.intentions.open] == [A] and rt.hub.cancels == []


@pytest.mark.parametrize("how", ["no lane", "no answer"])
def test_six_hours_with_no_model_drop_nothing_and_one_thought_after_it_decides(how):
    rt = rule(concern(A, LETTER), chat_promise(B))
    bid, ask = rt.bid, rt.llm.request_json
    if how == "no lane":
        async def none(want):
            return None
        rt.bid = none
    else:
        rt.llm.request_json = lambda **kw: (None, "upstream 503", {})
    run(rt, *range(0, 360, 15))
    assert ids(rt) == [A, B] and rt.hub.asked == []
    rt.bid, rt.llm.request_json = bid, ask
    run(rt, *range(360, 480, 15))
    assert ids(rt) == [] and len(rt.llm.calls) == 1 and "after this thought" in rt.llm.calls[0]["user_prompt"]


def test_a_restart_keeps_what_was_shown_and_a_lost_record_asks_again():
    for lost in (False, True):
        rt = rule(concern(A, LETTER))
        run(rt, 60)
        if lost:
            del rt.bus.redis.kv[decide.DECIDE_KEY]
        again = rule(answer=IDLE, bus=rt.bus)
        asyncio.run(again.load())
        run(again, 121)
        assert ids(again) == ([A] if lost else []) and len(again.llm.calls) == int(lost)


def test_five_hours_off_cost_no_concern_its_time():
    rt = rule(concern(A, LETTER))
    off(rt, False)

    async def go():
        await rt.load()
        for minute in (45, 50):
            rt.clock_box["now"] = T0 + timedelta(minutes=minute)
            await rt.tick()
    asyncio.run(go())
    rt.bus.redis.kv[STATE_KEY] = rt.state.model_dump_json()
    off(rt, True)
    run(rt, 51, 200, 350)
    assert rt.presence.presence == "off" and ids(rt) == [A] and rt.llm.calls == []
    off(rt, False)
    run(rt, 351, 352)
    assert ids(rt) == [A] and rt.llm.calls == []
    run(rt, 362)
    assert len(rt.llm.calls) == 1
    run(rt, 425)
    assert ids(rt) == []


# --- a promise to Juniper -------------------------------------------------------------------------------------------------


def told(rt):
    return [r for r in rt.hub.asked if r.what == "promise_left"]


def test_a_promise_let_go_reaches_her_once_with_the_why():
    rt = rule(chat_promise(), answer={"reading": "no", "concerns": {"drop": [{"concern_id": A, "why": "I looked, and it is not mine to do"}]}})
    run(rt, 60)
    assert ids(rt) == [] and told(rt) == [] and json.loads(rt.bus.redis.kv[decide.DECIDE_KEY])["owed"]   # saved before it is sent
    run(rt, 61, 62, 70)
    [req] = told(rt)
    assert (req.gate_id, req.why, req.concern_name) == (gate.promise_id(A), "I looked, and it is not mine to do", SAID) and rt.decisions.owed == []


def test_a_promise_left_undecided_reaches_her_and_one_that_was_carried_does_not():
    rt = rule(chat_promise())
    run(rt, 60, 121, 122)
    assert ids(rt) == [] and [r.why for r in told(rt)] == [None] and "did not in the time" in told(rt)[0].reason
    kept = rule(chat_promise(), answer={"reading": "yes", "take_on": [{"concern_id": A, "why": "I said so"}]})
    run(kept, 60)
    kept.state = kept.state.model_copy(update={"concerns": [c.model_copy(update={"graded": "settled"}) for c in kept.state.concerns]})
    kept.intentions = it.finish(kept.intentions, kept.intentions.open[0], outcome="carried", note="done", now=T0 + timedelta(minutes=90))
    run(kept, 91, 92, 93)
    assert ids(kept) == [] and told(kept) == [] and left(kept)["taken_on"] == 1


def test_with_the_gate_off_an_undecided_promise_stays_and_a_no_is_told_when_it_is_on_again():
    rt = rule(chat_promise(), concern(B, LETTER), gated=False)
    run(rt, 60, 121, 300)
    assert ids(rt) == [A]
    rt.llm.answer = {"reading": "no", "concerns": {"drop": [{"concern_id": A, "why": "no longer"}]}}
    rt.state = rt.state.model_copy(update={"concerns": [c.model_copy(update={"last_evidence_at": T0 + timedelta(minutes=300)}) for c in rt.state.concerns]})
    run(rt, 361, 362)
    assert ids(rt) == [] and rt.hub.asked == [] and len(rt.decisions.owed) == 1
    rt.s.PRIME_GATE_ENABLED = True
    run(rt, 364)
    assert [r.why for r in told(rt)] == ["no longer"]


@pytest.mark.parametrize("why", ["unavailable", urllib.error.URLError("away"), urllib.error.HTTPError("u", 422, "older Hub", {}, None)])
def test_a_notice_hub_does_not_take_is_sent_again_after_a_restart(why):
    rt = rule(chat_promise(), answer={"reading": "no", "concerns": {"drop": [{"concern_id": A, "why": "no"}]}})
    run(rt, 60)
    rt.hub.gate = why
    run(rt, 61)
    again = rule(answer=IDLE, bus=rt.bus)
    asyncio.run(again.load())
    run(again, 64, 65)
    assert len(told(again)) == 1 and again.decisions.owed == []


def test_a_stop_right_after_the_send_sends_the_same_id_again():
    """Hub keeps one row for an id, so she gets one email."""
    rt = rule(chat_promise(), answer={"reading": "no", "concerns": {"drop": [{"concern_id": A, "why": "no"}]}})
    run(rt, 60)
    before = dict(rt.bus.redis.kv)
    run(rt, 61)
    rt.bus.redis.kv = before          # the save after the send never happened
    again = rule(answer=IDLE, bus=rt.bus)
    asyncio.run(again.load())
    run(again, 64)
    assert [r.gate_id for r in told(rt)] == [r.gate_id for r in told(again)] == [gate.promise_id(A)]


def test_the_state_and_the_record_are_saved_in_one_write():
    rt = rule(chat_promise())
    writes = []
    plain = rt.bus.redis.mset

    async def mset(values):
        writes.append(set(values))
        await plain(values)
    rt.bus.redis.mset = mset
    run(rt, 1)
    assert {STATE_KEY, decide.DECIDE_KEY} in writes


def test_a_promise_from_a_chat_takes_its_place_past_the_loop_guard():
    """It has no clock for a decision while it waits, so the one-promise-a-day place must not keep it waiting."""
    rt = rule(chat_promise(A))
    rt.s.PRIME_TURN_HANDBACK_ENABLED = True
    rt.state = rt.state.model_copy(update={"waiting": [chat_promise(B), concern(C, TURN, turn_who="curiosity")]})
    run(rt, 1)
    assert ids(rt) == [A, B] and [w.concern_id for w in rt.state.waiting] == [C]


# --- what the review found ----------------------------------------------------------------------------------------------------


TAKES = {"reading": "yes", "take_on": [{"concern_id": A, "why": "I said so"}]}


def test_a_let_go_whose_act_did_not_close_at_once_is_still_told():
    rt = rule(chat_promise(), answer=TAKES)
    run(rt, 60)
    plain, broken = rt._close, [True]

    async def close(act, component, **kw):
        return False if broken[0] and component == it.INTENTION_COMPONENT else await plain(act, component, **kw)
    rt._close = close
    rt.llm.answer = {"reading": "no", "concerns": {"drop": [{"concern_id": A, "why": "no longer"}]}}
    rt.state = rt.state.model_copy(update={"pending_changes": [PrimeChangeV1(text="something changed")]})
    run(rt, 70, 71)
    assert ids(rt) == [] and rt.intentions.open[0].pending_close and told(rt) == []   # not over, so nothing is said yet
    broken[0] = False
    run(rt, 74, 76, 80, 90)
    assert rt.intentions.open == [] and [r.why for r in told(rt)] == ["no longer"]


ASKS = {"reading": "yes", "move": {"kind": "curiosity_focus", "question": "What about it?", "why": "w", "refs": [{"kind": "turn", "id": TURN.partition(":")[2]}]}}


@pytest.mark.parametrize("answer", [TAKES, ASKS, {"reading": "yes", "take_on": [{"concern_id": A}]}, {"reading": "yes", "move": {"kind": "take_on", "concern_id": A}},
                                    {"reading": "no", "concerns": {"drop": [{"concern_id": A, "why": None}]}}])
def test_a_yes_that_was_refused_or_unreadable_gets_one_more_try_and_is_not_called_no_decision(answer):
    rt = rule(chat_promise(), answer=answer)

    async def no(*a, **kw):
        return "my take-ons are paused"
    rt._move_refusal = no
    run(rt, 60, 66, 75, 90, 121, 122, 125)
    assert len(rt.llm.calls) == 2 and ids(rt) == []
    said = [r.reason for r in rt.hub.asked if r.kind in ("choice_refused", "promise")]
    assert len(said) == 2 and not [r for r in rt.hub.asked if r.kind == "undecided"] and all("what Orion chose was refused" in s and "did not" not in s for s in said)
    assert left(rt)["could_not"] == 1


def test_a_promise_curiosity_looked_into_is_told_and_one_a_chat_answered_is_not():
    from orion.prime.acts import settle_concern

    for note, n in (("question act x: treated run r1 finding", 1), ("answered in chat with Juniper turn t1", 0)):
        rt = rule(chat_promise())
        run(rt, 1)
        rt.state, _ = settle_concern(rt.state, A, arm="treated", produced=True, now=T0 + timedelta(minutes=2), note=note)
        run(rt, 3, 5, 6)
        assert ids(rt) == [] and len(told(rt)) == n and all("No reply to Juniper is on record" in r.reason and "treated" not in r.reason for r in told(rt))


def test_a_record_that_could_not_be_read_at_the_start_is_not_written_over():
    rt = rule(chat_promise(), concern(B, LETTER), answer={"reading": "no", "concerns": {"drop": [{"concern_id": A, "why": "no"}]}})
    run(rt, 60)
    before = rt.bus.redis.kv[decide.DECIDE_KEY]
    again = rule(answer=IDLE, bus=rt.bus)
    plain, down = rt.bus.redis.get, [True]

    async def get(key):
        if down[0] and key == decide.DECIDE_KEY:
            raise ConnectionError("blip")
        return await plain(key)
    rt.bus.redis.get = get
    asyncio.run(again.load())
    run(again, 61, 62)
    assert rt.bus.redis.kv[decide.DECIDE_KEY] == before and again.hub.asked == []
    down[0] = False
    run(again, 63, 64)
    assert len(told(again)) == 1 and again.decisions.owed == [] and ids(again) == [B]


def test_a_record_nobody_can_understand_is_put_aside():
    rt = rule(concern(A, LETTER))
    rt.bus.redis.kv[decide.DECIDE_KEY] = "{not json"
    asyncio.run(rt.load())
    assert rt.bus.redis.kv[decide.DECIDE_KEY + ":unread"] == "{not json" and rt._decide_loaded


def test_answers_nobody_can_read_do_not_wake_prime_every_five_minutes():
    rt = rule(concern(A, LETTER))
    calls = []

    def junk(**kw):
        calls.append(1)
        return "not a dict", None, {}
    ask, rt.llm.request_json = rt.llm.request_json, junk
    run(rt, *range(60, 60 + 6 * 60, 5))
    assert ids(rt) == [A] and 6 <= len(calls) <= 14          # about two an hour, and not 72
    rt.llm.request_json = ask
    run(rt, *range(420, 460, 5))
    assert len(rt.llm.calls) == 1 and rt._decide_tries == 0 and ids(rt) == []


def test_decision_wakes_are_counted_and_have_a_daily_end_that_loses_nothing(monkeypatch):
    monkeypatch.setattr(decide, "WAKES_A_DAY", 3)
    rt = rule(concern(A, LETTER))
    calls = []

    def junk(**kw):
        calls.append(1)
        return "not a dict", None, {}
    ask, rt.llm.request_json = rt.llm.request_json, junk
    run(rt, *range(60, 60 + 5 * 60, 5))
    [day] = rt.decide_view()["days"]
    assert len(calls) == day["decision_wakes"] == 3 and ids(rt) == [A] and rt.hub.asked == []
    rt.llm.request_json = ask
    run(rt, *range(60 * 24, 60 * 26, 5))            # the next Denver day has its own count
    assert len(rt.llm.calls) >= 1 and ids(rt) == []


def test_a_week_with_no_model_ends_nothing_unseen():
    rt = rule(concern(A, LETTER, act_opened_at=T0), chat_promise(B))

    async def none(want):
        return None
    rt.bid = none
    run(rt, *range(0, 60 * 150, 60))
    assert ids(rt) == [A, B] and rt.hub.asked == [] and rt.state.concern_record == []
    del rt.bid
    rt.bid = rule().bid
    run(rt, 60 * 150, 60 * 150 + 5, 60 * 152, 60 * 153)
    assert ids(rt) == [] and len(told(rt)) == 1


def test_a_promise_that_ends_in_the_first_tick_after_the_deploy_is_told():
    from orion.prime.state import close_concern

    rt = rule(chat_promise())
    asyncio.run(rt.save())
    del rt.bus.redis.kv[decide.DECIDE_KEY]
    again = rule(answer=IDLE, bus=rt.bus)
    asyncio.run(again.load())
    c = again.state.concerns[0]
    again.state = close_concern(again.state, c, end="lapsed", now=T0, note="lapsed").model_copy(update={"concerns": []})
    run(again, 1, 2)
    assert len(told(again)) == 1


def test_a_slow_hub_is_asked_once_and_not_once_for_each_that_leaves():
    rt = rule(*(concern(f"{i:016d}", LETTER.replace("thread1", f"thread{i}")) for i in range(7)))
    run(rt, 60)
    rt.hub.gate = urllib.error.URLError("away")
    posts, plain = [], rt._post

    async def post(*a, **kw):
        posts.append(1)
        return await plain(*a, **kw)
    rt._post = post
    run(rt, 121)
    assert ids(rt) == [] and len(posts) <= 2 and len(rt.told.pending) == 7


def test_a_question_that_was_asked_and_brought_nothing_leaves_no_row_that_would_show_it_was_held_back():
    rt = rule(concern(A, LETTER), answer={"reading": "q", "move": {"kind": "curiosity_focus", "question": "What about it?", "why": "w", "concern_id": A}})
    run(rt, 60)
    assert len(rt.state.open_nominations) == 1
    rt.state = rt.state.model_copy(update={"open_nominations": []})      # it was closed with nothing
    rt.llm.answer = IDLE
    run(rt, 61, 125, 190, 195)
    assert ids(rt) == [] and [r for r in rt.hub.asked if r.kind == "undecided"] == []


# --- off --------------------------------------------------------------------------------------------------------------------


def test_with_the_rule_off_nothing_of_it_shows():
    rt = rule(concern(A, LETTER), concern(B, DREAM), on=False)
    run(rt, *range(0, 300, 30))
    assert rt.llm.calls == [] and ids(rt) == [A, B] and decide.DECIDE_KEY not in rt.bus.redis.kv
    rt.llm.answer = {"reading": "r", "take_on": [{"concern_id": A, "why": "w"}]}
    rt.state = rt.state.model_copy(update={"pending_changes": [PrimeChangeV1(text="something changed")]})
    run(rt, 301)
    assert rt.intentions.open == [] and "DECIDE" not in str(rt.llm.calls[0]) and "HOW LONG YOU HOLD THINGS" not in str(rt.llm.calls[0])


def test_what_left_while_the_rule_was_off_is_not_told_when_it_is_on_again():
    rt = rule(chat_promise())
    run(rt, 1)
    off_ = rule(answer=IDLE, on=False, bus=rt.bus)
    asyncio.run(off_.load())
    off_.state = PrimeStateV1()
    run(off_, 5)
    again = rule(answer=IDLE, bus=rt.bus)
    asyncio.run(again.load())
    run(again, 10, 12)
    assert told(again) == [] and again.decisions.owed == []


def test_the_reader_gets_each_day():
    rt = rule(concern(A, LETTER))
    run(rt, 60, 121)
    view = rt.decide_view()
    assert view["on"] is True and view["hours"] == "2 hours" and view["days"][0] == {"day": "2026-10-30", **decide.day_facts(rt.decisions.days["2026-10-30"])}
    assert view["days"][0]["undecided"] == 1 and "closet" not in json.dumps(view)
