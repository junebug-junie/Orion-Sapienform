"""The 2-hour clock on what Prime holds (orion/prime/decide.py). Pure. The loop: services/orion-mind/tests/test_prime_decide_loop.py."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.chores.turn import dropped_without_take_on
from orion.prime import decide as d
from orion.prime import gate
from orion.prime import intention as it
from orion.prime.choice import resolve_pick, shown_concerns
from orion.prime.presence import stop_clocks
from orion.prime.state import MAX_CONCERNS, PrimeConcernV1, PrimeNominationV1, PrimeStateV1, close_concern, observe, PrimeSnapshotV1, track_record
from orion.prime.thought import FrameInputs, build_frame, parse_answer, system_prompt

T0 = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
RULE = d.Rule.of(2)
NONE = it.PrimeIntentionsStateV1()
TURN = "turn:11111111-2222-4333-8444-555555555555"


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def held(cid="c1", ref="orion_day_letter:2026-12-23#thread1", **kw) -> PrimeConcernV1:
    return PrimeConcernV1(**{"concern_id": cid, "text": f"the words of {cid}", "event_ref": ref, "opened_at": T0, "last_evidence_at": T0, **kw})


def promise(cid="p1", who="chat_juniper", **kw) -> PrimeConcernV1:
    return held(cid, TURN, promise_text='a promise I made to Juniper in chat: "I will look at it"', turn_who=who, **kw)


def taken(st, c, now=T0, *, not_before=None, detail=None):
    act = it.make_act(c.concern_id, source=it.adapter_for(c.event_ref).SOURCE, horizon_sec=80000)
    st = it.take_on(st, c, why="it matters", thought_id="t", act=act, horizon_sec=80000, not_before=not_before, now=now)
    return st.model_copy(update={"open": [o.model_copy(update={"order_detail": detail}) if o.concern_id == c.concern_id else o for o in st.open]})


def question(cid, arm="treated", queued=True) -> PrimeNominationV1:
    return PrimeNominationV1(act_id="a", thought_id="t", focus_id="f", question="why?", why="w", arm=arm, opened_at=T0, concern_id=cid, queued=queued)


def shown(ds, state, minutes, ids=None, tried=()):
    ids = ids if ids is not None else [c.concern_id for c in state.concerns]
    return d.mark_thought(ds, state, asked=ids, tried={cid: "it was refused" for cid in tried}, thought_id="thought1", frame_at=at(minutes))


def saved(state, ds=None, st=NONE, minutes=0.0):
    return d.reconcile(ds or d.PrimeDecideStateV1(), state, st, at(minutes))[0]


# --- the clock -----------------------------------------------------------------------------------------------------


def test_it_leaves_at_two_hours_and_not_a_minute_before_and_wakes_nobody():
    state = PrimeStateV1(concerns=[held()])
    ds = shown(saved(state), state, 31)
    assert d.sweep(state, ds, NONE, RULE, at(119))[2] == []
    after, ds2, gone = d.sweep(state, ds, NONE, RULE, at(120))
    assert [c.concern_id for c in gone] == ["c1"] and after.concerns == [] and after.pending_changes == []
    [rec] = after.concern_record
    assert (rec.end, rec.note, rec.produced) == ("faded", "faded: held 2 hours with no decision", False)
    assert "left my list undecided" in after.recent_outcomes[-1] and "1 left undecided" in track_record(after) and "0 faded" in track_record(after)
    ds3, rep = d.reconcile(ds2, after, NONE, at(120))
    assert [x.outcome for x in rep.left] == ["undecided"] and ds3.owed == []


def test_what_no_finished_thought_was_told_to_decide_on_stays_however_long():
    state = PrimeStateV1(concerns=[held()])
    for ds in (saved(state), shown(saved(state), state, 29), shown(saved(state), state, 40, tried=["c1"])):
        assert d.sweep(state, ds, NONE, RULE, at(6 * 60))[2] == []


def test_a_decision_that_could_not_go_gives_one_more_try_and_only_one():
    state = PrimeStateV1(concerns=[held()])
    ds = shown(saved(state), state, 61, tried=["c1"])
    assert d.ask(state, ds, NONE, RULE, at(66)).pending_changes
    ds = shown(ds, state, 66, tried=["c1"])
    assert not d.ask(state, ds, NONE, RULE, at(70)).pending_changes and len(d.sweep(state, ds, NONE, RULE, at(120))[2]) == 1


def test_one_wake_for_all_that_wait_from_one_hour_and_none_when_a_thought_was_told():
    state = PrimeStateV1(concerns=[held(f"c{i}", opened_at=at(-i), last_evidence_at=at(-i)) for i in range(7)])
    ds = saved(state)
    assert not d.ask(state, ds, NONE, RULE, at(53)).pending_changes
    [one] = d.ask(state, ds, NONE, RULE, at(60)).pending_changes
    assert one.code == "concern_undecided" and one.text.startswith("7 things I hold wait") and one.ref == "prime_concern:c6"
    asked = d.ask(state, ds, NONE, RULE, at(60))
    assert d.ask(asked, ds, NONE, RULE, at(61)) is asked
    assert not d.ask(state, shown(ds, state, 45), NONE, RULE, at(60)).pending_changes


def test_every_wait_of_a_long_wake_text_fits():
    state = PrimeStateV1(concerns=[held(f"{i:064d}", text="w" * 300) for i in range(MAX_CONCERNS)])
    assert len(d.ask(state, d.PrimeDecideStateV1(), NONE, RULE, at(70)).pending_changes[0].text) <= 1000


def test_a_new_event_gives_two_new_hours():
    state = PrimeStateV1(concerns=[held(last_evidence_at=at(100))])
    ds = shown(saved(state), state, 45)
    assert d.sweep(state, ds, NONE, RULE, at(219))[2] == [] and d.sweep(state, ds, NONE, RULE, at(221))[2] == []
    assert d.ask(state, ds, NONE, RULE, at(161)).pending_changes and len(d.sweep(state, shown(ds, state, 161), NONE, RULE, at(220))[2]) == 1


def test_a_pause_stops_the_clock_and_prime_is_asked_again():
    """Off from minute 50 to 350: the ten minutes before the wake are still there."""
    state = PrimeStateV1(concerns=[held()])
    ds = shown(saved(state), state, 45)
    state = stop_clocks(state, at(50), at(350))
    assert d.sweep(state, ds, NONE, RULE, at(425))[2] == [] and not d.ask(state, ds, NONE, RULE, at(359)).pending_changes
    assert d.ask(state, ds, NONE, RULE, at(360)).pending_changes and d.sweep(state, ds, NONE, RULE, at(900))[2] == []


# --- what stops it ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("why", ["running", "waits its turn", "not before", "sent", "held back", "queued unknown"])
def test_something_decided_stands_still_and_a_question_hub_refused_does_not(why):
    c = held()
    state, st = PrimeStateV1(concerns=[c]), NONE
    if why in ("running", "waits its turn", "not before"):
        st = taken(NONE, c, not_before=at(600) if why == "not before" else None, detail="waiting: another" if why == "waits its turn" else None)
    else:
        state.open_nominations = [question("c1", arm="control" if why == "held back" else "treated", queued={"sent": True}.get(why))]
    ds = shown(saved(state), state, 40)
    assert d.sweep(state, ds, st, RULE, at(300))[2] == [] and not d.ask(state, saved(state), st, RULE, at(300)).pending_changes
    moved = d.hold(state, st, at(300))
    assert moved.concerns[0].last_evidence_at == at(300) and moved.concerns[0].opened_at == T0
    if why == "sent":
        state.open_nominations = [question("c1", queued=False)]
        assert d.hold(state, NONE, at(300)) is state and len(d.sweep(state, ds, NONE, RULE, at(300))[2]) == 1


def test_a_sent_and_a_held_back_question_read_the_same_in_the_frame():
    lines = []
    for arm, queued in (("treated", True), ("control", None)):
        state = PrimeStateV1(concerns=[held()], open_nominations=[question("c1", arm=arm, queued=queued)])
        lines.append(d.frame_lines(state, NONE, RULE, at(40))["c1"])
    assert lines[0] == lines[1] and "question of yours" in lines[0]


def test_a_second_win_stands_still_while_the_first_is_carried_and_still_ends_a_day_after_it_opened():
    first, second = held("w1", "attention_win:1"), held("w2", "attention_win:2")
    state, st = PrimeStateV1(concerns=[first, second]), taken(NONE, first)
    state = d.hold(state, st, at(23 * 60))
    ds = shown(saved(state), state, 40)
    assert d.sweep(state, ds, st, RULE, at(23 * 60 + 5))[2] == [] and "held back by what you took on about concern w1" in d.frame_lines(
        state, st, RULE, at(23 * 60 + 5))["w2"]
    assert [c.concern_id for c in it.age_out(state, st, at(24 * 60)).concerns] == ["w1"]


def test_the_waiting_list_has_no_clock_for_a_decision():
    state = PrimeStateV1(waiting=[held()])
    ds = shown(saved(state), PrimeStateV1(concerns=state.waiting), 40)
    after, _, gone = d.sweep(state, ds, NONE, RULE, at(300))
    assert gone == [] and len(after.waiting) == 1 and not d.ask(state, ds, NONE, RULE, at(300)).pending_changes


def test_an_answered_concern_leaves_by_itself_once_nothing_is_open_about_it():
    c = held(graded="settled")
    state = PrimeStateV1(concerns=[c, held("c2")])
    assert [x.concern_id for x in d.drop_settled(state, NONE, T0).concerns] == ["c2"]
    assert d.drop_settled(state, taken(NONE, c), T0) is state


def test_the_old_lives_are_unchanged():
    state = PrimeStateV1(concerns=[held(), promise()])
    late = observe(state, PrimeSnapshotV1(), at(24 * 60 + 1))
    assert [c.concern_id for c in late.concerns] == ["p1"] and observe(state, PrimeSnapshotV1(), at(72 * 60 + 1)).concerns == []


# --- how it left, and the promise ---------------------------------------------------------------------------------------


def gone(state, c, *, end=None, note=""):
    if end:
        state = close_concern(state, c, end=end, now=at(90), note=note)
    return state.model_copy(update={"concerns": [x for x in state.concerns if x.concern_id != c.concern_id],
                                    "waiting": [x for x in state.waiting if x.concern_id != c.concern_id]})


ROADS = [("dropped", "dropped unresolved: I no longer want to", "let_go", "I no longer want to", "Orion let it go"),
         ("dropped", "dropped unresolved: no reason given", "let_go", None, "Orion let it go"),
         ("dropped", "dropped: dream 2026-12-23: it repeats itself", "let_go", None, "it repeats itself"),
         ("displaced", "displaced: by x", "displaced", None, "took its place"),
         ("faded", "faded: nothing renewed it for 3 days", "other", None, "time ran out"),
         (None, "", "other", None, "no reason was recorded")]


@pytest.mark.parametrize("end,note,outcome,why,said", ROADS)
def test_a_promise_to_juniper_is_told_once_by_every_road_and_nothing_else_is(end, note, outcome, why, said):
    for c, told in ((promise(), True), (promise(who=None), True), (promise(who="curiosity"), False), (held(), False)):
        state = PrimeStateV1(concerns=[c])
        ds, rep = d.reconcile(saved(state), gone(state, c, end=end, note=note), NONE, at(90))
        assert [x.outcome for x in rep.left] == [outcome] and len(ds.owed) == told
        if told:
            [req] = ds.owed
            assert (req.what, req.kind, req.gate_id, req.why) == ("promise_left", "promise", gate.promise_id(c.concern_id), why) and said in req.reason
            assert "I will look at it" in req.concern_name
        again, rep2 = d.reconcile(ds, gone(state, c, end=end, note=note), NONE, at(91))
        assert again.owed == ds.owed and rep2.left == []


def test_a_promise_that_never_got_a_place_is_told_too():
    c = promise()
    state = PrimeStateV1(waiting=[c])
    ds, rep = d.reconcile(saved(state), PrimeStateV1(), NONE, at(90))
    assert rep.left[0].outcome == "left_waiting" and "never got one" in ds.owed[0].reason
    assert d.reconcile(saved(state), PrimeStateV1(concerns=[c]), NONE, at(90))[0].owed == []   # it got one


def test_a_promise_that_was_kept_or_is_still_being_carried_is_not_told():
    c = promise()
    state = PrimeStateV1(concerns=[c])
    for note, told in (("settled: answered in chat with Juniper turn t1", 0), ("settled: answered in curiosity run turn t1", 1),
                       ("settled: question act a1: treated run r1 finding", 1)):
        ds = d.reconcile(saved(state), gone(state, c, end="settled", note=note), NONE, at(90))[0]
        assert len(ds.owed) == told and all("own runs answered" in q.reason and "treated" not in q.reason for q in ds.owed)
    st = taken(NONE, c)
    ds, rep = d.reconcile(saved(state, st=st), PrimeStateV1(), st, at(90))   # its run can still answer her: said when that is over
    assert ds.owed == [] and rep.left == []
    for outcome, told in (("carried", 0), ("let_go", 1), ("not_carried", 1)):
        after = d.reconcile(ds, PrimeStateV1(), it.finish(st, st.open[0], outcome=outcome, note="n", now=at(95)), at(96))
        assert len(after[0].owed) == told and after[1].left[0].outcome == "taken_on"
    for outcome, told in (("carried", 0), ("not_carried", 1), ("let_go", 1)):
        done = it.finish(st, st.open[0], outcome=outcome, note="n", now=at(80))
        ds, rep = d.reconcile(saved(state, st=st), gone(state, c, end="dropped", note="dropped unresolved: over"), done, at(90))
        assert len(ds.owed) == told and rep.left[0].outcome == "taken_on"


def test_a_promise_stays_while_nobody_could_tell_her():
    state = PrimeStateV1(concerns=[promise(), held()])
    ds = shown(saved(state), state, 40)
    assert [c.concern_id for c in d.sweep(state, ds, NONE, RULE, at(130), can_tell=False)[2]] == ["c1"]
    assert len(d.sweep(state, ds, NONE, RULE, at(130))[2]) == 2


def test_the_day_says_what_share_was_carried_and_how_long_a_decision_took():
    concerns = [held(x) for x in ("a", "b", "c", "e", "s")]
    state = PrimeStateV1(concerns=concerns, open_nominations=[question("b")])
    st = taken(NONE, concerns[0])
    ds = saved(state, st=st, minutes=30)
    state = PrimeStateV1(concerns=[concerns[4].model_copy(update={"graded": "settled"})], concern_record=close_concern(
        PrimeStateV1(), concerns[2], end="dropped", now=at(60), note="dropped unresolved: no").concern_record)
    ds, _ = d.reconcile(ds, state, st, at(60))
    ds, _ = d.reconcile(ds, state.model_copy(update={"concerns": []}), st, at(61))
    assert "a" in ds.held                                   # its work is not over, so how it left is not known yet
    ds, _ = d.reconcile(ds, state.model_copy(update={"concerns": []}), it.finish(st, st.open[0], outcome="carried", note="n", now=at(62)), at(62))
    facts = d.day_facts(ds.days["2026-12-24"])
    assert {k: facts[k] for k in ("left", "taken_on", "asked", "let_go", "other", "answered", "carried_share", "median_min")} == {
        "left": 5, "taken_on": 1, "asked": 1, "let_go": 1, "other": 1, "answered": 1, "carried_share": 0.5, "median_min": 30.0}
    assert d.PrimeDecideStateV1.model_validate_json(ds.model_dump_json()) == ds
    assert d.PrimeDecideStateV1.model_validate({**ds.model_dump(mode="json"), "from_a_newer_image": 1}).days == ds.days


# --- the answer, the frame and the prompt ---------------------------------------------------------------------------------


def test_an_odd_take_on_costs_only_itself():
    answer, err = parse_answer({"reading": "r", "take_on": [{"concern_id": "c1", "why": "w"}, {"concern_id": "c2"}, "c3", {"concern_id": "c1", "why": "again"},
                                                            {"concern_id": "c4", "why": "later", "not_before": "x"}]})
    assert err is None and [(m.concern_id, m.why) for m in answer.take_on] == [("c1", "w"), ("c4", "later")] and len(answer.unread) == 2
    for none in (None, [], "none", ""):
        assert parse_answer({"reading": "r", "take_on": none})[0].take_on == []
    assert parse_answer({"take_on": {"concern_id": "c1", "why": "w"}})[0].take_on[0].concern_id == "c1"


def test_a_thought_with_several_decisions_picks_one_of_them_or_records_no_choice():
    shown_ = shown_concerns([held("c1"), held("c2"), held("c3")])
    two = {"reading": "r", "take_on": [{"concern_id": "c1", "why": "w"}, {"concern_id": "c2", "why": "w"}]}
    assert resolve_pick(parse_answer({**two, "pick": "c2"})[0], shown_) == ("c2", None)
    assert resolve_pick(parse_answer({**two, "pick": "c3"})[0], shown_) == (None, "pick_conflicts_move")
    assert resolve_pick(parse_answer(two)[0], shown_) == (None, "no_pick")


def test_a_chore_taken_on_from_the_list_is_no_refusal():
    c = held("c1", "chore:12")
    answer = parse_answer({"reading": "r", "take_on": [{"concern_id": "c1", "why": "w"}], "concerns": {"drop": [{"concern_id": "c1", "why": "done with it"}]}})[0]
    assert list(dropped_without_take_on(PrimeStateV1(concerns=[c]), NONE, answer)) == []


def test_the_frame_says_until_when_and_then_asks_and_never_offers_what_cannot_be():
    state = PrimeStateV1(concerns=[held(), promise(), held("c3", "intention:x")])
    early, late, over = (d.frame_lines(state, NONE, RULE, at(m), no_take_on={"p1"}) for m in (10, 40, 130))
    assert early["c1"] == "decide by 14:00 UTC (110 min left)"
    assert late["c1"] == ("DECIDE IN THIS THOUGHT: take it on, now or later (not_before), ask curiosity about it, or let it go with why. With none of these "
                          "it leaves your list at 14:00 UTC, undecided")
    assert "take it on" not in late["p1"] and "take it on" not in late["c3"] and "after this thought" in over["c1"]
    frame = build_frame(state, FrameInputs(now=at(40), decide=late, waiting=["(nothing)"], take_on=True))
    assert "\n  DECIDE IN THIS THOUGHT" in frame and "none of them has a clock for your decision yet" in frame
    assert "DECIDE" not in build_frame(state, FrameInputs(now=at(40), waiting=["(nothing)"], take_on=True))


KW = dict(take_on=True, contest=True, evidence_clock=True, to_juniper=True)


def test_the_prompt_gives_three_equal_decisions_a_no_and_a_later():
    prompt = " ".join(system_prompt(None, **KW, decide_in=RULE.words).split())
    for words in ("You have 2 hours to decide", "No is a full answer, and so is later", "None of the three is the better one", "Its age is no reason to let something go",
                  "take it on with a not_before", "That is written down as undecided, not as your no", "You may let a promise go",
                  '"take_on": [] | [{"concern_id"', "Keeping a concern says it still matters"):
        assert words in prompt, words
    for gone_ in ('("not yet")', "One move per thought", "fades after a day (a promise", "<HOURS>", "<MAX_CONCERNS>", '"kind": "take_on"', "choose at most one move (curiosity_focus, take_on"):
        assert gone_ not in prompt, gone_
    assert prompt.index('"take_on": []') < prompt.index('"move": null | {"kind"')
    assert "email that says so" not in system_prompt(None, **{**KW, "to_juniper": False}, decide_in=RULE.words)


def test_with_the_rule_off_the_prompt_is_as_it_was():
    plain = system_prompt(None, **KW)
    assert '("not yet")' in plain and "HOW LONG YOU HOLD THINGS" not in plain and '"take_on": []' not in plain


def test_a_choice_that_was_refused_is_not_written_down_as_no_decision():
    c = promise()
    state = PrimeStateV1(concerns=[c])
    ds = shown(shown(saved(state), state, 61, tried=["p1"]), state, 66, tried=["p1"])
    after, ds, [out] = d.sweep(state, ds, NONE, RULE, at(120))
    [rec] = after.concern_record
    assert rec.note == "faded: held 2 hours and what I chose for it was refused" and "it was refused" in after.recent_outcomes[-1]
    assert "0 faded" in track_record(after) and "1 whose time ran out because what I chose for them was refused" in track_record(after)
    ds, rep = d.reconcile(ds, after, NONE, at(120))
    assert rep.left[0].outcome == "could_not" and "Orion decided on it" in ds.owed[0].reason and "did not" not in ds.owed[0].reason
    later = shown(shown(saved(state), state, 61, tried=["p1"]), state, 100)      # a later thought that says nothing undoes no choice
    assert d.sweep(state, later, NONE, RULE, at(120))[0].concern_record[0].note.endswith("was refused")
    anew = PrimeStateV1(concerns=[c.model_copy(update={"last_evidence_at": at(110)})])
    assert d.sweep(anew, shown(later, anew, 150), NONE, RULE, at(230))[0].concern_record[0].note.endswith("with no decision")
    aged = d.reconcile(later, gone(state, c, end="lapsed", note="aged out"), NONE, at(110))[0]
    assert "Its time ran out. Orion had chosen something for it, and that was refused" in aged.owed[0].reason


def test_the_two_hour_wait_after_a_run_with_no_reply_stops_the_clock_and_a_days_wait_does_not():
    a, b = held("c1", event_ref="dream_day:2026-12-23#new0"), held("c2", event_ref="dream_day:2026-12-23#new0")
    state = PrimeStateV1(concerns=[a, b])
    for outcome, stands in (("not_carried", True), ("let_go", False)):
        st = taken(NONE, a)
        st = it.finish(st, st.open[0], outcome=outcome, note="n", now=at(30))
        assert d.stopped(a, state, st, at(60)) is None                   # it had its one run: nothing to wait for
        assert (d.stopped(b, state, st, at(60)) is not None) is stands and d.stopped(b, state, st, at(151)) is None


def test_the_old_day_does_not_end_what_no_thought_was_told_about():
    state = PrimeStateV1(concerns=[held()])
    late = at(25 * 60)
    assert observe(state, PrimeSnapshotV1(), late, keep=d.not_shown(state, saved(state), RULE)).concerns == state.concerns
    ds = shown(saved(state), state, 40)
    assert d.not_shown(state, ds, RULE) == set() and d.outlasts_the_day(state, (), can_tell=False) == {"c1"}
    after = d.sweep(observe(state, PrimeSnapshotV1(), late, keep=["c1"]), ds, NONE, RULE, late)[0]
    assert after.concern_record[-1].note.endswith("with no decision")            # its own words, not "nothing renewed it"
    waiting_for_her = PrimeStateV1(concerns=[promise()])
    assert d.outlasts_the_day(waiting_for_her, (), can_tell=False) == set() and d.outlasts_the_day(waiting_for_her, ["p1"], can_tell=False) == {"p1"}


def test_work_that_ended_and_then_ran_out_of_time_is_counted_beside_the_carried_share():
    c = held()
    state = PrimeStateV1(concerns=[c])
    st = taken(NONE, c)
    ds = saved(state, st=st)
    ds = d.reconcile(ds, state, it.finish(st, st.open[0], outcome="not_carried", note="n", now=at(5)), at(5))[0]
    after, ds, _ = d.sweep(state, shown(ds, state, 40), NONE, RULE, at(130))
    facts = d.day_facts(next(iter(d.reconcile(ds, after, NONE, at(130))[0].days.values())))
    assert facts["taken_on"] == 1 and facts["carried_then_ran_out"] == 1


def test_every_take_on_of_one_thought_fits_in_the_note_before_its_cut():
    from orion.prime.thought import Applied, TakeOnMoveV1, summary_note, woke_note

    def take(n):
        return TakeOnMoveV1(kind="take_on", concern_id=f"{n:016x}", why="w" * 200, not_before="2026-12-25T07:00:00+00:00")

    applied = Applied(PrimeStateV1(), [], [], [], [], take(9), None, [], [], [], False)
    applied.also_taken = [take(n) for n in range(6)]
    note = (woke_note(["x" * 300]) + " | " + summary_note(applied, slots=(7, 3), now_refs=(7, 3)))[:500]
    assert all(f"| move take_on {n:016x}: ''" in note for n in (*range(6), 9))
    first = summary_note(applied, slots=(7, 3), wins=[f"{4:016x}"])      # what won attention keeps its words
    assert f"| move take_on {4:016x}: 'wwwwwwwwww" in first and first.index(f"{4:016x}") < first.index(f"{0:016x}")
    assert len(woke_note(["x" * 300]) + " | " + first) <= 500
    applied.also_taken = [take(n) for n in range(3)]
    assert summary_note(applied).count(": 'wwwwwwwwww") == 4
    applied.also_taken = [take(1)]
    assert f"move take_on {1:016x} not before 2026-12-25T07:00:00+00:00: 'www" in summary_note(applied)


def test_a_sent_and_a_held_back_question_leave_the_same_words_and_the_same_rows():
    c = promise()
    asked = PrimeStateV1(concerns=[c], open_nominations=[question("p1")])
    ds = saved(asked)
    sent = d.reconcile(ds, gone(asked, c, end="settled", note="settled: question act a1: treated run r1 finding"), NONE, at(90))[0]
    state = PrimeStateV1(concerns=[c])
    after, ds, _ = d.sweep(state, shown(ds, state, 40), NONE, RULE, at(130))
    back = d.reconcile(ds, after, NONE, at(130))[0]
    [one], [two] = sent.owed, back.owed
    assert one.model_dump(exclude={"at", "thought_id"}) == two.model_dump(exclude={"at", "thought_id"})
    share = [{k: v for k, v in d.day_facts(x.days["2026-12-24"]).items()} for x in (sent, back)]
    assert share[0] == share[1]


def test_a_notice_that_had_to_wait_says_when_the_promise_left_and_what_was_kept_stays_kept():
    c = promise()
    state, st = PrimeStateV1(concerns=[c]), taken(NONE, c)
    for note, told in (("dropped unresolved: no longer", 1), ("settled: answered in chat with Juniper turn t1", 0)):
        ds = d.reconcile(saved(state, st=st), gone(state, c, end="dropped" if told else "settled", note=note), st, at(90))[0]
        ds, rep = d.reconcile(ds, PrimeStateV1(), it.finish(st, st.open[0], outcome="not_carried", note="n", now=at(1500)), at(1500))   # its record is gone by now
        assert len(ds.owed) == told and list(ds.days) == ["2026-12-24"] and len(rep.left) == 1
        assert all(q.at == at(90) and q.why == "no longer" for q in ds.owed)


def test_no_take_on_is_offered_when_there_is_no_time_left_for_a_run():
    state = PrimeStateV1(concerns=[promise()])
    for minutes, offered in ((69 * 60, True), (70 * 60 + 1, False)):
        no = it.no_take_on_ids(NONE, state.concerns, at(minutes))
        assert ("p1" not in no) is offered and ("take it on" in d.frame_lines(state, NONE, RULE, at(minutes), no_take_on=no)["p1"]) is offered
        assert (it.take_on_refusal("p1", state, NONE, at(minutes), enabled=True) is None) is offered
