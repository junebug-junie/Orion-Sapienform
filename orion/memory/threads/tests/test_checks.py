"""What code refuses: quotes that are not there, words given to the wrong person, causes nobody stated."""

from __future__ import annotations

import json

import pytest

from orion.memory.threads.checks import Checked, OpenAsk, Person, Turn, Unreadable, check_moves, check_telling, read_answer
from orion.memory.threads.fold import fold
from orion.memory.threads.tests.helpers import at, fix, move, tid

TURN = Turn("t7", "ok so back left. vet can see them at 6", "Good. Is it any worse today?", at(8.2))
SHOWN = {"t1": tid("dog"), "t2": tid("prx")}
ASKED = move("asks", "dog", at(2.7), "t3", "Which leg?", "orion", owed_by="juniper")
ASKS = {"q1": OpenAsk(ASKED.move_id, tid("dog"), "asks", "juniper", "Which leg?")}


def offer(kind="adds", thread="t1", quote="vet can see them at 6", half="juniper", **kw):
    return dict(kind=kind, thread=thread, quote=quote, half=half, **kw)


def check(*items, turn=TURN):
    return check_moves(items, turn, SHOWN, ASKS)


def reasons(checked: Checked):
    return [d.reason for d in checked.dropped]


def test_a_quote_that_is_not_there_is_dropped_whole_and_the_others_stay():
    bad = offer(quote="the vet at six")
    got = check(bad, offer())
    assert [m.quote for m in got.kept] == ["vet can see them at 6"] and got.outcome == "kept"
    assert [(d.reason, d.offered) for d in got.dropped] == [("quote_not_found", bad)]


def test_orions_words_given_as_junipers_are_dropped():
    assert reasons(check(offer(quote="Is it any worse today?"))) == ["wrong_side"]


def test_an_unknown_thread_is_dropped_and_an_answer_to_nothing_loses_its_link():
    got = check(offer(thread="t9"), offer("answers", quote="back left"), offer("answers", quote="back left", answers="q7"))
    assert reasons(got) == ["unknown_thread", "link_dropped", "same_move_twice"]
    assert got.outcome == "kept" and check(offer(thread="t9")).outcome == "failed"


def test_no_moves_offered_is_nothing():
    assert check().outcome == "nothing"


def test_an_answer_goes_where_its_question_is():
    [m] = check(offer("answers", thread="t2", quote="ok so back left", answers="q1")).kept
    assert m.thread_id == tid("dog") and m.responds_to == ASKED.move_id


def test_an_answer_can_point_at_a_question_in_the_same_exchange():
    turn = Turn("t4", "What do you think?", "I'd do it.", at(3))
    got = check(offer("asks", "new1", "What do you think?", title="A fix", owed_by="orion"), offer("answers", "new1", "I'd do it.", "orion", answers="m1"), turn=turn)
    assert got.kept[1].responds_to == got.kept[0].move_id and [t.title for t in got.threads] == ["A fix"]


def test_a_new_thread_gets_the_same_id_on_a_rerun_and_none_when_its_moves_were_dropped():
    new = offer("opens", "new1", title="The vet")
    assert check(new).threads == check(new).threads and check(new).kept[0].thread_id == check(new).threads[0].thread_id
    assert check(offer("opens", "new1", "not said", title="X")).threads == []


def test_opening_a_thread_that_is_open_adds_to_it():
    assert check(offer("opens")).kept[0].kind == "adds"


@pytest.mark.parametrize("item", ["text", {}, offer("jumps"), offer("asks"), offer("asks", owed_by="nobody"), offer(half="claude")])
def test_a_bad_shape_is_dropped_and_not_raised(item):
    assert reasons(check(item)) == ["bad_shape"]


# Review focus 1: the same words twice in a message.
def test_the_same_words_twice_make_one_move():
    turn = Turn("t1", "yes yes. I said yes.", "", at())
    got = check(offer(quote="yes"), offer(quote="yes"), turn=turn)
    assert len(got.kept) == 1 and reasons(got) == ["same_move_twice"]


# Review focus 2: the stored text, not a cleaned copy.
@pytest.mark.parametrize("stored, tidied", [
    ("she" + chr(0x2019) + "s limping", "she's limping"),
    ("one" + chr(0x2028) + "two", "one two"),
    (chr(0x201C) + "back left" + chr(0x201D), '"back left"'),
    ("poor thing " + chr(0x1F415), "poor thing"),
])
def test_a_quote_is_the_stored_text(stored, tidied):
    turn = Turn("t1", f"so {stored}", "", at())
    assert check(offer(quote=stored), turn=turn).kept[0].quote == stored
    again = check(offer(quote=tidied), turn=turn)
    assert reasons(again) == ["quote_not_found"] or tidied in stored


# Review focus 5: cut off, or not JSON.
@pytest.mark.parametrize("text", ["", None, "I could not find any.", '{"moves": [{"kind": "adds"}, {"kind"', "[]", "{}", '{"moves": null}'])
def test_an_answer_that_cannot_be_read_is_never_no_moves(text):
    with pytest.raises(Unreadable):
        read_answer(text, "moves")


def test_a_fenced_answer_is_read():
    assert read_answer('```json\n{"moves": []}\n```', "moves") == {"moves": []}


# --- tellings ----------------------------------------------------------------------------------

F2 = Turn("t2", "How are you doing over there?", "Honestly? My replies keep getting lost, and it bugs me.", at(1.5))
F4 = Turn("t4", "Claude got a fix back, PR y. It saves the reply before sending it.", "That sounds like the real cause. I'd do it.", at(2.8))
F5 = Turn("t5", "Good, let's go with it.", "Yes.", at(2.9))
LOST = move("asks", "fix", at(1.5), "t2", "My replies keep getting lost", "orion", owed_by="other")
PLAN = move("proposes", "fix", at(2.8), "t4", "Claude got a fix back, PR y.", owed_by="juniper")
YES = move("decides", "fix", at(2.9), "t5", "let's go with it", responds_to=PLAN.move_id)
PEOPLE = [Person("Juniper", "she/her"), Person("Orion", "they/them")]


def state(*more):
    return fold([LOST, PLAN, YES, *more], at(4))[tid("fix")]


def tell(*story, gist="Orion's replies were getting lost and a fix was agreed.", thread=None, cuts=()):
    raw = {"title": "Lost replies", "gist": gist, "story": list(story)}
    return check_telling(raw, thread or state(), [F2, F4, F5], cuts, PEOPLE)


def line(text="Orion said their replies kept getting lost.", messages=("m1.orion",), **kw):
    return dict(text=text, messages=list(messages), **kw)


def test_a_sentence_with_no_message_is_dropped():
    got = tell(line(), line("It was a hard day.", ()), line("It was a hard day.", ("m9.orion",)))
    assert len(got.kept) == 1 and reasons(got) == ["no_message", "no_message"] and got.refused is None


def test_a_cause_with_no_quote_is_orions_own_reading():
    cause = {"from": "v1", "to": "v2", "quote": ""}
    [s] = tell(line("Claude proposed a fix because the replies were lost.", ("m1.orion", "m2.juniper"), cause=cause)).kept
    assert s.basis == "orion_reading" and s.cause.from_move == LOST.move_id
    [made_up] = tell(line("Claude proposed a fix.", ("m2.juniper",), cause={**cause, "quote": "because of the replies"})).kept
    assert made_up.basis == "orion_reading" and made_up.cause.quote is None


def test_a_cause_somebody_stated_is_said():
    cause = {"from": "v1", "to": "v2", "quote": "That sounds like the real cause."}
    [s] = tell(line("Orion agreed that this was the real cause.", ("m2.orion",), cause=cause)).kept
    assert s.basis == "said" and s.cause.quote


def test_a_cause_hidden_in_the_wording_is_orions_own_reading():
    [s] = tell(line("The fix was agreed because the replies were lost.", ("m3.juniper",))).kept
    assert s.basis == "orion_reading" and s.cause is None


@pytest.mark.parametrize("pair", [("v1", "v2"), ("v2", "v1")])
def test_a_cut_cause_refuses_the_whole_telling(pair):
    cause = {"from": pair[0], "to": pair[1], "quote": "That sounds like the real cause."}
    cut = fix("cut_cause", "fix", at(3), "t5", responds_to=LOST.move_id, other_move=PLAN.move_id)
    for got in (tell(line(), line(cause=cause), thread=state(cut)), tell(line(), line(cause=cause), cuts=[frozenset((LOST.move_id, PLAN.move_id))])):
        assert got.refused == "a_cut_cause_came_back" and got.kept == []


def test_words_in_the_wrong_mouth_are_dropped():
    got = tell(line(), line("Juniper said the replies kept getting lost.", ("m1.orion",)), line('Juniper wrote "save everything twice".', ("m2.juniper",)))
    assert reasons(got) == ["wrong_side", "quoted_words_not_in_the_message"]


def test_names_and_pronouns_come_from_the_chat_and_the_people_page():
    got = tell(line(), line("Then Marta agreed.", ("m3.juniper",)), line("Orion said his replies were lost.", ("m1.orion",)))
    assert reasons(got) == ["unknown_name", "wrong_pronoun"]
    assert tell(line(), gist="Orion lost his replies.").refused == "wrong_pronoun"


def test_a_name_with_an_apostrophe_still_names_the_person():
    """"Juniper's starter ... she" was refused, and the second invented day lost its story to it (2026-12-26)."""
    assert tell(line(), gist="Juniper's plan was agreed, and she was glad.").refused is None
    assert tell(line(), gist="Orion's replies were lost, and he was sad.").refused == "wrong_pronoun"


def test_the_limits_of_a_telling():
    got = tell(*[line()] * 8, gist="One. Two. Three.")
    assert len(got.kept) == 6 and reasons(got) == ["gist_too_long", "too_many_sentences", "too_many_sentences"] and got.gist == "One. Two."


@pytest.mark.parametrize("raw, why", [(None, "bad_shape"), ({"gist": "x"}, "bad_shape"), ({"gist": "", "story": []}, "no_gist"), ({"gist": "Lost.", "story": []}, "no_story")])
def test_a_telling_with_nothing_in_it_is_refused(raw, why):
    assert check_telling(raw, state(), [F2, F4, F5]).refused == why


def test_a_dropped_item_can_be_saved():
    assert json.loads(check(offer(quote="no")).dropped[0].model_dump_json())["offered"]["quote"] == "no"
