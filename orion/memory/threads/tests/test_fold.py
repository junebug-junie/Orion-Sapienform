"""The rules of the fold: what is owed, what rests, what comes back, and what a fix undoes."""

from __future__ import annotations

import random
from uuid import uuid5

import pytest
from pydantic import ValidationError

from orion.memory.threads.checks import check_moves
from orion.memory.threads.fold import fold, move_id_for
from orion.memory.threads.keeper import ask_labels, ask_view
from orion.memory.threads.source import Turn
from orion.memory.threads.tests.helpers import NS, at, fix, move, thread, tid
from orion.schemas.chat_thread import ThreadMoveV1

ASK = move("asks", "dog", at(2.7), "t3", "Which leg?", "orion", owed_by="juniper")
OPEN = move("opens", "dog", at(2.7), "t3", "The dog's been limping since last night.")
ANSWER = move("answers", "dog", at(8.2), "t7", "ok so back left", responds_to=ASK.move_id)
RESULT = move("happens", "dog", at(11), "t8", "It's a sprain.", closes=True)


def one(moves, now, name="dog", threads=()):
    return fold(moves, now, threads)[tid(name)]


def test_an_answer_five_hours_later_leaves_nothing_owed():
    before = one([OPEN, ASK], at(3))
    assert [(o.by, o.quote) for o in before.owed] == [("juniper", "Which leg?")]
    assert one([OPEN, ASK, ANSWER], at(9)).owed == ()


def test_what_is_owed_stays_owed_while_the_thread_rests():
    state = one([OPEN, ASK], at(2.7, days=3))
    assert state.standing == "resting" and len(state.owed) == 1
    assert one([OPEN, ASK], at(2.6, days=3)).standing == "open"


@pytest.mark.parametrize("closes, standing", [(True, "settled"), (False, "open")])
def test_only_a_result_that_closes_settles(closes, standing):
    result = move("happens", "dog", at(11), "t8", "It's a sprain.", closes=closes)
    assert one([OPEN, ASK, ANSWER, result], at(12)).standing == standing


def test_a_result_does_not_settle_what_is_still_owed_until_it_is_paid():
    assert one([OPEN, ASK, RESULT], at(12)).standing == "open"
    late = move("answers", "dog", at(12), "t9", "back left", responds_to=ASK.move_id)
    assert one([OPEN, ASK, RESULT, late], at(13)).standing == "settled"


def test_talk_on_a_settled_thread_reopens_it_and_counts_one_return():
    back = move("adds", "dog", at(0, days=30), "t13", "The dog's limping again.")
    ask = move("asks", "dog", at(0, days=30), "t13", "The same leg?", "orion", owed_by="juniper")
    state = one([OPEN, ASK, ANSWER, RESULT, back, ask], at(1, days=30))
    assert (state.standing, state.came_back) == ("open", 1)


def test_the_rest_of_the_message_that_closed_it_does_not_reopen_it():
    kind_word = move("adds", "dog", at(11), "t8", "I'm glad it's only that.", "orion")
    state = one([OPEN, ASK, ANSWER, RESULT, kind_word], at(12))
    assert (state.standing, state.came_back) == ("settled", 0)


def test_a_thread_that_rested_and_is_spoken_of_came_back():
    state = one([OPEN, move("adds", "dog", at(0, days=5), "t9", "He is better.")], at(1, days=5))
    assert (state.standing, state.came_back) == ("open", 1)


def test_doubted_and_stood_are_counts_of_their_own():
    doubt = move("doubts", "dog", at(12), "t9", "No, that came later.")
    assert one([OPEN, doubt], at(12.5)).in_doubt
    stands = fix("stands", "dog", at(13), "t9")
    state = one([OPEN, doubt, stands], at(14))
    assert (state.in_doubt, state.doubted, state.stood, state.came_back) == (False, 1, 1, 0)
    assert [(o.kind, o.by) for o in state.owed] == [("stands", "orion")]       # they still have to tell her
    told = move("answers", "dog", at(14), "t10", "I looked, and I remember it this way.", "orion", responds_to=stands.move_id)
    assert one([OPEN, doubt, stands, told], at(15)).owed == ()


def test_standing_by_one_move_answers_only_the_doubt_about_that_move():
    about_ask = move("doubts", "dog", at(12), "t9", "Hm.", made_by="night", responds_to=ASK.move_id)
    about_open = move("doubts", "dog", at(12), "t9", "Hm.", made_by="night", responds_to=OPEN.move_id)
    assert about_ask.move_id != about_open.move_id
    state = one([OPEN, ASK, about_ask, about_open, fix("stands", "dog", at(13), responds_to=ASK.move_id)], at(14))
    assert state.in_doubt and state.stood == 1 and [o.kind for o in state.owed] == ["asks"]


def test_a_cut_removes_the_effect_and_cutting_the_cut_brings_it_back():
    cut = fix("cut", "dog", at(12), n=1, responds_to=ASK.move_id)
    assert one([OPEN, ASK, cut], at(13)).owed == ()
    back = fix("cut", "dog", at(13), n=2, responds_to=cut.move_id)
    assert len(one([OPEN, ASK, cut, back], at(14)).owed) == 1


def test_taking_back_one_row_of_a_fix_takes_back_the_fix():
    f = uuid5(NS, "fix-7")
    cut = fix("cut", "dog", at(12), n=7, responds_to=ASK.move_id, right_place="thread", other_thread=tid("leg"))
    placed = move("asks", "leg", at(2.7), "t3", "Which leg?", "orion", owed_by="juniper", made_by="orion", fix_id=f,
                  because="I looked", made_in_turn="orion-turn")
    assert set(fold([OPEN, ASK, cut, placed], at(13))) == {tid("dog"), tid("leg")}
    undo = fix("cut", "dog", at(13), n=8, responds_to=cut.move_id)
    assert set(fold([OPEN, ASK, cut, placed, undo], at(14))) == {tid("dog")}


def test_a_join_keeps_the_older_title_and_can_be_cut():
    vet = move("opens", "vet", at(8), "t7", "vet can see them at 6")
    names = [thread("dog", "The dog's limp"), thread("vet", "The vet")]
    join = fix("join", "vet", at(9), n=3, other_thread=tid("dog"))
    states = fold([OPEN, vet, join], at(10), names)
    assert list(states) == [tid("dog")] and states[tid("dog")].title == "The dog's limp"
    assert states[tid("dog")].joined == (tid("vet"),)
    apart = fix("cut", "vet", at(10), n=4, responds_to=join.move_id)
    assert set(fold([OPEN, vet, join, apart], at(11), names)) == {tid("dog"), tid("vet")}


def test_a_split_moves_only_the_named_moves():
    more = move("adds", "dog", at(4), "t5", "Also the car needs tyres.")
    split = fix("split", "dog", at(5), n=5, responds_to=more.move_id, other_thread=tid("car"))
    states = fold([OPEN, ASK, more, split], at(6))
    assert [m.quote for m in states[tid("car")].moves] == ["Also the car needs tyres."]
    assert more.move_id not in {m.move_id for m in states[tid("dog")].moves} and len(states[tid("dog")].owed) == 1


def test_the_same_moves_twice_or_in_another_order_give_the_same_state():
    doubt = move("doubts", "dog", at(12), "t9", "No, that came later.")
    moves = [OPEN, ASK, ANSWER, RESULT, doubt, move("opens", "vet", at(8), "t7", "vet at 6"),
             fix("join", "vet", at(13), other_thread=tid("dog")), fix("cut", "dog", at(14), n=2, responds_to=RESULT.move_id)]
    want = fold(moves, at(15))
    for seed in range(20):
        mixed = moves + moves
        random.Random(seed).shuffle(mixed)
        assert fold(mixed, at(15)) == want


def test_asking_again_is_one_debt_asked_twice():
    again = move("asks", "dog", at(3), "t5", "you never told me which leg.", "orion", owed_by="juniper", responds_to=ASK.move_id)
    [owed] = one([OPEN, ASK, again], at(4)).owed
    assert owed.asked_again == 1 and one([OPEN, ASK, again, ANSWER], at(9)).owed == ()


def test_a_note_about_a_telling_is_owed_and_does_not_wake_the_thread():
    note = ThreadMoveV1(move_id=move_id_for(None, None, "asks", None, tid("dog")), thread_id=tid("dog"), kind="asks", owed_by="orion",
                        source_ref="telling:2", made_by="night", said_at=at(0, days=1), created_at=at(0, days=1))
    state = one([OPEN, ASK, ANSWER, RESULT, note], at(1, days=1))
    assert (state.standing, state.came_back, len(state.owed)) == ("settled", 0, 1)
    assert one([OPEN, ASK, ANSWER, RESULT, note, fix("changed", "dog", at(2, days=1), None)], at(3, days=1)).owed == ()


def test_let_go_is_not_kept_and_reopen_brings_it_back():
    gone = fix("let_go", "dog", at(12))
    assert one([OPEN, gone], at(13)).standing == "not_kept"
    assert one([OPEN, gone, fix("reopen", "dog", at(13), None, n=1)], at(14)).standing == "open"


# --- ids and shape ---------------------------------------------------------------------------


def test_two_cuts_on_one_message_are_two_rows_and_a_resend_is_one():
    f = uuid5(NS, "f")

    def cut(fix_id=f, about=OPEN):
        return move_id_for("t9", None, "cut", None, tid("dog"), fix_id=fix_id, responds_to=about.move_id)

    def cause(second):
        return move_id_for("t9", None, "cut_cause", None, tid("dog"), fix_id=f, responds_to=OPEN.move_id, other_move=second.move_id)

    assert cut() == cut() and cut() != cut(about=ASK) and cut() != cut(fix_id=uuid5(NS, "g"))
    assert cause(ASK) != cause(ANSWER)


def test_a_split_of_three_moves_is_three_rows_with_one_fix():
    rows = [fix("split", "dog", at(5), n=5, responds_to=m.move_id, other_thread=tid("car")) for m in (OPEN, ASK, ANSWER)]
    assert len({r.move_id for r in rows}) == 3 and len({r.fix_id for r in rows}) == 1


def test_a_part_that_belongs_to_no_thread_can_be_saved():
    cut = fix("cut", "dog", at(9), n=1, responds_to=ASK.move_id, right_place="none")
    looked = fix("stands", None, at(9), "t3", n=2, side="orion", right_place="none")
    state = fold([OPEN, ASK, cut, looked], at(10))
    assert state[tid("dog")].owed == () and state[tid("dog")].stood == 0 and list(state) == [tid("dog")]
    for wrong in (lambda: fix("cut", None, at(9), responds_to=ASK.move_id, right_place="none"), lambda: fix("stands", None, at(9)),
                  lambda: move("adds", None, at(9)), lambda: fix("stands", None, at(9), right_place="none", made_by="night")):
        with pytest.raises(ValidationError, match="no thread"):
            wrong()


@pytest.mark.parametrize("said, why", [
    (dict(right_place=None), "unsure is allowed"),
    (dict(right_place="thread"), "other thread"),
    (dict(right_place="none", other_thread=tid("x")), "other thread"),
    (dict(right_place="new", because=" "), "reason"),
    (dict(right_place="new", made_in_turn=None), "the turn it was made in"),
    (dict(right_place="new", fix_id=None), "id of its command"),
])
def test_a_cut_that_says_too_little_is_refused(said, why):
    with pytest.raises(ValidationError, match=why):
        fix("cut", "dog", at(9), responds_to=ASK.move_id, **said)


def test_a_fix_keeps_what_led_to_it():
    doubt = move("doubts", "dog", at(12), "t9", "No, that came later.")
    cut = fix("cut", "dog", at(13), responds_to=ASK.move_id, prompted_by=doubt.move_id, read_turns=["t3", "t9"], by_model="local")
    assert ThreadMoveV1.model_validate_json(cut.model_dump_json()) == cut


def test_a_result_that_code_found_never_closes():
    with pytest.raises(ValidationError, match="never closes"):
        move("happens", "fix", at(9), None, None, None, source_ref="pr:1234", closes=True, made_by="code")


def test_the_records_are_registered():
    from orion.schemas.registry import resolve

    for name in ("ChatThreadV1", "ThreadMoveV1", "ThreadTellingV1", "ThreadKeepV1", "ThreadNightV1"):
        assert resolve(name).__name__ == name


@pytest.mark.parametrize("when, turn", [(at(14), "t10"), (at(12.9), "t9")])      # later, or in the reply of the turn in which they stood by it
def test_what_orion_owes_after_standing_by_a_memory_is_paid_when_the_keeper_sees_them_tell_her(when, turn):
    """Nothing could close it: the keeper lists only what has words (Orion's review of PR #6037, question 6)."""
    doubt = move("doubts", "dog", at(12), "t8", "No, it was the other leg")
    stands = fix("stands", "dog", at(13), "t0", made_in_turn="t9")
    owed = one([OPEN, doubt, stands], at(13.5))
    [(label, ask)] = ask_labels([owed]).items()
    assert (ask.move_id, ask.by, ask.quote) == (stands.move_id, "orion", "No, it was the other leg")
    [view] = ask_view({label: ask}, {tid("dog"): "t1"})
    assert view["who"] == "Juniper" and view["owed"] == ", Orion owes the answer"
    talk = move("adds", "dog", when, turn, "Did you book the vet?", "orion")
    assert [o.kind for o in one([OPEN, doubt, stands, talk], at(15)).owed] == ["stands"]      # other talk is not telling her
    got = check_moves([{"about": "which leg", "half": "orion", "quote": "it was the back left one", "thread": "t1", "kind": "answers", "answers": label}],
                      Turn(turn, "hm", "I looked, and it was the back left one.", when), {"t1": tid("dog")}, {label: ask})
    state = one([OPEN, doubt, stands, *got.kept], at(15))
    assert state.owed == () and (state.stood, state.doubted) == (1, 1)      # that they stood is still counted


@pytest.mark.parametrize("kind, words", [("decides", "okay then"), ("answers", "okay then"), ("asks", "Which leg is it then?")])
def test_nothing_that_juniper_says_pays_or_swallows_what_orion_has_to_tell_her(kind, words):
    doubt, stands = move("doubts", "dog", at(12), "t8", "No, it was the other leg"), fix("stands", "dog", at(13), "t0")
    asks = ask_labels([one([OPEN, doubt, stands], at(13.5))])
    item = {"about": "x", "half": "juniper", "quote": words, "thread": "t1", "kind": kind, "answers": "q1", **({"owed_by": "orion"} if kind == "asks" else {})}
    got = check_moves([item], Turn("t10", words, "Hm.", at(14)), {"t1": tid("dog")}, asks)
    state = one([OPEN, doubt, stands, *got.kept], at(15))
    assert [o.kind for o in state.owed] == (["stands", "asks"] if kind == "asks" else ["stands"]) and got.kept
