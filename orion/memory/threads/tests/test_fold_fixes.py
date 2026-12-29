"""What a correction does to the threads: cut and place, split, take back, stand by, and the state as it was."""

from __future__ import annotations

import random
from uuid import uuid5

import pytest

from orion.memory.threads.fold import fold, latest_doubt
from orion.memory.threads.tests.helpers import NS, at, fix, move, thread, tid

OPEN = move("opens", "dog", at(1), "t3", "The dog's been limping.")
ASK = move("asks", "dog", at(1), "t3", "Which leg?", "orion", owed_by="juniper")
ANSWER = move("answers", "dog", at(6), "t7", "ok so back left", responds_to=ASK.move_id)
VET = move("opens", "vet", at(3), "t5", "The vet can see them at 6.")
CAR = move("adds", "dog", at(4), "t6", "The car needs tyres.")
TOW = move("adds", "dog", at(4), "t6", "And a tow bar.")
DOUBT = move("doubts", "dog", at(8), "t8", "No, that came later.")


def quotes(state):
    return [m.quote for m in state.moves if m.quote]


def cut_to(gone, to, when, n, right_place="thread", **more):
    """The two rows of ``cut --to``: out of one thread, and the same words into another."""
    f = uuid5(NS, f"fix-{n}")
    kind = "asks" if gone.kind == "asks" else "adds"
    copy = move(kind, to, gone.said_at, gone.turn_id, gone.quote, gone.side, owed_by=gone.owed_by, made_by="orion", fix_id=f, because="I looked",
                made_in_turn="orion-turn", **more)
    return [fix("cut", "dog", when, n=n, responds_to=gone.move_id, right_place=right_place, other_thread=tid(to)), copy]


def test_a_cut_part_is_gone_from_one_thread_and_there_in_the_other():
    states = fold([OPEN, VET, CAR, *cut_to(CAR, "vet", at(9), 1)], at(10))
    assert CAR.quote not in quotes(states[tid("dog")]) and CAR.quote in quotes(states[tid("vet")])


def test_an_answer_follows_its_question_to_the_other_thread_and_still_pays_it():
    states = fold([OPEN, ASK, ANSWER, VET, *cut_to(ASK, "vet", at(9), 1)], at(10))
    assert states[tid("vet")].owed == () and states[tid("dog")].owed == ()
    assert "ok so back left" in quotes(states[tid("vet")]) and "ok so back left" not in quotes(states[tid("dog")])
    unpaid = fold([OPEN, ASK, VET, *cut_to(ASK, "vet", at(9), 1)], at(10))
    assert [o.quote for o in unpaid[tid("vet")].owed] == ["Which leg?"] and unpaid[tid("dog")].owed == ()


def test_an_answer_given_after_the_question_was_moved_pays_it_too():
    late = ANSWER.model_copy(update={"said_at": at(11), "created_at": at(11)})
    assert fold([OPEN, ASK, VET, *cut_to(ASK, "vet", at(9), 1), late], at(12))[tid("vet")].owed == ()


def test_a_question_moved_twice_is_followed_twice():
    first = cut_to(ASK, "vet", at(9), 1)
    f = uuid5(NS, "fix-2")
    second = [fix("cut", "vet", at(10), n=2, responds_to=first[1].move_id, right_place="new", other_thread=tid("legs")),
              move("asks", "legs", ASK.said_at, "t3", "Which leg?", "orion", owed_by="juniper", made_by="orion", fix_id=f, because="again", made_in_turn="o2")]
    states = fold([OPEN, ASK, ANSWER, VET, *first, *second], at(11))
    assert states[tid("legs")].owed == () and "ok so back left" in quotes(states[tid("legs")]) and quotes(states[tid("vet")]) == [VET.quote]


def test_taking_back_the_first_of_two_moves_leaves_the_words_in_one_place():
    first = cut_to(CAR, "vet", at(9), 1)
    second = [fix("cut", "vet", at(10), n=2, responds_to=first[1].move_id, right_place="new", other_thread=tid("car")),
              move("opens", "car", CAR.said_at, "t6", CAR.quote, made_by="orion", fix_id=uuid5(NS, "fix-2"), because="again", made_in_turn="o2")]
    undo = fix("cut", "dog", at(11), n=3, responds_to=first[0].move_id)
    redo = fix("cut", "dog", at(12), n=4, responds_to=undo.move_id)

    def where(*more):
        return {name for name in ("dog", "vet", "car") if (s := fold([OPEN, VET, CAR, *first, *second, *more], at(13)).get(tid(name))) and CAR.quote in quotes(s)}

    assert where() == {"car"} and where(undo) == {"dog"} and where(undo, redo) == {"car"}
    assert where(fix("cut", "car", at(11), n=5, responds_to=second[0].move_id)) == {"vet"}


def split(n=5, when=at(9)):
    return [fix("split", "dog", when, n=n, responds_to=m.move_id, other_thread=tid("car"), right_place="new") for m in (CAR, TOW, ASK)]


def test_a_split_of_three_is_one_new_thread_and_taking_back_one_row_restores_all_three():
    rows = split()
    states = fold([OPEN, ASK, ANSWER, CAR, TOW, *rows], at(10), [thread("car", "The car")])
    assert set(quotes(states[tid("car")])) >= {CAR.quote, TOW.quote, ASK.quote} and states[tid("car")].title == "The car"
    assert states[tid("car")].owed == () and states[tid("dog")].owed == ()      # the answer went with its question
    for row in rows:
        back = fix("cut", "dog", at(11), n=6, responds_to=row.move_id)
        assert fold([OPEN, ASK, ANSWER, CAR, TOW, *rows, back], at(12)).keys() == {tid("dog")}


def test_an_answer_split_away_from_its_question_still_pays_it():
    away = fix("split", "dog", at(9), n=5, responds_to=ANSWER.move_id, other_thread=tid("car"), right_place="new")
    more = move("adds", "car", at(4), "t6", "The car again.")
    assert fold([OPEN, ASK, ANSWER, more, away], at(10))[tid("dog")].owed == ()


def test_a_fix_taken_back_twice_applies_again():
    cut = cut_to(CAR, "vet", at(9), 1)
    undo = fix("cut", "dog", at(10), n=2, responds_to=cut[0].move_id)
    redo = fix("cut", "dog", at(11), n=3, responds_to=undo.move_id)
    base = [OPEN, VET, CAR, *cut]
    assert CAR.quote in quotes(fold([*base, undo], at(12))[tid("dog")]) and CAR.quote not in quotes(fold([*base, undo], at(12))[tid("vet")])
    assert CAR.quote not in quotes(fold([*base, undo, redo], at(12))[tid("dog")]) and CAR.quote in quotes(fold([*base, undo, redo], at(12))[tid("vet")])


def test_stands_on_a_move_and_stands_on_a_thread():
    about = move("doubts", "dog", at(7), "t7", "ok so back left", made_by="night", responds_to=ANSWER.move_id)
    base = [OPEN, ASK, ANSWER, CAR, about, DOUBT]
    on_move = fold([*base, fix("stands", "dog", at(9), n=1, responds_to=CAR.move_id)], at(10))[tid("dog")]
    assert on_move.in_doubt and len(on_move.doubts) == 2 and on_move.owed == ()
    whole = fold([*base, fix("stands", "dog", at(9), n=1)], at(10))[tid("dog")]
    assert not whole.in_doubt and [(o.kind, o.by) for o in whole.owed] == [("stands", "orion")]


def test_a_doubt_that_is_saved_after_the_fix_of_it_does_not_come_back():
    """She doubts and Orion fixes it in the same reply. The keeper reads her message only after that."""
    fixed = fix("cut", "dog", at(8.1), n=1, responds_to=CAR.move_id, seq=1)
    assert not fold([OPEN, CAR, fixed, DOUBT.model_copy(update={"seq": 2})], at(9))[tid("dog")].in_doubt


def test_adding_what_was_missed_is_a_fix_but_a_copy_from_elsewhere_is_not():
    f = uuid5(NS, "fix-4")
    placed = move("adds", "dog", at(8), "t8", "He won't eat.", made_by="orion", fix_id=f, because="missed", made_in_turn="o")
    assert not fold([OPEN, DOUBT.model_copy(update={"said_at": at(7)}), placed], at(9))[tid("dog")].in_doubt
    doubted_vet = move("doubts", "vet", at(3), "t5", "No, at 7.")
    assert fold([OPEN, VET, CAR, doubted_vet, *cut_to(CAR, "vet", at(9), 1)], at(10))[tid("vet")].in_doubt


def test_the_newest_doubt_not_answered_yet():
    about = move("doubts", "dog", at(9), "t7", "ok so back left", made_by="night", responds_to=ANSWER.move_id)
    base = [OPEN, ASK, ANSWER, DOUBT, about]
    assert latest_doubt(base, tid("dog")) == about.move_id and latest_doubt(base, tid("dog"), ANSWER.move_id) == about.move_id
    assert latest_doubt(base, tid("dog"), OPEN.move_id) == DOUBT.move_id      # hers is about the whole thread
    assert latest_doubt([*base, fix("stands", "dog", at(10), n=1)], tid("dog")) is None
    assert latest_doubt(base, tid("vet")) is None and latest_doubt([], tid("dog")) is None


def test_the_state_as_it_was_before_a_late_turn_and_a_join():
    first = [m.model_copy(update={"seq": n}) for n, m in enumerate((OPEN, ASK, VET), start=1)]
    late = move("adds", "dog", at(2), "t4", "He won't put weight on it.", seq=4)
    join = fix("join", "vet", at(9), n=1, other_thread=tid("dog"), seq=5)
    assert fold([*first, late, join], at(10), through_seq=3) == fold(first, at(10))
    assert set(fold([*first, late, join], at(10), through_seq=5)) == {tid("dog")}
    assert fold([OPEN], at(10), through_seq=3) == {}      # not saved yet, so not seen


@pytest.mark.parametrize("seed", range(10))
def test_the_order_the_rows_come_in_changes_nothing(seed):
    cut = cut_to(ASK, "vet", at(9), 1)
    moves = [OPEN, ASK, ANSWER, VET, CAR, TOW, DOUBT, *cut, *split(n=7, when=at(9.5))[:2], fix("cut", "dog", at(10), n=2, responds_to=cut[0].move_id),
             fix("join", "vet", at(11), n=3, other_thread=tid("dog"))]
    moves = [m.model_copy(update={"seq": n}) for n, m in enumerate(moves, start=1)]
    want = fold(moves, at(12))
    random.Random(seed).shuffle(moves)
    assert fold(moves, at(12)) == want
