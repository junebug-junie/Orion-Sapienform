"""What the dig calls to cut a cause, look again and say what changed. The rows go through the same record the keeper saves."""

from __future__ import annotations

from uuid import uuid4

import pytest

from orion.memory.threads.checks import cut_pairs
from orion.memory.threads.fixes import FixRefused, again, changed, cut_cause
from orion.memory.threads.fold import fold
from orion.memory.threads.retell import due, what_changed
from orion.memory.threads.tests.helpers import at, fix, move, thread, tid

HEAT, LATE = move("opens", "bread", at(0), "a", "the oven ran hot"), move("adds", "bread", at(1), "b", "the bread was late")
OTHER = move("opens", "dog", at(1), "c", "the dog limps")
THREADS = [thread("bread"), thread("dog")]
NOTE = move("asks", "bread", at(3), None, None, None, owed_by="orion", source_ref="telling:2", made_by="night")


def how(when=at(5), **more):
    return {"fix_id": uuid4(), "made_in_turn": "turn-9", "now": when, **more}


def state(moves, name="bread", when=at(9)):
    return fold(moves, when, THREADS)[tid(name)]


def test_a_cut_cause_is_one_row_that_the_night_acts_on_and_the_same_command_twice_is_one_row():
    doubt = move("doubts", "bread", at(2), "b", "was it?", responds_to=HEAT.move_id)
    args = ([HEAT, LATE, doubt], THREADS, tid("bread"), HEAT.move_id, LATE.move_id, "They were on different days.")
    one = how(read_turns=["a", "b"])
    [row] = cut_cause(*args, **one).moves
    assert (row.kind, row.made_by, row.because, row.prompted_by, row.read_turns) == ("cut_cause", "orion", "They were on different days.", doubt.move_id, ["a", "b"])
    assert cut_cause(*args, **one).moves[0].move_id == row.move_id
    moves = [HEAT, LATE, row]
    assert len(cut_pairs(moves)) == 1 and not state(moves).in_doubt
    assert [d.why_now for d in due(fold(moves, at(9)), moves, {}, at(-9), at(15)) if d.thread_id == tid("bread")] == ["first"]
    for a, b in ((HEAT, LATE), (LATE, HEAT)):
        with pytest.raises(FixRefused, match="cut already"):
            cut_cause(moves, THREADS, tid("bread"), a.move_id, b.move_id, "again", **how())


@pytest.mark.parametrize("one, other, words, why", [
    (HEAT, HEAT, "x", "two different"), (HEAT, OTHER, "x", "in this thread"), (HEAT, LATE, "  ", "your words")])
def test_a_cut_cause_that_can_not_stand_is_refused_with_a_reason(one, other, words, why):
    with pytest.raises(FixRefused, match=why):
        cut_cause([HEAT, LATE, OTHER], THREADS, tid("bread"), one.move_id, other.move_id, words, **how())


def test_again_asks_for_a_new_telling_and_does_not_open_what_orion_let_go():
    [row] = again([HEAT], THREADS, tid("bread"), "I want to see it whole.", **how(at(days=9))).moves
    now = state([HEAT, row], when=at(days=9))
    assert (row.kind, now.came_back, now.standing) == ("again", 1, "open")
    gone = fix("let_go", "bread", at(2), None, n=3, source_ref="x")
    with pytest.raises(FixRefused, match="let this one go"):
        again([HEAT, gone], THREADS, tid("bread"), "x", **how())
    with pytest.raises(FixRefused, match="no such thread"):
        again([HEAT], THREADS, tid("nothing"), "x", **how())


def test_changed_pays_the_note_in_orions_own_words_and_only_when_there_is_one():
    words = "I had the days mixed up."
    [row] = changed([HEAT, NOTE], THREADS, tid("bread"), words, **how()).moves
    got = what_changed(state([HEAT, NOTE, row]))
    assert (row.because, row.source_ref, row.responds_to) == (words, "telling:2", NOTE.move_id) and (got.text, got.not_written) == (words, False)
    assert state([HEAT, NOTE, row]).last_touched == state([HEAT, NOTE]).last_touched      # writing it is not coming back to it
    for moves in ([HEAT], [HEAT, NOTE, row]):
        with pytest.raises(FixRefused, match="not told again"):
            changed(moves, THREADS, tid("bread"), words, **how())


def test_a_thread_is_found_by_the_name_it_had_before_it_was_joined():
    join = fix("join", "dog", at(4), "c", n=8, other_thread=tid("bread"))
    [row] = again([HEAT, OTHER, join], THREADS, tid("dog"), "x", **how()).moves
    assert row.thread_id == tid("bread")
