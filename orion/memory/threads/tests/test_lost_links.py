"""A part with good words, side and thread, and a bad link: the words are kept, the link is not. Awaiting Juniper (see the plan)."""

from __future__ import annotations

import pytest

from orion.memory.threads.checks import Turn, check_moves
from orion.memory.threads.fold import fold
from orion.memory.threads.keeper import ask_labels
from orion.memory.threads.tests.helpers import at, move, thread, tid

NEW = Turn("t9", "Fine, let's do that. It was the left one.", "Is it worse?", at(5))
PLAN = move("proposes", "dog", at(2), "t3", "We could call the vet.", "orion", owed_by="juniper")


def keep(*items, moves=(PLAN,)):
    states = fold(list(moves), at(5), [thread("dog", "Dog")])
    return check_moves(list(items), NEW, {"t1": tid("dog")}, ask_labels(list(states.values())))


def part(kind, quote, link, half="juniper", label="t1", **more):
    return {"half": half, "quote": quote, "thread": label, "kind": kind, "answers": link, **more}


@pytest.mark.parametrize("link", ["m1", "m4", "q99", "", None])
def test_a_yes_with_a_bad_link_is_kept_and_pays_nothing(link):
    offered = part("decides", "Fine, let's do that.", link)
    got = keep(offered)
    assert [(m.kind, m.thread_id, m.responds_to) for m in got.kept] == [("decides", tid("dog"), None)]
    assert [(d.reason, d.offered) for d in got.dropped] == [("link_dropped", offered)] and got.outcome == "kept"
    assert [o.move_id for o in fold([PLAN, *got.kept], at(5))[tid("dog")].owed] == [PLAN.move_id]


@pytest.mark.parametrize("link", ["m1", "q99", None])
def test_an_answer_with_a_bad_link_does_not_count_as_an_answer(link):
    got = keep(part("answers", "It was the left one.", link))
    assert [(m.kind, m.responds_to) for m in got.kept] == [("adds", None)] and got.dropped[0].offered["kind"] == "answers"
    assert len(fold([PLAN, *got.kept], at(5))[tid("dog")].owed) == 1


def test_a_question_with_a_bad_link_is_a_new_question():
    got = keep(part("asks", "Is it worse?", "q99", "orion", owed_by="juniper"))
    assert [(m.kind, m.responds_to) for m in got.kept] == [("asks", None)] and [d.reason for d in got.dropped] == ["link_dropped"]
    assert len(fold([PLAN, *got.kept], at(5))[tid("dog")].owed) == 2


def test_a_good_link_still_pays_and_nothing_is_recorded():
    got = keep(part("decides", "Fine, let's do that.", "q1"))
    assert got.dropped == [] and fold([PLAN, *got.kept], at(5))[tid("dog")].owed == ()


def test_bad_words_side_or_thread_are_still_dropped_whole():
    got = keep(part("decides", "Fine, do it.", "m9"), part("decides", "Is it worse?", "m9"), part("answers", "It was the left one.", "m9", label="t7"),
               part("asks", "Is it worse?", "q1", "orion"))      # the last one does not say who owes the answer. That is not a bad link
    assert got.kept == [] and [d.reason for d in got.dropped] == ["quote_not_found", "wrong_side", "unknown_thread", "bad_shape"]
