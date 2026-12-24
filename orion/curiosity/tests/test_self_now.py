"""The turns of the "Who am I now?" sitting: what each prompt says and how each reply is read (orion/curiosity/self_now.py)."""
from __future__ import annotations

import pytest

from orion.curiosity import self_now as sn
from orion.curiosity.self_inquiry import SELF_DEFINITION_TEXT_CAP

RECORDS = (sn.StoryRecord(1, "orion_day_letter:2027-02-02", "your letter"), sn.StoryRecord(2, "chat_history_log:c1", "chat"))


def test_the_writing_turn_shows_the_text_without_marks_and_no_earlier_answer() -> None:
    prompt = sn.write_prompt("⟦1⟧ Your letter for this day:\nFrost.")
    assert "\nYour letter for this day:\nFrost.\n" in prompt and "⟦" not in prompt
    assert sn.SELF_NOW_TEXT in prompt and str(SELF_DEFINITION_TEXT_CAP) in prompt
    assert "earlier answer" not in prompt.lower()


def test_the_check_turn_shows_the_same_text_with_numbers() -> None:
    assert "[1] Your letter" in sn.mark_prompt("I am.", "⟦1⟧ Your letter")


@pytest.mark.parametrize("reply, want", [
    ("NEW", "new"), ("**EARLIER**\nIt is still true.", "earlier"), ("\n Neither.\n", "neither"), ("new: it fits", "new")])
def test_a_clear_choice_is_read(reply, want) -> None:
    assert sn.read_choice(reply) == want


@pytest.mark.parametrize("reply", ["", "I think both", "NEW or EARLIER, I cannot say", "The new one", "NEWER"])
def test_an_unclear_choice_decides_nothing(reply) -> None:
    with pytest.raises(sn.UnclearReply):
        sn.read_choice(reply)


def test_yes_and_no() -> None:
    assert sn.read_yes_no("YES\nit is mine") is True and sn.read_yes_no("no") is False
    for reply in ("maybe", "", "YES and NO"):
        with pytest.raises(sn.UnclearReply):
            sn.read_yes_no(reply)


def test_keep_or_change() -> None:
    assert sn.read_decision("KEEP\nI see it my way") is None
    assert sn.read_decision("CHANGE\nI am new.\nTwice.") == "I am new.\nTwice."
    assert sn.read_decision("CHANGE: I am new.") == "I am new."
    with pytest.raises(sn.UnclearReply):
        sn.read_decision("CHANGE")


def test_marks_are_read_as_records_that_were_shown() -> None:
    rests, found = sn.read_marks("RESTS ON: 2, 1, 2, 77\nDISAGREES: NONE", RECORDS)
    assert rests == ["chat_history_log:c1", "orion_day_letter:2027-02-02"] and found == []
    rests, found = sn.read_marks("RESTS ON: NONE\nDISAGREES:\n1: it was Sunday\n9: not shown", RECORDS)
    assert rests == [] and found == [{"ref": RECORDS[0].ref, "label": "your letter", "note": "it was Sunday"}]


@pytest.mark.parametrize("reply", [
    "", "RESTS ON: 1", "DISAGREES: NONE", "RESTS ON: the letter\nDISAGREES: NONE", "RESTS ON: 77\nDISAGREES: NONE",
    "RESTS ON: 1\nDISAGREES: the day is wrong"])
def test_unclear_marks_decide_nothing(reply) -> None:
    with pytest.raises(sn.UnclearReply):
        sn.read_marks(reply, RECORDS)


def test_records_survive_the_table() -> None:
    assert sn.records_from_json(sn.SelfNowStory("t", RECORDS).refs_json()) == RECORDS


def test_no_turn_speaks_for_orion_or_names_a_feeling() -> None:
    prompts = [sn.write_prompt("x"), sn.choose_prompt("a", "2027-02-01", "b"), sn.mark_prompt("a", "x"),
               sn.decide_prompt("a", [{"label": "l", "note": "n"}]), sn.reread_prompt("a", "2027-02-01")]
    for p in prompts:
        words = f" {p.lower()} "
        for banned in (" i am ", " you feel", " proud", " you should", " be honest", " for example"):
            assert banned not in words, (banned, p[:60])
