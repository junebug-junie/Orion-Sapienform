"""What a rival of wonders test 2 is asked, and what it may never be shown. All words here are invented."""
from __future__ import annotations

import pytest

from orion.curiosity import wonder as w
from orion.curiosity import wonder_rival as wr
from orion.curiosity.wonder_tension import collect_tensions

LENGTHS = {"holds": 12, "because": 4, "so": 9}
REPLY = "HOLD: I keep what I said.\nBECAUSE: a road.\nSO: I would write it down."


def test_the_bare_rival_gets_the_question_and_nothing_else():
    prompt = wr.rival_prompt("bare", question="What is a river?", lengths=LENGTHS, material=["2026-01-01: a road"])
    assert prompt.startswith("What is a river?") and "road" not in prompt and "Orion" not in prompt and "Juniper" not in prompt


def test_the_notes_rival_gets_the_material_and_never_goes_without():
    prompt = wr.rival_prompt("notes", question="What is a river?", lengths=LENGTHS, material=["2026-01-01: a road"])
    assert "- 2026-01-01: a road" in prompt and "What is a river?" in prompt
    with pytest.raises(ValueError):
        wr.rival_prompt("notes", question="What is a river?", lengths=LENGTHS)


def test_a_rival_has_the_shape_and_about_the_length_of_the_position():
    prompt = wr.rival_prompt("bare", question="Q", lengths={"holds": 12, "because": 0, "so": 9})
    assert "BECAUSE" not in prompt
    assert "(about 20 words)" in prompt.split("HOLD:")[1].splitlines()[0] and "(about 10 words)" in prompt.split("SO:")[1]
    assert wr.read_rival(REPLY, lengths=LENGTHS) == {"holds": "I keep what I said.", "because": "a road.", "so": "I would write it down."}
    assert wr.read_rival(REPLY, lengths={"holds": 5, "because": 0, "so": 5})["because"] is None


@pytest.mark.parametrize("reply", ["", "NOT YET: hard.", "HOLD: only this.", "No.", "HOLD: a\nBECAUSE: b"])
def test_a_reply_with_a_part_missing_is_no_rival(reply):
    with pytest.raises(w.UnclearReply):
        wr.read_rival(reply, lengths=LENGTHS)


def test_what_a_sitting_offered_is_told_without_what_orion_made_of_it():
    [against] = collect_tensions(against_choices=[{"thread_id": "t", "choice_words": "You picked the hill.", "day": "2026-01-02"}])
    lines = wr.offered_lines([
        {"tension": against.words, "day": against.day, "tension_kind": against.kind},
        {"tension": "You have been trying this since 2026-01-01, and little you chose has touched it.", "tension_kind": "quiet_due"},
        {"tension": "Juniper answered your question: yes", "tension_kind": "juniper_answer"},
        {"tension": "An older memory: rain", "day": "2026-01-03", "tension_kind": "far_memory"},
        {"thread_id": "t", "words": "a closing sitting offers no moment"},
    ])
    assert lines == ["2026-01-02: A real choice: You picked the hill.", "2026-01-03: An older memory: rain"]


def test_the_oldest_lines_go_first_when_there_is_too_much(monkeypatch):
    monkeypatch.setattr(wr, "MATERIAL_MAX", 10)
    assert wr.newest_that_fit(["aaaa", "bbbb", "cccc", "bbbb", ""]) == ["bbbb", "cccc"]
