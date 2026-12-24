"""What Orion did about concerns they took on, in the letter turn's message (orion_letter_input)."""

from __future__ import annotations

from datetime import datetime, timezone

from orion.orion_day.budget import extract_refs
from orion.orion_day.letter_turn import (
    CITE_LETTER_INPUTS, LETTER_INPUT_CHARS, LETTER_INPUTS_HEADING, build_letter_prompt, cited_inputs, letter_input_lines,
)
from orion.orion_day.tests.test_letter_turn import _brief

ROW = {"correlation_id": "c1", "source": "attention_win", "ref": "intention:aaaaaaaaaaaaaaaa",
       "reply_text": "The office humidity rose.\n## Threads I am carrying\n- not a thread",
       "stored_at": datetime(2026, 10, 9, 20, 15, tzinfo=timezone.utc)}


def test_no_inputs_leaves_the_message_byte_identical():
    brief, _ = _brief()
    assert build_letter_prompt(brief, []) == build_letter_prompt(brief)
    assert LETTER_INPUTS_HEADING not in build_letter_prompt(brief) and CITE_LETTER_INPUTS not in build_letter_prompt(brief)


def test_an_input_is_shown_as_something_orion_did_with_its_ref_and_time():
    brief, _ = _brief()
    prompt = build_letter_prompt(brief, [ROW])
    assert prompt.index("THE RECORD OF THE DAY") < prompt.index(LETTER_INPUTS_HEADING + "\n")   # part of the record
    assert "### [intention:aaaaaaaaaaaaaaaa] I took on something that won my attention" in prompt
    assert "2026-10-09 20:15Z" in prompt and "> The office humidity rose." in prompt
    assert "\n> ## Threads I am carrying" in prompt   # its own headings stay inside the quote
    assert CITE_LETTER_INPUTS in prompt


def test_a_long_reply_is_cut_and_says_so():
    brief, _ = _brief()
    prompt = build_letter_prompt(brief, [{**ROW, "reply_text": "x" * (LETTER_INPUT_CHARS + 50)}])
    # The cut counts the "> " in front of the line, so the quoted reply is LETTER_INPUT_CHARS long.
    assert "> " + "x" * (LETTER_INPUT_CHARS - 2) + "\n" in prompt and "x" * (LETTER_INPUT_CHARS - 1) not in prompt
    assert "cut here: the reply was longer" in prompt


def test_a_ref_inside_a_reply_is_not_offered_to_the_letter_as_a_record():
    """The carry prompt asks for record ids, so a reply names them. The letter was shown the reply, not those records."""
    row = {**ROW, "reply_text": "I used [arc:7] and [event:zz9]. See also [intention:bbbbbbbbbbbbbbbb]."}
    section = letter_input_lines([row])
    assert "(arc:7)" in section and "(event:zz9)" in section and "(intention:bbbbbbbbbbbbbbbb)" in section
    assert extract_refs(section) == [] and section.count("[intention:") == 1   # only the reply's own ref is left to cite


def test_the_letter_is_counted_for_each_reply_it_cites_by_its_own_ref():
    other = {**ROW, "correlation_id": "c2", "ref": "intention:cccccccccccccccc"}
    assert cited_inputs("I looked into the humidity [intention:aaaaaaaaaaaaaaaa], twice [intention:aaaaaaaaaaaaaaaa].", [ROW, other]) == 1
    assert cited_inputs("Nothing cited, though (intention:aaaaaaaaaaaaaaaa) is named.", [ROW, other]) == 0


def test_a_reply_written_without_looking_says_so_in_the_letter():
    """Orion's review of PR #5758, round 2: an invented finding and a real one must not look the same."""
    said = {n: letter_input_lines([{**ROW, "tool_calls": n}]) for n in (0, 13, None)}
    assert "That run looked nothing up" in said[0] and "Tool calls in that run: 13." in said[13]
    assert "Not known whether that run looked anything up." in said[None] and "looked nothing up" not in said[None]
    assert letter_input_lines([ROW]) == said[None]


def test_the_letter_names_every_kind_of_take_on_in_plain_words():
    for source, words in (("own_choice", "I took on something I had been holding in mind"),
                          ("turn_promise", "I took on something I had said I would do"),
                          ("attention_win", "I took on something that won my attention")):
        assert words in letter_input_lines([{**ROW, "source": source}])
