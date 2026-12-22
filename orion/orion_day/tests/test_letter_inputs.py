"""What Orion did about concerns they took on, in the letter turn's message (orion_letter_input)."""

from __future__ import annotations

from datetime import datetime, timezone

from orion.orion_day.letter_turn import (
    CITE_LETTER_INPUTS, LETTER_INPUT_CHARS, LETTER_INPUTS_HEADING, build_letter_prompt,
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
    assert "x" * LETTER_INPUT_CHARS in prompt and "x" * (LETTER_INPUT_CHARS + 1) not in prompt
    assert "cut here: the reply was longer" in prompt
