"""Orion's guess, the stranger's prompt, and what a later run is shown (design of 2026-12-29). Every example is made up."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.curiosity.ask_juniper import (
    PICKS, answers_section, ask_cypher, clean_guess, parse_ask, parse_took, stranger_prompt, took_cypher,
)
from orion.curiosity.focus import FocusRow
from orion.curiosity.kickoff_prompt import build_kickoff_prompt
from orion.curiosity.study_material import StudyMaterial
from orion.curiosity.worldview import WorldviewSnapshot

NOW = datetime(2026, 12, 29, 15, 0, tzinfo=timezone.utc)
RUN = "a1b2c3d4e5f6"
FOCUS = FocusRow(focus_id="f1", question="Which kettle?", why="I only have the picture", origin="self", status="taken",
                 created_at=NOW - timedelta(hours=2), expires_at=NOW + timedelta(hours=40), offered_at=NOW, offered_run_id=RUN,
                 chat_correlation_id="reverie:q1")


def _prompt(focus=None, **kw):
    return build_kickoff_prompt(StudyMaterial(generated_at=NOW), view=WorldviewSnapshot(), run_id=RUN, focus=focus, **kw)


def test_the_stranger_is_told_the_cards_words_and_nothing_else():
    """Acceptance check 2, word for word. A new word here is a change to the experiment."""
    assert stranger_prompt("Which kettle do you reach for?", "I only have the picture.", "Two kettles on one shelf.") == (
        "Someone is about to answer the card below. Guess what they will say.\n"
        "\n"
        "Question: Which kettle do you reach for?\n"
        "Why it is asked: I only have the picture.\n"
        "What was already found: Two kettles on one shelf.\n"
        "\n"
        'Write one sentence of at most 25 words that starts with "You\'ll say". Write nothing else.'
    )
    assert "Why" not in stranger_prompt("Which kettle?") and "found" not in stranger_prompt("Which kettle?")


@pytest.mark.parametrize("raw, kept", [
    ("You'll say the tin one, because it rattles.", "You'll say the tin one, because it rattles."),
    (' "You’ll say  the tin\none." ', "You’ll say the tin one."),
    ("you'll say yes", "you'll say yes"),
    ("I think she will say the tin one.", ""),
    ("You'll say", ""),
    ("You'll say " + "very " * 22 + "much", "You'll say " + "very " * 22 + "much"),
    ("You'll say " + "very " * 23 + "much", ""),
    ("", ""), (None, ""),
])
def test_one_form_for_both_guesses(raw, kept):
    assert clean_guess(raw) == kept


def test_only_a_run_that_can_ask_can_guess_and_it_is_told_where_not_to():
    text = " ".join(_prompt(FOCUS, ask_juniper_enabled=True, juniper_guess_enabled=True).split())
    assert "t.ask_guess = " in text and "GUESSING HER ANSWER" in text
    assert "Do not guess about her health or about people close to her" in text
    assert "No guess is fine" in text
    assert "Until she has answered and tapped, keep the guess in those three fields only" in text
    assert all(w in text for w in ("not in hop notes", "not in your findings", "not in your closing text"))
    assert "orion_scope.juniper_guess marks" in text and "sealed = true" in text
    for other in (_prompt(FOCUS, ask_juniper_enabled=True), _prompt(None, ask_juniper_enabled=True, juniper_guess_enabled=True),
                  _prompt(FOCUS, juniper_guess_enabled=True)):
        assert "ask_guess" not in other


def test_the_node_as_shown_guesses_nothing_when_copied_unchanged():
    ask = parse_ask({"ask_juniper": "", "ask_guess": "", "ask_guess_because": "", "ask_guess_rests_on": ""})
    assert (ask.guess, ask.because, ask.rests_on) == ("", "", "")
    assert "t.ask_guess AS ask_guess" in ask_cypher(RUN)
    assert parse_took({"ask_took": "", "ask_took_id": ""}) is None


def _answered(**kw):
    return {"ask_id": "c1", "question": "Which kettle?", "status": "answered", "answer": "The tin one.", **kw}


def test_a_later_run_is_shown_the_guess_the_tap_and_the_correction():
    text = "\n".join(answers_section([_answered(guess="You'll say the blue one.", because="It is on the shelf.", pick="stranger",
                                                correction="It is not about the shelf.\n\nIt is the NOISE.", took="A made-up line.")]))
    for words in ("You'll say the blue one.", "It is on the shelf.", PICKS["stranger"], "It is the NOISE.", "A made-up line."):
        assert words in text
    # No second guess, whether or not a reason was kept (Hub stopped, or guessing was off): never "she has not said yet".
    alone = "\n".join(answers_section([_answered(guess="You'll say x y.")]))
    assert "no second guess" in alone and "has not said yet" not in alone
    waits = "\n".join(answers_section([_answered(guess=None, guess_waits=True)]))
    assert "has not said yet" in waits and "no second guess" not in waits
    assert "guess" not in "\n".join(answers_section([_answered()]))


def test_only_a_run_shown_an_answer_may_write_what_it_took():
    shown = _prompt(juniper_answers=[_answered()], juniper_guess_enabled=True)
    assert "t.ask_took = " in shown and "never as her words" in shown
    for other in (_prompt(juniper_guess_enabled=True), _prompt(juniper_answers=[_answered()]),
                  _prompt(juniper_answers=[{**_answered(), "status": "dismissed", "answer": None}], juniper_guess_enabled=True)):
        assert "ask_took" not in other


def test_the_line_must_name_its_answer():
    assert parse_took({"ask_took": " She  chose by sound. ", "ask_took_id": "curiosity-question-ab12"}) == (
        "curiosity-question-ab12", "She chose by sound.")
    assert parse_took({"ask_took": "x", "ask_took_id": ""}) is None and parse_took({"ask_took": "x", "ask_took_id": "a b"}) is None
    assert len(parse_took({"ask_took": "x" * 900, "ask_took_id": "c1"})[1]) == 300
    with pytest.raises(ValueError):
        took_cypher("x' OR 1=1")
