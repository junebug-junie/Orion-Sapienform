"""Did the guess's words stand in something she could read? Every text here is invented."""
from __future__ import annotations

import pytest

from orion.curiosity.guess_seen import guess_was_shown

CARD = "Which kettle do you reach for? I only have the picture. Two kettles on one shelf."
LONG = "You'll say you keep the red kettle because it whistles like your old train set."


@pytest.mark.parametrize("guess, text", [
    ("You'll say blue.", "My guess is blue, and I will find out."),
    ("You'll say blue.", "I think she'll say “Blue”."),
    ("You'll say no.", "You'll say no, I expect."),
    ("You'll say the blue one.", "I guess it is the blue one."),
    ("You'll say warm milk with honey.", "Warm milk, with HONEY: I keep coming back to that."),
    (LONG, "Note 3: the red kettle because it whistles. That is all."),
    (LONG, "Between us, I expect the red kettle."),
    ("You'll say it was just for me.", "You'll say it was just for me."),
    ("You'll say you do not think about it at all.", "ask_guess: You'll say you do not think about it at all."),
    ("You'll say the blue one.", "My guess? The blue one."),
    ("You'll say the blue one.", "**My guess:**\n\n- the blue one"),
    ("You'll say the blue one.", "I think Juniper will pick the blue one."),
    ("You'll say the blue one.", "I bet she picks the blue one."),
    ("You'll say the blue one.", "My prediction is the blue one."),
    ("You'll say the blue one.", "My guess is that you will say the blue [person_fact:12] one."),
])
def test_copied_words_are_found(guess, text):
    assert guess_was_shown(guess, CARD, ["Nothing here.", text]) is True


@pytest.mark.parametrize("guess, text", [
    ("You'll say blue.", "The blue door was open, and blue light came in."),
    ("You'll say no.", "No, there was no one there. I guess there was nothing to say, so no."),
    ("You'll say the blue one.", "The blue one was on the left in frame 12."),
    ("You'll say yes.", "Yes. I would say so."),
    ("You'll say it was one of the things you had to do.", "It was one of the things you had to do that day."),
    (LONG, "A kettle was red. A train set stood by the window, an old one."),
    (LONG, "I guess the kettle boiled."),
    ("You'll say there are two kettles on one shelf for luck.", "I saw two kettles on one shelf in the picture."),
    ("You'll say the bright yellow one.", "I expected a card today. Later the bright yellow one was gone from the desk."),
])
def test_common_words_and_the_cards_own_words_are_not(guess, text):
    assert guess_was_shown(guess, CARD, [text]) is False


def test_a_guess_with_no_words_of_its_own_finds_nothing():
    assert guess_was_shown("You'll say", CARD, ["You'll say"]) is False


def test_another_wording_is_not_found():
    """The limit, on purpose: this check sees copied words only."""
    assert guess_was_shown("You'll say the blue one.", CARD, ["I bet she goes for the one the colour of the sky."]) is False
