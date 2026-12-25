"""A settled guess of Orion's and Prime's hunger: one miss is one surprise, and its words say whose chance it was."""
from __future__ import annotations

from orion.prime.hunger import chance_words, is_outcome_surprisal


def test_a_guess_is_a_surprise_by_its_kind_and_is_called_a_guess():
    assert is_outcome_surprisal("expectation_result", {})
    assert chance_words("expectation_result", 0.05) == "your own guess, made from your picture of what is going on, gave what happened a 5.0% chance"
    assert chance_words("prediction_surprise", 0.05).startswith("the forecast")
