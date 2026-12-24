"""From a word to a chance, and from a result to a weight. Pure.

The four sizes are set by hand. After 200 settled guesses they are compared with what happened (GET /mind-expectations, "sizes"), and
they change only by a pull request."""
from __future__ import annotations

import math
from typing import Optional

from orion.prediction.surprisal import outcome_surprisal

WORDS: dict[str, float] = {"much less": 0.25, "less": 0.5, "none": 1.0, "more": 2.0, "much more": 4.0}  # multiplies the usual odds
USUAL_MIN, USUAL_MAX = 0.10, 0.90  # outside: "the usual will happen" is all there is to say
THIN_USUAL_N = 14  # a usual rate that rests on fewer windows is shown, and stays out of a claim's record


def stated_chance(usual: float, word: str) -> float:
    odds = usual / (1.0 - usual) * WORDS[word]
    return odds / (1.0 + odds)


def weight(usual: float, stated: float, happened: bool) -> float:
    """ln(stated / usual) of what happened: above zero, the guess did better than the usual rate; 0, it added nothing."""
    return math.log(stated / usual) if happened else math.log((1.0 - stated) / (1.0 - usual))


def surprise(stated: float, happened: bool) -> float:
    return outcome_surprisal(stated, happened)


def chance_of_result(stated: float, result: str) -> Optional[float]:
    """The stated chance of what really happened; None when nobody could settle it."""
    return stated if result == "happened" else 1.0 - stated if result == "did_not_happen" else None
