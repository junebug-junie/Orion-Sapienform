"""Words to chances, the weight of a result, and a claim's record. Design: 2026-12-24-expecting-loop-design.md."""
from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

from orion.schemas.expecting import ExpectationWord

WORD_ODDS: dict[str, float] = {"much less": 0.25, "less": 0.5, "as usual": 1.0, "more": 2.0, "much more": 4.0}  # set by hand
OFFER_MIN, OFFER_MAX = 0.10, 0.90  # only things that usually happen this often say anything
THIN_USUAL_N = 14  # a usual rate on fewer windows is shown, and stays out of a claim's record
RETURN_AT = -0.4  # a claim comes back once its losses since its last answer reach this
RECORD_LOST = -3.0  # 20 to 1 against: from here "bad luck" and "the link was wrong" are no longer accepted
WAKE_LINE, WAKE_LINE_MIN, WAKE_LINE_MAX = 0.25, 0.20, 0.33


def stated_chance(usual: float, word: ExpectationWord | str) -> float:
    odds = usual / (1.0 - usual) * WORD_ODDS[word]
    return odds / (1.0 + odds)


def weight(usual: float, stated: float, happened: bool) -> float:
    """Above zero: the guess did better than the usual rate."""
    return math.log(stated / usual) if happened else math.log((1.0 - stated) / (1.0 - usual))


def chance_of_result(stated: float, happened: bool) -> float:
    return stated if happened else 1.0 - stated


def counts_for_record(usual_n: int, result_weight: Optional[float]) -> bool:
    return result_weight is not None and usual_n >= THIN_USUAL_N


def record(weights: Iterable[float]) -> float:
    return math.fsum(weights)


def comes_back(losses_since_answer: Sequence[float]) -> bool:
    """Only losses add up. A win does not pay for a miss Orion has not looked at."""
    return math.fsum(w for w in losses_since_answer if w < 0) <= RETURN_AT + 1e-9


def wake_line(activation: Optional[float]) -> float:
    """Feeling's one say: the more activated (0 to 1), the smaller the miss that starts a run. None: it could not be read."""
    if activation is None or not math.isfinite(activation):
        return WAKE_LINE
    a = min(1.0, max(0.0, activation))
    low, high = (WAKE_LINE_MIN, WAKE_LINE) if a < 0.5 else (WAKE_LINE, WAKE_LINE_MAX)
    return low + (high - low) * (a * 2 if a < 0.5 else a * 2 - 1)


def starts_a_run(chance: float, line: float) -> bool:
    return chance <= line
