"""The maths and the rules of an expedition: two rival answers, tests that split them, and how the trip ends. Pure.

Design: docs/superpowers/specs/2026-12-25-explorer-expeditions-design.md. Only the paper trial uses it today
(services/orion-explorer/evals/run_expeditions_paper_trial.py). No service imports it.

Red and Blue hold answers that cannot both be true. A test is one yes-or-no question about one place. Each side says how likely "yes" is if its own answer is
right, and both numbers are stored before the place is opened. Code picks the test that is expected to tell most about who is right (Lindley 1956).
A weight is a score between the two answers. It is not the chance that an answer is true, unless the two answers cover everything that can happen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional

CHANCE_MIN, CHANCE_MAX = 0.05, 0.95     # one sloppy reading can not settle a trip
WORTH_MIN = 0.02                        # nats. Below it a test is not run
HELD_AT, GRADED_MIN = 0.90, 3
QUOTE_MIN = 3                           # characters. An empty quote is no quote
COIN = math.log(2)

Outcome = Literal["yes", "no", "unclear"]
Ending = Literal["one_held", "both_wrong", "not_settled", "no_difference"]


class RuleBroken(ValueError):
    """A step the rules do not allow, such as opening a place before both guesses are stored."""


def clamp(p: float) -> float:
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError(f"not a chance: {p!r}")
    return min(CHANCE_MAX, max(CHANCE_MIN, p))


def entropy(p: float) -> float:
    return -sum(x * math.log(x) for x in (p, 1.0 - p) if x > 0.0)


def worth(w: float, a: float, b: float) -> float:
    """Expected information, in nats, about which side is right. ``w``: Red's weight. ``a``, ``b``: the chance of "yes" under Red's and under Blue's answer."""
    return max(0.0, entropy(w * a + (1 - w) * b) - w * entropy(a) - (1 - w) * entropy(b))


def update(w: float, a: float, b: float, outcome: Outcome) -> float:
    """Red's weight after one reading. "unclear" moves nothing."""
    if outcome == "unclear":
        return w
    a, b = clamp(a), clamp(b)
    red, blue = (a, b) if outcome == "yes" else (1 - a, 1 - b)
    return w * red / (w * red + (1 - w) * blue)


def quoted(quote: object, record: str) -> bool:
    """The quote is in the record, whitespace and case aside."""
    said = " ".join(str(quote or "").split()).casefold()
    return len(said) >= QUOTE_MIN and said in " ".join(record.split()).casefold()


@dataclass
class Test:
    test_id: str
    place: str
    cost: float = 1.0
    red: Optional[float] = None
    blue: Optional[float] = None
    guessed_at: Optional[datetime] = None
    opened_at: Optional[datetime] = None
    outcome: Optional[Outcome] = None

    @property
    def graded(self) -> bool:
        return self.outcome in ("yes", "no")


@dataclass
class Trip:
    """One trip. The order is enforced here: guess, then open, then read."""

    weight: float                       # Red's
    tests: list[Test] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.weight = clamp(self.weight)

    def _get(self, test_id: str) -> Test:
        for t in self.tests:
            if t.test_id == test_id:
                return t
        raise RuleBroken(f"no test {test_id}")

    def guess(self, test_id: str, red: float, blue: float, at: datetime) -> None:
        t = self._get(test_id)
        if self.opened(t.place):
            raise RuleBroken(f"{t.place} was opened before the guess on {test_id}")
        if t.guessed_at is not None:
            raise RuleBroken(f"the guess on {test_id} is stored already")
        t.red, t.blue, t.guessed_at = clamp(red), clamp(blue), at

    def opened(self, place: str) -> bool:
        return any(t.place == place and t.opened_at is not None for t in self.tests)

    def next(self) -> Optional[Test]:
        """The test worth most for its cost, or None. A place answers one test only: a second one on it would count the same thing twice."""
        best = None
        for t in self.tests:
            if t.guessed_at is None or self.opened(t.place):
                continue
            value = worth(self.weight, t.red, t.blue)
            if value >= WORTH_MIN and (best is None or value / t.cost > best[0]):
                best = (value / t.cost, t)
        return best[1] if best else None

    def open(self, test_id: str, at: datetime) -> None:
        t = self._get(test_id)
        if t.guessed_at is None:
            raise RuleBroken(f"{test_id} has no stored guess")
        if at <= t.guessed_at:
            raise RuleBroken(f"{test_id} was opened at or before the time of its guess")
        if self.opened(t.place):
            raise RuleBroken(f"{t.place} was opened already")
        t.opened_at = at

    def read(self, test_id: str, outcome: Outcome) -> None:
        t = self._get(test_id)
        if t.opened_at is None or t.outcome is not None:
            raise RuleBroken(f"{test_id} is not open to a reading")
        t.outcome = outcome
        self.weight = update(self.weight, t.red, t.blue, outcome)

    @property
    def graded(self) -> list[Test]:
        return [t for t in self.tests if t.graded]

    @property
    def held(self) -> bool:
        return len(self.graded) >= GRADED_MIN and max(self.weight, 1 - self.weight) >= HELD_AT

    def loss(self, side: Literal["red", "blue"]) -> float:
        """Mean surprise of one side's guesses, in nats. A coin scores ln 2."""
        got = [-math.log(getattr(t, side) if t.outcome == "yes" else 1 - getattr(t, side)) for t in self.graded]
        return sum(got) / len(got) if got else COIN

    def ending(self) -> Ending:
        if not any(t.opened_at for t in self.tests):
            return "no_difference"
        if len(self.graded) >= GRADED_MIN and min(self.loss("red"), self.loss("blue")) > COIN:
            return "both_wrong"
        if self.held and self.loss("red" if self.weight >= 0.5 else "blue") < COIN:
            return "one_held"
        return "not_settled"


__all__ = ["CHANCE_MAX", "CHANCE_MIN", "COIN", "GRADED_MIN", "HELD_AT", "RuleBroken", "Test", "Trip", "WORTH_MIN", "clamp", "entropy", "quoted", "update",
           "worth"]
