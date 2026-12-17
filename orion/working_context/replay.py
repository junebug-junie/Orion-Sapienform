"""The test the working context has to pass before it may choose anything. Pure: no I/O.

Fixed in the design before any newer read was looked at (2026-12-15-prime-presence-mesh, "How we will know"):

* One read is one unit. Its score under a ranking is the chance that a cited experience ranks above one shown in the same
  read and not cited; a coin flip is 0.50.
* A read is usable when a run chose from its list, cited one and left one, and at least one shown experience has a stored
  link path from something held at that moment. The last part is decided from links alone, before any cite is looked at.
* Pass: the full formula beats BOTH the order shown and the formula without links, each at 5% two-sided, in a permutation
  test that flips whole days, over at least 300 reads and 21 days, reverie and Prime apart."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from typing import Mapping, Optional, Sequence

from orion.temporal_self.now import NO_CHOICE_ORGANS

RANKINGS = ("shown_order", "recency", "own_strength", "full")
MIN_READS, MIN_DAYS, ALPHA = 300, 21, 0.05
PERMUTATIONS = 20_000
APART = frozenset({"reverie", "prime"})                       # reported, never pooled: seeded or held reads
LEFT_OUT = NO_CHOICE_ORGANS | {"prime_catchup"}                # not a list a run chose from, or shown in time order
# Link writers added after the test was fixed. Their links would change what is graded, so the replay never reads them.
NOT_GRADED = ("sight",)
GRADE_FROM = datetime.fromisoformat("2026-12-01T00:00:00+00:00")  # newer reads are graded once, together


@dataclass(frozen=True)
class Read:
    """One stored read with each shown experience's value under every ranking (higher ranks first)."""

    shown_id: str
    organ: str
    day: date
    cited: frozenset[str]
    values: Mapping[str, Mapping[str, float]]  # ranking -> event id -> value
    shuffled: bool = False
    reached: int = 0         # shown experiences with a link path from something held
    reached_earned: int = 0  # of those, how many still have one when links made from old records are left out


def usable_shape(organ: str, run_ref: Optional[str], shown: Sequence[str], cited: frozenset[str]) -> bool:
    """A run chose from this list, cited one and left one. An arc read's row is written from its cites: left out."""
    return (organ not in LEFT_OUT and not str(run_ref or "").startswith("thought_decision:")
            and 0 < len(cited & set(shown)) < len(set(shown)))


def read_score(values: Mapping[str, float], cited: frozenset[str]) -> Optional[float]:
    ups = [v for e, v in values.items() if e in cited]
    downs = [v for e, v in values.items() if e not in cited]
    if not ups or not downs:
        return None
    return sum(1.0 if u > d else 0.5 if u == d else 0.0 for u in ups for d in downs) / (len(ups) * len(downs))


def day_flip_p(diffs: Sequence[tuple[date, float]], *, seed: int = 5155, rounds: int = PERMUTATIONS) -> float:
    """Two-sided p of the mean difference, flipping the sign of whole days: reads of one day are not independent."""
    by_day: dict[date, float] = defaultdict(float)
    for day, d in diffs:
        by_day[day] += d
    sums, rng = list(by_day.values()), random.Random(seed)
    seen = abs(sum(sums))
    hits = sum(1 for _ in range(rounds) if abs(sum(s if rng.random() < 0.5 else -s for s in sums)) >= seen - 1e-12)
    return (hits + 1) / (rounds + 1)


def _mean(xs: Sequence[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def scores(reads: Sequence[Read]) -> dict[str, Optional[float]]:
    return {k: _mean([s for r in reads if (s := read_score(r.values[k], r.cited)) is not None]) for k in RANKINGS}


def described(pool: Sequence[Read]) -> dict:
    """What a verdict rests on. Reported beside it and never part of it: the pass rule was fixed before any read was seen."""
    lived = [r for r in pool if r.reached_earned]
    organs = Counter(r.organ for r in pool)
    top = organs.most_common(1)[0][0] if organs else None
    rest = [r for r in pool if r.organ != top]
    return {"links": {"shown_reached": sum(r.reached for r in pool),
                      "reached_only_by_backfill": sum(r.reached - r.reached_earned for r in pool),
                      "reads_reached_by_earned": {"reads": len(lived), "scores": scores(lived)}},
            "without_the_largest_organ": {"organ": top, "its_share": round(organs[top] / len(pool), 2) if pool else None,
                                          "reads": len(rest), "scores": scores(rest)}}


def grade(reads: Sequence[Read]) -> dict:
    """The one planned grading. ``verdict``: too_few, passed or not_shown (never "the context is wrong").

    A pass is about the pooled organs. It says nothing about Prime or reverie, which are not in the pool, so it does not
    allow the context to choose what goes in Prime's thought. That needs its own test on Prime's reads."""
    pool = [r for r in reads if r.organ not in APART and not r.shuffled]
    days = len({r.day for r in pool})
    out: dict = {"reads": len(pool), "days": days, "scores": scores(pool),
                 "per_organ": {o: {"reads": len(rs), "scores": scores(rs)} for o in sorted({r.organ for r in reads})
                               if (rs := [r for r in reads if r.organ == o and not r.shuffled])},
                 "shuffled_apart": {"reads": len(sh := [r for r in reads if r.shuffled and r.organ not in APART]),
                                    "scores": scores(sh)}, **described(pool)}
    if len(pool) < MIN_READS or days < MIN_DAYS:
        return {**out, "verdict": "too_few"}
    beats = {}
    for rival in ("shown_order", "own_strength"):
        diffs = [(r.day, read_score(r.values["full"], r.cited) - read_score(r.values[rival], r.cited)) for r in pool]
        beats[rival] = {"difference": _mean([d for _, d in diffs]), "p": day_flip_p(diffs)}
    passed = all(b["difference"] > 0 and b["p"] < ALPHA for b in beats.values())
    return {**out, "beats": beats, "verdict": "passed" if passed else "not_shown"}


__all__ = ["ALPHA", "APART", "GRADE_FROM", "LEFT_OUT", "MIN_DAYS", "MIN_READS", "NOT_GRADED", "RANKINGS", "Read", "day_flip_p", "described", "grade",
           "read_score", "scores", "usable_shape"]
