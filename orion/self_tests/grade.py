"""The answer to a test, worked out once, after it has ended.

One measure: the stored novelty score of the run's finding. Runs without the feed are compared with usual runs of the same kind,
in standard deviations of the usual runs of that kind. The two kinds are put together by how much each can tell.

A run without the feed marks nothing as shown, so its moments come up in the run after it, whose feed is larger. That run is
neither usual nor without. It is left out, unless it went without the feed itself.

Chance is judged by redrawing the same blocks. If leaving the feed out did nothing, the runs that lost it could as well have been
any others of their block. Each redraw also leaves out the runs after its own losses. It needs no bell curve, and slow change over
the weeks cannot fool it: a block spans a short time.

Three answers. They use one bar, 2.5%:

* ``held_up``: it moved the way Orion said, and a difference this large, in either direction, comes by chance at most 2.5% of the time.
* ``was_wrong``: not held up, and a true change of 0.4 or more that way would give a result this low at most 1.25% of the time. That
  is the upper end of the same two-sided 2.5% interval.
* ``could_not_tell``: neither.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Literal, Optional

import numpy as np

from orion.self_tests.draw import BLOCK

BAR = 0.025
MATTERS_SD = 0.4
REDRAWS = 20_000
CHUNK = 1000     # redraws held in memory at once
ENOUGH = 2 * BLOCK    # usual scores a kind needs. With fewer, their spread says too little to divide by

Verdict = Literal["held_up", "was_wrong", "could_not_tell"]


@dataclass(frozen=True)
class Start:
    """One start that drew. ``score`` None: no finding, or no score."""

    nth: int          # its place among all starts of this test, of both kinds
    kind: str
    block: int
    place: int
    lost: bool
    score: Optional[float]


@dataclass(frozen=True)
class Missing:
    lost_starts: int
    lost_without_score: int
    usual_starts: int
    usual_without_score: int
    p_chance: float
    differs: bool


@dataclass(frozen=True)
class Grade:
    verdict: Verdict
    expects: str
    missing: Missing
    effect_sd: Optional[float]        # without the feed minus usual, in SD. None: nothing to compare
    p_chance: Optional[float]         # a difference this large, either way, by chance
    p_if_it_mattered: Optional[float]   # a result this low if the true change were 0.4 the way Orion said
    lost_scored: int
    usual_scored: int
    left_out_after: int               # runs right after one without the feed
    kinds_left_out: tuple[str, ...]   # too few scores to compare

    def words(self) -> list[str]:
        """Plain lines for Orion. If the groups differ in how often a score is missing, that comes first."""
        m = self.missing
        missing = (f"A score was missing for {m.lost_without_score} of {m.lost_starts} runs without the feed, and for "
                   f"{m.usual_without_score} of {m.usual_starts} usual runs.")
        head = {"held_up": "It held up", "was_wrong": "It was wrong", "could_not_tell": "It could not be told"}[self.verdict]
        if self.effect_sd is None:
            result = f"{head}: there were too few scores to compare."
        else:
            result = (f"{head}: without the feed, novelty was {self.effect_sd:+.2f} standard deviations from usual "
                      f"({self.lost_scored} runs against {self.usual_scored}). You expected it to go {self.expects}. "
                      f"By chance alone, a difference this large comes {self.p_chance:.1%} of the time.")
            if self.verdict == "was_wrong":
                result += f" A change of {MATTERS_SD} or more that way is ruled out. A smaller one is not."
        notes = [f"{self.left_out_after} runs right after a run without the feed were not compared: the held moments came up in them.",
                 *(f"{name.replace('_', ' ').capitalize()} runs were left out: they had too few scores." for name in self.kinds_left_out
                   if self.effect_sd is not None),
                 "You knew that a test was running, and you could notice a missing feed. Which runs drew it was hidden from you.",
                 "The question was only what being shown the feed section adds. The same moments can reach a run in other ways. So this says "
                 "nothing about whether your parts reach each other.",
                 "Novelty is not worth: a new finding can be useless."]
        if m.differs:
            return ["Read this first: runs without the feed differ from usual runs in how often a score is missing, so the two groups "
                    f"may not be alike. {missing}", result, *notes]
        return [result, missing, *notes]


def _checked(starts: Iterable[Start], losses: int) -> list[Start]:
    rows = sorted(starts, key=lambda s: s.nth)
    if len({s.nth for s in rows}) != len(rows):
        raise ValueError("two starts have the same number")
    blocks: dict[tuple[str, int], list[Start]] = defaultdict(list)
    for s in rows:
        blocks[s.kind, s.block].append(s)
    for (kind, block), got in blocks.items():
        lost = sum(s.lost for s in got)
        if ([s.place for s in got] != list(range(len(got))) or len(got) > BLOCK
                or not losses - (BLOCK - len(got)) <= lost <= losses):
            raise ValueError(f"block {block} of {kind} is not one this draw could have made")
    return rows


def _after(lost: np.ndarray) -> np.ndarray:
    """For each row of draws: the runs right after a run that lost the feed, and did not lose it themselves."""
    after = np.zeros_like(lost)
    after[:, 1:] = lost[:, :-1]
    return after & ~lost


def _parts(lost: np.ndarray, usual: np.ndarray, columns: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """(sum of difference times weight, sum of weights) over the kinds. A column is a value and whether it counts."""
    top, weight = np.zeros(len(lost)), np.zeros(len(lost))
    for value, counts in columns:
        n1, n0, s1, s0 = lost @ counts, usual @ counts, lost @ (value * counts), usual @ (value * counts)
        ok = (n1 > 0) & (n0 > 0)
        d = np.divide(s1, n1, out=np.zeros_like(s1), where=ok) - np.divide(s0, n0, out=np.zeros_like(s0), where=ok)
        w = np.where(ok, n1 * n0 / np.maximum(n1 + n0, 1), 0.0)
        top, weight = top + d * w, weight + w
    return top, weight


def _tails(seen: float, redrawn: np.ndarray) -> tuple[float, float]:
    """Chance of a value this low, and this high. The real draw counts as one of the draws, so neither is ever 0."""
    n = len(redrawn) + 1
    return float((1 + (redrawn <= seen + 1e-9).sum()) / n), float((1 + (redrawn >= seen - 1e-9).sum()) / n)


def grade(starts: Iterable[Start], expects: Literal["up", "down"], *, losses: int, redraws: int = REDRAWS,
          seed: int = 20261230) -> Grade:
    """The answer. ``seed`` is fixed, so the same rows give the same answer."""
    if expects not in ("up", "down"):
        raise ValueError(f"expects is up or down, not {expects!r}")
    rows = _checked(starts, losses)
    sign = 1.0 if expects == "up" else -1.0
    lost = np.array([[s.lost for s in rows]], bool).reshape(1, -1)
    after = _after(lost)
    usual = ~lost & ~after
    has = np.array([s.score is not None for s in rows], float)
    score = np.array([s.score or 0.0 for s in rows], float)
    kind = np.array([s.kind for s in rows], object)
    kinds = sorted({s.kind for s in rows})

    scores: list[tuple[np.ndarray, np.ndarray]] = []
    shifted: list[tuple[np.ndarray, np.ndarray]] = []
    absent: list[tuple[np.ndarray, np.ndarray]] = []
    compared, left_out = np.zeros(len(rows), bool), []
    for name in kinds:
        mine = kind == name
        absent.append((1 - has, mine.astype(float)))
        plain = score[usual[0] & mine & (has > 0)]
        if not (lost[0] & mine & (has > 0)).any() or len(plain) < ENOUGH or plain.std(ddof=1) <= 0:
            left_out.append(name)
            continue
        compared |= mine
        scaled = score / plain.std(ddof=1)
        scores.append((scaled, mine * has))
        # As if the true change were 0.4 that way: take it off the runs that lost the feed, and redraw again.
        shifted.append((scaled - sign * MATTERS_SD * lost[0], mine * has))
    columns = (scores, shifted, absent)

    def value(draws: np.ndarray, which: list) -> np.ndarray:
        rest = ~draws & ~_after(draws)
        top, weight = _parts(draws.astype(float), rest.astype(float), which)
        return np.divide(top, weight, out=np.zeros_like(top), where=weight > 0)

    seen = [float(value(lost, which)[0]) for which in columns] if rows else [0.0] * 3
    redrawn: list[list[np.ndarray]] = [[], [], []]
    names = {key: i for i, key in enumerate(sorted({(s.kind, s.block) for s in rows}))}
    where = (np.array([names[s.kind, s.block] for s in rows], int), np.array([s.place for s in rows], int))
    rng = np.random.default_rng(seed)
    for first in range(0, redraws if rows else 0, CHUNK):
        keys = rng.random((min(CHUNK, redraws - first), len(names), BLOCK))
        # A block that is not full keeps its unreached places: a loss may have been waiting there.
        draws = (keys <= np.partition(keys, losses - 1, axis=2)[:, :, losses - 1:losses])[:, where[0], where[1]]
        for got, which in zip(redrawn, columns):
            got.append(value(draws, which))
    drawn = [np.concatenate(got) if got else np.zeros(0) for got in redrawn]

    def both_ways(i: int) -> float:
        return min(1.0, 2 * min(_tails(seen[i], drawn[i])))

    p_missing = both_ways(2)
    missing = Missing(int(lost.sum()), int((lost[0] * (1 - has)).sum()), int(usual.sum()), int((usual[0] * (1 - has)).sum()),
                      p_missing, p_missing <= BAR)
    effect = p_chance = p_matters = None
    verdict: Verdict = "could_not_tell"
    if scores:
        effect, p_chance = seen[0], both_ways(0)
        low, high = _tails(seen[1], drawn[1])
        p_matters = low if sign > 0 else high
        if effect * sign > 0 and p_chance <= BAR:
            verdict = "held_up"
        elif p_matters <= BAR / 2:
            verdict = "was_wrong"
    return Grade(verdict, expects, missing, effect, p_chance, p_matters, int((lost[0] & compared & (has > 0)).sum()),
                 int((usual[0] & compared & (has > 0)).sum()), int(after.sum()), tuple(left_out))
