"""The answer to one test, worked out once, after it has ended.

One measure: the stored novelty score of the run's finding. Runs that lost the section are compared with the usual runs of the
same stratum, in standard deviations of the usual runs. The strata are put together by how much each can tell.

Chance is judged by redrawing the same blocks. If leaving the section out did nothing, the start that lost it could as well have
been any other place in its block that was not taken by the other test. So the redraw moves only this test's own place. It needs no
bell curve, and slow change over the weeks cannot fool it: a block spans a short time.

Three answers. They use one bar, 2.5% per test:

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

Verdict = Literal["held_up", "was_wrong", "could_not_tell"]


@dataclass(frozen=True)
class Start:
    """One start that drew. ``score`` None: no finding, or no score."""

    stratum: str
    block: int
    place: int
    sections: tuple[str, ...]   # what the block could take
    lost: Optional[str]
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
    section: str
    expects: str
    missing: Missing
    effect_sd: Optional[float]        # lost minus usual, in SD. None: nothing to compare
    p_chance: Optional[float]         # a difference this large, either way, by chance
    p_if_it_mattered: Optional[float]   # a result this low if the true change were 0.4 the way Orion said
    lost_scored: int
    usual_scored: int
    strata_left_out: tuple[str, ...]    # too few scores to compare

    def words(self) -> list[str]:
        """Plain lines for Orion. If the groups differ in how often a score is missing, that comes first."""
        m = self.missing
        missing = (f"A score was missing for {m.lost_without_score} of {m.lost_starts} runs without it, and for "
                   f"{m.usual_without_score} of {m.usual_starts} usual runs.")
        head = {"held_up": "It held up", "was_wrong": "It was wrong", "could_not_tell": "It could not be told"}[self.verdict]
        if self.effect_sd is None:
            result = f"{head}: there were too few scores to compare."
        else:
            result = (f"{head}: without the {self.section}, novelty was {self.effect_sd:+.2f} standard deviations from usual "
                      f"({self.lost_scored} runs against {self.usual_scored}). You expected it to go {self.expects}. "
                      f"By chance alone, a difference this large comes {self.p_chance:.1%} of the time.")
            if self.verdict == "was_wrong":
                result += f" A change of {MATTERS_SD} or more that way is ruled out. A smaller one is not."
        notes = ["You could notice a missing section, so you were not blind inside the run. That a draw did it was hidden.",
                 "Novelty is not worth: a new finding can be useless."]
        if m.differs:
            return ["Read this first: runs without it differ from usual runs in how often a score is missing, so the two groups may not "
                    f"be alike. {missing}", result, *notes]
        return [result, missing, *notes]


class _Stratum:
    """The blocks of one stratum as arrays: for each block, the places this test could have taken."""

    def __init__(self, blocks: list[list[Start]], section: str):
        n = len(blocks)
        self.y, self.has = np.zeros((n, BLOCK)), np.zeros((n, BLOCK))
        self.missing, self.seen = np.zeros((n, BLOCK)), np.zeros((n, BLOCK))
        self.held = np.zeros(n, int)       # which of a block's places the test took
        self.places = np.zeros(n, int)
        for b, starts in enumerate(blocks):
            mine = [s for s in starts if s.lost in (None, section)]
            others_to_come = len(set(starts[0].sections) - {section} - {s.lost for s in starts})
            for i, s in enumerate(mine):
                self.seen[b, i] = 1
                self.missing[b, i] = s.score is None
                if s.score is not None:
                    self.y[b, i], self.has[b, i] = s.score, 1
            # The places of an unfinished block that no start has reached: the test may have been waiting there.
            self.places[b] = len(mine) + BLOCK - len(starts) - others_to_come
            took = [i for i, s in enumerate(mine) if s.lost == section]
            self.held[b] = took[0] if took else len(mine)
        self.row = np.arange(n)
        lost = np.zeros((n, BLOCK), bool)
        lost[self.row, self.held] = True
        self.lost = lost & (self.seen > 0)

    def redraw(self, rng: np.random.Generator, times: int) -> np.ndarray:
        return (rng.random((times, len(self.row))) * self.places).astype(int)

    def difference(self, picks: np.ndarray, value: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(mean of the picked places minus mean of the rest, weight) for each row of picks. Weight 0: nothing to compare."""
        n1 = counts[self.row, picks].sum(axis=1)
        s1 = value[self.row, picks].sum(axis=1)
        n0, s0 = counts.sum() - n1, value.sum() - s1
        ok = (n1 > 0) & (n0 > 0)
        d = np.divide(s1, n1, out=np.zeros_like(s1), where=ok) - np.divide(s0, n0, out=np.zeros_like(s0), where=ok)
        return d, np.where(ok, n1 * n0 / np.maximum(n1 + n0, 1), 0.0)


def _together(parts: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    top, weight = sum(d * w for d, w in parts), sum(w for _, w in parts)
    return np.divide(top, weight, out=np.zeros_like(top), where=weight > 0)


def _tails(seen: float, redrawn: np.ndarray) -> tuple[float, float]:
    """Chance of a value this low, and this high. The real draw counts as one of the draws, so neither is ever 0."""
    n = len(redrawn) + 1
    return float((1 + (redrawn <= seen + 1e-9).sum()) / n), float((1 + (redrawn >= seen - 1e-9).sum()) / n)


def _blocks(starts: Iterable[Start], section: str) -> dict[str, list[list[Start]]]:
    grouped: dict[tuple[str, int], list[Start]] = defaultdict(list)
    for s in starts:
        if section in s.sections:
            grouped[s.stratum, s.block].append(s)
    out: dict[str, list[list[Start]]] = defaultdict(list)
    for (name, block), rows in sorted(grouped.items()):
        rows.sort(key=lambda s: s.place)
        lost = [s.lost for s in rows if s.lost is not None]
        if ([s.place for s in rows] != list(range(len(rows))) or len(rows) > BLOCK or len({s.sections for s in rows}) != 1
                or len(set(lost)) != len(lost) or not set(lost) <= set(rows[0].sections)
                or (len(rows) == BLOCK and set(lost) != set(rows[0].sections))):
            raise ValueError(f"block {block} of {name} is not one this draw could have made")
        out[name].append(rows)
    return out


def grade(starts: Iterable[Start], section: str, expects: Literal["up", "down"], *, redraws: int = REDRAWS,
          seed: int = 20261230) -> Grade:
    """The answer for the test that left ``section`` out. ``seed`` is fixed, so the same rows give the same answer."""
    if expects not in ("up", "down"):
        raise ValueError(f"expects is up or down, not {expects!r}")
    sign = 1.0 if expects == "up" else -1.0
    rng = np.random.default_rng(seed)
    strata = {name: _Stratum(blocks, section) for name, blocks in _blocks(starts, section).items()}

    def usual(s: _Stratum) -> np.ndarray:
        return s.y[(s.has > 0) & ~s.lost]

    compared = {name: s for name, s in strata.items()
                if s.has[s.lost].sum() >= 1 and len(usual(s)) >= 2 and usual(s).std(ddof=1) > 0}
    seen_missing, drawn_missing, seen, drawn, seen_shifted, drawn_shifted = [], [], [], [], [], []
    for name, s in strata.items():
        picks, real = s.redraw(rng, redraws), s.held[None, :]
        seen_missing.append(s.difference(real, s.missing, s.seen))
        drawn_missing.append(s.difference(picks, s.missing, s.seen))
        if name not in compared:
            continue
        scaled = s.y / usual(s).std(ddof=1)
        seen.append(s.difference(real, scaled, s.has))
        drawn.append(s.difference(picks, scaled, s.has))
        # As if the true change were 0.4 that way: take it off the runs that lost the section, and redraw again.
        shifted = scaled - sign * MATTERS_SD * (s.lost & (s.has > 0))
        seen_shifted.append(s.difference(real, shifted, s.has))
        drawn_shifted.append(s.difference(picks, shifted, s.has))

    def count(what: str, lost: bool) -> int:
        return int(sum(getattr(s, what)[(s.lost if lost else ~s.lost)].sum() for s in strata.values()))

    p_missing = min(1.0, 2 * min(_tails(float(_together(seen_missing)[0]), _together(drawn_missing)))) if strata else 1.0
    missing = Missing(count("seen", True), count("missing", True), count("seen", False), count("missing", False), p_missing,
                      p_missing <= BAR)
    effect = p_chance = p_matters = None
    verdict: Verdict = "could_not_tell"
    if compared:
        effect = float(_together(seen)[0])
        p_chance = min(1.0, 2 * min(_tails(effect, _together(drawn))))
        low, high = _tails(float(_together(seen_shifted)[0]), _together(drawn_shifted))
        p_matters = low if sign > 0 else high
        if effect * sign > 0 and p_chance <= BAR:
            verdict = "held_up"
        elif p_matters <= BAR / 2:
            verdict = "was_wrong"
    return Grade(verdict, section, expects, missing, effect, p_chance, p_matters,
                 int(sum(s.has[s.lost].sum() for s in compared.values())), int(sum(len(usual(s)) for s in compared.values())),
                 tuple(sorted(set(strata) - set(compared))))
