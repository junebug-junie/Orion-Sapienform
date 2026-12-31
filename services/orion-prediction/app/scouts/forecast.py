"""What an organ sentinel expects of one kind of row, and how odd what it saw was (issue #5157, tasks C2 and C3). Pure: no reads,
no clock. Design: docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md ("The sentinels").

Time runs backwards in whole hours from the end of the graded window: ``counts[0]`` is the hour that has just ended. A window
is six of those hours, so a look is only ever compared with windows that start at the same time of day.

Two forecasts, both from the latest 28 days of hours outside any changed episode:

* Silence, by its length. P(a silence of n hours or more) = P(an hour is empty) * P(an empty hour is followed by another)^(n-1).
  Each chance starts with one imagined case of each kind, so neither is ever 0.
* Count, only for a window that is not empty: a zero-truncated negative binomial, its mean by time of day (four windows a day)
  and one spread for all of them. A Poisson would call ordinary bursts odd all day: the live spread is up to 42 times the mean.

A look makes both tests, so it takes the smaller p and doubles it. Surprise is -ln p in nats, less ln(looks a day): Bonferroni, in
nats. It is always the planned 60 and never the looks made so far, which after a pause would let the first looks through for nothing.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.special import betainc, gammaln
from scipy.stats import poisson

WINDOW_H = 6
SLOTS = 24 // WINDOW_H
HISTORY_H = 28 * 24
HISTORY_WINDOWS = HISTORY_H // WINDOW_H
CHECK_WINDOWS = 56                # the weekly check grades this many windows, none of them used in its fit
CHECK_H = CHECK_WINDOWS * WINDOW_H + HISTORY_H   # 42 days
NULL_SETS = 10_000
BINS = 10
BAR = math.log(10)                # the same bar as Prime's surprise need (orion/prime/hunger.py SURPRISE_BAR_FLOOR)
TESTS = 2                         # silence and count


@dataclass(frozen=True)
class Forecast:
    """Stored before the read. ``mean`` and ``spread`` are the untruncated negative binomial's; a spread this large is a Poisson."""

    p_empty: float                # an hour is empty
    p_stay: float                 # an empty hour is followed by another
    empty_hours: int              # real ones, so a reader sees how much rests on the imagined cases
    hours: int
    mean: tuple[float, ...]       # by window of the day; [0] is the graded window's own
    spread: float
    windows: int
    filled_windows: int

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    # --- silence -----------------------------------------------------------------------------------------------------
    def log_silence(self, hours: int) -> float:
        """ln of the chance. A log, because a long silence has a chance too small for a float."""
        return 0.0 if hours <= 0 else math.log(self.p_empty) + (hours - 1) * math.log(self.p_stay)

    @property
    def p_empty_window(self) -> float:
        return math.exp(self.log_silence(WINDOW_H))

    def expecting(self, rows: float) -> "Forecast":
        """The same forecast when acts are expected to add ``rows`` to the graded window (stated before the read)."""
        return replace(self, mean=(max(self.mean[0] + rows, 1e-6), *self.mean[1:]))

    # --- count, given that the window is not empty ---------------------------------------------------------------------
    def _cdf(self, x: np.ndarray, slot: np.ndarray | int) -> np.ndarray:
        mu, r = np.asarray(self.mean)[slot], self.spread
        q = r / (r + mu)
        p0 = q ** r
        x = np.asarray(x, float)
        full = betainc(r, np.maximum(x, 0) + 1, q)
        return np.where(x < 1, 0.0, (full - p0) / (1 - p0))

    def p_count(self, n: int, slot: int = 0) -> float:
        """Two-sided: the chance of a count at least this odd in a window that is not empty."""
        low, high = float(self._cdf(n, slot)), 1.0 - float(self._cdf(n - 1, slot))
        return min(1.0, max(2.0 * min(low, high), 1e-300))

    def count_range(self, p: float = 0.9, slot: int = 0) -> tuple[int, int]:
        """The middle ``p`` of a window that is not empty, for a reader."""
        xs = np.arange(1, _top(self, slot) + 1)
        cdf = self._cdf(xs, slot)
        return int(xs[np.searchsorted(cdf, (1 - p) / 2)]), int(xs[min(np.searchsorted(cdf, (1 + p) / 2), len(xs) - 1)])


def _top(f: Forecast, slot: int) -> int:
    """A count no window reaches: far past the mean of the widest tail."""
    mu, r = f.mean[slot], f.spread
    return int(mu + 60 * math.sqrt(mu + mu * mu / r) + 60)


def _fit_counts(x: np.ndarray, slot: np.ndarray) -> tuple[tuple[float, ...], float]:
    x = x.astype(float)
    start = np.array([x[slot == s].mean() if (slot == s).any() else x.mean() for s in range(SLOTS)])

    def loss(t: np.ndarray) -> float:
        mu, r = np.exp(t[:SLOTS])[slot], math.exp(t[SLOTS])
        log_q = np.log(r / (r + mu))
        logp = gammaln(x + r) - gammaln(r) - gammaln(x + 1) + r * log_q + x * np.log(mu / (r + mu))
        return float(-(logp - np.log(-np.expm1(r * log_q))).sum())

    bounds = [(-6.0, 12.0)] * SLOTS + [(-5.0, 7.0)]
    fits = [minimize(loss, np.append(np.log(start), r0), method="L-BFGS-B", bounds=bounds) for r0 in (-1.0, 1.5)]
    best = min(fits, key=lambda o: o.fun).x
    mean = np.exp(best[:SLOTS])
    # A part of the day with no filled window has no mean of its own: it takes the average of those that do.
    seen = np.array([(slot == s).any() for s in range(SLOTS)])
    mean[~seen] = mean[seen].mean()
    return tuple(float(m) for m in mean), float(math.exp(best[SLOTS]))


def usable_windows(left_out: np.ndarray, start_h: int) -> np.ndarray:
    """Windows (0 is the graded one) that lie wholly in the history from ``start_h`` back, none of their hours left out."""
    n = len(left_out) // WINDOW_H
    ok = ~left_out[:n * WINDOW_H].reshape(n, WINDOW_H).any(axis=1)
    ok &= np.arange(n) * WINDOW_H >= start_h
    return np.flatnonzero(ok)


def fit(counts: np.ndarray, left_out: np.ndarray, start_h: int) -> Optional[Forecast]:
    """The forecast from hour ``start_h`` back. ``left_out``: hours before the region's history, or inside a changed episode.
    None: fewer than 28 days of hours, or no filled window at all."""
    hours = np.flatnonzero(~left_out)
    hours = hours[hours >= start_h][:HISTORY_H]
    windows = usable_windows(left_out, start_h)[:HISTORY_WINDOWS]
    if len(hours) < HISTORY_H or len(windows) < HISTORY_WINDOWS:
        return None
    empty = counts[hours] == 0
    in_use = np.zeros(len(counts), bool)
    in_use[hours] = True
    older = hours[(hours > 0) & in_use[hours - 1]]           # an hour whose next hour is in the history too
    after_empty = older[counts[older] == 0] - 1
    totals = counts[:len(counts) // WINDOW_H * WINDOW_H].reshape(-1, WINDOW_H).sum(axis=1)[windows]
    filled = totals > 0
    if not filled.any():
        return None
    mean, spread = _fit_counts(totals[filled], windows[filled] % SLOTS)
    return Forecast(p_empty=float((empty.sum() + 1) / (len(hours) + 2)),
                    p_stay=float(((counts[after_empty] == 0).sum() + 1) / (len(after_empty) + 2)),
                    empty_hours=int(empty.sum()), hours=len(hours), mean=mean, spread=spread,
                    windows=len(windows), filled_windows=int(filled.sum()))


# --- the grade ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Grade:
    raw_nats: float               # of the smaller p, doubled
    surprise_nats: float          # after the charge
    changed: bool
    test: str                     # which of the two was the odder: silence | count
    p_count: Optional[float]      # None: the window is empty, so the count was not tested


def charge(looks_a_day: int) -> float:
    return math.log(max(1, looks_a_day))


def grade(f: Forecast, rows: int, silent_h: int, looks_a_day: int) -> Grade:
    silence, pc = f.log_silence(silent_h), f.p_count(rows) if rows > 0 else None
    by_count = pc is not None and math.log(pc) < silence
    raw = max(0.0, -(math.log(pc) if by_count else silence) - math.log(TESTS))
    surprise = raw - charge(looks_a_day)
    return Grade(raw, surprise, surprise >= BAR, "count" if by_count else "silence", pc)


def silence_visible_h(f: Forecast, looks_a_day: int) -> int:
    """The first length of silence, in whole hours, that would be ``changed``."""
    need = math.log(TESTS) + charge(looks_a_day) + BAR
    if -math.log(f.p_empty) >= need:
        return 1
    return 1 + math.ceil(round((need + math.log(f.p_empty)) / -math.log(f.p_stay), 9))


# --- the weekly check ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class NullSets:
    """What 56 windows drawn from the forecast itself look like, 10,000 times."""

    empty_low: int                # the middle 99 % of the number of empty windows
    empty_high: int
    worst_gap: float              # the 99th percentile of the largest gap of the mean PIT


def _pit_gap(f: Forecast, totals: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """Mean PIT for counts (Czado, Gneiting and Held 2009): the largest gap from the straight line, at the bin edges. The last
    axis is the windows of one set."""
    p0 = f.p_empty_window
    high = np.where(totals < 1, p0, p0 + (1 - p0) * f._cdf(totals, slots))
    low = np.where(totals < 1, 0.0, p0 + (1 - p0) * f._cdf(totals - 1, slots))
    width = np.maximum(high - low, 1e-12)
    return np.max([np.abs(np.clip((u - low) / width, 0, 1).mean(axis=-1) - u)
                   for u in np.arange(1, BINS) / BINS], axis=0)


def draw(f: Forecast, sets: int, windows: int, rng: np.random.Generator) -> np.ndarray:
    """``sets`` runs of ``windows`` window totals, from the forecast: hours empty in its own runs, counts from its own spread."""
    start = min(1.0, f.p_empty * (1 - f.p_stay) / max(1 - f.p_empty, 1e-12))   # so that p_empty of the hours are empty
    state = rng.random(sets) < f.p_empty
    filled = np.zeros((sets, windows), bool)
    for h in range(windows * WINDOW_H):
        if h:
            state = rng.random(sets) < np.where(state, f.p_stay, start)
        filled[:, h // WINDOW_H] |= ~state
    out = np.zeros((sets, windows), int)
    for s in range(SLOTS):
        table = f._cdf(np.arange(1, _top(f, s) + 1), s)
        out[:, s::SLOTS] = 1 + np.searchsorted(table, rng.random(out[:, s::SLOTS].shape))
    return np.where(filled, out, 0)


def null_sets(f: Forecast, slots: np.ndarray, rng: np.random.Generator, sets: int = NULL_SETS) -> NullSets:
    drawn = draw(f, sets, len(slots), rng)
    empty = np.sort((drawn == 0).sum(axis=1))
    k = int(sets * 0.005)
    return NullSets(int(empty[k]), int(empty[sets - 1 - k]),
                    float(np.quantile(_pit_gap(f, drawn, np.arange(len(slots)) % SLOTS), 0.99)))


def check(f: Forecast, totals: np.ndarray, slots: np.ndarray, null: NullSets) -> list[str]:
    """Why these windows do not fit the forecast; empty when they do."""
    why, empty = [], int((totals == 0).sum())
    if not null.empty_low <= empty <= null.empty_high:
        why.append(f"{empty} of {len(totals)} windows empty; forecast {null.empty_low} to {null.empty_high}")
    gap = float(_pit_gap(f, totals, slots))
    if gap > null.worst_gap:
        why.append(f"spread: gap {gap:.3f}; forecast at most {null.worst_gap:.3f}")
    return why


def episodes_allowed(looks_28d: int, looks_a_day: int) -> int:
    """How many closed episodes a right forecast would give 99 times in 100: each look crosses with chance 1 / (10 * looks a day)."""
    return int(poisson.ppf(0.99, looks_28d / (math.exp(BAR) * max(1, looks_a_day))))


def calibrate(counts: np.ndarray, left_out: np.ndarray, rng: np.random.Generator, sets: int = NULL_SETS
              ) -> Optional[list[str]]:
    """The check on the latest 56 windows, fitted on the 28 days before them. None: not enough history (42 days)."""
    test = usable_windows(left_out, WINDOW_H)[:CHECK_WINDOWS]      # window 0 is about to be read
    if len(test) < CHECK_WINDOWS:
        return None
    f = fit(counts, left_out, int(test[-1] + 1) * WINDOW_H)
    if f is None:
        return None
    totals = counts[:len(counts) // WINDOW_H * WINDOW_H].reshape(-1, WINDOW_H).sum(axis=1)[test]
    return check(f, totals, test % SLOTS, null_sets(f, test % SLOTS, rng, sets))


__all__ = ["BAR", "CHECK_H", "CHECK_WINDOWS", "Forecast", "Grade", "HISTORY_H", "HISTORY_WINDOWS", "NullSets", "SLOTS",
           "WINDOW_H", "calibrate", "charge", "check", "draw", "episodes_allowed", "fit", "grade", "null_sets",
           "silence_visible_h", "usable_windows"]
