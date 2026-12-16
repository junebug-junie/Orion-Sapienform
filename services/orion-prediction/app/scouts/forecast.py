"""What an organ sentinel expects of one kind of row, and how odd what it saw was (issue #5157, task C2). Pure: no reads,
no clock. Design: docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md ("The sentinels").

Time runs backwards in whole hours from the end of the graded window: ``counts[0]`` is the hour that has just ended. A window
is six of those hours, so a look is only ever compared with windows that start at the same time of day.

Two forecasts, both from the latest 28 days of hours outside any changed episode:

* Silence, by its length. P(a silence of n hours or more) = P(an hour is empty) * P(an empty hour is followed by another)^(n-1).
  Each chance starts with one imagined case of each kind, so neither is ever 0.
* Count, only for a window that is not empty: a zero-truncated negative binomial, its mean by time of day (four windows a day)
  and one spread for all of them. A Poisson would call ordinary bursts odd all day: the live spread is up to 42 times the mean.

A look makes both tests, so it takes the smaller p and doubles it. Surprise is -ln p in nats, less ln(looks in the last 24 h):
Bonferroni, in nats.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.special import betainc, gammaln

WINDOW_H = 6
SLOTS = 24 // WINDOW_H
HISTORY_H = 28 * 24
HISTORY_WINDOWS = HISTORY_H // WINDOW_H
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


def charge(looks_24h: int) -> float:
    return math.log(max(1, looks_24h))


def grade(f: Forecast, rows: int, silent_h: int, looks_24h: int) -> Grade:
    silence, pc = f.log_silence(silent_h), f.p_count(rows) if rows > 0 else None
    by_count = pc is not None and math.log(pc) < silence
    raw = max(0.0, -(math.log(pc) if by_count else silence) - math.log(TESTS))
    surprise = raw - charge(looks_24h)
    return Grade(raw, surprise, surprise >= BAR, "count" if by_count else "silence", pc)


def silence_visible_h(f: Forecast, looks_24h: int) -> int:
    """The first length of silence, in whole hours, that would be ``changed``."""
    need = math.log(TESTS) + charge(looks_24h) + BAR
    if -math.log(f.p_empty) >= need:
        return 1
    return 1 + math.ceil(round((need + math.log(f.p_empty)) / -math.log(f.p_stay), 9))


__all__ = ["BAR", "Forecast", "Grade", "HISTORY_H", "HISTORY_WINDOWS", "SLOTS", "WINDOW_H", "charge", "fit", "grade",
           "silence_visible_h", "usable_windows"]
