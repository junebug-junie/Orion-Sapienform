"""Whole-body structure (causal geometry Layer 2): pure numpy, no I/O.

Spec: docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md, "Layer 2". Issue #3290.

Input is a (T, n) array of channels in 5-minute buckets (body pressures, bus channel counts,
cognition and world counts). NaN marks a bucket the source did not cover in full.

* ``tod_residuals`` turns levels into **surprise**: each value minus the same channel's mean for
  that hour of day over the previous up-to-14 days. Only earlier days enter the profile, so
  no value is compared with a profile that already contains it. This keeps "both follow the
  clock" from posing as coupling.
* ``window_features`` computes, for one window: total correlation (coupling), effective number
  of modes, the leading mode, O-information (redundancy vs synergy), and cross-group total
  correlation (body vs mind).
* ``shifted_null_window`` draws each channel's window from a different time, at least a guard
  apart from every other channel. That breaks coupling and keeps each channel's own rhythm.
* ``match_modes`` checks whether modes stay recognisable from one day to the next.

Everything is Gaussian (correlation-matrix) information theory. Correlations are shrunk toward
the identity by a fixed amount before any log-determinant, so a window with fewer rows than
channels still has a finite value. The null gets the same shrinkage, so the bias cancels in
"observed minus null".

No alpha line (Juniper's rule): every comparison reports effect, null spread and P(real).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from orion.metrics.coupling_rules import (
    BUCKETS_PER_DAY,
    COPY_THRESHOLD,
    MIN_PRESENCE,
    PROFILE_DAYS,
    PROFILE_MIN_DAYS,
    SHRINKAGE,
)

BUCKETS_PER_HOUR = 12


def tod_residuals(
    values: np.ndarray,
    bucket_index: np.ndarray,
    *,
    profile_days: int = PROFILE_DAYS,
    min_days: int = PROFILE_MIN_DAYS,
) -> np.ndarray:
    """Value minus that channel's hour-of-day mean over the previous ``profile_days`` days.

    ``bucket_index`` is the absolute 5-minute bucket number (epoch seconds // 300) of each row.
    A row whose profile rests on fewer than ``min_days`` earlier days is NaN, as is a NaN input.
    """
    values = np.asarray(values, dtype=float)
    idx = np.asarray(bucket_index, dtype=np.int64)
    if values.ndim != 2 or len(idx) != len(values):
        raise ValueError(f"tod_residuals: values {values.shape} vs index {idx.shape}")
    day = idx // BUCKETS_PER_DAY
    hour = (idx // BUCKETS_PER_HOUR) % 24
    d0 = int(day.min())
    n_days = int(day.max()) - d0 + 1
    n = values.shape[1]
    sums = np.zeros((n_days, 24, n))
    counts = np.zeros((n_days, 24, n))
    finite = np.isfinite(values)
    np.add.at(sums, (day - d0, hour), np.where(finite, values, 0.0))
    np.add.at(counts, (day - d0, hour), finite.astype(float))
    with np.errstate(invalid="ignore"):
        hour_mean = sums / counts  # (day, hour, ch), NaN where the hour had no data
    present = np.isfinite(hour_mean)
    cs = np.concatenate([np.zeros((1, 24, n)), np.cumsum(np.where(present, hour_mean, 0.0), axis=0)])
    cc = np.concatenate([np.zeros((1, 24, n)), np.cumsum(present.astype(float), axis=0)])
    out = np.full_like(values, np.nan)
    rel = day - d0
    lo = np.maximum(rel - profile_days, 0)
    s = cs[rel, hour] - cs[lo, hour]
    c = cc[rel, hour] - cc[lo, hour]
    ok = c >= min_days
    with np.errstate(invalid="ignore", divide="ignore"):
        profile = s / c
    out[ok] = values[ok] - profile[ok]
    return out


def select_channels(x: np.ndarray, *, min_presence: float = MIN_PRESENCE) -> np.ndarray:
    """Indices of channels present in at least ``min_presence`` of rows and not constant."""
    x = np.asarray(x, dtype=float)
    present = np.isfinite(x).mean(axis=0) >= min_presence
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(x, axis=0)
    return np.flatnonzero(present & (sd > 0))


def merge_copies(x: np.ndarray, *, threshold: float = COPY_THRESHOLD) -> list[list[int]]:
    """Group channels that are near-exact copies (|r| >= threshold over the whole series).

    One bus message often lights several channels: a request and its reply, or the four
    ``social:claim:*`` channels one revision writes. Counted as separate channels, that plumbing
    reads as "coupling" even on a quiet night (the 2026-11-24 first replay: z >= 2.7 on every quiet
    night). Each group becomes one channel (see ``merged_series``). Groups are connected
    components of the |r| >= threshold graph.
    """
    r = np.abs(correlation(x))
    n = len(r)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(np.triu(r >= threshold, k=1))):
        parent[find(int(i))] = find(int(j))
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def merged_series(x: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    """One column per group: the mean of its members' standardized values (NaN-aware).

    A member that moves opposite to the group's first member (r < 0) is sign-flipped first, so an
    anti-copy adds to the group instead of cancelling it.
    """
    x = np.asarray(x, dtype=float)
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    z = (x - mu) / np.where(sd > 0, sd, 1.0)
    r = correlation(x)
    for g in groups:
        for i in g[1:]:
            if r[g[0], i] < 0:
                z[:, i] = -z[:, i]
    with np.errstate(invalid="ignore"):
        cols = [np.nanmean(z[:, list(g)], axis=1) if len(g) > 1 else z[:, g[0]] for g in groups]
    return np.stack(cols, axis=1)


def merge_named_copies(
    x: np.ndarray,
    names: Sequence[str],
    group: Mapping[str, str] | None = None,
    *,
    threshold: float = COPY_THRESHOLD,
) -> tuple[np.ndarray, list[str], dict[str, str], dict[str, object]]:
    """Collapse near-exact copies and name the survivor ``name(+N copies)``.

    Same naming as the Patch 2 replay. Live Layer 1 must use this or bus request/reply
    pairs read as coupling (the 2026-11-24 quiet-night artifact).
    """
    groups = merge_copies(x, threshold=threshold)
    merged = merged_series(x, groups)
    new_names: list[str] = []
    new_group: dict[str, str] = dict(group) if group else {}
    merged_sets: list[list[str]] = []
    for g in groups:
        name = names[g[0]] if len(g) == 1 else f"{names[g[0]]}(+{len(g) - 1} copies)"
        new_names.append(name)
        if group:
            new_group[name] = group[names[g[0]]]
        if len(g) > 1:
            merged_sets.append([names[i] for i in g])
    info: dict[str, object] = {"before": len(names), "after": len(groups), "groups": merged_sets}
    return merged, new_names, new_group, info


def correlation(x: np.ndarray) -> np.ndarray:
    """Correlation of a (T, n) window. A missing value is set to the column mean.

    That shrinks a correlation toward 0 (conservative) and never invents one. A column that is
    constant in this window gets zero correlation with everything (and 1 on the diagonal).
    """
    x = np.asarray(x, dtype=float)
    mu = np.nanmean(x, axis=0)
    xc = np.where(np.isfinite(x), x - mu, 0.0)
    sd = np.sqrt((xc ** 2).mean(axis=0))
    z = np.divide(xc, sd, out=np.zeros_like(xc), where=sd > 0)
    r = z.T @ z / len(z)
    np.fill_diagonal(r, 1.0)
    return np.clip(r, -1.0, 1.0)


def _shrink(r: np.ndarray, lam: float = SHRINKAGE) -> np.ndarray:
    return (1.0 - lam) * r + lam * np.eye(len(r))


def total_correlation(r: np.ndarray, *, lam: float = SHRINKAGE) -> float:
    """Gaussian multi-information in nats: -½ log det R (Watanabe 1960)."""
    return float(-0.5 * np.linalg.slogdet(_shrink(r, lam))[1])


def o_information(r: np.ndarray, *, lam: float = SHRINKAGE) -> float:
    """Gaussian O-information in nats (Rosas et al. 2019): TC minus dual TC.

    Positive: the parts repeat each other (redundancy). Negative: information held only by the
    parts together (synergy). For a correlation matrix R with precision P = R⁻¹:
    Ω = -log det R - ½ Σ log P_ii.
    """
    rs = _shrink(r, lam)
    p = np.linalg.inv(rs)
    return float(-np.linalg.slogdet(rs)[1] - 0.5 * np.log(np.diag(p)).sum())


def participation_ratio(r: np.ndarray) -> float:
    """Effective number of modes: (Σλ)² / Σλ² = n² / ‖R‖²_F. 1 = one mode, n = independent."""
    return float(len(r) ** 2 / (r ** 2).sum())


def cross_total_correlation(r: np.ndarray, a: Sequence[int], b: Sequence[int], *, lam: float = SHRINKAGE) -> float:
    """Gaussian mutual information between channel groups a and b: TC(a∪b) - TC(a) - TC(b)."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    ab = np.concatenate([a, b])
    return (
        total_correlation(r[np.ix_(ab, ab)], lam=lam)
        - total_correlation(r[np.ix_(a, a)], lam=lam)
        - total_correlation(r[np.ix_(b, b)], lam=lam)
    )


def top_modes(r: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Largest k eigenvalues (as shares of n) and their eigenvectors (columns), sign-fixed.

    Sign rule: the largest-magnitude loading is positive, so the same mode on two days gets the
    same sign.
    """
    w, v = np.linalg.eigh(r)
    order = np.argsort(w)[::-1][:k]
    w, v = w[order], v[:, order]
    flip = np.sign(v[np.argmax(np.abs(v), axis=0), np.arange(v.shape[1])])
    return w / len(r), v * flip


def match_modes(ref: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """For each reference mode (column of ``ref``), the best |cosine| with any mode in ``cur``.

    Greedy one-to-one matching, strongest pair first.
    """
    return match_modes_detail(ref, cur)[0]


def match_modes_detail(ref: np.ndarray, cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Like ``match_modes``, plus the 1-based column index in ``cur`` each ref mode matched.

    ``partners[i]`` is 0 when reference mode i was left unmatched.
    """
    sim = np.abs(ref.T @ cur)
    out = np.zeros(ref.shape[1])
    partners = np.zeros(ref.shape[1], dtype=int)
    used_r, used_c = set(), set()
    for flat in np.argsort(sim, axis=None)[::-1]:
        i, j = np.unravel_index(flat, sim.shape)
        i, j = int(i), int(j)
        if i in used_r or j in used_c:
            continue
        out[i] = sim[i, j]
        partners[i] = j + 1
        used_r.add(i)
        used_c.add(j)
        if len(used_r) == ref.shape[1] or len(used_c) == cur.shape[1]:
            break
    return out, partners


@dataclass(frozen=True)
class WindowFeatures:
    coupling: float  # total correlation, nats
    modes_effective: float
    leading_share: float  # top eigenvalue / n
    leading_vector: np.ndarray
    redundancy_synergy: float  # O-information, nats
    body_mind: float | None  # cross-group TC, nats; None without both groups


def window_features(
    x: np.ndarray,
    *,
    groups: Mapping[str, Sequence[int]] | None = None,
    lam: float = SHRINKAGE,
) -> WindowFeatures:
    """All Layer 2 features of one (T, n) window except drift (which needs two windows)."""
    r = correlation(x)
    shares, vecs = top_modes(r, 1)
    body_mind = None
    if groups and groups.get("body") and groups.get("mind"):
        body_mind = cross_total_correlation(r, groups["body"], groups["mind"], lam=lam)
    return WindowFeatures(
        coupling=total_correlation(r, lam=lam),
        modes_effective=participation_ratio(r),
        leading_share=float(shares[0]),
        leading_vector=vecs[:, 0],
        redundancy_synergy=o_information(r, lam=lam),
        body_mind=body_mind,
    )


def structure_drift(r_prev: np.ndarray, r_cur: np.ndarray) -> float:
    """How fast the pattern changes: RMS difference between two correlation matrices."""
    n = len(r_cur)
    return float(np.sqrt(((r_cur - r_prev) ** 2).sum() / (n * (n - 1))))


def null_starts(
    n_rows: int,
    length: int,
    n_channels: int,
    *,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Random window starts, one per channel, spread so every pair is at least ``gap`` apart.

    Starts are a random permutation of an even grid over the series with a small jitter. Returns
    (starts, gap). The caller reports ``gap``, because a pair of channels closer than their own
    lagged coupling keeps some of it, and that makes the null conservative.
    """
    room = n_rows - length
    if room < n_channels:
        raise ValueError(f"null_starts: {n_rows} rows leave no room for {n_channels} shifted windows of {length}")
    step = room // n_channels
    jitter = rng.integers(0, max(1, step // 2), size=n_channels)
    starts = rng.permutation(n_channels) * step + jitter
    gap = step - (max(1, step // 2) - 1)
    return starts, int(gap)


def shifted_null_window(x: np.ndarray, length: int, starts: np.ndarray) -> np.ndarray:
    """A (length, n) window in which channel i comes from rows starts[i]..starts[i]+length."""
    return np.stack([x[s:s + length, i] for i, s in enumerate(starts)], axis=1)


def z_and_p_real(observed: float, null: np.ndarray, *, higher_is_structure: bool = True) -> tuple[float, float]:
    """(observed - null mean) / null sd, and the share of null draws on the "less structure" side.

    ``higher_is_structure`` is False for a feature where structure reads low (effective modes).
    """
    null = np.asarray(null, dtype=float)
    sd = float(null.std(ddof=1)) if len(null) > 1 else 0.0
    z = (observed - float(null.mean())) / sd if sd > 0 else float("nan")
    beaten = null < observed if higher_is_structure else null > observed
    return z, float(beaten.mean())


STABLE_SIMILARITY = 0.7  # median match >= 0.7: cos^2 >= ~0.5, about half the mode carries over
# Once enough back-to-back pairs exist, the weakest pair must also clear chance (Orion PR #4470 r3).
MIN_PAIRS_FOR_MIN_CLAUSE = 5


@dataclass(frozen=True)
class BlockStability:
    """Mode stability between back-to-back blocks of one length (the slow test)."""

    pairs: int
    median_by_rank: np.ndarray
    pair_similarity_by_rank: np.ndarray  # shape (pairs, k); each back-to-back match
    pair_partner_rank: np.ndarray  # shape (pairs, k); 1-based cur rank each ref rank matched
    chance_median_by_rank: np.ndarray | None  # None: no room for a shifted copy this long
    chance_max_by_rank: np.ndarray | None
    null_min_gap: int | None  # closest two channels in any shifted copy, in rows (5-min buckets)

    @property
    def min_by_rank(self) -> np.ndarray:
        """Weakest pair match per rank (same axis as median_by_rank)."""
        return self.pair_similarity_by_rank.min(axis=0)

    @property
    def stable_ranks(self) -> list[int] | None:
        """1-based ranks whose median (and, if pairs>=5, min) clear the bar and chance."""
        if self.chance_max_by_rank is None:
            return None
        out = []
        for i, v in enumerate(self.median_by_rank):
            if v < STABLE_SIMILARITY or v <= self.chance_max_by_rank[i]:
                continue
            if (self.pairs >= MIN_PAIRS_FOR_MIN_CLAUSE
                    and float(self.min_by_rank[i]) <= float(self.chance_max_by_rank[i])):
                continue
            out.append(i + 1)
        return out

    @property
    def withdrawn_by_min_clause(self) -> list[dict]:
        """Ranks that pass median but fail the pairs>=5 minimum clause."""
        if self.chance_max_by_rank is None or self.pairs < MIN_PAIRS_FOR_MIN_CLAUSE:
            return []
        out = []
        for i, v in enumerate(self.median_by_rank):
            if v >= STABLE_SIMILARITY and v > self.chance_max_by_rank[i]:
                mn = float(self.min_by_rank[i])
                cm = float(self.chance_max_by_rank[i])
                if mn <= cm:
                    out.append({"rank": i + 1, "median": round(float(v), 3),
                                "min": round(mn, 3), "chance_max": round(cm, 3),
                                "reason": "min_clause_pairs_ge_5"})
        return out


def block_stability(x: np.ndarray, block: int, k: int, *, rng: np.random.Generator,
                    n_null: int = 20) -> BlockStability | None:
    """Match each block's top ``k`` modes to the next block's; None when fewer than 2 blocks fit.

    Chance is the same statistic on shifted copies (every channel from a different time): each of
    ``n_null`` draws is the median match over ``pairs`` independent pairs of copies, so the real
    median and the chance median are averaged over the same number of matches. Few channels give
    a high chance floor, so a fixed bar alone can pass noise. With long blocks the copies overlap
    in time and can keep slow shared structure, which makes the floor conservative; the closest
    channel gap is returned so the caller can report it.
    """
    starts = list(range(0, len(x) - block + 1, block))
    if len(starts) < 2:
        return None
    vecs = [top_modes(correlation(x[s:s + block]), k)[1] for s in starts]
    details = [match_modes_detail(vecs[i - 1], vecs[i]) for i in range(1, len(vecs))]
    sims = np.array([d[0] for d in details])
    partners = np.array([d[1] for d in details])
    pairs = len(sims)
    if len(x) - block < x.shape[1]:  # no room for shifted copies this long
        return BlockStability(pairs, np.median(sims, axis=0), sims, partners, None, None, None)
    gaps, null = [], []
    for _ in range(n_null):
        draw = []
        for _ in range(pairs):
            copies = []
            for _ in range(2):
                st, gap = null_starts(len(x), block, x.shape[1], rng=rng)
                gaps.append(gap)
                copies.append(top_modes(correlation(shifted_null_window(x, block, st)), k)[1])
            draw.append(match_modes(*copies))
        null.append(np.median(draw, axis=0))
    null = np.array(null)
    return BlockStability(
        pairs, np.median(sims, axis=0), sims, partners,
        np.median(null, axis=0), null.max(axis=0), min(gaps),
    )
