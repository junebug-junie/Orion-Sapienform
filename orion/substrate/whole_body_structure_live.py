"""Live Layer 2 features (causal geometry Patch 4, issue #3291): pure numpy, no I/O.

Spec: docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md, "Layer 2".
Gate: docs/superpowers/evidence/2026-11-24-whole-body-structure-replay/report.md.

Only the features the Patch 2 gate kept are computed:

* **body coupling** -- total correlation of the body pressures (``body:*`` channels only, the
  replay's body-only block). Kept: beat its null in 54% of windows and reached rest on 7 of 15
  quiet nights over 30 days.
* **body-mind coupling** -- mutual information between the body group and the mind group of the
  whole-body block. Kept provisional, display only: its replay rest test rests on only 3 quiet
  nights (2 of 3 within 1 SD). The spark-signal question is settled: orion-biometrics computes it,
  so it is body (issue #3794, PR #4846), and the coupling still beats its null without it.

Held (beat null, never rest): whole-body coupling, O-information. Dropped: effective modes,
leading share, structure drift. None of them is computed here.

The channel rule and the null match ``scripts/whole_body_structure_replay.py``, with one live
addition: a channel must also be present in 75% of the scored 24 h window (``WINDOW_MIN_PRESENCE``), so
an outage of a body, bus or level channel in the last day drops it instead of reading as
"decoupled". Count channels (acts, turns, salience, curiosity) are zero-filled by the loader, so
an outage there would read as quiet, not missing. Today they do not enter at all: ``is_active``
needs nonzero in 90% of buckets, and live 12-09 turns were zero in 390 of 2017 buckets, acts in
915, curiosity in 1922 (Orion's review of PR #4846).

The channel set is re-selected every hour, so it can change. Each reading carries
``channel_set_hash`` (the merged channel names, hashed) so a reader can see when two hours were
scored on different sets, and the Hub marks those hours.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import warnings

import numpy as np

from orion.substrate import whole_body_structure as wbs
from orion.substrate.causal_geometry_channels import TWO_SIDED_BUS_CHANNELS
from orion.substrate.causal_geometry_links import members_by_name

WINDOW_BUCKETS = wbs.BUCKETS_PER_DAY  # 24 h of 5-minute buckets
SPAN_DAYS = 7  # channel rule and shifted null draw from the last 7 days of surprise
N_NULL = 20  # same as the Patch 2 replay
TOP_PAIRS = 10  # body x mind pairs named per hour (issue #4869)
# Live-only rule: a channel must be present in 75% of the scored 24 h window. The span rule (90%)
# is the replay's; this one only stops an outage of 6 h or more in the last day from reading as
# "decoupled". It is looser than 90% because the bus mirror marks some buckets partial every day
# (28 of 288 on 2026-12-09, which put every bus channel at 89.6%).
WINDOW_MIN_PRESENCE = 0.75
LEVEL_CHANNELS = ("world:cooling_watts",)


@dataclass(frozen=True)
class PairReading:
    """One body x mind pair in the scored window. Members are the copies behind a merged name."""

    body: str
    mind: str
    r: float
    body_members: tuple[str, ...]
    mind_members: tuple[str, ...]

    @property
    def wildcard(self) -> bool:
        """A channel that can gain a member. ``reply:*`` and ``result:*`` do not: their star is a request id."""
        return any(
            "*" in m and "reply" not in m and "result" not in m for m in (*self.body_members, *self.mind_members)
        )


@dataclass(frozen=True)
class FeatureReading:
    observed: float
    null: np.ndarray
    null_min_gap: int
    channels: int
    channels_by_group: dict[str, int] = field(default_factory=dict)
    channel_set_hash: str | None = None
    top_pairs: tuple[PairReading, ...] | None = None

    @property
    def null_mean(self) -> float:
        return float(self.null.mean())

    @property
    def null_sd(self) -> float:
        return float(self.null.std(ddof=1)) if len(self.null) > 1 else 0.0

    def z_and_p_real(self) -> tuple[float | None, float]:
        z, p = wbs.z_and_p_real(self.observed, self.null, higher_is_structure=True)
        return (z if np.isfinite(z) else None), p


def is_active(raw_col: np.ndarray, name: str) -> bool:
    """Replay rule: a count channel is nonzero in >= 90% of covered buckets. Levels pass."""
    if name.startswith("body:") or name in LEVEL_CHANNELS:
        return True
    covered = raw_col[np.isfinite(raw_col)]
    return covered.size > 0 and float(np.mean(covered != 0)) >= wbs.MIN_PRESENCE


def channel_set_hash(names: Sequence[str]) -> str:
    """Short stable id of a channel set (order-free), so a set change is visible in the row."""
    return hashlib.sha1("\n".join(sorted(names)).encode()).hexdigest()[:12]


def _present_in_window(x: np.ndarray, window: int) -> np.ndarray:
    return np.isfinite(x[-window:]).mean(axis=0) >= WINDOW_MIN_PRESENCE


def _merge(x: np.ndarray, names: Sequence[str], group: Mapping[str, str] | None = None):
    """``merge_named_copies``, quiet about rows where every member of a copy group is missing
    (that row stays NaN, which is right; numpy would warn once per hour in the service log)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return wbs.merge_named_copies(x, list(names), dict(group) if group else None)


def _vs_null(
    x: np.ndarray,
    fn: Callable[[np.ndarray], float],
    *,
    window: int,
    n_null: int,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray, int]:
    """fn on the last ``window`` rows, and on ``n_null`` shifted copies drawn from all of ``x``."""
    observed = float(fn(x[-window:]))
    null, gaps = [], []
    for _ in range(n_null):
        starts, gap = wbs.null_starts(len(x), window, x.shape[1], rng=rng)
        gaps.append(gap)
        null.append(float(fn(wbs.shifted_null_window(x, window, starts))))
    return observed, np.asarray(null), int(min(gaps))


def body_coupling(
    res_span: np.ndarray,
    names: Sequence[str],
    *,
    window: int = WINDOW_BUCKETS,
    n_null: int = N_NULL,
    rng: np.random.Generator,
) -> tuple[FeatureReading | None, str | None]:
    """Total correlation of the body pressures. Returns (reading, reason it is None)."""
    cols = [j for j, n in enumerate(names) if n.startswith("body:")]
    if len(cols) < 2:
        return None, "body_coupling: fewer than 2 body channels loaded"
    xb = res_span[:, cols]
    keep = [int(j) for j in wbs.select_channels(xb) if _present_in_window(xb, window)[j]]
    if len(keep) < 2:
        return None, "body_coupling: fewer than 2 body channels pass the presence rules (90% of the span, 75% of the window)"
    merged, mnames, _, _ = _merge(xb[:, keep], [names[cols[j]] for j in keep])
    if merged.shape[1] < 2:
        return None, "body_coupling: fewer than 2 body channels after the copy merge"
    try:
        obs, null, gap = _vs_null(
            merged, lambda w: wbs.total_correlation(wbs.correlation(w)), window=window, n_null=n_null, rng=rng
        )
    except ValueError as exc:  # span too short for the shifted copies
        return None, f"body_coupling: {exc}"
    return FeatureReading(
        obs, null, gap, merged.shape[1], {"body": merged.shape[1]}, channel_set_hash(mnames)
    ), None


def top_body_mind_pairs(
    window_x: np.ndarray,
    names: Sequence[str],
    body: Sequence[int],
    mind: Sequence[int],
    groups: Sequence[Sequence[str]],
    *,
    top: int = TOP_PAIRS,
) -> tuple[PairReading, ...]:
    """The body x mind pairs with the largest |r| in the scored window, strongest first."""
    r = wbs.correlation(window_x)
    members = members_by_name(names, groups)
    ranked = sorted(((i, j) for i in body for j in mind), key=lambda p: (-abs(r[p]), names[p[0]], names[p[1]]))
    return tuple(
        PairReading(names[i], names[j], float(r[i, j]), tuple(members[names[i]]), tuple(members[names[j]]))
        for i, j in ranked[:top]
    )


def body_mind_coupling(
    raw_span: np.ndarray,
    res_span: np.ndarray,
    names: Sequence[str],
    group: Mapping[str, str],
    *,
    window: int = WINDOW_BUCKETS,
    n_null: int = N_NULL,
    rng: np.random.Generator,
) -> tuple[FeatureReading | None, str | None]:
    """Cross-group total correlation, body vs mind, over the whole-body block.

    Channels sent by both sides (``TWO_SIDED_BUS_CHANNELS``) are left out before the copy merge."""
    present = _present_in_window(res_span, window)
    sel = [
        int(j) for j in wbs.select_channels(res_span)
        if present[j] and is_active(raw_span[:, j], names[j]) and names[j] not in TWO_SIDED_BUS_CHANNELS
    ]
    if len(sel) < 2:
        return None, "body_mind_coupling: fewer than 2 channels pass the channel rules (90% of the span, 75% of the window, active counts)"
    sel_names = [names[j] for j in sel]
    merged, mnames, mgroup, merge_info = _merge(res_span[:, sel], sel_names, {n: group[n] for n in sel_names})
    body = [i for i, n in enumerate(mnames) if mgroup.get(n) == "body"]
    mind = [i for i, n in enumerate(mnames) if mgroup.get(n) == "mind"]
    if not body or not mind:
        return None, f"body_mind_coupling: needs both groups (body={len(body)}, mind={len(mind)})"
    try:
        obs, null, gap = _vs_null(
            merged,
            lambda w: wbs.cross_total_correlation(wbs.correlation(w), body, mind),
            window=window,
            n_null=n_null,
            rng=rng,
        )
    except ValueError as exc:
        return None, f"body_mind_coupling: {exc}"
    world = sum(1 for n in mnames if mgroup.get(n) == "world")
    return FeatureReading(
        obs, null, gap, merged.shape[1], {"body": len(body), "mind": len(mind), "world": world},
        channel_set_hash(mnames),
        top_body_mind_pairs(merged[-window:], mnames, body, mind, merge_info["groups"]),
    ), None
