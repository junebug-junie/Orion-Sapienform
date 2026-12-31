"""Rolling baselines, math utilities, and homeostatic need trajectories for Feeling. Pure."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Mapping, Optional, Sequence

DEFAULT_VELOCITY_WINDOW_SEC = 3600.0
DEFAULT_MAX_STALE_SEC = 600.0
DEFAULT_STAGNATION_WINDOW_SEC = 4 * 3600.0
DEFAULT_STAGNATION_FLOOR = 0.65
DEFAULT_STAGNATION_MIN_SAMPLES = 3
DEFAULT_STAGNATION_MAX_IMPROVEMENT = 0.05
# Maximum allowed gap between consecutive samples inside a stagnation span (prevents multi-hour
# telemetry blackouts from counting as continuous sustained burden).
DEFAULT_STAGNATION_MAX_GAP_SEC = 3600.0
# Minimum baseline history span (as a fraction of velocity window) required before claiming velocity.
MIN_BASELINE_FRACTION = 0.25
MAX_BASELINE_FRACTION = 1.50


def utc(dt: datetime) -> datetime:
    """Normalize naive or aware datetimes to UTC so tick/transition IDs are canonical."""
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc)
    return dt.replace(tzinfo=timezone.utc)


def finite_opt(val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def noisy_or(values: Iterable[float]) -> float:
    """Bounded probabilistic-OR combination in [0, 1], ignoring non-finite inputs."""
    prod = 1.0
    for v in values:
        f = float(v)
        if not math.isfinite(f):
            continue
        clamped = min(1.0, max(0.0, f))
        prod *= 1.0 - clamped
    return min(1.0, max(0.0, 1.0 - prod))


@dataclass(frozen=True)
class NeedSnapshot:
    """One stored physiology_state tick's need deficits (None = unread)."""

    tick_id: str
    observed_at: datetime
    deficits: Mapping[str, Optional[float]]


@dataclass(frozen=True)
class NeedTrajectory:
    """Velocity and sustained-burden summary for one need at ``now``."""

    need: str
    tick_id: str
    observed_at: datetime
    current: float
    baseline: Optional[float]
    delta: float
    baseline_available: bool
    sustained_high: bool
    span_sec: float
    sample_count: int


def need_trajectory(
    snapshots: Sequence[NeedSnapshot],
    need: str,
    now: datetime,
    *,
    velocity_window_sec: float = DEFAULT_VELOCITY_WINDOW_SEC,
    max_stale_sec: float = DEFAULT_MAX_STALE_SEC,
    stagnation_window_sec: float = DEFAULT_STAGNATION_WINDOW_SEC,
    stagnation_floor: float = DEFAULT_STAGNATION_FLOOR,
    stagnation_min_samples: int = DEFAULT_STAGNATION_MIN_SAMPLES,
    stagnation_max_improvement: float = DEFAULT_STAGNATION_MAX_IMPROVEMENT,
    stagnation_max_gap_sec: float = DEFAULT_STAGNATION_MAX_GAP_SEC,
) -> Optional[NeedTrajectory]:
    """Compute trailing velocity and chronic stagnation for ``need`` at ``now``.

    Returns ``None`` when no fresh finite sample exists within ``max_stale_sec`` (unread, never 0).
    """
    now_utc = utc(now)
    pts: list[tuple[datetime, str, float]] = []
    for snap in snapshots:
        t = utc(snap.observed_at)
        if t > now_utc:
            continue
        val = finite_opt(snap.deficits.get(need))
        if val is None:
            continue
        pts.append((t, snap.tick_id, val))
    if not pts:
        return None

    pts.sort(key=lambda r: r[0])
    latest_t, latest_tick, latest_val = pts[-1]
    if (now_utc - latest_t).total_seconds() > max_stale_sec:
        return None

    # Find baseline sample closest to (latest_t - velocity_window_sec) inside [0.25w, 1.5w].
    min_age = velocity_window_sec * MIN_BASELINE_FRACTION
    max_age = velocity_window_sec * MAX_BASELINE_FRACTION
    best_baseline: Optional[tuple[float, float, float]] = None  # (distance_to_target, age, val)
    for t, _tid, val in pts[:-1]:
        age = (latest_t - t).total_seconds()
        if min_age <= age <= max_age:
            dist = abs(age - velocity_window_sec)
            if best_baseline is None or dist < best_baseline[0]:
                best_baseline = (dist, age, val)

    if best_baseline is not None:
        baseline_val: Optional[float] = best_baseline[2]
        delta = round(latest_val - baseline_val, 6)
        baseline_available = True
        span_sec = best_baseline[1]
    else:
        baseline_val = None
        delta = 0.0
        baseline_available = False
        span_sec = 0.0

    # Chronic stagnation: stayed at/above stagnation_floor across stagnation_window_sec without
    # dropping and without a multi-hour telemetry blackout inside the window.
    stag_pts = [
        (t, val)
        for t, _tid, val in pts
        if 0.0 <= (latest_t - t).total_seconds() <= stagnation_window_sec
    ]
    sustained_high = False
    if len(stag_pts) >= stagnation_min_samples:
        oldest_stag_t, oldest_stag_val = stag_pts[0]
        stag_span = (latest_t - oldest_stag_t).total_seconds()
        min_in_span = min(v for _, v in stag_pts)
        max_gap = max(
            (stag_pts[i][0] - stag_pts[i - 1][0]).total_seconds()
            for i in range(1, len(stag_pts))
        )
        if (
            stag_span >= stagnation_window_sec * 0.75
            and max_gap <= stagnation_max_gap_sec
            and min_in_span >= stagnation_floor
            and (latest_val - oldest_stag_val) >= -stagnation_max_improvement
        ):
            sustained_high = True

    return NeedTrajectory(
        need=need,
        tick_id=latest_tick,
        observed_at=latest_t,
        current=latest_val,
        baseline=baseline_val,
        delta=delta,
        baseline_available=baseline_available,
        sustained_high=sustained_high,
        span_sec=span_sec,
        sample_count=len(stag_pts),
    )


__all__ = [
    "DEFAULT_MAX_STALE_SEC",
    "DEFAULT_STAGNATION_FLOOR",
    "DEFAULT_STAGNATION_MAX_GAP_SEC",
    "DEFAULT_STAGNATION_MAX_IMPROVEMENT",
    "DEFAULT_STAGNATION_MIN_SAMPLES",
    "DEFAULT_STAGNATION_WINDOW_SEC",
    "DEFAULT_VELOCITY_WINDOW_SEC",
    "NeedSnapshot",
    "NeedTrajectory",
    "finite_opt",
    "need_trajectory",
    "noisy_or",
    "utc",
]
