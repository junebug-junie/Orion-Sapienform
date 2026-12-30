"""The walkway by parts of the day: how likely is someone, a dog or the mail truck between 9 and 12?

Design: docs/superpowers/specs/2026-12-30-street-bands-design.md (walkway idea 7, second version).
Pure functions, shared by the writer (services/orion-prediction/app/street_bands.py) and the reader
(services/orion-actions/app/walkway_forecast.py). No clock and no database here.

What is predicted: an ARRIVAL, the first moment a kind of thing is in view after five minutes without one. The
camera cannot tell one car from another, and nobody can name them, so cars are not a subject. The mail truck
is a kind the detector knows, not one particular car.

Every forecast carries a FLAT guess beside it: the chance if arrivals were spread evenly over the watched
hours of these five bands (6 to 22, night left out). Beating
that guess is the only evidence that Orion knows the street's hours and not just how busy it is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Iterable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from orion.prediction.surprisal import log_loss

STREAM_ID = "walkway"
LOCAL_TZ = "America/Denver"
MODEL = "band_rate_28d_v1"

# Local hours [start, end). Night is left out: it was not in the test this model was chosen on.
BANDS: tuple[tuple[int, int], ...] = ((6, 9), (9, 12), (12, 15), (15, 18), (18, 22))
# Detector labels in vision_scene_inventory.counts.
SUBJECTS: tuple[str, ...] = ("person", "dog", "mail truck")
# Someone nearly always comes by between 9 and 18, so for people "how many times" is the real question.
COUNTED: frozenset[str] = frozenset({"person"})

HISTORY_DAYS = 28
MIN_DAYS = 10              # watched days of the same band before anything is stated
MIN_COVERAGE = 0.8         # share of the band's minutes the camera delivered
ARRIVAL_GAP_SEC = 300.0
P_MIN, P_MAX = 0.02, 0.98
RANGE_LOW_Q, RANGE_HIGH_Q = 0.1, 0.9
SKILL_MIN_N = 60           # about four days of forecasts


@dataclass(frozen=True)
class BandForecast:
    subject: str
    local_date: date
    band_start: int
    band_end: int
    window_start: datetime
    window_end: datetime
    p: float
    flat_p: float
    count_low: Optional[int]
    count_high: Optional[int]
    support_days: int


def clamp(p: float) -> float:
    return min(P_MAX, max(P_MIN, p))


def band_window(day: date, band: tuple[int, int], tz: ZoneInfo) -> tuple[datetime, datetime]:
    start = datetime.combine(day, time(band[0]), tzinfo=tz)
    end = datetime.combine(day, time(band[1]), tzinfo=tz)
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)


def band_coverage(minutes_by_hour: Mapping[datetime, int], start: datetime, end: datetime) -> float:
    """Share of the band's minutes with at least one frame. Keys are UTC hour starts."""
    hours = int((end - start).total_seconds() // 3600)
    if hours <= 0:
        return 0.0
    seen = sum(min(60, int(minutes_by_hour.get(start + timedelta(hours=h), 0))) for h in range(hours))
    return seen / (60.0 * hours)


def count_in(arrivals: Iterable[datetime], start: datetime, end: datetime) -> int:
    return sum(1 for a in arrivals if start <= a < end)


def _quantile(sorted_counts: Sequence[int], q: float) -> int:
    i = int(math.floor(q * (len(sorted_counts) - 1) + 0.5))
    return sorted_counts[max(0, min(len(sorted_counts) - 1, i))]


def forecast_day(day: date, arrivals: Mapping[str, Sequence[datetime]], minutes_by_hour: Mapping[datetime, int],
                 *, tz: ZoneInfo) -> list[BandForecast]:
    """Every band of ``day``, from the watched bands of the ``HISTORY_DAYS`` before it. A band with fewer than
    ``MIN_DAYS`` watched days states nothing."""
    watched: list[tuple[tuple[int, int], datetime, datetime]] = []
    for back in range(1, HISTORY_DAYS + 1):
        for band in BANDS:
            ws, we = band_window(day - timedelta(days=back), band, tz)
            if band_coverage(minutes_by_hour, ws, we) >= MIN_COVERAGE:
                watched.append((band, ws, we))
    hours = sum(b[1] - b[0] for b, _, _ in watched)
    out: list[BandForecast] = []
    for subject in SUBJECTS:
        seen = arrivals.get(subject) or ()
        counts: dict[tuple[int, int], list[int]] = {b: [] for b in BANDS}
        for band, ws, we in watched:
            counts[band].append(count_in(seen, ws, we))
        rate = (sum(sum(c) for c in counts.values()) + 0.5) / (hours + 1.0)   # arrivals per watched hour
        for band in BANDS:
            c = sorted(counts[band])
            if len(c) < MIN_DAYS:
                continue
            ws, we = band_window(day, band, tz)
            counted = subject in COUNTED
            out.append(BandForecast(
                subject=subject, local_date=day, band_start=band[0], band_end=band[1], window_start=ws, window_end=we,
                p=clamp((sum(1 for n in c if n > 0) + 1.0) / (len(c) + 2.0)),
                flat_p=clamp(1.0 - math.exp(-rate * (band[1] - band[0]))),
                count_low=_quantile(c, RANGE_LOW_Q) if counted else None,
                count_high=_quantile(c, RANGE_HIGH_Q) if counted else None,
                support_days=len(c)))
    return out


def score(count: int, coverage: float) -> str:
    """met if it came; missed only when the camera watched enough of the band to have seen it."""
    if count > 0:
        return "met"
    return "missed" if coverage >= MIN_COVERAGE else "unscorable"


def in_range(count: int, coverage: float, low: Optional[int], high: Optional[int]) -> Optional[bool]:
    """None when there is no range, or when a half-watched band's count is only a lower bound."""
    if low is None or high is None or coverage < MIN_COVERAGE:
        return None
    return low <= count <= high


def skill(rows: Iterable[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """How much less wrong than the flat guess, over graded rows. None under ``SKILL_MIN_N`` rows."""
    graded = [r for r in rows if r.get("status") in ("met", "missed")]
    if len(graded) < SKILL_MIN_N:
        return None
    mine = sum(log_loss(float(r["p"]), r["status"] == "met", P_MIN) for r in graded)
    flat = sum(log_loss(float(r["flat_p"]), r["status"] == "met", P_MIN) for r in graded)
    return {"n": len(graded), "percent_better_than_flat": round(100.0 * (1.0 - mine / flat))}
