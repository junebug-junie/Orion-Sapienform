"""Collapse clock rows to ticks and measure one window (R10, R11, R24).

Rows that share an ``occurred_at`` or a tick id are one tick. ``rate_period_sec`` is
the window length divided by the tick count (the mean rate). ``last_event_phase``
uses the median tick gap as its period, so a missed tick does not move the phase.
The spread is the population coefficient of variation of the gaps between ticks
(``pstdev / mean``), so a Poisson clock sits at 1. Fewer than two ticks, or a
median gap of 0, stores null periods and ``burst`` — never 0. A clock whose
spread is at least 1 (event-driven, not a steady period) stores a null phase
on purpose (R11). A fresh phase is stored only when the spread is below
``PHASE_SPREAD_MAX`` (0.9) and the median gap is at least
``PHASE_MIN_GAP_SEC`` (30 s). Spread in ``[0.9, 1)`` keeps yesterday's phase
when the caller passes one, and stores null otherwise, so a spread that
wobbles across 1 does not flip the phase on and off.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from statistics import mean, median, pstdev
from typing import Mapping
from zoneinfo import ZoneInfo

UTC = timezone.utc
DENVER = ZoneInfo("America/Denver")
# Phase is counted from this instant, not from the sliding window start (#4502).
# Two Denver days of the same rhythm then share a phase a listen can use.
PHASE_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
# Fresh phase only below this. At or above 1.0 the phase is null (R11).
# The band [0.9, 1) keeps yesterday's phase when one was stored, else null.
# vision_percept sat on the old gate (phase iff spread < 1) and flipped
# whenever a day's spread crossed 1.
PHASE_SPREAD_MAX = 0.9
# 30 s is the shortest median gap with a day-scale phase. attention_frames
# (~2 s) and vision_scene_inventory (~5 s) sit under it: the fraction of a
# 2 s slot is which millisecond the last row landed, and that jumps every
# Denver day. It is not a phase a listener can use.
PHASE_MIN_GAP_SEC = 30.0
# A copied phase is kept only when its origin window ended within this many
# Denver days of the window being measured. Older than that stores null.
PHASE_CARRY_MAX_DAYS = 2
# A real table that returns zero rows in the window is a skip, not a measured
# silence (#4998). A stopped writer stays distinct from a 1-tick burst.
NO_ROWS_SKIP_REASON = "no_rows"
# A non-burst clock whose ticks span less than half the window is marked as
# partial coverage (#5010), so a 72 h retention table (~21% of a 14-day window)
# is not read as fourteen days of rhythm.
PARTIAL_COVERAGE_THRESHOLD = 0.5


@dataclass(frozen=True)
class MeasureResult:
    """One window's measured rhythm. Load holds are filled by the reducer, not here."""

    window_start: datetime
    window_end: datetime
    window_length_sec: float
    tick_count: int
    rate_period_sec: float | None
    median_tick_gap_sec: float | None
    spread: float | None
    active_day_share: float
    hourly_tick_shares: tuple[float, ...]
    last_event_phase: float | None
    burst: bool
    source_first_tick_at: datetime | None
    source_coverage_sec: float | None
    skip_reason: str | None = None
    coverage_share: float | None = None
    partial_coverage: bool = False


def coverage_share(
    source_coverage_sec: float | None,
    window_length_sec: float | None,
) -> float | None:
    """Fraction of ``window_length_sec`` spanned by ``source_coverage_sec``, or None."""
    if source_coverage_sec is None or window_length_sec is None:
        return None
    try:
        span = float(source_coverage_sec)
        length = float(window_length_sec)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(span) and math.isfinite(length)) or length <= 0 or span < 0:
        return None
    return span / length


def is_partial_coverage(
    source_coverage_sec: float | None,
    window_length_sec: float | None,
    *,
    burst: bool = False,
    skip_reason: str | None = None,
) -> bool:
    """True when a measured (non-burst, non-skipped) clock spans less than half the window (#5010).

    Skipped rows (including ``no_rows``), burst rows (a single tick always has
    0 s span), rows with no recorded coverage (pre-v2), and zero-length windows
    return False.
    """
    if skip_reason or burst:
        return False
    share = coverage_share(source_coverage_sec, window_length_sec)
    if share is None:
        return False
    return share < PARTIAL_COVERAGE_THRESHOLD


def collapse_to_ticks(
    timestamps: list[datetime | str] | tuple[datetime | str, ...],
    tick_key_values: list[str | None] | tuple[str | None, ...] | None = None,
) -> list[datetime]:
    """One tick per shared time or shared tick id. The tick's time is the earliest row.

    Union-find also joins two tick keys that meet only at a timestamp that is not
    either key's earliest row. The measure SQL does not. It groups by tick key,
    then by time, so that rarer join stays here. Ticks that do not need it match
    ``measure_from_aggregate(aggregate_fields(...))``.
    """

    stamps: list[datetime | str] = list(timestamps)
    keys: list[str | None]
    if tick_key_values is None:
        keys = [None] * len(stamps)
    else:
        keys = list(tick_key_values)
    if len(stamps) != len(keys):
        raise ValueError("timestamps and tick_key_values must be the same length")

    parent = list(range(len(stamps)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_time: dict[datetime, int] = {}
    by_key: dict[str, int] = {}
    for i, (stamp, key) in enumerate(zip(stamps, keys)):
        instant = _utc(stamp)
        prior = by_time.get(instant)
        if prior is None:
            by_time[instant] = i
        else:
            union(i, prior)
        if key:
            prior_key = by_key.get(key)
            if prior_key is None:
                by_key[key] = i
            else:
                union(i, prior_key)

    groups: dict[int, list[datetime]] = {}
    for i, stamp in enumerate(stamps):
        groups.setdefault(find(i), []).append(_utc(stamp))
    ticks = [min(group) for group in groups.values()]
    ticks.sort()
    return ticks


def measure_ticks(
    ticks: list[datetime | str] | tuple[datetime | str, ...],
    window_start: datetime,
    window_end: datetime,
    *,
    previous_phase: float | None = None,
) -> MeasureResult:
    """Measure ticks inside ``[window_start, window_end)``.

    ``active_day_share`` is how many of the 24 Denver hours of the day contain a tick,
    divided by 24. ``hourly_tick_shares`` is the fraction of ticks in each Denver hour.
    ``last_event_phase`` is how far the last tick sits into the median tick gap,
    counted from ``PHASE_EPOCH`` (Unix epoch). The mean rate (window length over
    tick count) stays on ``rate_period_sec`` and is not the phase period: that
    mean jumps when one tick is missed.     Phase is stored only when the clock is not a burst. A fresh phase needs
    spread below PHASE_SPREAD_MAX and a median gap of at least PHASE_MIN_GAP_SEC.
    Spread in [0.9, 1) keeps ``previous_phase`` when the caller has yesterday's
    value, and stores null otherwise. Spread at least 1, or a gap under 30 s,
    stores null (R11). A sliding window start is not the origin: that origin
    moves every Denver day (#4502).
    """

    start = _utc(window_start)
    end = _utc(window_end)
    if end < start:
        raise ValueError("window_end is before window_start")
    inside = sorted(_utc(tick) for tick in ticks if start <= _utc(tick) < end)
    length = (end - start).total_seconds()
    gaps = [(b - a).total_seconds() for a, b in zip(inside, inside[1:])]
    gap_median = median(gaps) if gaps else None
    burst = len(inside) < 2 or gap_median == 0
    if burst:
        rate: float | None = None
        gap_out: float | None = None
        spread: float | None = None
        phase: float | None = None
    else:
        assert gap_median is not None
        rate = length / len(inside)
        gap_out = float(gap_median)
        gap_mean = mean(gaps)
        spread = pstdev(gaps) / gap_mean
        phase = resolve_phase(spread, gap_out, inside[-1], previous_phase)
    shares = _hourly_shares(inside)
    active = sum(1 for share in shares if share > 0) / 24.0
    source_first = inside[0] if inside else None
    source_last = inside[-1] if inside else None
    _, source_coverage = _tick_span(source_first, source_last)
    skip_reason = NO_ROWS_SKIP_REASON if len(inside) == 0 else None
    cov_share = coverage_share(source_coverage, length)
    partial = is_partial_coverage(
        source_coverage, length, burst=burst, skip_reason=skip_reason
    )
    return MeasureResult(
        window_start=window_start,
        window_end=window_end,
        window_length_sec=length,
        tick_count=len(inside),
        rate_period_sec=rate,
        median_tick_gap_sec=gap_out,
        spread=spread,
        active_day_share=active,
        hourly_tick_shares=shares,
        last_event_phase=phase,
        burst=burst,
        source_first_tick_at=source_first,
        source_coverage_sec=source_coverage,
        skip_reason=skip_reason,
        coverage_share=cov_share,
        partial_coverage=partial,
    )


def carry_origin_allowed(
    origin: datetime,
    window_end: datetime,
    *,
    max_days: int = PHASE_CARRY_MAX_DAYS,
) -> bool:
    """True when ``origin`` is a Denver day strictly before ``window_end``, at most ``max_days`` back."""
    gap = (window_end.astimezone(DENVER).date() - origin.astimezone(DENVER).date()).days
    return 0 < gap <= max_days


def phase_was_carried(
    spread: float | None,
    phase: float | None,
    previous: float | None,
) -> bool:
    """True when this window kept ``previous`` instead of computing a fresh phase."""
    if spread is None or phase is None or previous is None:
        return False
    if spread < PHASE_SPREAD_MAX or spread >= 1.0:
        return False
    return abs(float(phase) - float(previous)) < 1e-9


def phase_of_last(last_tick: datetime | str, period_sec: float) -> float:
    """Fraction of ``period_sec`` the last tick sits at, from ``PHASE_EPOCH``.

    The result is in ``[0, 1)``. Callers pass the median tick gap. The mean rate
    (window length over tick count) is stored on ``rate_period_sec`` and is not
    this period: it jumps when one tick is missed. A burst, a clock whose
    spread is at least 1, or whose median gap is below PHASE_MIN_GAP_SEC,
    does not call this for a fresh phase. ``resolve_phase`` decides.
    """

    if period_sec <= 0:
        raise ValueError("phase period must be positive")
    elapsed = (_utc(last_tick) - PHASE_EPOCH).total_seconds()
    return (elapsed % period_sec) / period_sec


def resolve_phase(
    spread: float | None,
    median_gap: float | None,
    last_tick: datetime | str | None,
    previous_phase: float | None = None,
) -> float | None:
    """Phase for one window, or null when the period is not steady enough.

    Fresh phase when ``spread < 0.9`` and the median gap is at least 30 s.
    Null when ``spread >= 1`` or the gap is under 30 s. In ``[0.9, 1)`` keep
    ``previous_phase`` when it sits in ``[0, 1)``, else null. That band is
    where vision_percept flipped: a spread that crossed 1 turned phase on
    and off. The 30 s floor drops attention_frames (~2 s) and scene inventory
    (~5 s), whose last-tick fraction is which millisecond the last row landed.
    """

    if spread is None or median_gap is None or median_gap < PHASE_MIN_GAP_SEC:
        return None
    if spread >= 1.0:
        return None
    if spread < PHASE_SPREAD_MAX:
        if last_tick is None or not isinstance(last_tick, (datetime, str)):
            return None
        return phase_of_last(last_tick, median_gap)
    if previous_phase is None:
        return None
    kept = float(previous_phase)
    if kept < 0.0 or kept >= 1.0:
        return None
    return kept


def _tick_span(
    first: datetime | None, last: datetime | None
) -> tuple[datetime | None, float | None]:
    """Earliest tick and the seconds from it to the latest. Empty is null."""
    if first is None or last is None:
        return None, None
    span = (last - first).total_seconds()
    if span < 0:
        return first, None
    return first, span


def aggregate_fields(ticks: list[datetime | str] | tuple[datetime | str, ...]) -> dict[str, object]:
    """One-row shape of the SQL collapse: counts and gap stats, not the source rows.

    ``_source_sql`` computes this in Postgres. Tests build the same dict from tick
    times and pass it through ``measure_from_aggregate``.
    """

    ordered = sorted(_utc(tick) for tick in ticks)
    gaps = [(b - a).total_seconds() for a, b in zip(ordered, ordered[1:])]
    hours = [0] * 24
    for tick in ordered:
        hours[tick.astimezone(DENVER).hour] += 1
    fields: dict[str, object] = {
        "raw_rows": len(ordered),
        "tick_count": len(ordered),
        "first_tick": ordered[0] if ordered else None,
        "last_tick": ordered[-1] if ordered else None,
        "median_gap": median(gaps) if gaps else None,
        "gap_sd": pstdev(gaps) if gaps else None,
        "gap_mean": mean(gaps) if gaps else None,
    }
    for hour, count in enumerate(hours):
        fields[f"h{hour}"] = count
    return fields


def measure_from_aggregate(
    row: Mapping[str, object],
    window_start: datetime,
    window_end: datetime,
    *,
    previous_phase: float | None = None,
) -> MeasureResult:
    """Turn one SQL aggregate row into the same result ``measure_ticks`` would store."""

    start = _utc(window_start)
    end = _utc(window_end)
    if end < start:
        raise ValueError("window_end is before window_start")
    length = (end - start).total_seconds()
    tick_count = int(row["tick_count"])  # type: ignore[arg-type]
    hours = tuple(int(row[f"h{hour}"]) for hour in range(24))  # type: ignore[arg-type]
    total = sum(hours)
    if total == 0:
        shares = tuple(0.0 for _ in range(24))
    else:
        shares = tuple(count / total for count in hours)
    active = sum(1 for count in hours if count > 0) / 24.0
    median_gap = _optional_float(row.get("median_gap"))
    gap_sd = _optional_float(row.get("gap_sd"))
    gap_mean = _optional_float(row.get("gap_mean"))
    burst = tick_count < 2 or median_gap is None or median_gap == 0
    if burst:
        rate: float | None = None
        gap_out: float | None = None
        spread: float | None = None
        phase: float | None = None
    else:
        assert median_gap is not None
        rate = length / tick_count
        gap_out = median_gap
        last = row.get("last_tick")
        if gap_mean is None or gap_mean == 0 or gap_sd is None or last is None:
            spread = None
            phase = None
        else:
            spread = gap_sd / gap_mean
            phase = resolve_phase(
                spread,
                gap_out,
                last if isinstance(last, (datetime, str)) else None,
                previous_phase,
            )
    first_raw = row.get("first_tick")
    last_raw = row.get("last_tick")
    source_first = _utc(first_raw) if isinstance(first_raw, (datetime, str)) and tick_count > 0 else None
    source_last = _utc(last_raw) if isinstance(last_raw, (datetime, str)) and tick_count > 0 else None
    _, source_coverage = _tick_span(source_first, source_last)
    skip_reason = NO_ROWS_SKIP_REASON if tick_count == 0 else None
    cov_share = coverage_share(source_coverage, length)
    partial = is_partial_coverage(
        source_coverage, length, burst=burst, skip_reason=skip_reason
    )
    return MeasureResult(
        window_start=window_start,
        window_end=window_end,
        window_length_sec=length,
        tick_count=tick_count,
        rate_period_sec=rate,
        median_tick_gap_sec=gap_out,
        spread=spread,
        active_day_share=active,
        hourly_tick_shares=shares,
        last_event_phase=phase,
        burst=burst,
        source_first_tick_at=source_first,
        source_coverage_sec=source_coverage,
        skip_reason=skip_reason,
        coverage_share=cov_share,
        partial_coverage=partial,
    )


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)  # type: ignore[arg-type]


def _hourly_shares(ticks: list[datetime]) -> tuple[float, ...]:
    counts = [0] * 24
    for tick in ticks:
        counts[tick.astimezone(DENVER).hour] += 1
    total = sum(counts)
    if total == 0:
        return tuple(0.0 for _ in range(24))
    return tuple(count / total for count in counts)


def _utc(stamp: datetime | str) -> datetime:
    """Timezone-aware UTC. An ISO-8601 string is accepted. Anything else raises."""
    parsed = _as_datetime(stamp)
    if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
        raise ValueError("timestamps must be timezone-aware")
    return parsed.astimezone(UTC)


def _as_datetime(stamp: datetime | str) -> datetime:
    if isinstance(stamp, datetime):
        return stamp
    if isinstance(stamp, str):
        text = stamp.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            return datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"unparseable timestamp: {stamp!r}") from exc
    raise ValueError(f"unparseable timestamp: {stamp!r}")
