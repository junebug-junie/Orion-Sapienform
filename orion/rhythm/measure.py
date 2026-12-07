"""Collapse clock rows to ticks and measure one window (R10, R11, R24).

Rows that share an ``occurred_at`` or a tick id are one tick. ``rate_period_sec`` is
the window length divided by the tick count (the mean rate). ``last_event_phase``
uses the median tick gap as its period, so a missed tick does not move the phase.
The spread is the population coefficient of variation of the gaps between ticks
(``pstdev / mean``), so a Poisson clock sits at 1. Fewer than two ticks, or a
median gap of 0, stores null periods and ``burst`` — never 0. A clock whose
spread is at least ``PHASE_SPREAD_MAX`` (0.9; event-driven, not a steady
period) stores a null phase on purpose (R11). A median gap below
``PHASE_MIN_PERIOD_SEC`` (60 s) also stores a null phase, so sub-minute
sampling jitter does not invent a usable period (#4528 Orion r2).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from statistics import mean, median, pstdev
from typing import Mapping
from zoneinfo import ZoneInfo

UTC = timezone.utc
DENVER = ZoneInfo("America/Denver")
# Phase is counted from this instant, not from the sliding window start (#4502).
# Two Denver days of the same rhythm then share a phase a listen can use.
PHASE_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
# Phase needs a steady period. Spread at or above this is event-driven (R11).
# 0.9 leaves headroom under 1.0 so a clock that sits near 1.0 does not flip
# phase on and off day to day (Orion r2 on PR #4528).
PHASE_SPREAD_MAX = 0.9
# Gaps shorter than this are sampling jitter, not a period a listen can use.
PHASE_MIN_PERIOD_SEC = 60.0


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
) -> MeasureResult:
    """Measure ticks inside ``[window_start, window_end)``.

    ``active_day_share`` is how many of the 24 Denver hours of the day contain a tick,
    divided by 24. ``hourly_tick_shares`` is the fraction of ticks in each Denver hour.
    ``last_event_phase`` is how far the last tick sits into the median tick gap,
    counted from ``PHASE_EPOCH`` (Unix epoch). The mean rate (window length over
    tick count) stays on ``rate_period_sec`` and is not the phase period: that
    mean jumps when one tick is missed. Phase is stored only when the clock is
    not a burst, the spread is below PHASE_SPREAD_MAX, and the median gap is at
    least PHASE_MIN_PERIOD_SEC. Event-driven or sub-minute clocks get a null
    phase on purpose (R11; Orion r2 on PR #4528). A sliding window start is not the
    origin: that origin moves every Denver day (#4502).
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
        if spread < PHASE_SPREAD_MAX and gap_out >= PHASE_MIN_PERIOD_SEC:
            phase = phase_of_last(inside[-1], gap_out)
        else:
            phase = None
    shares = _hourly_shares(inside)
    active = sum(1 for share in shares if share > 0) / 24.0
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
    )


def phase_of_last(last_tick: datetime | str, period_sec: float) -> float:
    """Fraction of ``period_sec`` the last tick sits at, from ``PHASE_EPOCH``.

    The result is in ``[0, 1)``. Callers pass the median tick gap. The mean rate
    (window length over tick count) is stored on ``rate_period_sec`` and is not
    this period: it jumps when one tick is missed. A burst, or a clock whose
    spread is at least PHASE_SPREAD_MAX, or whose median gap is below
    PHASE_MIN_PERIOD_SEC, does not call this. Those store a null phase on
    purpose (R11).
    """

    if period_sec <= 0:
        raise ValueError("phase period must be positive")
    elapsed = (_utc(last_tick) - PHASE_EPOCH).total_seconds()
    return (elapsed % period_sec) / period_sec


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
            if (
                spread < PHASE_SPREAD_MAX
                and median_gap >= PHASE_MIN_PERIOD_SEC
                and isinstance(last, (datetime, str))
            ):
                phase = phase_of_last(last, median_gap)
            else:
                phase = None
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
