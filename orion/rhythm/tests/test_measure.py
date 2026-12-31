"""R10 measure math: collapse rows to ticks, then rate period, median gap, and spread."""

from __future__ import annotations

import re
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from orion.rhythm.measure import collapse_to_ticks, measure_ticks

UTC = timezone.utc
DENVER = ZoneInfo("America/Denver")
START = datetime(2026, 1, 1, tzinfo=UTC)


def _window(seconds: float = 100.0) -> tuple[datetime, datetime]:
    return START, START + timedelta(seconds=seconds)


def _at(*seconds: float) -> list[datetime]:
    return [START + timedelta(seconds=s) for s in seconds]


def test_burst_when_fewer_than_two_ticks():
    start, end = _window()
    for ticks in ([], _at(10)):
        result = measure_ticks(ticks, start, end)
        assert result.burst is True
        assert result.tick_count == len(ticks)
        assert result.rate_period_sec is None
        assert result.median_tick_gap_sec is None
        assert result.spread is None
        assert result.last_event_phase is None
        assert result.window_length_sec == pytest.approx(100.0)


def test_burst_when_median_gap_is_zero():
    start, end = _window()
    result = measure_ticks(_at(10, 10), start, end)
    assert result.burst is True
    assert result.tick_count == 2
    assert result.rate_period_sec is None
    assert result.median_tick_gap_sec is None
    assert result.spread is None
    assert result.last_event_phase is None


def test_rate_period_is_window_length_over_tick_count():
    start, end = _window(100)
    # Uneven gaps, so the rate period is not the median gap.
    result = measure_ticks(_at(0, 10, 30, 70), start, end)
    assert result.burst is False
    assert result.tick_count == 4
    assert result.rate_period_sec == pytest.approx(25.0)
    assert result.median_tick_gap_sec == pytest.approx(20.0)


def test_spread_is_population_cv_of_tick_gaps():
    start, end = _window(100)
    result = measure_ticks(_at(0, 10, 30, 70), start, end)
    gaps = [10.0, 20.0, 40.0]
    expected = statistics.pstdev(gaps) / statistics.mean(gaps)
    assert result.spread == pytest.approx(expected)
    assert result.spread != pytest.approx(statistics.stdev(gaps) / statistics.mean(gaps))


def test_spread_is_zero_when_gaps_are_equal():
    start, end = _window(90)
    result = measure_ticks(_at(0, 30, 60), start, end)
    assert result.burst is False
    assert result.spread == pytest.approx(0.0)
    assert result.rate_period_sec == pytest.approx(30.0)
    assert result.median_tick_gap_sec == pytest.approx(30.0)


def test_ticks_outside_the_window_are_dropped():
    start, end = _window(100)
    result = measure_ticks(_at(-10, 10, 40, 100), start, end)
    assert result.tick_count == 2
    assert result.burst is False
    assert result.rate_period_sec == pytest.approx(50.0)
    assert result.median_tick_gap_sec == pytest.approx(30.0)


def test_hourly_shares_and_active_day_share_use_denver_hours():
    # 2026-12-05 07:30 UTC is 00:30 in Denver (MST, UTC-7). 19:30 UTC is 12:30.
    start = datetime(2026, 12, 5, tzinfo=UTC)
    end = datetime(2026, 12, 6, tzinfo=UTC)
    noon = datetime(2026, 12, 5, 19, 30, tzinfo=UTC)
    midnight = datetime(2026, 12, 5, 7, 30, tzinfo=UTC)
    later_noon = datetime(2026, 12, 5, 19, 45, tzinfo=UTC)
    result = measure_ticks([midnight, noon, later_noon], start, end)
    assert result.burst is False
    assert result.hourly_tick_shares[0] == pytest.approx(1 / 3)
    assert result.hourly_tick_shares[12] == pytest.approx(2 / 3)
    assert sum(result.hourly_tick_shares) == pytest.approx(1.0)
    assert result.active_day_share == pytest.approx(2 / 24)
    assert result.hourly_tick_shares[0] > 0
    denver_hours = {
        midnight.astimezone(DENVER).hour,
        noon.astimezone(DENVER).hour,
    }
    assert denver_hours == {0, 12}


def test_last_event_phase_uses_the_median_gap_not_the_mean_rate():
    from orion.rhythm.measure import PHASE_EPOCH, phase_of_last

    # 7 s past midnight, so the window start is not on the same grid as the
    # Unix epoch. One gap is 120 s (above PHASE_MIN_GAP_SEC). The mean rate
    # is the 400 s window over two ticks (200 s). Phase uses the median gap.
    start = START + timedelta(seconds=7)
    end = start + timedelta(seconds=400)
    last = start + timedelta(seconds=160)
    result = measure_ticks([start + timedelta(seconds=40), last], start, end)
    assert result.spread == pytest.approx(0.0)
    assert result.rate_period_sec == pytest.approx(200.0)
    assert result.median_tick_gap_sec == pytest.approx(120.0)
    assert result.last_event_phase == pytest.approx(phase_of_last(last, 120.0))
    assert result.last_event_phase != pytest.approx(phase_of_last(last, result.rate_period_sec))
    sliding = ((last - start).total_seconds() % 120.0) / 120.0
    assert PHASE_EPOCH == datetime(1970, 1, 1, tzinfo=UTC)
    assert result.last_event_phase != pytest.approx(sliding)


def test_phase_matches_across_adjacent_denver_days():
    """A regular clock keeps its phase when the window slides one Denver day.

    The period divides the 14-day window, so the measured rate is that period
    on both days. It does not divide a day, so a phase counted from the
    sliding window start moves. A phase counted from the Unix epoch does not.
    """
    period = 10080.0
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    end_a = datetime(2026, 12, 6, tzinfo=DENVER).astimezone(UTC)
    end_b = datetime(2026, 12, 7, tzinfo=DENVER).astimezone(UTC)

    def ticks_for(end: datetime) -> list[datetime]:
        start = end - timedelta(days=14)
        first = int((start - epoch).total_seconds() // period) + 1
        last = int((end - epoch).total_seconds() // period)
        return [epoch + timedelta(seconds=n * period) for n in range(first, last + 1)]

    def sliding(result, ticks: list[datetime], end: datetime) -> float:
        start = end - timedelta(days=14)
        inside = [tick for tick in ticks if start <= tick < end]
        rate = result.rate_period_sec
        assert rate is not None
        elapsed = (inside[-1] - start).total_seconds()
        return (elapsed % rate) / rate

    ticks_a = ticks_for(end_a)
    ticks_b = ticks_for(end_b)
    day_a = measure_ticks(ticks_a, end_a - timedelta(days=14), end_a)
    day_b = measure_ticks(ticks_b, end_b - timedelta(days=14), end_b)
    assert day_a.burst is False and day_b.burst is False
    assert day_a.rate_period_sec == pytest.approx(period)
    assert day_b.rate_period_sec == pytest.approx(period)
    assert day_a.last_event_phase == pytest.approx(day_b.last_event_phase)
    assert sliding(day_a, ticks_a, end_a) != pytest.approx(sliding(day_b, ticks_b, end_b))


def test_dropped_tick_keeps_phase_when_the_median_gap_stays():
    """One missed tick changes the mean rate. The median gap, and the phase, stay.

    The series is one tick every ``period`` seconds from the Unix epoch, so
    every tick sits at phase 0 when the period is that gap. Dropping an
    interior tick doubles one gap. The median of the rest is still ``period``.
    Day-over-day phase stays the phase of the full series.
    """
    from orion.rhythm.measure import phase_of_last

    period = 10080.0
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    end_a = datetime(2026, 12, 6, tzinfo=DENVER).astimezone(UTC)
    end_b = datetime(2026, 12, 7, tzinfo=DENVER).astimezone(UTC)

    def ticks_for(end: datetime) -> list[datetime]:
        start = end - timedelta(days=14)
        first = int((start - epoch).total_seconds() // period) + 1
        last = int((end - epoch).total_seconds() // period)
        return [epoch + timedelta(seconds=n * period) for n in range(first, last + 1)]

    full_a = ticks_for(end_a)
    full_b = ticks_for(end_b)
    dropped_b = full_b[:10] + full_b[11:]
    day_a = measure_ticks(full_a, end_a - timedelta(days=14), end_a)
    day_b = measure_ticks(full_b, end_b - timedelta(days=14), end_b)
    day_miss = measure_ticks(dropped_b, end_b - timedelta(days=14), end_b)
    assert day_a.median_tick_gap_sec == pytest.approx(period)
    assert day_miss.median_tick_gap_sec == pytest.approx(period)
    assert day_miss.rate_period_sec != pytest.approx(day_b.rate_period_sec)
    assert day_miss.spread is not None and day_miss.spread < 1
    assert day_miss.last_event_phase == pytest.approx(day_a.last_event_phase)
    assert day_miss.last_event_phase == pytest.approx(day_b.last_event_phase)
    assert day_miss.rate_period_sec is not None
    rate_phase = phase_of_last(dropped_b[-1], day_miss.rate_period_sec)
    assert day_miss.last_event_phase != pytest.approx(rate_phase)


def test_last_event_phase_is_null_when_spread_is_at_least_one():
    start, end = _window(200)
    # Gaps 1, 1, 100. Population CV is above 1, so R11 stores no phase.
    result = measure_ticks(_at(0, 1, 2, 102), start, end)
    assert result.burst is False
    assert result.spread is not None and result.spread >= 1
    assert result.last_event_phase is None


def test_last_event_phase_is_null_when_spread_is_near_one():
    """Spread just under 1.0 used to flip phase day to day at the old gate."""
    from orion.rhythm.measure import PHASE_SPREAD_MAX

    start, end = _window(2000)
    # Gaps 120, 120, 760 → population CV ~0.905, above PHASE_SPREAD_MAX and below 1.
    result = measure_ticks(_at(0, 120, 240, 1000), start, end)
    assert result.burst is False
    assert result.spread is not None
    assert PHASE_SPREAD_MAX <= result.spread < 1
    assert result.last_event_phase is None


def test_last_event_phase_is_null_when_median_gap_is_under_30s():
    from orion.rhythm.measure import PHASE_MIN_GAP_SEC

    start, end = _window(200)
    # Steady 4 s gaps: usable CV, unusable period (scene_inventory-like).
    # attention_frames (~2 s) is the same shape. 30 s is the floor.
    result = measure_ticks(_at(0, 4, 8, 12, 16, 20), start, end)
    assert result.burst is False
    assert result.spread is not None and result.spread < 1
    assert result.median_tick_gap_sec == pytest.approx(4.0)
    assert result.median_tick_gap_sec < PHASE_MIN_GAP_SEC
    assert result.last_event_phase is None


def test_phase_min_gap_is_30_and_the_check_sql_matches_it():
    """The SQL floor is the Python constant. 30 s, not 60 s."""
    from orion.rhythm.measure import PHASE_MIN_GAP_SEC
    from orion.sql_migration_drift import auto_apply_refusals

    assert PHASE_MIN_GAP_SEC == 30.0
    root = Path(__file__).resolve().parents[3]
    v1 = (root / "services/orion-sql-db/manual_migration_rhythm_clock_measure_v1.sql").read_text()
    v2 = (root / "services/orion-sql-db/manual_migration_rhythm_clock_measure_v2.sql").read_text()
    hand = (root / "scripts/sql/2026-12-07_rhythm_clock_measure_phase_check.sql").read_text()
    vision = (
        root / "services/orion-sql-db/manual_migration_vision_scene_inventory_observed_at_idx.sql"
    ).read_text()
    def code(text: str) -> str:
        return "\n".join(line.split("--", 1)[0] for line in text.splitlines())

    floor = str(int(PHASE_MIN_GAP_SEC))
    for sql in (code(v1), code(hand)):
        assert f">= {floor}" in sql
        assert f"< {floor}" in sql
    names = ("rhythm_clock_measure_regular_phase", "rhythm_clock_measure_coverage")
    for name in names:
        assert f"DROP CONSTRAINT IF EXISTS {name}" in code(hand)
        assert f"ADD CONSTRAINT {name} CHECK" in code(hand)
    assert "VALIDATE" not in code(hand).upper()
    assert "DROP CONSTRAINT" not in code(v2)
    assert "services/orion-sql-db" not in str(
        root / "scripts/sql/2026-12-07_rhythm_clock_measure_phase_check.sql"
    ).replace(str(root) + "/", "")
    assert auto_apply_refusals(v2, {"rhythm_clock_measure"}) == []
    assert auto_apply_refusals(vision, {"vision_scene_inventory"}) == []
    assert "manual_migration_rhythm_clock_measure_v2.sql" < (
        "manual_migration_vision_scene_inventory_observed_at_idx.sql"
    )


def test_carry_stops_after_two_denver_days():
    from orion.rhythm.measure import PHASE_CARRY_MAX_DAYS, carry_origin_allowed

    end = datetime(2026, 12, 6, 7, 0, tzinfo=UTC)
    assert PHASE_CARRY_MAX_DAYS == 2
    assert carry_origin_allowed(end - timedelta(days=1), end)
    assert carry_origin_allowed(end - timedelta(days=2), end)
    assert not carry_origin_allowed(end - timedelta(days=3), end)
    assert not carry_origin_allowed(end, end)


def test_spread_band_keeps_yesterdays_phase():
    """0.9 <= spread < 1 keeps yesterday, and stores null when there is none."""
    from orion.rhythm.measure import aggregate_fields, measure_from_aggregate

    start, end = _window(2000)
    ticks = _at(0, 120, 240, 1000)
    fields = aggregate_fields(ticks)
    bare = measure_from_aggregate(fields, start, end)
    assert bare.spread is not None and 0.9 <= bare.spread < 1
    assert bare.last_event_phase is None
    kept = measure_from_aggregate(fields, start, end, previous_phase=0.42)
    assert kept.last_event_phase == pytest.approx(0.42)
    dropped = measure_ticks(ticks, start, end, previous_phase=0.42)
    assert dropped.last_event_phase == pytest.approx(0.42)


def test_collapse_merges_same_time_or_same_tick_key():
    t1 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 1, 0, 1, tzinfo=UTC)
    t3 = datetime(2026, 1, 1, 0, 2, tzinfo=UTC)
    assert collapse_to_ticks([t1, t1], ["a", "b"]) == [t1]
    assert collapse_to_ticks([t2, t1], ["a", "a"]) == [t1]
    assert collapse_to_ticks([t1, t2], ["a", "b"]) == [t1, t2]
    # Same time joins a and b; the shared key then pulls in t3.
    assert collapse_to_ticks([t1, t1, t3], ["a", "b", "b"]) == [t1]
    assert collapse_to_ticks([t1, t2], [None, None]) == [t1, t2]


def test_zero_ticks_have_an_empty_daily_shape():
    start, end = _window()
    result = measure_ticks([], start, end)
    assert result.hourly_tick_shares == (0.0,) * 24
    assert result.active_day_share == pytest.approx(0.0)


def test_measure_model_round_trip_and_burst_contract():
    from orion.schemas.rhythm import RhythmClockMeasureV1

    start, end = _window(360)
    result = measure_ticks(_at(0, 120, 240), start, end)
    row = RhythmClockMeasureV1(
        clock_id="orion-mind.prime_tick",
        window_start=result.window_start,
        window_end=result.window_end,
        window_length_sec=result.window_length_sec,
        tick_count=result.tick_count,
        rate_period_sec=result.rate_period_sec,
        median_tick_gap_sec=result.median_tick_gap_sec,
        spread=result.spread,
        active_day_share=result.active_day_share,
        hourly_tick_shares=list(result.hourly_tick_shares),
        last_event_phase=result.last_event_phase,
        load_holds_ge_10m=None,
        burst=result.burst,
    )
    assert row.burst is False
    assert len(row.hourly_tick_shares) == 24

    short = row.model_dump()
    short["hourly_tick_shares"] = [0.0] * 23
    with pytest.raises(ValidationError):
        RhythmClockMeasureV1.model_validate(short)

    burst = measure_ticks(_at(5), start, end)
    quiet = RhythmClockMeasureV1(
        clock_id="orion-mind.prime_tick",
        window_start=burst.window_start,
        window_end=burst.window_end,
        window_length_sec=burst.window_length_sec,
        tick_count=burst.tick_count,
        rate_period_sec=None,
        median_tick_gap_sec=None,
        spread=None,
        active_day_share=burst.active_day_share,
        hourly_tick_shares=list(burst.hourly_tick_shares),
        last_event_phase=None,
        load_holds_ge_10m=2,
        burst=True,
    )
    assert quiet.load_holds_ge_10m == 2
    zero_period = quiet.model_dump()
    zero_period["rate_period_sec"] = 0.0
    with pytest.raises(ValidationError):
        RhythmClockMeasureV1.model_validate(zero_period)


def _sql_group_ticks(times: list[datetime], keys: list[str | None]) -> list[datetime]:
    """The measure SQL: group by tick key, then one row per distinct time.

    This does not join two keys that share only a non-minimal timestamp.
    ``collapse_to_ticks`` still does that rarer join.
    """

    buckets: dict[str, list[datetime]] = {}
    for stamp, key in zip(times, keys):
        buckets.setdefault(key if key else stamp.isoformat(), []).append(stamp)
    return sorted({min(group) for group in buckets.values()})


def _same_measure(left, right) -> None:
    assert left.tick_count == right.tick_count
    assert left.burst is right.burst
    assert left.skip_reason == right.skip_reason
    assert left.partial_coverage is right.partial_coverage
    assert left.window_length_sec == pytest.approx(right.window_length_sec)
    assert left.active_day_share == pytest.approx(right.active_day_share)
    assert left.hourly_tick_shares == pytest.approx(right.hourly_tick_shares)
    for name in (
        "rate_period_sec",
        "median_tick_gap_sec",
        "spread",
        "last_event_phase",
        "source_coverage_sec",
        "coverage_share",
    ):
        got = getattr(left, name)
        want = getattr(right, name)
        if want is None:
            assert got is None
        else:
            assert got == pytest.approx(want)
    assert left.source_first_tick_at == right.source_first_tick_at


def test_aggregate_matches_measure_ticks_without_the_cross_key_join():
    """Ticks that do not need the rarer union-find join match the SQL aggregate."""
    from orion.rhythm.measure import aggregate_fields, measure_from_aggregate

    start, end = _window(200)
    times = _at(0, 20, 40, 70)
    keys = ["a", "a", "b", "c"]
    sql_ticks = _sql_group_ticks(times, keys)
    assert collapse_to_ticks(times, keys) == sql_ticks
    direct = measure_ticks(sql_ticks, start, end)
    via = measure_from_aggregate(aggregate_fields(sql_ticks), start, end)
    _same_measure(via, direct)


def test_cross_key_same_timestamp_join_is_not_what_sql_groups():
    """Two keys that meet only at a non-minimal timestamp stay two SQL ticks."""
    t1 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 1, 0, 1, tzinfo=UTC)
    t3 = datetime(2026, 1, 1, 0, 2, tzinfo=UTC)
    times = [t1, t2, t2, t3]
    keys = ["a", "a", "b", "b"]
    assert collapse_to_ticks(times, keys) == [t1]
    assert _sql_group_ticks(times, keys) == [t1, t2]


def test_sql_aggregate_matches_measure_ticks():
    from orion.rhythm.measure import aggregate_fields, measure_from_aggregate

    start, end = _window(100)
    ticks = _at(0, 10, 30, 70)
    direct = measure_ticks(ticks, start, end)
    via = measure_from_aggregate(aggregate_fields(ticks), start, end)
    _same_measure(via, direct)


def test_iso_text_timestamps_are_measured():
    start, end = _window(100)
    result = measure_ticks(
        ["2026-01-01T00:00:10+00:00", "2026-01-01T00:00:40Z"],
        start,
        end,
    )
    assert result.tick_count == 2
    assert result.burst is False
    assert result.rate_period_sec == pytest.approx(50.0)
    assert result.median_tick_gap_sec == pytest.approx(30.0)


def test_unparseable_text_timestamp_raises():
    start, end = _window(100)
    with pytest.raises(ValueError, match="unparseable"):
        measure_ticks(["not-a-timestamp"], start, end)


def test_schema_is_registered():
    from orion.schemas.registry import SCHEMA_REGISTRY, resolve
    from orion.schemas.rhythm import RHYTHM_CLOCK_MEASURE_KIND, RhythmClockMeasureV1

    assert resolve("RhythmClockMeasureV1") is RhythmClockMeasureV1
    reg = SCHEMA_REGISTRY["RhythmClockMeasureV1"]
    assert reg.model is RhythmClockMeasureV1
    assert reg.kind == RHYTHM_CLOCK_MEASURE_KIND == "rhythm.clock_measure.v1"


def test_grant_lives_outside_the_migration(repo_root):
    migration = (
        repo_root / "services/orion-sql-db/manual_migration_rhythm_clock_measure_v1.sql"
    ).read_text()
    grant = (repo_root / "scripts/sql/2026-12-05_grant_orion_readonly_rhythm.sql").read_text()
    assert "CREATE TABLE" in migration.upper()
    assert "PRIMARY KEY (clock_id, window_end)" in migration
    assert re.search(r"(?im)^\s*GRANT\b", migration) is None
    assert re.search(
        r"(?im)^\s*GRANT SELECT ON (public\.)?rhythm_clock_measure TO orion_readonly\s*;",
        grant,
    )


def test_zero_ticks_sets_no_rows_skip_reason_while_single_tick_does_not():
    """Issue #4998: zero source rows is a skip (no_rows), not a measured silence."""
    from orion.rhythm.measure import (
        NO_ROWS_SKIP_REASON,
        aggregate_fields,
        measure_from_aggregate,
    )

    start, end = _window(14 * 86400)
    empty_direct = measure_ticks([], start, end)
    empty_agg = measure_from_aggregate(aggregate_fields([]), start, end)
    _same_measure(empty_agg, empty_direct)
    assert empty_agg.tick_count == 0
    assert empty_agg.burst is True
    assert empty_agg.skip_reason == NO_ROWS_SKIP_REASON == "no_rows"
    assert empty_agg.source_first_tick_at is None
    assert empty_agg.source_coverage_sec is None
    assert empty_agg.coverage_share is None
    assert empty_agg.partial_coverage is False

    # A single real tick is burst/silent with 0 s span, not a no_rows skip.
    one_direct = measure_ticks(_at(10), start, end)
    one_agg = measure_from_aggregate(aggregate_fields(_at(10)), start, end)
    _same_measure(one_agg, one_direct)
    assert one_agg.tick_count == 1
    assert one_agg.burst is True
    assert one_agg.skip_reason is None
    assert one_agg.source_coverage_sec == pytest.approx(0.0)
    assert one_agg.coverage_share == pytest.approx(0.0)
    assert one_agg.partial_coverage is False


def test_partial_coverage_flags_short_span_and_clears_full_span():
    """Issue #5010: a non-burst clock spanning less than half the 14-day window is marked."""
    from orion.rhythm.measure import (
        PARTIAL_COVERAGE_THRESHOLD,
        aggregate_fields,
        coverage_share,
        is_partial_coverage,
        measure_from_aggregate,
    )

    window_sec = 14 * 86400.0
    start, end = _window(window_sec)
    assert PARTIAL_COVERAGE_THRESHOLD == 0.5

    # Live 2026-12-11 attention_frames case: 262,206 s in 1,209,600 s (~21.7%).
    attn_ticks = _at(0, 1000, 262206)
    attn = measure_ticks(attn_ticks, start, end)
    attn_agg = measure_from_aggregate(aggregate_fields(attn_ticks), start, end)
    _same_measure(attn_agg, attn)
    assert attn.burst is False
    assert attn.source_coverage_sec == pytest.approx(262206.0)
    assert attn.coverage_share == pytest.approx(262206.0 / window_sec)
    assert attn.partial_coverage is True

    # 72h retention (orion-field-digester.receipt_poll): 259,200 s (~21.4%).
    receipt = measure_ticks(_at(0, 1000, 259200), start, end)
    assert receipt.partial_coverage is True
    assert receipt.coverage_share == pytest.approx(259200.0 / window_sec)

    # Just under half vs exactly half vs full window.
    under_half = measure_ticks(_at(0, 1000, 604799), start, end)
    assert under_half.partial_coverage is True
    at_half = measure_ticks(_at(0, 1000, 604800), start, end)
    assert at_half.coverage_share == pytest.approx(0.5)
    assert at_half.partial_coverage is False
    full = measure_ticks(_at(0, 600000, 1200000), start, end)
    assert full.partial_coverage is False

    # Zero-length window guard (no division by zero), pre-v2 null, and non-finite guards.
    zero_win = measure_ticks([], START, START)
    assert zero_win.window_length_sec == 0.0
    assert zero_win.coverage_share is None
    assert zero_win.partial_coverage is False
    assert coverage_share(100.0, 0.0) is None
    assert is_partial_coverage(100.0, 0.0) is False
    assert coverage_share(None, window_sec) is None
    assert is_partial_coverage(None, window_sec) is False
    assert coverage_share(float("nan"), window_sec) is None
    assert is_partial_coverage(100.0, window_sec, burst=True) is False
    assert is_partial_coverage(100.0, window_sec, skip_reason="no_rows") is False


def test_measure_model_rejects_short_span_without_partial_coverage_mark():
    """Issue #5010 contract: a short span stored on RhythmClockMeasureV1 without partial_coverage fails."""
    from orion.schemas.rhythm import RhythmClockMeasureV1

    window_sec = 14 * 86400.0
    start, end = _window(window_sec)
    shares = [0.0] * 24
    shares[0] = 1.0
    base = {
        "clock_id": "orion-attention-runtime.attention_frames",
        "window_start": start,
        "window_end": end,
        "window_length_sec": window_sec,
        "tick_count": 1000,
        "rate_period_sec": window_sec / 1000,
        "median_tick_gap_sec": 60.0,
        "spread": 0.2,
        "active_day_share": 1 / 24,
        "hourly_tick_shares": shares,
        "last_event_phase": 0.25,
        "load_holds_ge_10m": None,
        "burst": False,
        "source_first_tick_at": start,
        "source_coverage_sec": 262206.0,
    }
    # Short span without partial_coverage=True MUST fail validation.
    with pytest.raises(ValidationError, match="partial_coverage"):
        RhythmClockMeasureV1.model_validate(base)

    marked = RhythmClockMeasureV1.model_validate(
        {
            **base,
            "coverage_share": 262206.0 / window_sec,
            "partial_coverage": True,
        }
    )
    assert marked.partial_coverage is True
    assert marked.coverage_share == pytest.approx(262206.0 / window_sec)
    round_trip = RhythmClockMeasureV1.model_validate(marked.model_dump(mode="json"))
    assert round_trip == marked

    # Full span falsely claiming partial_coverage=True MUST fail validation.
    with pytest.raises(ValidationError, match="partial_coverage"):
        RhythmClockMeasureV1.model_validate(
            {
                **base,
                "source_coverage_sec": 1_000_000.0,
                "coverage_share": 1_000_000.0 / window_sec,
                "partial_coverage": True,
            }
        )

    # Wrong coverage_share MUST fail validation.
    with pytest.raises(ValidationError, match="coverage_share"):
        RhythmClockMeasureV1.model_validate(
            {
                **base,
                "coverage_share": 0.99,
                "partial_coverage": True,
            }
        )

    # Backward compatibility: a historical DB row with tick_count=0 and skip_reason=None still loads.
    legacy_zero = RhythmClockMeasureV1(
        clock_id="orion-mind.prime_tick",
        window_start=start,
        window_end=end,
        window_length_sec=window_sec,
        tick_count=0,
        rate_period_sec=None,
        median_tick_gap_sec=None,
        spread=None,
        active_day_share=0.0,
        hourly_tick_shares=[0.0] * 24,
        last_event_phase=None,
        load_holds_ge_10m=None,
        burst=True,
        skip_reason=None,
    )
    assert legacy_zero.partial_coverage is False
    assert legacy_zero.coverage_share is None
