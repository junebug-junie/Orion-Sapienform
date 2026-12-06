"""R10 measure math: collapse rows to ticks, then rate period, median gap, and spread."""

from __future__ import annotations

import re
import statistics
from datetime import datetime, timedelta, timezone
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


def test_last_event_phase_is_fraction_of_the_rate_period():
    start, end = _window(100)
    result = measure_ticks(_at(10, 40), start, end)
    assert result.spread == pytest.approx(0.0)
    assert result.rate_period_sec == pytest.approx(50.0)
    assert result.last_event_phase == pytest.approx(0.8)


def test_last_event_phase_is_null_when_spread_is_at_least_one():
    start, end = _window(200)
    # Gaps 1, 1, 100. Population CV is above 1, so R11 stores no phase.
    result = measure_ticks(_at(0, 1, 2, 102), start, end)
    assert result.burst is False
    assert result.spread is not None and result.spread >= 1
    assert result.last_event_phase is None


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

    start, end = _window(90)
    result = measure_ticks(_at(0, 30, 60), start, end)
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
