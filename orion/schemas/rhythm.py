"""Stored measure of one clock over one fixed window (Layer A1, R10, R23, R24).

Producer: the daily reducer on orion-durable-runs, one row per clock per window.
The table is ``rhythm_clock_measure``. This model is the row contract. It does not
ride a bus channel.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

RHYTHM_CLOCK_MEASURE_KIND = "rhythm.clock_measure.v1"


class RhythmClockMeasureV1(BaseModel):
    """One clock, one window: rate period, gap shape, Denver day shape, and load.

    ``skip_reason`` is set when this window was not measured. A later pass that
    measures the clock writes it null.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["rhythm.clock_measure.v1"] = RHYTHM_CLOCK_MEASURE_KIND
    clock_id: str = Field(min_length=1)
    window_start: AwareDatetime
    window_end: AwareDatetime
    window_length_sec: float = Field(ge=0)
    tick_count: int = Field(ge=0)
    rate_period_sec: Optional[float] = None
    median_tick_gap_sec: Optional[float] = None
    spread: Optional[float] = None
    active_day_share: float = Field(ge=0, le=1)
    hourly_tick_shares: list[float] = Field(min_length=24, max_length=24)
    last_event_phase: Optional[float] = None
    load_holds_ge_10m: Optional[int] = Field(default=None, ge=0)
    burst: bool
    skip_reason: Optional[str] = None
    # Earliest tick in the window, and seconds from it to the latest tick.
    # Null on a skip. Overlapping 14-day windows make day-over-day deltas weak;
    # this span says how much of the window the source actually filled.
    source_first_tick_at: Optional[AwareDatetime] = None
    source_coverage_sec: Optional[float] = Field(default=None, ge=0)
    # Derived from source_coverage_sec / window_length_sec (null when coverage
    # is unknown or window_length_sec is 0). ``partial_coverage`` is true when a
    # measured (non-burst, non-skipped) clock covers less than half the window.
    coverage_share: Optional[float] = Field(default=None, ge=0)
    partial_coverage: bool = False
    # Window end the copied phase came from. Null when this window computed
    # its own phase, or stored none. Set only with last_event_phase.
    phase_carried_from: Optional[AwareDatetime] = None

    @model_validator(mode="after")
    def _periods_match_r10(self) -> "RhythmClockMeasureV1":
        from orion.rhythm.measure import (
            PHASE_MIN_GAP_SEC,
            PHASE_SPREAD_MAX,
            coverage_share as compute_coverage_share,
            is_partial_coverage,
        )

        shares = self.hourly_tick_shares
        if any(share < 0 or share > 1 for share in shares):
            raise ValueError("hourly_tick_shares must each be in [0, 1]")
        occupied = sum(1 for share in shares if share > 0) / 24.0
        if abs(self.active_day_share - occupied) > 1e-6:
            raise ValueError("active_day_share must equal occupied Denver hours / 24")
        if self.tick_count == 0:
            if any(share != 0 for share in shares):
                raise ValueError("zero ticks store 24 zero hourly shares")
        elif abs(sum(shares) - 1.0) > 1e-6:
            raise ValueError("hourly_tick_shares must sum to 1")
        span = (self.window_end - self.window_start).total_seconds()
        if abs(self.window_length_sec - span) > 1e-6:
            raise ValueError("window_length_sec must equal the window")
        if self.window_end < self.window_start:
            raise ValueError("window_end is before window_start")
        if self.tick_count < 2 and not self.burst:
            raise ValueError("fewer than 2 ticks is a burst clock")
        if self.phase_carried_from is not None and self.last_event_phase is None:
            raise ValueError("phase_carried_from is set only when a phase was copied")
        expected_share = compute_coverage_share(self.source_coverage_sec, self.window_length_sec)
        expected_partial = is_partial_coverage(
            self.source_coverage_sec,
            self.window_length_sec,
            burst=self.burst,
            skip_reason=self.skip_reason,
        )
        if self.coverage_share is not None:
            if (
                not math.isfinite(self.coverage_share)
                or expected_share is None
                or abs(self.coverage_share - expected_share) > 1e-6
            ):
                raise ValueError("coverage_share must equal source_coverage_sec / window_length_sec")
        if self.partial_coverage != expected_partial:
            if expected_partial:
                raise ValueError(
                    "a measured clock whose source_coverage_sec is below half the window must set partial_coverage=True"
                )
            raise ValueError(
                "partial_coverage is set only when a measured clock covers less than half the window"
            )
        if self.burst:
            if (
                self.rate_period_sec is not None
                or self.median_tick_gap_sec is not None
                or self.spread is not None
                or self.last_event_phase is not None
            ):
                raise ValueError("a burst clock stores null periods and no phase, never 0")
            return self
        if self.rate_period_sec is None or self.rate_period_sec <= 0:
            raise ValueError("rate period must be positive when the clock is not burst")
        if self.median_tick_gap_sec is None or self.median_tick_gap_sec <= 0:
            raise ValueError("median tick gap must be positive when the clock is not burst")
        if self.spread is None or self.spread < 0:
            raise ValueError("spread must be set when the clock is not burst")

        phase = self.last_event_phase
        gap = self.median_tick_gap_sec
        # Fresh phase is required only under 0.9 with a gap of at least 30 s.
        # [0.9, 1) may keep yesterday's phase or store null. Spread >= 1 is null.
        steady = self.spread < PHASE_SPREAD_MAX and gap is not None and gap >= PHASE_MIN_GAP_SEC
        if phase is not None:
            if phase < 0 or phase >= 1:
                raise ValueError("last_event_phase must be in [0, 1)")
            if self.spread >= 1:
                raise ValueError("phase is stored only when spread is below 1")
            if gap is None or gap < PHASE_MIN_GAP_SEC:
                raise ValueError("phase is stored only when the median gap is at least 30s")
        elif steady:
            raise ValueError("a steady clock stores last_event_phase in [0, 1)")
        return self
