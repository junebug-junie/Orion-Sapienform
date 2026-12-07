"""Stored measure of one clock over one fixed window (Layer A1, R10, R23, R24).

Producer: the daily reducer on orion-durable-runs, one row per clock per window.
The table is ``rhythm_clock_measure``. This model is the row contract. It does not
ride a bus channel.
"""

from __future__ import annotations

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

    @model_validator(mode="after")
    def _periods_match_r10(self) -> "RhythmClockMeasureV1":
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
        # Match orion.rhythm.measure.PHASE_SPREAD_MAX / PHASE_MIN_PERIOD_SEC.
        phase_ok = self.spread < 0.9 and self.median_tick_gap_sec >= 60.0
        if phase_ok:
            phase = self.last_event_phase
            if phase is None or phase < 0 or phase >= 1:
                raise ValueError("a regular clock stores last_event_phase in [0, 1)")
        elif self.last_event_phase is not None:
            raise ValueError(
                "phase is stored only when spread is below 0.9 and median gap is at least 60s"
            )
        return self
