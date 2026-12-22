"""One sentinel look: what it forecast, what it read and how it graded itself (issue #5157, task C1).

Design: docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md. orion-prediction is the only writer of both tables;
orion-explorer reads ``scout_look``. A look is named ``scout_look:<look_id>`` wherever another record points at it.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

# The row of ``experience_blind_window`` that says when the comparison of modes closes. orion-explorer writes it when the first
# context-led look runs (that time plus 28 days). No row: the test has not started, so there is nothing to hide yet.
MODE_TEST_WINDOW = "exploration_mode"
# The look columns hidden while it runs. ``picked_by`` is the arm, and ``reach`` gives it away.
MODE_TEST_HIDDEN = ("picked_by", "reach")

LookStatus = Literal["stable", "changed", "unavailable", "inconclusive"]

# Why a look has no surprise, or that a stable one is only quiet so far.
NOT_READ_YET = "not_read_yet"                  # stored before the read; a look that never got further keeps it
READ_FAILED = "read_failed"                    # with the error after a colon
FORECAST_FAILED = "forecast_failed"            # the same: what was read could not be turned into a forecast
TOO_LITTLE_HISTORY = "too_little_history"
CALIBRATION_NOT_RUN = "calibration_not_run"
NOT_CALIBRATED = "not_calibrated"
TRUNCATED = "truncated"                        # the window held more rows than one read may take
QUIET_TOO_EARLY = "quiet_too_early"


class ScoutLookV1(BaseModel):
    """One row of ``scout_look``. The forecast is stored first, then the read, then the grade. Then it does not change."""

    model_config = ConfigDict(extra="ignore")

    look_id: str = Field(min_length=1, max_length=80)
    scout: Literal["organ", "graph"]
    region_id: str = Field(min_length=1, max_length=120)
    upstream: str = Field(min_length=1, max_length=200)      # two regions with the same one are one signal
    silence_visible_h: Optional[float] = Field(default=None, gt=0)  # hours of silence that would cross the bar
    changed_since: Optional[AwareDatetime] = None            # when the open changed episode began
    window_start: Optional[AwareDatetime] = None
    forecast_json: dict[str, Any]
    forecast_at: AwareDatetime
    read_at: Optional[AwareDatetime] = None
    status: LookStatus
    surprise_nats: Optional[float] = None                    # after the charge for looking often
    raw_nats: Optional[float] = None
    reach: float
    picked_by: Literal["reach", "explore"]
    # {"refs": ["temporal_self_event:<id>", ...], "rows": how many were read, "seconds": how long it took}. Empty before the read.
    opened_json: dict[str, Any] = Field(default_factory=dict)
    grading_json: Optional[dict[str, Any]] = None            # null when there is no surprise
    independent: Optional[bool] = None                       # null: unknown, or not graded
    reason: Optional[str] = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _a_look_says_only_what_it_saw(self) -> "ScoutLookV1":
        graded = self.status in ("stable", "changed")
        if graded and (self.read_at is None or self.surprise_nats is None or self.raw_nats is None):
            raise ValueError(f"a {self.status} look needs a finished read and a surprise")
        if not graded and (self.surprise_nats is not None or self.raw_nats is not None or self.grading_json is not None
                           or self.independent is not None):
            raise ValueError(f"a look that is {self.status} has no surprise and no grading record")
        if not graded and not self.reason:
            raise ValueError(f"a look that is {self.status} must say why")
        if self.status == "stable" and self.reason not in (None, QUIET_TOO_EARLY):
            raise ValueError("the only reason a stable look carries is quiet_too_early")
        if self.independent is not None and not self.grading_json:
            raise ValueError("independent needs the grading record it rests on")
        if self.read_at is not None and self.read_at < self.forecast_at:
            raise ValueError("the read came before the forecast")
        return self


class ScoutRegionBaselineV1(BaseModel):
    """Someone accepted what a region does now: its history starts again at ``history_from``, or it ended at ``ended_at``."""

    model_config = ConfigDict(extra="ignore")

    region_id: str = Field(min_length=1, max_length=120)
    history_from: Optional[AwareDatetime] = None
    ended_at: Optional[AwareDatetime] = None
    accepted_by: str = Field(min_length=1, max_length=80)
    accepted_at: AwareDatetime

    @model_validator(mode="after")
    def _one_of_the_two(self) -> "ScoutRegionBaselineV1":
        if (self.history_from is None) == (self.ended_at is None):
            raise ValueError("a region starts again or has ended: give one of history_from and ended_at")
        return self


__all__ = [
    "CALIBRATION_NOT_RUN", "FORECAST_FAILED", "LookStatus", "MODE_TEST_HIDDEN", "MODE_TEST_WINDOW", "NOT_CALIBRATED", "NOT_READ_YET",
    "QUIET_TOO_EARLY", "READ_FAILED", "ScoutLookV1", "ScoutRegionBaselineV1", "TOO_LITTLE_HISTORY", "TRUNCATED",
]
