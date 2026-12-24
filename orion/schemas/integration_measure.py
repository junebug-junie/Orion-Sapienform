"""The weekly integration measure: the run's brief and its one row (issue #3296).

Spec: docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md (rev 8). Workflow integration.measure in
orion-durable-runs, started by the cortex verb skills.integration.measure.v1. The number is printed and never used:
no reward, goal, gate or attention weight reads it.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

INTEGRATION_MEASURE_WORKFLOW = "integration.measure"
INTEGRATION_MEASURE_SKILL = "skills.integration.measure.v1"
INTEGRATION_MEASURE_TABLE = "integration_measure"
INTEGRATION_MEASURE_RUN_PREFIX = "integration-measure-"
INTEGRATION_MEASURE_NODES: tuple[str, ...] = ("measure", "store", "finish")
# The end of the window patches 1 and 2 used. That window is scored once, offline, and never by this run.
FIXED_WINDOW_END = date(2026, 12, 22)
WINDOW_DAYS = 27  # the length the controls and the null were built for
MIN_CONTROL_RUNS = 100
SETTLE_HOURS = 9  # rows still arrive after a window ends (up to 2.5 hours late in December 2026), and its id is spent once

Outcome = Literal["above", "above_but_queue", "above_queue_not_measured", "explained", "none_seen", "could_not_measure"]


def run_id_for(window_end: date) -> str:
    """One window, one run, one row, however often it is asked for."""
    return f"{INTEGRATION_MEASURE_RUN_PREFIX}{window_end:%Y%m%d}"


def last_window_end(now: datetime, *, settle_hours: int = SETTLE_HOURS) -> date:
    """The latest Monday whose window is over and settled at ``now``."""
    at = now.astimezone(timezone.utc) - timedelta(hours=settle_hours)
    return at.date() - timedelta(days=at.weekday())


def window_bounds(window_end: date) -> tuple[datetime, datetime]:
    end = datetime(window_end.year, window_end.month, window_end.day, tzinfo=timezone.utc)
    return end - timedelta(days=WINDOW_DAYS), end


class IntegrationMeasureRunBriefV1(BaseModel):
    """``integration_measure`` is a required literal, so no other brief can be read as this one."""

    model_config = ConfigDict(extra="forbid")

    integration_measure: Literal["integration.measure"]
    window_end: date  # a Monday, 00:00 UTC

    @field_validator("window_end")
    @classmethod
    def _after_the_fixed_window(cls, v: date) -> date:
        if v <= FIXED_WINDOW_END:
            raise ValueError(f"window_end must be after {FIXED_WINDOW_END}: the window that ends there is scored once, offline")
        if v.weekday() != 0:
            raise ValueError("window_end must be a Monday: one window a week, one row a week")
        return v


class DroppedPartV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    part: str = Field(min_length=1)
    rows: int = Field(ge=0)
    reason: str = Field(min_length=1)


class LeftOutKindV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = Field(min_length=1)
    rows: int = Field(ge=0)
    reason: str = Field(min_length=1)


class IntegrationMeasureV1(BaseModel):
    """One row per run in ``integration_measure``. could_not_measure is a row too, and says why."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: Literal["integration.measure.v1"] = "integration.measure.v1"
    run_id: str = Field(min_length=1)
    window_start: AwareDatetime
    window_end: AwareDatetime
    finished_at: AwareDatetime
    outcome: Outcome
    sentence: str = Field(min_length=1)
    why: str | None = Field(default=None, min_length=1)  # could_not_measure only

    version: Literal["main"] = "main"
    pass_name: Literal["3a_others_waits"] = "3a_others_waits"
    grain_hours: float = Field(default=1.0, ge=1.0, le=1.0)
    size_bits_per_step: float | None = None
    size_low: float | None = None  # 95% interval: whole days resampled, at the chosen cut
    size_high: float | None = None
    weakest_cut: str | None = None
    p_real: float | None = Field(default=None, ge=0.0, le=1.0)
    strict_size_bits_per_step: float | None = None
    strict_p_real: float | None = Field(default=None, ge=0.0, le=1.0)
    # What this window's own controls could see, 80% of the time.
    detectable: str | None = Field(default=None, min_length=1)
    detectable_multiplier: float | None = Field(default=None, gt=0.0)
    detectable_bits_per_step: float | None = None
    strict_pass_finds_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    outage_reads_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    parts_used: list[str] = Field(default_factory=list)
    dropped_parts: list[DroppedPartV1] = Field(default_factory=list)
    left_out_kinds: list[LeftOutKindV1] = Field(default_factory=list)
    rows_by_part: dict[str, int] = Field(default_factory=dict)
    rows_dropped: dict[str, int] = Field(default_factory=dict)  # includes names_an_integration_measure
    passes: dict[str, dict] = Field(default_factory=dict)
    passes_not_measured: dict[str, str] = Field(default_factory=dict)
    controls_runs: int | None = Field(default=None, ge=1)
    controls_failures: list[str] = Field(default_factory=list)
    controls_not_tested: list[str] = Field(default_factory=list)  # a control whose cause never shows here proves nothing
    missing_hours: int | None = Field(default=None, ge=0)
    # How much of the window the health record could speak about. Without these, "0 missing" may mean "nothing could be checked".
    hours_checked: int | None = Field(default=None, ge=0)  # all twelve five-minute buckets usable
    hours_checked_in_part: int | None = Field(default=None, ge=0)
    hours_not_checkable: int | None = Field(default=None, ge=0)
    wall_sec: float | None = Field(default=None, ge=0.0)  # what the measuring process cost, its workers included
    cpu_sec: float | None = Field(default=None, ge=0.0)

    spec_revision: str = Field(min_length=1)
    parts_hash: str = Field(min_length=1)
    code_revision: str = Field(min_length=1)  # sha256 over the measuring code: the image holds no git revision

    @model_validator(mode="after")
    def _whole(self):
        ends = self.window_end.astimezone(timezone.utc).date()
        if (self.window_start, self.window_end) != window_bounds(ends):
            raise ValueError(f"the window must be {WINDOW_DAYS} days long and end at 00:00 UTC")
        if self.run_id != run_id_for(ends):
            raise ValueError("run_id must come from window_end")
        numbers = (self.size_bits_per_step, self.size_low, self.size_high, self.p_real, self.weakest_cut)
        if self.outcome == "could_not_measure":
            if self.why is None:
                raise ValueError("could_not_measure needs a reason")
            if any(v is not None for v in numbers):
                raise ValueError("could_not_measure carries no size")
            return self
        if self.why is not None or any(v is None for v in (*numbers, self.detectable, self.detectable_multiplier,
                                                          self.detectable_bits_per_step)) or not self.parts_used:
            raise ValueError("a measured row needs its size, interval, p_real, cut, detectable strength and parts, and no why")
        if self.controls_failures or (self.controls_runs or 0) < MIN_CONTROL_RUNS:
            raise ValueError(f"a measured row needs {MIN_CONTROL_RUNS} runs of each control, and none failed")
        return self


VERDICT_TEXT: dict[str, str] = {
    "above": "Linked beyond shared jobs, Juniper's turns and the GPU queue.",
    "above_but_queue": "Linked, but not told apart from sharing one GPU queue.",
    "above_queue_not_measured": "Linked; whether that is only the shared GPU queue was not measured.",
    "explained": "The link seen at first is not seen once a shared cause is taken out.",
    "none_seen": "None seen for all parts together; links between some would not show.",
}


def measure_label(row: IntegrationMeasureV1, *, limit: int = 300) -> str:
    """The chronicle label: window, size, detectable strength, verdict. The whole fixed sentence is in the row and the
    event's payload; it is several times longer than a label may be."""
    head = f"Integration test, {row.window_start:%Y-%m-%d} to {row.window_end:%Y-%m-%d}: "
    if row.outcome == "could_not_measure":
        text = f"{head}could not measure: {row.why}"
        return text if len(text) <= limit else text[:limit - 4].rstrip() + " ..."
    return (f"{head}{row.size_bits_per_step:.4f} bits per step at the weakest cut (95% {row.size_low:.4f} to {row.size_high:.4f}). "
            f"It can detect a link that multiplies a part's next step by {row.detectable_multiplier:.1f} "
            f"(about {row.detectable_bits_per_step:.4f} bits). {VERDICT_TEXT[row.outcome]}")


__all__ = [
    "DroppedPartV1", "FIXED_WINDOW_END", "INTEGRATION_MEASURE_NODES", "INTEGRATION_MEASURE_SKILL", "INTEGRATION_MEASURE_TABLE",
    "INTEGRATION_MEASURE_WORKFLOW", "IntegrationMeasureRunBriefV1", "IntegrationMeasureV1", "LeftOutKindV1", "SETTLE_HOURS", "last_window_end",
    "measure_label", "run_id_for", "window_bounds",
]
