"""Contracts for Hecate project sessions (spec 2026-12-16 section 5, part 3)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from orion.autonomy.thermal_gate import (
    DEFAULT_CRITICAL_C,
    DEFAULT_HOT_C,
    DEFAULT_HOT_REARM_C,
    DEFAULT_MAX_READING_AGE_SEC,
)

SessionState = Literal["asked", "waking", "running", "closing", "ended"]
WokenBy = Literal["session", "juniper", "unknown"]
WokeSource = Literal["heartbeat", "power_command"]


class HecateSessionConfigV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    max_sessions_per_window: int = Field(default=3, ge=1)
    window_days: int = Field(default=7, ge=1)
    max_session_minutes: int = Field(default=180, ge=1)
    step_cutoff_minutes: int = Field(default=150, ge=1)
    close_lease_wait_minutes: int = Field(default=15, ge=1)
    wake_grace_minutes: int = Field(default=20, ge=1)
    wake_failed_cooldown_minutes: int = Field(default=360, ge=0)
    quiet_hours_tz: str = Field(default="America/Denver", min_length=1)
    quiet_hours_start: int = Field(default=22, ge=0, le=23)
    quiet_hours_end: int = Field(default=7, ge=0, le=23)
    max_reading_age_sec: float = Field(default=DEFAULT_MAX_READING_AGE_SEC, gt=0.0)
    hot_c: float = Field(default=DEFAULT_HOT_C)
    hot_rearm_c: float = Field(default=DEFAULT_HOT_REARM_C)
    critical_c: float = Field(default=DEFAULT_CRITICAL_C)
    heat_stale_end_minutes: int = Field(default=15, ge=1)
    closet_max_c: Optional[float] = None


class HecateHeatVerdictV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: str
    reason: str
    degraded: bool
    temp_c: Optional[float] = None
    age_sec: Optional[float] = None
    at: AwareDatetime


class HecateLeaseSnapshotV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checked_at: AwareDatetime
    decision: str
    other_leases: list[dict[str, Any]] = Field(default_factory=list)


class OrionProjectSessionV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(default_factory=lambda: f"hsess_{uuid4().hex[:12]}")
    project_id: str
    concern_id: str = ""
    correlation_id: str = ""
    state: SessionState = "asked"
    asked_at: AwareDatetime
    woke_at: Optional[AwareDatetime] = None
    woke_source: Optional[WokeSource] = None
    ready_at: Optional[AwareDatetime] = None
    end_by: Optional[AwareDatetime] = None
    closing_at: Optional[AwareDatetime] = None
    shutdown_at: Optional[AwareDatetime] = None
    ended_at: Optional[AwareDatetime] = None
    woken_by: WokenBy = "unknown"
    steps_run: int = Field(default=0, ge=0)
    active_run_id: Optional[str] = None
    active_lease_ids: list[str] = Field(default_factory=list)
    leases_seen: Optional[dict[str, Any]] = None
    heat_verdict: Optional[dict[str, Any]] = None
    heat_stale_since: Optional[AwareDatetime] = None
    peak_cabinet_temp_c: Optional[float] = None
    closet_temp_start_c: Optional[float] = None
    closet_temp_peak_c: Optional[float] = None
    end_reason: Optional[str] = None
    notified_juniper_at: Optional[AwareDatetime] = None
    updated_at: AwareDatetime


class HecateSessionBudgetV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sessions_used: int = Field(ge=0)
    sessions_max: int = Field(ge=1)
    sessions_left: int = Field(ge=0)
    minutes_used: float = Field(ge=0.0)
    minutes_max: float = Field(ge=0.0)
    minutes_left: float = Field(ge=0.0)
    window_days: int = Field(ge=1)


class ProjectSessionStartRequestV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: str = Field(min_length=1, max_length=120)
    concern_id: str = Field(default="", max_length=64)
    correlation_id: str = Field(default="", max_length=200)
    run_id: Optional[str] = Field(default=None, max_length=120)


class ProjectSessionStartResultV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: bool
    status: Literal["opened", "reused", "refused", "unavailable"]
    session_id: Optional[str] = None
    state: Optional[SessionState] = None
    step_cutoff_at: Optional[AwareDatetime] = None
    detail: Optional[str] = None
    budget: Optional[HecateSessionBudgetV1] = None
