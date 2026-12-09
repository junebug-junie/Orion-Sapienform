"""Physical body contracts (Hermes car / orion-body-runtime).

Phase 1 slice of
``docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md``
§6.2 / §7.2 / §21 Phase 1.

These are typed state and command envelopes only. They do not authorize motion.
Hub command, curiosity, and autonomy paths stay later phases. Live publish from
``orion-body-runtime`` is Phase 2.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PHYSICAL_BODY_STATE_KIND = "physical_body.state.v1"
PHYSICAL_BODY_ACTION_REQUEST_KIND = "physical_body.action_request.v1"
PHYSICAL_BODY_COMMAND_KIND = "physical_body.command.v1"
PHYSICAL_BODY_OUTCOME_KIND = "physical_body.outcome.v1"
PHYSICAL_BODY_CONTROL_OWNER_KIND = "physical_body.control_owner.v1"
PHYSICAL_BODY_STORED_KIND = "physical_body.stored.v1"

# Reason on a "completed" outcome when the car has no wheel encoders: the Uno
# applied the output and its TTL ran out; nobody observed the wheels move.
# Readers must check the reason, never treat status "completed" as motion.
COMPLETED_NO_ENCODERS_REASON = "applied_output_ttl_elapsed (no encoders: wheel motion not observed)"

# Leaf availability: measured vs missing vs inhibited. ``not_fitted`` means the
# hardware path is known-absent (battery sense, mic, E_STOP latch), not "we
# forgot to look."
LeafAvailability = Literal[
    "observed",
    "unknown",
    "stale",
    "unreachable",
    "expected_offline",
    "inhibited",
    "not_fitted",
]

ControlMode = Literal[
    "SAFE_IDLE",
    "RC_CONTROL",
    "RC_TEACH",
    "HUB_MANUAL",
    "ORION_COMMAND",
    "ORION_AUTONOMOUS",
    "E_STOP",
]

CommandOwner = Literal[
    "none",
    "physical_rc",
    "hub_lease",
    "orion_cortex",
    "hardware_estop",
]

OutcomeStatus = Literal[
    "accepted",
    "rejected",
    "started",
    "applied",
    "completed",
    "interrupted_manual_takeover",
    "stopped_by_safety",
    "failed",
    "timeout",
    "unknown",
]


# Phase 4 (spec 2026-12-08-body-car-phase4-experience-spec.md §4.1): a state
# row the runtime marks as a change event that matters to lived context.
# Heartbeats carry change_kind=None and are never stored in Postgres.
# When several changes land in one snapshot the runtime picks the first in
# CHANGE_KIND_PRIORITY as change_kind and lists the rest in change_detail.
ChangeKind = Literal[
    "fault",
    "link_lost",
    "session_opened",
    "control_changed",
    "link_restored",
]
CHANGE_KIND_PRIORITY: tuple[str, ...] = (
    "fault",
    "link_lost",
    "session_opened",
    "control_changed",
    "link_restored",
)

# Phase 3 spec §3.3: why motion_observed is (or is not) set. Only
# "witnessed" may carry a motion_observed value; every other reason keeps it
# NULL, so a sleeping or late camera never reads as a stuck wheel.
# "uncalibrated": a valid pair exists but the threshold has not been learned
# from the labeled attended pairs yet (issue #4744), so no verdict is given.
# "weak_pair": a pair exists but the phase-correlation peak is below the
# threshold (blur, dark, unrelated views): doubt, so no verdict either.
WitnessReason = Literal[
    "witnessed",
    "policy_off",
    "device_down",
    "late_pair",
    "gate_refused",
    "uncalibrated",
    "weak_pair",
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class PhysicalBodyLeafV1(BaseModel):
    """One component leaf inside PhysicalBodyStateV1 / body.inspect."""

    model_config = ConfigDict(extra="forbid")

    availability: LeafAvailability
    observed_at: Optional[datetime] = None
    source: str = Field(min_length=1)
    reason: Optional[str] = None
    value: Optional[Any] = None

    @model_validator(mode="after")
    def _freshness_requires_timestamp(self) -> PhysicalBodyLeafV1:
        # observed/stale/unreachable need a last-seen time for any later
        # staleness rule. expected_offline / not_fitted / unknown / inhibited
        # may legitimately lack one.
        if self.availability in ("observed", "stale", "unreachable") and self.observed_at is None:
            raise ValueError(
                f"availability={self.availability} requires observed_at"
            )
        return self


class PhysicalBodyStateV1(BaseModel):
    """Thin live physical state. Athena must not invent liveness from silence."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["physical_body.state.v1"] = PHYSICAL_BODY_STATE_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    event_id: str = Field(min_length=1)
    correlation_id: Optional[str] = None
    observed_at: datetime
    generated_at: datetime = Field(default_factory=_utcnow)
    control_mode: ControlMode
    command_owner: CommandOwner
    # Component leaves. Missing keys are not calm defaults — readers treat
    # absent leaves as unknown until a publisher fills them.
    pi: PhysicalBodyLeafV1
    uno: PhysicalBodyLeafV1
    serial: PhysicalBodyLeafV1
    motor_driver: PhysicalBodyLeafV1
    battery: PhysicalBodyLeafV1
    e_stop: PhysicalBodyLeafV1
    camera: Optional[PhysicalBodyLeafV1] = None
    audio: Optional[PhysicalBodyLeafV1] = None
    active_action_id: Optional[str] = None
    provenance: dict[str, str] = Field(default_factory=dict)
    # Phase 4: set only on non-droppable change rows (never on heartbeats).
    change_kind: Optional[ChangeKind] = None
    change_from: Optional[str] = None
    change_to: Optional[str] = None
    change_detail: dict[str, Any] = Field(default_factory=dict)

    @field_validator("body_id", "event_id")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must be non-empty")
        return v

    @model_validator(mode="after")
    def _mode_owner_pair_legal(self) -> PhysicalBodyStateV1:
        # Bus rows must match resolve_control_owner pairs, not free-mix enums.
        from orion.embodiment.physical_body_control import legal_mode_owner_pairs

        if (self.control_mode, self.command_owner) not in legal_mode_owner_pairs():
            raise ValueError(
                f"illegal (control_mode, command_owner)=({self.control_mode!r}, "
                f"{self.command_owner!r}); must be a _PRECEDENCE pair"
            )
        return self

    @model_validator(mode="after")
    def _change_fields_need_kind(self) -> PhysicalBodyStateV1:
        if self.change_kind is None and (
            self.change_from is not None or self.change_to is not None or self.change_detail
        ):
            raise ValueError("change_from/change_to/change_detail require change_kind")
        return self

    @model_validator(mode="after")
    def _estop_mode_requires_fitted_interlock(self) -> PhysicalBodyStateV1:
        # Soft stop / TTL must not masquerade as hardware E_STOP. Declared Atlas
        # fitted=false pins the leaf to {not_fitted, unknown} so a producer
        # cannot bypass via availability=inhibited until the latch is fitted.
        from orion.body_atlas.physical_body_declared import declared_parts_by_role

        declared = declared_parts_by_role().get("e_stop")
        latch_fitted = bool(declared and declared.facts.get("fitted") == "true")
        if not latch_fitted:
            if self.e_stop.availability not in ("not_fitted", "unknown"):
                raise ValueError(
                    "e_stop.availability must be not_fitted or unknown while "
                    "declared Atlas e_stop fitted=false (cannot claim "
                    f"{self.e_stop.availability!r})"
                )
            if self.control_mode == "E_STOP" or self.command_owner == "hardware_estop":
                raise ValueError(
                    "control_mode=E_STOP / owner=hardware_estop forbidden while "
                    "declared Atlas e_stop fitted=false"
                )
            return self

        if self.control_mode == "E_STOP" or self.command_owner == "hardware_estop":
            if self.e_stop.availability not in ("observed", "inhibited"):
                raise ValueError(
                    "E_STOP claim requires e_stop.availability in "
                    "{observed, inhibited} when latch is fitted; "
                    f"got {self.e_stop.availability!r}"
                )
        return self


class PhysicalBodyActionRequestV1(BaseModel):
    """Semantic, bounded movement request. Never a raw motor tuple from an LLM."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["physical_body.action_request.v1"] = PHYSICAL_BODY_ACTION_REQUEST_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    action_id: str = Field(min_length=1)
    correlation_id: str = Field(min_length=1)
    skill: str = Field(min_length=1)
    goal_ref: Optional[str] = None
    state_ref: Optional[str] = None
    max_speed: Optional[int] = Field(default=None, ge=0, le=255)
    deadline_at: Optional[datetime] = None
    timeout_ms: Optional[int] = Field(default=None, gt=0, le=60_000)
    stop_conditions: list[str] = Field(default_factory=list)
    expected_outcome_ref: Optional[str] = None
    source_controller: str = Field(min_length=1)
    requested_at: datetime = Field(default_factory=_utcnow)


class PhysicalBodyCommandV1(BaseModel):
    """Lower-level bounded motor command. Only the Pi runtime may issue this."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["physical_body.command.v1"] = PHYSICAL_BODY_COMMAND_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    action_id: str = Field(min_length=1)
    command_id: str = Field(min_length=1)
    correlation_id: str = Field(min_length=1)
    left_speed: int = Field(ge=-255, le=255)
    right_speed: int = Field(ge=-255, le=255)
    ttl_ms: int = Field(ge=100, le=1000)
    issued_at: datetime = Field(default_factory=_utcnow)
    source_runtime: Literal["orion-body-runtime"] = "orion-body-runtime"


class PhysicalBodyOutcomeV1(BaseModel):
    """Observed result of a request/command. Unknown is not success."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["physical_body.outcome.v1"] = PHYSICAL_BODY_OUTCOME_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    action_id: str = Field(min_length=1)
    command_id: Optional[str] = None
    correlation_id: str = Field(min_length=1)
    status: OutcomeStatus
    reason: str = Field(min_length=1)
    applied_left: Optional[int] = None
    applied_right: Optional[int] = None
    observed_at: datetime = Field(default_factory=_utcnow)
    evidence_refs: list[str] = Field(default_factory=list)
    # Phase 4 typed copies of what evidence_refs already carries as strings.
    # who is self-declared, not authenticated (issue #4511).
    source: Optional[str] = None
    who: Optional[str] = None
    requested_left: Optional[int] = None
    requested_right: Optional[int] = None
    requested_ttl_ms: Optional[int] = None
    uno_session: Optional[str] = None
    seq: Optional[int] = None
    applied_at: Optional[datetime] = None
    # Phase 3 motion witness. NULL unless witness_reason == "witnessed".
    # Never derived from status: the Uno ack is not motion.
    motion_observed: Optional[bool] = None
    witness_reason: Optional[WitnessReason] = None
    witness: dict[str, Any] = Field(default_factory=dict)

    @field_validator("reason")
    @classmethod
    def _reason_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("reason must be non-empty")
        return v

    @model_validator(mode="after")
    def _success_requires_applied_speeds(self) -> PhysicalBodyOutcomeV1:
        # unknown/failed/… may omit speeds; completed/applied must show what ran.
        if self.status in ("completed", "applied"):
            if self.applied_left is None and self.applied_right is None:
                raise ValueError(
                    f"status={self.status!r} requires applied_left or "
                    "applied_right (unknown is not success)"
                )
        return self

    @model_validator(mode="after")
    def _motion_needs_valid_pair(self) -> PhysicalBodyOutcomeV1:
        # A missing, late or uncalibrated pair is NULL, never false.
        if self.motion_observed is not None and self.witness_reason != "witnessed":
            raise ValueError(
                "motion_observed may be set only with witness_reason='witnessed' "
                f"(got {self.witness_reason!r})"
            )
        return self


class PhysicalBodyControlOwnerV1(BaseModel):
    """Explicit single motor owner. Precedence is enforced in code, not flags."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["physical_body.control_owner.v1"] = PHYSICAL_BODY_CONTROL_OWNER_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    mode: ControlMode
    owner: CommandOwner
    e_stop_latched: bool = False
    hub_lease_id: Optional[str] = None
    orion_action_id: Optional[str] = None
    reason: str = Field(min_length=1)
    observed_at: datetime = Field(default_factory=_utcnow)

    @model_validator(mode="after")
    def _mode_owner_pair_legal(self) -> PhysicalBodyControlOwnerV1:
        from orion.embodiment.physical_body_control import legal_mode_owner_pairs

        if (self.mode, self.owner) not in legal_mode_owner_pairs():
            raise ValueError(
                f"illegal (mode, owner)=({self.mode!r}, {self.owner!r}); "
                "must be a _PRECEDENCE pair"
            )
        return self


class PhysicalBodyStoredV1(BaseModel):
    """sql-writer's durable ack to the Pi outbox (Phase 4 §4.2).

    Published on orion:physical_body:stored after the Postgres commit, and
    again on conflict, so a republished row always earns a fresh ack.
    event_ids are the outbox event ids (the bus payload event_id for state,
    `pbo-<action_id>-<status>` for outcomes, `pbo-<action_id>-<status>-witness` for an outcome's
    camera-witness follow-up; the Pi sends the id in the envelope trace as outbox_event_id). rejected maps an event id to
    the dead-letter reason; a rejected id is acked too, so the Pi stops
    retrying it and the reject stays visible.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["physical_body.stored.v1"] = PHYSICAL_BODY_STORED_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    event_ids: list[str] = Field(default_factory=list)
    rejected: dict[str, str] = Field(default_factory=dict)
    stored_at: datetime = Field(default_factory=_utcnow)
    writer: str = "orion-sql-writer"
