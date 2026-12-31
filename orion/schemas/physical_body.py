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

from orion.schemas.grammar import ActV1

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
    # Phase 6: an Orion session lease ended. The runtime publishes it as its
    # own change row (change_to = ended_reason), never merged into another
    # kind, so the row always exists. Not now-worthy.
    "session_ended",
]
CHANGE_KIND_PRIORITY: tuple[str, ...] = (
    "fault",
    "link_lost",
    "session_opened",
    "control_changed",
    "link_restored",
    "session_ended",
)

# Phase 6 (docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md).
# The model picks a direction word and an effort word. Speeds come only from
# the Pi's translation table (services/orion-body-runtime/app/motion_table.py).
BodyMotion = Literal["forward", "back", "spin_left", "spin_right"]
BodyEffort = Literal["low", "medium"]
ORION_MOVE_MIN_MS = 200
ORION_MOVE_MAX_MS = 1000
# Reason prefix of a refusal made before the motion gate (lease, RC freshness,
# gap, effort). Such a row spends no move, opens no act and never reaches the
# now. A gate refusal keeps the "gate:" prefix.
ADMISSION_REASON_PREFIX = "admission:"
OrionSessionStatus = Literal["pending_rc_proof", "live", "ended"]
DemoKind = Literal["arm_proof", "drive"]
HUMAN_LABEL_WORDS: tuple[str, ...] = ("moved", "not_moved", "wheels_up")
HUMAN_LABEL_CONFOUNDER_PREFIX = "confounder:"
APPLIED_TRACE_MAX_SAMPLES = 600


def valid_human_label(label: str) -> bool:
    """moved / not_moved / wheels_up / confounder:<word>. Given by a person, never inferred."""
    if label in HUMAN_LABEL_WORDS:
        return True
    if label.startswith(HUMAN_LABEL_CONFOUNDER_PREFIX):
        what = label[len(HUMAN_LABEL_CONFOUNDER_PREFIX):]
        return bool(what) and what.replace("_", "").isalnum() and len(what) <= 40
    return False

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


class PhysicalBodyOrionSessionV1(BaseModel):
    """The session lease Juniper arms at the car (Phase 6 spec 6.1).

    Minted on the Pi. Orion may ask for a move only while status is "live".
    An ended lease never revives. who is self-declared (issue #4511).
    """

    model_config = ConfigDict(extra="forbid")

    lease_id: str = Field(min_length=1)
    who: str = Field(min_length=1)
    status: OrionSessionStatus
    armed_at: datetime
    live_at: Optional[datetime] = None
    expires_at: datetime
    moves_used: int = Field(default=0, ge=0)
    moves_max: int = Field(ge=1)
    ended_reason: Optional[str] = None

    @model_validator(mode="after")
    def _status_matches_fields(self) -> PhysicalBodyOrionSessionV1:
        if self.status == "live" and self.live_at is None:
            raise ValueError("status=live requires live_at")
        if self.status == "ended" and not (self.ended_reason or "").strip():
            raise ValueError("status=ended requires ended_reason")
        if self.status != "ended" and self.ended_reason is not None:
            raise ValueError("ended_reason is set only when status=ended")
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
    # Phase 6: the current (or last) Orion session lease. None: never armed
    # since the runtime started.
    orion_session: Optional[PhysicalBodyOrionSessionV1] = None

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
    """One bounded move Orion asks for. Never a raw motor tuple from an LLM.

    Phase 6 reshaped this model in place (spec "Proposed schema / API
    changes" item 1). Before Phase 6 the kind had no channel, producer,
    consumer or stored row, so no reader of the old shape exists. Removed:
    max_speed, timeout_ms, stop_conditions, goal_ref, state_ref, deadline_at,
    expected_outcome_ref. extra="forbid" refuses a message that still carries
    one. Speed comes only from the Pi table; duration only from duration_ms.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["physical_body.action_request.v1"] = PHYSICAL_BODY_ACTION_REQUEST_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    action_id: str = Field(min_length=1)
    correlation_id: str = Field(min_length=1)
    skill: Literal["traverse"] = "traverse"
    motion: BodyMotion
    effort: BodyEffort
    duration_ms: int = Field(ge=ORION_MOVE_MIN_MS, le=ORION_MOVE_MAX_MS)
    why: str = Field(min_length=1, max_length=280)
    orion_session_id: str = Field(min_length=1)
    source_controller: Literal["orion-cortex-exec"] = "orion-cortex-exec"
    requested_at: datetime = Field(default_factory=_utcnow)

    @field_validator("why")
    @classmethod
    def _why_non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("why must be non-empty")
        return v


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
    # Phase 6. All optional: an attended nudge sets none of them.
    # traverse_acts rides only the first outcome row of an admitted Orion
    # request; sql-writer opens the acts in the transaction that stores the row.
    traverse_acts: Optional[list[ActV1]] = None
    why: Optional[str] = Field(default=None, max_length=280)
    orion_session_id: Optional[str] = None
    # Given by a person at drive time. Orion never infers a label.
    human_label: Optional[str] = None
    label_by: Optional[str] = None
    # When the label was given. A later label wins over an earlier one, however late either arrives.
    labelled_at: Optional[datetime] = None
    demo_kind: Optional[DemoKind] = None
    # RC demonstration: [t_ms, left, right] per telemetry line while mode=rc.
    applied_trace: Optional[list[list[int]]] = Field(default=None, max_length=APPLIED_TRACE_MAX_SAMPLES)
    trace_truncated: Optional[bool] = None
    # A hint for the caller on a too_soon / rc_proof_stale refusal. Not stored.
    retry_after_s: Optional[float] = Field(default=None, ge=0)

    @field_validator("human_label")
    @classmethod
    def _human_label_known(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not valid_human_label(v):
            raise ValueError(
                "human_label must be moved, not_moved, wheels_up or confounder:<word>"
            )
        return v

    @field_validator("applied_trace")
    @classmethod
    def _trace_rows_are_triples(cls, v: Optional[list[list[int]]]) -> Optional[list[list[int]]]:
        if v is not None and any(len(row) != 3 for row in v):
            raise ValueError("applied_trace rows are [t_ms, left, right]")
        return v

    @model_validator(mode="after")
    def _label_needs_labeler(self) -> PhysicalBodyOutcomeV1:
        if self.human_label is not None and not (self.label_by or "").strip():
            raise ValueError("human_label requires label_by")
        return self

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
