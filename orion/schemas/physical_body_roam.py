"""Free roam contracts for the physical body (Hermes car).

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md

Every model here rides a NEW channel. PhysicalBodyStateV1 is not changed,
because its readers use extra="forbid" and would drop every row until
rebuilt. PhysicalBodyOutcomeV1 has one new optional field, labelled_at. The Pi
sends it only on a label, so orion-sql-writer is rebuilt before the Pi.

Three rules these shapes keep:

* No model supplies a motor speed. A steer carries a bias and a pace WORD.
  The Pi turns words into speeds from its own table, under the window's
  speed ceiling. Only a person's jog (operator request) names raw speeds.
* The Pi drives from its own camera reflex. A steer is advice with a short
  life. With no steer the car still avoids, slows and stops by itself.
* One stored row per stretch of driving (a segment), never one per motor line.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, ClassVar, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PHYSICAL_BODY_OPERATOR_REQUEST_KIND = "physical_body.operator_request.v1"
PHYSICAL_BODY_OPERATOR_REPLY_KIND = "physical_body.operator_reply.v1"
PHYSICAL_BODY_ROAM_REQUEST_KIND = "physical_body.roam_request.v1"
PHYSICAL_BODY_ROAM_STATUS_KIND = "physical_body.roam_status.v1"
PHYSICAL_BODY_ROAM_SEGMENT_KIND = "physical_body.roam_segment.v1"
BODY_ROAM_DECISION_KIND = "body_roam.decision.v1"
BODY_PLACE_REQUEST_KIND = "body_place.request.v1"
BODY_PLACE_REPLY_KIND = "body_place.reply.v1"

# A lease minted from the Hub panel starts with this prefix. It is live at
# once (no RC stick proof): Juniper's written waiver of 2026-12-25 in
# docs/hardware/orion-body-wiring.md. A lease armed at the car keeps the
# "session:" prefix and its RC proof.
ROAM_WINDOW_LEASE_PREFIX = "window:"

# The firmware cap after the v2.1 flash (analogWrite range). The Pi refuses a
# ceiling above what the Uno's hello reports.
ROAM_SPEED_HARD_MAX = 255
ROAM_WINDOW_MAX_MIN = 240
ROAM_MAX_SECONDS = 3600
ROAM_FREE_SECTORS = 9
ROAM_TRACE_MAX_SAMPLES = 240
# The Uno prints its sensors about 15 times a second, so a 30 s segment has about 450 readings.
ROAM_SENSE_TRACE_MAX_ROWS = 900
# What each place in a sense_trace row holds. The one definition: the Pi builds its rows from it.
ROAM_SENSE_COLUMNS = ("t_ms", "dist_cm", "line_left", "line_middle", "line_right", "acc_x_mg", "acc_y_mg", "acc_z_mg",
                      "turn_x_dps", "turn_y_dps", "turn_z_dps", "volt_raw")
ROAM_STEER_MAX_TTL_S = 20.0

OperatorOp = Literal[
    "open_window",   # mint a window lease: minutes, speed_ceiling
    "close_window",  # end the lease and any roam in it
    "stop",          # stop the motors now and end the roam; the window stays open
    "jog",           # one move by Juniper's hand: left, right, duration_ms
    "label",         # her label for a past move: action_id, label
    "talk",          # record the car mic for talk_seconds and send it as her chat turn
]

RoamOp = Literal["start", "stop", "steer", "set_intent"]

# Who chose. "orion": Orion started or stopped it (cortex verb). "juniper":
# she pressed the button. "planner": the fast look-and-choose loop (steer only).
RoamChooser = Literal["orion", "juniper", "planner"]

# Words, never numbers. The Pi table maps them to speeds.
RoamPace = Literal["hold", "slow", "cruise", "fast"]

RoamPhase = Literal[
    "idle",       # no roam running
    "cruising",   # driving where the floor is free
    "avoiding",   # turning away from something close
    "escaping",   # stuck: backing out and turning
    "holding",    # roam is on but the car is stopped on purpose (pace hold, or waiting for a fresh frame)
    "ended",
]

RoamEndReason = Literal[
    "stopped_by_orion",
    "stopped_by_juniper",
    "rc_takeover",
    "window_closed",
    "window_expired",
    "time_up",
    "stuck",            # too many escapes in a short time
    "camera_blind",     # no fresh frame for too long
    "eyes_lost",        # the front distance sensor answered in this roam and then went silent
    "bus_lost",         # the STOP button could not reach the car, so it stopped itself
    "link_lost",        # serial to the Uno dropped
    "uno_session_changed",
    "estop",
    "fault",
    "runtime_restart",
]

RoamSegmentEvent = Literal[
    "stuck", "escape", "avoid", "steer_applied", "hold", "resume", "blind", "look",
    "near",      # the front distance sensor, not the camera, stopped the car: detail = cm
    "close_up",  # the camera saw one blurred surface at the nose
    "eyes",      # the distance sensor: detail = "lost" (no reading for 0.5 s) or "back"
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _non_blank(v: str) -> str:
    if not v.strip():
        raise ValueError("must be non-empty")
    return v


class PhysicalBodyOperatorRequestV1(BaseModel):
    """One thing Juniper asks the car for, from the Hub embodiment panel.

    Only orion-hub publishes it, and only from a route her own browser can
    call. who is self-declared (issue #4511).
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["physical_body.operator_request.v1"] = PHYSICAL_BODY_OPERATOR_REQUEST_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    request_id: str = Field(min_length=1)
    op: OperatorOp
    who: str = Field(default="juniper", min_length=1)
    requested_at: datetime = Field(default_factory=_utcnow)
    source_controller: Literal["orion-hub"] = "orion-hub"
    # open_window
    minutes: Optional[int] = Field(default=None, ge=1, le=ROAM_WINDOW_MAX_MIN)
    speed_ceiling: Optional[int] = Field(default=None, ge=1, le=ROAM_SPEED_HARD_MAX)
    # jog: raw speeds are allowed here because a person chose them.
    left: Optional[int] = Field(default=None, ge=-ROAM_SPEED_HARD_MAX, le=ROAM_SPEED_HARD_MAX)
    right: Optional[int] = Field(default=None, ge=-ROAM_SPEED_HARD_MAX, le=ROAM_SPEED_HARD_MAX)
    duration_ms: Optional[int] = Field(default=None, ge=100, le=5000)
    # label
    action_id: Optional[str] = None
    label: Optional[str] = None
    # talk
    talk_seconds: Optional[float] = Field(default=None, ge=1, le=20)

    @model_validator(mode="after")
    def _op_has_its_fields(self) -> PhysicalBodyOperatorRequestV1:
        need = {
            "open_window": ("minutes",),
            "jog": ("left", "right", "duration_ms"),
            "label": ("action_id", "label"),
            "talk": ("talk_seconds",),
        }.get(self.op, ())
        missing = [f for f in need if getattr(self, f) is None]
        if missing:
            raise ValueError(f"op={self.op} requires {', '.join(missing)}")
        if self.op == "label":
            from orion.schemas.physical_body import valid_human_label

            if not valid_human_label(self.label or ""):
                raise ValueError("label must be moved, not_moved, wheels_up or confounder:<word>")
        return self


class PhysicalBodyOperatorReplyV1(BaseModel):
    """The Pi's answer to one operator request. ok=False always carries a reason word."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["physical_body.operator_reply.v1"] = PHYSICAL_BODY_OPERATOR_REPLY_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    request_id: str = Field(min_length=1)
    op: OperatorOp
    ok: bool
    reason: Optional[str] = None
    lease_id: Optional[str] = None
    action_id: Optional[str] = None
    detail: dict[str, Any] = Field(default_factory=dict)
    replied_at: datetime = Field(default_factory=_utcnow)

    @model_validator(mode="after")
    def _refusal_says_why(self) -> PhysicalBodyOperatorReplyV1:
        if not self.ok and not (self.reason or "").strip():
            raise ValueError("ok=false requires reason")
        return self


class PhysicalBodyRoamRequestV1(BaseModel):
    """Start, stop, steer, or re-aim a roam.

    start / stop / set_intent are chosen acts: Orion's come from the cortex
    verb skills.body.roam.v1, Juniper's from the Hub panel. steer is the
    planner's advice and is not an act.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["physical_body.roam_request.v1"] = PHYSICAL_BODY_ROAM_REQUEST_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    request_id: str = Field(min_length=1)
    correlation_id: str = Field(min_length=1)
    op: RoamOp
    chooser: RoamChooser
    source_controller: Literal["orion-cortex-exec", "orion-hub", "orion-body-roam"]
    requested_at: datetime = Field(default_factory=_utcnow)
    # The window lease this roam runs in. Required for start.
    lease_id: Optional[str] = None
    # Set by the Pi's reply for start; required on stop / steer / set_intent.
    roam_id: Optional[str] = None
    # start / set_intent: what the roam is for, in words. The planner reads it.
    intent: Optional[str] = Field(default=None, max_length=280)
    why: Optional[str] = Field(default=None, max_length=280)
    max_seconds: Optional[int] = Field(default=None, ge=10, le=ROAM_MAX_SECONDS)
    # steer: -1.0 is hard left, 0 is straight on, +1.0 is hard right.
    bias: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    pace: Optional[RoamPace] = None
    steer_ttl_s: Optional[float] = Field(default=None, gt=0, le=ROAM_STEER_MAX_TTL_S)
    # steer: the decision row this advice came from.
    decision_id: Optional[str] = None

    @model_validator(mode="after")
    def _op_has_its_fields(self) -> PhysicalBodyRoamRequestV1:
        if self.op == "start":
            if not (self.lease_id or "").strip():
                raise ValueError("start requires lease_id")
            if not (self.intent or "").strip() or not (self.why or "").strip():
                raise ValueError("start requires intent and why")
        else:
            if not (self.roam_id or "").strip():
                raise ValueError(f"op={self.op} requires roam_id")
        if self.op == "steer":
            if self.bias is None or self.pace is None or self.steer_ttl_s is None:
                raise ValueError("steer requires bias, pace and steer_ttl_s")
            if self.chooser != "planner":
                raise ValueError("steer comes only from the planner")
        elif self.chooser == "planner":
            raise ValueError("the planner may only steer")
        if self.op == "set_intent" and not (self.intent or "").strip():
            raise ValueError("set_intent requires intent")
        want = {"orion": "orion-cortex-exec", "juniper": "orion-hub", "planner": "orion-body-roam"}[self.chooser]
        if self.source_controller != want:
            raise ValueError(f"chooser={self.chooser} must come from {want}")
        return self


class PhysicalBodyRoamSteerV1(BaseModel):
    """The steer in force, as the Pi holds it."""

    model_config = ConfigDict(extra="forbid")

    bias: float = Field(ge=-1.0, le=1.0)
    pace: RoamPace
    received_at: datetime
    expires_at: datetime
    decision_id: Optional[str] = None


class PhysicalBodyRoamStatusV1(BaseModel):
    """What the roam is doing right now. Published about once a second while a
    window is open, and at once on a change. Not stored: the segment is the record.

    Also the answer to a roam request: request_id / accepted / refuse_reason
    are set on the status published in reply to that request.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["physical_body.roam_status.v1"] = PHYSICAL_BODY_ROAM_STATUS_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    event_id: str = Field(min_length=1)
    observed_at: datetime
    # The window lease, if one is open.
    lease_id: Optional[str] = None
    window_expires_at: Optional[datetime] = None
    speed_ceiling: Optional[int] = Field(default=None, ge=1, le=ROAM_SPEED_HARD_MAX)
    # The roam, if one is running or just ended.
    roam_id: Optional[str] = None
    phase: RoamPhase
    started_by: Optional[Literal["orion", "juniper"]] = None
    intent: Optional[str] = Field(default=None, max_length=280)
    started_at: Optional[datetime] = None
    ends_at: Optional[datetime] = None
    ended_reason: Optional[RoamEndReason] = None
    # What the motors were last told.
    left: int = Field(default=0, ge=-ROAM_SPEED_HARD_MAX, le=ROAM_SPEED_HARD_MAX)
    right: int = Field(default=0, ge=-ROAM_SPEED_HARD_MAX, le=ROAM_SPEED_HARD_MAX)
    # What the camera reflex sees: how much free floor per sector, left to
    # right, 0.0 (blocked at the bumper) to 1.0 (free to the horizon). None:
    # no fresh frame.
    free: Optional[list[float]] = Field(default=None, min_length=ROAM_FREE_SECTORS, max_length=ROAM_FREE_SECTORS)
    frame_age_ms: Optional[int] = Field(default=None, ge=0)
    # Image shift between the last two frames, in pixels at reflex resolution.
    # The "am I moving" number. None: not measured.
    shift_px: Optional[float] = Field(default=None, ge=0)
    stuck_count: int = Field(default=0, ge=0)
    escapes: int = Field(default=0, ge=0)
    # The decisions that got the car stuck in this roam, newest last, each once: the one in force when the trouble
    # behind an escape began. Left out of the message while there is none, so a reader built before the field still
    # takes the status. The segment's "stuck_choice" events are the stored record.
    stuck_decision_ids: list[str] = Field(default_factory=list, max_length=10)
    segments_stored: int = Field(default=0, ge=0)
    steer: Optional[PhysicalBodyRoamSteerV1] = None
    # Set only on the status that answers a request.
    request_id: Optional[str] = None
    accepted: Optional[bool] = None
    refuse_reason: Optional[str] = None

    @field_validator("free")
    @classmethod
    def _free_in_range(cls, v: Optional[list[float]]) -> Optional[list[float]]:
        if v is not None and any(x < 0.0 or x > 1.0 for x in v):
            raise ValueError("free values are 0.0 to 1.0")
        return v

    @model_validator(mode="after")
    def _shape(self) -> PhysicalBodyRoamStatusV1:
        if self.phase == "ended" and self.ended_reason is None:
            raise ValueError("phase=ended requires ended_reason")
        if self.phase != "ended" and self.ended_reason is not None:
            raise ValueError("ended_reason is set only when phase=ended")
        if self.accepted is False and not (self.refuse_reason or "").strip():
            raise ValueError("accepted=false requires refuse_reason")
        if self.accepted is not None and not (self.request_id or "").strip():
            raise ValueError("accepted requires request_id")
        return self


class PhysicalBodyRoamSegmentV1(BaseModel):
    """One stretch of roaming, at most about 30 s. The stored record, and the
    training row: what the motors were told, what the camera saw, what happened.

    trace rows are [t_ms, left, right, free_ahead_pct, shift_px_x10, phase_code]
    sampled about four times a second. phase_code: 0 cruising, 1 avoiding,
    2 escaping, 3 holding.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["physical_body.roam_segment.v1"] = PHYSICAL_BODY_ROAM_SEGMENT_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    segment_id: str = Field(min_length=1)
    roam_id: str = Field(min_length=1)
    lease_id: str = Field(min_length=1)
    seq_no: int = Field(ge=0)
    started_by: Literal["orion", "juniper"]
    intent: str = Field(min_length=1, max_length=280)
    why: Optional[str] = Field(default=None, max_length=280)
    correlation_id: str = Field(min_length=1)
    started_at: datetime
    ended_at: datetime
    uno_session: Optional[str] = None
    speed_ceiling: int = Field(ge=1, le=ROAM_SPEED_HARD_MAX)
    trace: list[list[int]] = Field(max_length=ROAM_TRACE_MAX_SAMPLES)
    # What the car's own sensors read (firmware v2.2 and newer), every reading, about 15 a second:
    # one value per ROAM_SENSE_COLUMNS, in that order. The segment's "senses" event says which firmware sent them, how
    # many were kept, cut at the row cap, and dropped as damaged.
    # null: not read. dist_cm -1: nothing within 2 m. The line values are raw 0..1023. volt_raw is the battery
    # divider's raw reading, not volts. Empty: the firmware is older than v2.2, or nothing arrived.
    sense_trace: list[list[Optional[int]]] = Field(default_factory=list, max_length=ROAM_SENSE_TRACE_MAX_ROWS)
    # [t_ms, event word, detail] in order.
    events: list[list[Any]] = Field(default_factory=list, max_length=200)
    # Time-weighted share of the segment with the motors on, 0..1.
    driven_share: float = Field(ge=0.0, le=1.0)
    # Sum of camera shift over the segment (pixels at reflex resolution). Not metres.
    shift_px_total: float = Field(ge=0.0)
    stuck_count: int = Field(default=0, ge=0)
    escapes: int = Field(default=0, ge=0)
    decision_ids: list[str] = Field(default_factory=list)
    # percept sha256 of the look at the start and end, when one was uploaded.
    look_before: Optional[str] = None
    look_after: Optional[str] = None
    # Set on the last segment of a roam only.
    roam_ended_reason: Optional[RoamEndReason] = None

    @field_validator("trace")
    @classmethod
    def _trace_rows(cls, v: list[list[int]]) -> list[list[int]]:
        if any(len(row) != 6 for row in v):
            raise ValueError("trace rows are [t_ms, left, right, free_ahead_pct, shift_px_x10, phase_code]")
        return v

    @field_validator("sense_trace")
    @classmethod
    def _sense_rows(cls, v: list[list[Optional[int]]]) -> list[list[Optional[int]]]:
        if any(len(row) != len(ROAM_SENSE_COLUMNS) or row[0] is None for row in v):
            raise ValueError(f"sense_trace rows are {list(ROAM_SENSE_COLUMNS)}")
        return v

    @field_validator("events")
    @classmethod
    def _event_rows(cls, v: list[list[Any]]) -> list[list[Any]]:
        if any(len(row) != 3 for row in v):
            raise ValueError("event rows are [t_ms, event, detail]")
        return v

    @model_validator(mode="after")
    def _times(self) -> PhysicalBodyRoamSegmentV1:
        if self.ended_at < self.started_at:
            raise ValueError("ended_at is before started_at")
        return self


class BodyRoamOptionV1(BaseModel):
    """One way the car could go, as the planner put it to Kev."""

    model_config = ConfigDict(extra="forbid")

    option_id: Literal["left", "ahead", "right", "turn_around", "hold"]
    summary: str = Field(min_length=1, max_length=400)
    # Free floor in that direction, 0..1, from the Pi reflex. None: not known.
    free: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    # How unlike any remembered place this view is, 0 (seen often) to 1 (new). None: not scored.
    novelty: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    things: list[str] = Field(default_factory=list, max_length=20)
    # True when the roam's intent names something the detector found here.
    holds_target: bool = False


class BodyRoamDecisionV1(BaseModel):
    """One look-and-choose step of the planner: what was seen, the options,
    what Kev chose, and the steer that was sent. Stored in body_roam_decision.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["body_roam.decision.v1"] = BODY_ROAM_DECISION_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    decision_id: str = Field(min_length=1)
    roam_id: str = Field(min_length=1)
    correlation_id: str = Field(min_length=1)
    decided_at: datetime = Field(default_factory=_utcnow)
    intent: str = Field(min_length=1, max_length=280)
    # The frame this decision looked at.
    look_sha256: Optional[str] = None
    look_taken_at: Optional[datetime] = None
    caption: Optional[str] = Field(default=None, max_length=600)
    place_id: Optional[str] = None
    place_is_new: Optional[bool] = None
    options: list[BodyRoamOptionV1] = Field(min_length=1, max_length=5)
    # What chose: "kev" (the model answered), "reflex_only" (no model answer:
    # no steer was sent and the Pi drove by its own reflex).
    chosen_by: Literal["kev", "reflex_only"]
    chosen: Optional[Literal["left", "ahead", "right", "turn_around", "hold"]] = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    kev_latency_ms: Optional[float] = Field(default=None, ge=0)
    # The steer that went to the Pi. None: nothing was sent.
    bias: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    pace: Optional[RoamPace] = None
    # Why no steer, or why this one, in a word: no_frame, vision_down, kev_down, chose, stale_roam.
    outcome: str = Field(min_length=1, max_length=60)
    # Milliseconds for each stage: fetch, detect, caption, embed, kev.
    timings_ms: dict[str, float] = Field(default_factory=dict)
    # The house map (docs/superpowers/specs/2026-12-29-body-house-map-design.md). Each is left out of the message while
    # it is None, so a reader built before the map still takes the row.
    # What the look was, kept for good unless Orion forgets the place. Not a picture. Never shown or logged.
    look_embedding: Optional[list[float]] = Field(default=None, min_length=1, max_length=4096)
    embedding_model: Optional[str] = None
    # The likeliest places and their chances, and whether the likeliest one is likely enough to learn from.
    belief: Optional[dict[str, float]] = Field(default=None, max_length=8)
    place_sure: Optional[bool] = None
    # Per way on offer: {way, next: [[place, chance]], no_trouble, tries, troubles}. Made before the steer.
    route_guess: Optional[dict[str, Any]] = None
    # True: Orion refused this place. The row then holds no picture address, caption, things, place or embedding.
    # False: compared with every refusal, and none matched. Empty: not compared (no look, or nobody could), or the map is
    # switched off.
    place_refused: Optional[bool] = None
    # "ended": the map used up its driving time or its days, in this roam or before it. "unknown": the map is on, and
    # nobody could say how it stands, so nothing was written. Empty: before the map, or switched off.
    map_state: Optional[Literal["writing", "ended", "unknown"]] = None

    @model_validator(mode="after")
    def _choice_matches(self) -> BodyRoamDecisionV1:
        if self.chosen_by == "kev" and self.chosen is None:
            raise ValueError("chosen_by=kev requires chosen")
        if self.chosen_by == "reflex_only" and (self.chosen is not None or self.bias is not None):
            raise ValueError("reflex_only carries no choice and no steer")
        if self.chosen is not None and self.chosen not in {o.option_id for o in self.options}:
            raise ValueError("chosen must be one of the options")
        if self.place_refused:
            held = [f for f in ("look_sha256", "caption", "place_id", "look_embedding", "belief", "route_guess")
                    if getattr(self, f) is not None]
            if held or any(o.things for o in self.options):
                raise ValueError(f"a refused place is not described: {', '.join(held) or 'things'}")
        return self

    # The map's fields. A reader built before them refuses a message that names one.
    MAP_FIELDS: ClassVar[tuple[str, ...]] = ("look_embedding", "embedding_model", "belief", "place_sure", "route_guess",
                                             "place_refused", "map_state")

    def message(self) -> dict[str, Any]:
        """The bus payload: every field, but a map field only when it holds something."""
        data = self.model_dump(mode="json")
        return {k: v for k, v in data.items() if v is not None or k not in self.MAP_FIELDS}


PlaceOp = Literal[
    "forget",    # delete what is stored about a place. If the car sees it again, it becomes a new place, or part of a near one
    "refuse",    # forget it, and keep one embedding so that the car never remembers it again
    "unrefuse",  # delete a refusal: the car may learn the place again
]


class BodyPlaceRequestV1(BaseModel):
    """Orion forgets a place, refuses it for good, or takes a refusal back. Two steps: a request without a code only
    says what would go; the answer holds a code; the same request with that code does it. There is no undo.

    An act of Orion's own, from the cortex verb skills.body.place.v1. Nobody else may send it.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["body_place.request.v1"] = BODY_PLACE_REQUEST_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    request_id: str = Field(min_length=1)
    correlation_id: str = Field(min_length=1)
    op: PlaceOp
    # forget and refuse: a place_id. unrefuse: a refusal_id.
    target_id: str = Field(min_length=1, max_length=80)
    code: Optional[str] = Field(default=None, min_length=1, max_length=40)
    chooser: Literal["orion"] = "orion"
    source_controller: Literal["orion-cortex-exec"] = "orion-cortex-exec"
    requested_at: datetime = Field(default_factory=_utcnow)


class BodyPlaceReachV1(BaseModel):
    """How far a refusal reaches. It goes by likeness, so it can cover more than the one place. Numbers only."""

    model_config = ConfigDict(extra="forbid")

    # Stored looks that name a place, and how many of them the refusal would catch.
    looks_total: int = Field(ge=0)
    looks_caught: int = Field(ge=0)
    # Of the caught: old looks without an embedding, counted by the middle of their place.
    caught_by_middle: int = Field(default=0, ge=0)
    # Neither the look nor its place can be compared with the refusal, so nobody knows.
    looks_not_compared: int = Field(default=0, ge=0)
    # Looks without numbers of their own that the middle of their place puts outside. One of them may be inside.
    outside_by_middle: int = Field(default=0, ge=0)
    # The places whose looks close the refusal: counted as caught by the middle, or not compared. At most 40 ids.
    stand_in_places: list[str] = Field(default_factory=list, max_length=40)
    # Other known places, how many have their middle inside, and the looks those hold.
    places_total: int = Field(ge=0)
    places_inside: int = Field(ge=0)
    places_inside_looks: int = Field(ge=0)
    # How unlike the refused place the caught looks are, from their own embeddings: 0 is the same. Empty: none had one.
    unlike_median: Optional[float] = Field(default=None, ge=0)
    unlike_max: Optional[float] = Field(default=None, ge=0)
    cut_off: float = Field(gt=0)
    cut_off_measured: bool = False


class BodyPlaceReplyV1(BaseModel):
    """The planner's answer. done=False with ok=True is the preview. It never says what the place looked like."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["body_place.reply.v1"] = BODY_PLACE_REPLY_KIND
    schema_version: Literal["v1"] = "v1"
    body_id: str = Field(default="orion-body", min_length=1)
    request_id: str = Field(min_length=1)
    op: PlaceOp
    target_id: str = Field(min_length=1, max_length=80)
    ok: bool
    done: bool = False
    # A word: unknown_place, unknown_refusal, roam_running, roam_just_ended, bad_code, store_down, not_finished,
    # not_finished_picture_key, picture_key, looks_without_numbers (refuse: with the reach, and no code).
    reason: Optional[str] = None
    # What would go, or what went.
    looks: Optional[int] = Field(default=None, ge=0)
    routes: Optional[int] = Field(default=None, ge=0)
    # preview: routes between other places. They are worked out again from the stored rows, and then replaced.
    other_routes: Optional[int] = Field(default=None, ge=0)
    pictures: Optional[int] = Field(default=None, ge=0)
    bets: Optional[int] = Field(default=None, ge=0)
    since: Optional[datetime] = None
    # refuse, preview: what else the refusal would cover.
    reach: Optional[BodyPlaceReachV1] = None
    # preview: say this back to do it.
    code: Optional[str] = None
    # refuse, done: the id that takes it back.
    refusal_id: Optional[str] = None
    replied_at: datetime = Field(default_factory=_utcnow)

    @model_validator(mode="after")
    def _refusal_says_why(self) -> BodyPlaceReplyV1:
        if not self.ok and not (self.reason or "").strip():
            raise ValueError("ok=false requires reason")
        if self.done and not self.ok:
            raise ValueError("done requires ok")
        return self
