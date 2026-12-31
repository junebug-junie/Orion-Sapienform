"""Substrate Atlas visual grammar schemas (distinct from schema_kernel ConceptAtomV1)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

GrammarEventKind = Literal[
    "trace_started",
    "trace_ended",
    "atom_emitted",
    "edge_emitted",
    "temporal_hop_emitted",
    "compaction_emitted",
    "projection_emitted",
    "annotation_emitted",
    # Doing on one track (rung 2, docs/superpowers/specs/2026-10-14-orion-
    # thinking-architecture-design.md section 3.2): an efference copy of an act.
    # Opened before the act runs (with what it expects), closed by act_id when
    # its outcome is known. Persisted to grammar_acts by orion-sql-writer.
    "act_opened",
    "act_closed",
]

# Closed, versioned verb vocabulary (design section 3.2). The same at every
# level. Producers as of rung 2: make (orion-thought paintings; orion-durable-runs journal
# compose), infer / ask / sense (orion-durable-runs curiosity, self-inquiry, self-sense eval,
# body economy A5), say (hub chat
# reply, outreach), ask (outreach), look (reading), play (hub retro leisure
# session, 2026-10-22: docs/superpowers/specs/2026-10-22-orion-plays-zelda-design.md
# section E), infer / ask / predict (orion-mind Orion Prime: a thought, a question for
# curiosity, and a held concern graded on whether a question about it settled;
# orion/prime/acts.py, tests in orion/prime/tests). The others are reserved by the
# design and have no producer yet; a new producer must ship with a test.
ActVerb = Literal[
    "sense",
    "look",
    "recall",
    "infer",
    "predict",
    "say",
    "ask",
    "wait",
    "make",
    "maintain",
    "regulate",
    "play",
    # Physical movement of the body car (body car Phase 4, docs/superpowers/specs/2026-12-08-body-car-phase4-
    # experience-spec.md section 4.4). Its own posterior cell act:traverse, so motion never pools with make/maintain.
    # Producer: orion-body-runtime, Orion-source actions only (Phase 6); orion/grammar/body_acts.py builds it.
    "traverse",
]

ActLevel = Literal["metabolic", "organ", "faculty", "deliberate"]

# What an act can be checked against. Each is a BINARY "did this happen by the
# horizon" event, so a horizon that passes with no evidence is a real 0, not a
# guess (that is what lets the writer close expired acts honestly).
#   juniper_replied   -- Juniper sent Orion a chat turn after the act, before
#                        the horizon, by when her turn STARTED. Resolved by
#                        orion-sql-writer from the hub ingress hop
#                        (cockpit_turn_sighting; chat_history_log created_at
#                        fallback); producers never self-report it.
#   artifact_produced -- the act produced its artifact (an image stored, a
#                        reading with real content) before the horizon.
#                        Reported by the producer on close.
#   juniper_answered  -- Juniper answered the camera ask the act opened (a name,
#                        yes/no, same/different) before it expired; dismissed,
#                        "don't know" or unanswered at expiry is 0. Resolved by
#                        orion-sql-writer from the orion_ask row
#                        (orion/grammar/camera_ask_acts.py ask_grade, attention
#                        patch 4a); producers never self-report it.
#   promise_kept      -- a promise Orion made Juniper was kept by the horizon
#                        (72 h): a later judged reply quotes the delivering text
#                        (intention ledger D2,
#                        docs/superpowers/specs/2026-11-11-intention-ledger-design.md).
#                        Opened and producer-closed by orion-hub
#                        (orion/grammar/promise_acts.py); a horizon with no keep is
#                        a 0, or void (not graded) when Juniper wrote no chat turn
#                        inside it. SHADOW until #3531: no grader, track record or
#                        learner reads these acts (promise_acts.SHADOW_ACT_SIGNALS).
# output_used (act consequence bets, docs/superpowers/specs/2026-11-25-act-consequence-bets-design.md):
# another organ used this act's output by the horizon; graded by orion/grammar/output_used.py.
# motor_applied / motion_witnessed (body car Phase 4 section 4.4): resolver-graded by orion-sql-writer from the
# embodied_action row of the act's action id (orion/grammar/body_acts.py). motor_applied is the Uno acknowledging the
# setpoint it latched: NOT evidence of motion. motion_witnessed is graded only from a witness independent of the
# motor path (embodied_action.motion_observed with witness_reason='witnessed'); otherwise not graded (censored).
# CONSUMER-FIRST: ActExpectV1 forbids unknown values, so sql-writer and substrate-runtime deploy before a producer.
ActSignal = Literal[
    "juniper_replied",
    "artifact_produced",
    "juniper_answered",
    "promise_kept",
    "output_used",
    "look_face_verdict_possible",
    "motor_applied",
    "motion_witnessed",
]

# Who supplied an act's outcome.
ActOutcomeSource = Literal["producer", "resolver", "expired"]

AtomType = Literal[
    "raw_span",
    "observation",
    "signal",
    "entity",
    "claim",
    "affective_cue",
    "salience_marker",
    "uncertainty_marker",
    "memory_claim",
    "stance_influence",
    "reasoning_step",
    "action_candidate",
    "spoken_output",
    "scene_state",
    "compaction",
    "projection",
]

RelationType = Literal[
    "derived_from",
    "supports",
    "contradicts",
    "temporal_successor",
    "compacted_into",
    "expands_to",
    "influenced",
    "recalled_by",
    "projected_from",
    "caused_candidate",
    "rendered_as",
    "same_as",
    "near",
    "contains",
    "references",
]

TemporalHopType = Literal[
    "same_turn",
    "prior_turn",
    "prior_session",
    "memory_recall",
    "dream_reentry",
    "projection",
    "counterfactual",
    "compaction_window",
    "future_candidate",
]


class GrammarProvenanceV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_service: str
    source_component: str | None = None
    source_event_id: str | None = None
    source_trace_id: str | None = None
    source_payload_ref: str | None = None
    code_version: str | None = None
    model_id: str | None = None
    prompt_id: str | None = None


class TimeRangeV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: datetime
    end: datetime | None = None


class GrammarAtomV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["grammar_atom.v1"] = "grammar_atom.v1"
    atom_id: str
    trace_id: str
    atom_type: AtomType
    semantic_role: str
    layer: str
    dimensions: list[str] = Field(default_factory=list)
    summary: str
    text_value: str | None = None
    confidence: float | None = None
    salience: float | None = None
    uncertainty: float | None = None
    time_range: TimeRangeV1 | None = None
    source_event_id: str | None = None
    payload_ref: str | None = None
    renderer_hint: str | None = None


class GrammarEdgeV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["grammar_edge.v1"] = "grammar_edge.v1"
    edge_id: str
    trace_id: str
    from_atom_id: str
    to_atom_id: str
    relation_type: RelationType
    confidence: float | None = None
    salience: float | None = None
    layer_from: str | None = None
    layer_to: str | None = None
    temporal_relation: str | None = None
    evidence_event_ids: list[str] = Field(default_factory=list)


class TemporalHopV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["grammar_temporal_hop.v1"] = "grammar_temporal_hop.v1"
    hop_id: str
    trace_id: str
    from_atom_id: str
    to_atom_id: str | None = None
    hop_type: TemporalHopType
    direction: Literal["backward", "forward", "lateral"]
    reason: str
    confidence: float | None = None
    turn_distance: int | None = None
    session_distance: int | None = None
    target_time_range: TimeRangeV1 | None = None


class GrammarCompactionV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["grammar_compaction.v1"] = "grammar_compaction.v1"
    compaction_id: str
    trace_id: str
    source_atom_ids: list[str]
    output_atom_id: str
    compaction_type: str
    method: str
    summary: str
    preserves: list[str] = Field(default_factory=list)
    drops: list[str] = Field(default_factory=list)
    confidence: float | None = None


class GrammarProjectionV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["grammar_projection.v1"] = "grammar_projection.v1"
    projection_id: str
    trace_id: str
    source_atom_ids: list[str]
    projection_type: str
    summary: str
    confidence: float | None = None
    expires_at: datetime | None = None
    projected_atom_id: str | None = None


class ActExpectV1(BaseModel):
    """What an act expects, written BEFORE it runs (the efference copy).

    A producer declares only what it genuinely knows: which signal the act is
    about, which way it should move, and by when. The magnitude
    (``predicted``) is NOT hand-written: orion-sql-writer stamps the current
    EffectPosterior mean for (verb, actor, signal) when it persists the open,
    exactly as ExpectedEffectV1 does for dispatches. ``basis`` says, in words,
    where the horizon and direction came from, and must not be empty.
    """

    model_config = ConfigDict(extra="forbid")

    signal_id: ActSignal
    direction: Literal["increase", "decrease", "no_change"] = "increase"
    horizon_sec: float = Field(gt=0.0)
    basis: str = Field(min_length=1)
    # Writer-stamped. A producer leaves these unset.
    predicted: float | None = None
    predicted_n: int | None = Field(default=None, ge=0)
    cold_start: bool | None = None


class ActCostV1(BaseModel):
    """Currency the act spent. None means not measured, never zero."""

    model_config = ConfigDict(extra="forbid")

    seconds: float | None = Field(default=None, ge=0.0)
    gpu_seconds: float | None = Field(default=None, ge=0.0)
    tokens: int | None = Field(default=None, ge=0)
    watts: float | None = Field(default=None, ge=0.0)


class ActCostV2(BaseModel):
    """ActCostV1 plus the body economy's per-constraint currencies (body economy Patch A2,
    docs/superpowers/specs/2026-10-23-organism-body-economy-design.md, Organ 3 "ActCostV2").

    Additive and optional: every V1 field, same meaning. None means not measured, never zero.

    * ``seconds``: wall time from act_opened to act_closed. The act ledger fills it on a PRODUCER
      close when the producer left it unset and the open time is known. A resolver or expired
      close is stamped at the horizon (or at Juniper's reply), so its wall time is not what the
      act spent: left None.
    * ``gpu_slot_s_by_lane``: GPU pool slot-seconds held, per lane (pool role). Filled on close
      from ``gpu_pool_events`` leases whose ``turn_correlation_id`` is the act's correlation_id.
    * ``wh_by_host``: watt-hours of the WHOLE MACHINE above rest, per host: the host's chassis watts
      (at the wall) above its rest, split over the act's GPU pool leases by each card's above-idle
      share of the host's load (cards + CPU), then by lease share (orion/energy/act_energy.py,
      orion/grammar/act_energy_fill.py). A host with no chassis meter or no rest falls back to GPU
      above idle and ``basis["wh"]`` says so for that host. CPU above rest is in the split but not
      charged to an act (an act does not name its containers). An act with no GPU lease, or a card
      with no reading, leaves it None.
    * ``wh_gpu_by_host``: the GPU-above-idle part alone (the act's card watts above each card's idle
      floor, by lease share). ``wh_by_host - wh_gpu_by_host`` is the overhead (fans, PSU loss,
      memory) the act caused; it can read below 0 on a short act, because the chassis meter and the
      cards are not read at the same instant.
    * ``usd``: dollars for ``wh_by_host`` at the house tariff's marginal $/kWh. None without Wh or
      without a recent rate.
    * ``heat_c_by_host``: cabinet degC the act adds, per host: the fitted heat sensitivity
      (config/physiology/heat_sensitivity.yaml) x ``wh_gpu_by_host`` / 100. The fit's regressor is
      compute watts, so the GPU part is its input. A host with no usable fit is absent.
    * ``basis``: per field, in words, how it was measured (cards, samples, share, rate, fit), or
      why it was not.
    * ``juniper_msgs``: messages that reached Juniper. Not measured yet.
    * ``claude_limit_events``: Claude limit events the act triggered. Not measured yet.

    CONSUMER-FIRST: ``ActV1.cost`` accepts V1 or V2, but V1 and ActV1 are extra="forbid", so a
    reader running older code rejects a V2 payload outright. Producers keep sending V1 (or no cost)
    until every reader of ``orion:grammar:event`` (sql-writer, and substrate-runtime reading
    ``grammar_events``) runs code that knows V2. The writer-side fill below never crosses the bus:
    it lands only in ``grammar_acts.cost_json``.
    """

    model_config = ConfigDict(extra="forbid")

    seconds: float | None = Field(default=None, ge=0.0)
    gpu_seconds: float | None = Field(default=None, ge=0.0)
    tokens: int | None = Field(default=None, ge=0)
    watts: float | None = Field(default=None, ge=0.0)
    gpu_slot_s_by_lane: dict[str, float] | None = None
    wh_by_host: dict[str, float] | None = None
    wh_gpu_by_host: dict[str, float] | None = None
    juniper_msgs: int | None = Field(default=None, ge=0)
    claude_limit_events: int | None = Field(default=None, ge=0)
    usd: float | None = Field(default=None, ge=0.0)
    heat_c_by_host: dict[str, float] | None = None
    basis: dict[str, str] | None = None

    @model_validator(mode="after")
    def _non_negative_maps(self) -> "ActCostV2":
        for name in ("gpu_slot_s_by_lane", "wh_by_host", "wh_gpu_by_host", "heat_c_by_host"):
            for key, value in (getattr(self, name) or {}).items():
                if value < 0:
                    raise ValueError(f"{name}[{key!r}] must be >= 0, got {value!r}")
        return self

    @classmethod
    def from_any(cls, cost: "ActCostV1 | ActCostV2 | None") -> "ActCostV2 | None":
        if cost is None:
            return None
        if isinstance(cost, cls):
            return cost
        return cls(**cost.model_dump())


class ActOutcomeV1(BaseModel):
    """What actually happened, on the expectation's own scale."""

    model_config = ConfigDict(extra="forbid")

    value: float
    observed_at: datetime
    source: ActOutcomeSource = "producer"
    note: str = ""
    # False: the act could not run (no GPU seat, the run's deadline, a cancel, a harness turn that failed). The
    # producer sets it from its own structured state (exception class, status), never from note text. close_act
    # keeps the grade (value 0) but writes the KL, not -ln q(y), so the miss cannot wake Prime (#4125).
    # None: not said; today's behaviour. True is not sent: nothing reads it.
    # CONSUMER-FIRST: extra="forbid", so every reader of orion:grammar:event (sql-writer, substrate-runtime) must
    # run this code before a producer sends the field.
    ran: bool | None = None

    @model_validator(mode="after")
    def _binary_value(self) -> "ActOutcomeV1":
        # Every ActSignal is a binary event (see ActSignal above).
        if self.value not in (0.0, 1.0):
            raise ValueError(f"act outcome value must be 0 or 1, got {self.value!r}")
        if self.ran is False and self.value != 0.0:
            raise ValueError("an act that could not run cannot have produced its outcome (ran=False needs value 0)")
        return self

    @model_serializer(mode="wrap")
    def _omit_unsaid_ran(self, handler: Any) -> dict[str, Any]:
        # A close that does not say "ran" serializes exactly as before the field existed, so a producer rebuilt before
        # its readers only breaks them when it actually sends ran=False (consumer-first, #4125). Cost: the
        # serialization-mode JSON schema of this model reads as a free object; the validation schema is unchanged.
        # (Field(exclude_if=...) would avoid that, but services pin pydantic 2.10.)
        data = handler(self)
        if isinstance(data, dict) and data.get("ran") is None:
            data.pop("ran", None)
        return data


class ActV1(BaseModel):
    """One act, as a TOTE unit (Test -> Operate -> Test -> Exit).

    act_opened carries identity, verb, test_before and expect.
    act_closed carries the same act_id plus outcome (and cost if measured).
    ``error`` (outcome - predicted) is computed by the writer at close; a
    producer never fills it, because it never sees ``predicted``.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["grammar_act.v1"] = "grammar_act.v1"
    act_id: str = Field(min_length=1)
    parent_act_id: str | None = None
    level: ActLevel
    actor: str = Field(min_length=1)
    verb: ActVerb
    object_ref: str | None = None
    test_before: str | None = None
    expect: ActExpectV1 | None = None
    # V1 or V2 (consumer-first: see ActCostV2). A dict with only V1 keys parses as V1.
    cost: ActCostV1 | ActCostV2 | None = None
    outcome: ActOutcomeV1 | None = None
    error: float | None = None
    goal_ref: str | None = None
    workspace_ref: str | None = None

    @model_validator(mode="after")
    def _expect_required_above_metabolic(self) -> "ActV1":
        if self.level != "metabolic" and self.expect is None:
            raise ValueError(f"{self.level} act {self.act_id!r} must carry an expect")
        return self


class GrammarEventV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["grammar_event.v1"] = "grammar_event.v1"
    event_id: str
    event_kind: GrammarEventKind
    trace_id: str
    parent_event_id: str | None = None
    root_event_id: str | None = None
    session_id: str | None = None
    turn_id: str | None = None
    correlation_id: str | None = None
    emitted_at: datetime
    observed_at: datetime | None = None
    layer: str | None = None
    dimensions: list[str] = Field(default_factory=list)
    atom: GrammarAtomV1 | None = None
    edge: GrammarEdgeV1 | None = None
    temporal_hop: TemporalHopV1 | None = None
    compaction: GrammarCompactionV1 | None = None
    projection: GrammarProjectionV1 | None = None
    act: ActV1 | None = None
    provenance: GrammarProvenanceV1

    @model_validator(mode="after")
    def _act_events_carry_an_act(self) -> "GrammarEventV1":
        if self.event_kind in ("act_opened", "act_closed"):
            if self.act is None:
                raise ValueError(f"{self.event_kind} requires act")
            if self.event_kind == "act_closed" and self.act.outcome is None:
                raise ValueError("act_closed requires act.outcome")
        return self


class GrammarTraceV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["grammar_trace.v1"] = "grammar_trace.v1"
    trace_id: str
    trace_type: str
    session_id: str | None = None
    turn_id: str | None = None
    root_event_id: str | None = None
    started_at: datetime
    ended_at: datetime | None = None
    status: Literal["open", "closed"] = "open"
    summary: str | None = None
