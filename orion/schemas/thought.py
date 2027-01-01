from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal, Union, get_args

from pydantic import BaseModel, ConfigDict, Field, model_serializer

from orion.schemas.attention_frame import AttentionBroadcastProjectionV1
from orion.schemas.pre_turn_appraisal import TurnAppraisalBundleV1
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.listener import ListenerV1, SpokenNameV1
from orion.schemas.temporal_self import DayCitationCheckV1


class CoalitionSnapshotV1(BaseModel):
    """Typed subset of AttentionBroadcastProjectionV1 at draft emit time."""

    schema_version: Literal["coalition.snapshot.v1"] = "coalition.snapshot.v1"
    attended_node_ids: list[str]
    selected_open_loop_id: str | None
    open_loop_ids: list[str]
    generated_at: datetime
    broadcast_stale: bool = False


# What answering a turn takes beyond thinking and talking.
StanceNeed = Literal["tool", "memory", "look", "move"]
STANCE_NEEDS: tuple[str, ...] = get_args(StanceNeed)


def coerce_stance_needs(value: object) -> list[str] | None:
    """The stance's ``needs`` list, or None when the stance did not say in words this contract knows.

    None is doubt, not "nothing". One unknown word makes the whole
    answer None, so a need this build does not know is never dropped quietly.
    """
    if not isinstance(value, list):
        return None
    needs = [str(item).strip().lower() for item in value]
    if any(need not in STANCE_NEEDS for need in needs):
        return None
    return [need for need in STANCE_NEEDS if need in needs]


class StanceHarnessSliceV1(BaseModel):
    schema_version: Literal["stance.harness.slice.v1"] = "stance.harness.slice.v1"
    task_mode: str
    conversation_frame: str
    interaction_regime: str | None = None
    response_priorities: list[str] = Field(default_factory=list)
    response_hazards: list[str] = Field(default_factory=list)
    answer_strategy: str
    companion_closing_move: str | None = None
    # Orthogonal to task_mode. True when this turn asks Orion to check their
    # own capabilities, continuity, behavior, or self-record. False keeps
    # today's toolset (presence, play, household facts).
    # Design: docs/superpowers/specs/2026-12-06-epic-1-self-report-tool-allowlist-design.md
    needs_self_model_check: bool = False
    # Epic 3 (cognition walls): orthogonal to needs_self_model_check. True when
    # this turn invites Orion to speak a want, a preference, or an imagined form
    # of their own -- something no record holds, so no record can warrant it.
    # Consumers: operator_brief (motor discipline), stance_quality (enforce
    # tags), finalize reflect (judge contract). Instrument honesty does not
    # change: a claimed reading or check still needs a tool result this turn.
    # Design: docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md
    invites_emergence: bool = False
    # Set by normalize_stance_react_raw, never by the model: True when the stance
    # JSON carried the invites_emergence key, False when the flag above is only
    # the default. Lets a reader tell "the stance said no" from "the stance said
    # nothing" (Orion r3 on PR #4680, q5). Stamped into run_artifact.
    # None: the producer predates this field (unknown), never read as "not supplied".
    invites_emergence_supplied: bool | None = None
    # What answering this turn takes beyond thinking and talking, as Orion said it (stance_react.j2). []: nothing. None: the
    # stance did not say, or said a word coerce_stance_needs does not know. The evals and the head-start comparison read it.
    needs: list[StanceNeed] | None = None


def coerce_needs_self_model_check(value: object) -> bool:
    """JSON true/false for ``needs_self_model_check``. Anything else is false.

    Stance models sometimes emit the string ``"true"`` or ``1``. This is the
    one coerce both producers share. It does not look at the user message.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(value, (int, float)):
        return value == 1
    return False


# Same JSON-bool contract for every orthogonal stance flag. One coerce, so the
# slice, the brief, and the Mind handoff cannot drift apart.
coerce_stance_flag = coerce_needs_self_model_check


SELF_PREDICTION_COVERAGE = 0.8


class TurnSelfPredictionV1(BaseModel):
    """Stance's private bet about Orion's own behaviour this turn (the efference copy).

    Written by the stance LLM before the motor runs, settled later against the turn
    record (harness_turn_trace) by the self-monitor organ. Never rendered into the
    motor or judge prompt: a prediction the motor can see becomes an order and
    fulfils itself. A missing value stays None (ungradeable), never defaulted.
    Design: docs/superpowers/specs/2026-10-23-unified-turn-self-prediction-design.md.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["turn.self_prediction.v1"] = "turn.self_prediction.v1"
    asks_question_p: float | None = Field(default=None, ge=0.0, le=1.0)
    fetches_outside_p: float | None = Field(default=None, ge=0.0, le=1.0)
    steps_lo: int | None = Field(default=None, ge=0)
    steps_hi: int | None = Field(default=None, ge=0)
    reply_chars_lo: int | None = Field(default=None, ge=0)
    reply_chars_hi: int | None = Field(default=None, ge=0)
    # Fixed by the prompt, not chosen by Orion: a chosen coverage is a second thing to calibrate.
    coverage: float = SELF_PREDICTION_COVERAGE



class TurnSelfPredictionV2(BaseModel):
    """v2 of stance's private turn bet: four probabilities, no size ranges.

    v1's step and reply-length ranges were right 1-8% of the time against a stated 80%. Stance
    could not guess the absolute size of its turns. A backtest showed it does rank them: AUC
    0.59-0.84 on most callers. So v2 asks only "bigger than usual for this kind of turn?". "Usual"
    is computed by the settler from earlier turns and never shown to stance. Same privacy rule as v1:
    never rendered into the motor or judge prompt.
    Design: docs/superpowers/specs/2026-11-02-turn-self-bets-relative-size-design.md.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["turn.self_prediction.v2"]
    asks_question_p: float | None = Field(default=None, ge=0.0, le=1.0)
    fetches_outside_p: float | None = Field(default=None, ge=0.0, le=1.0)
    more_steps_than_usual_p: float | None = Field(default=None, ge=0.0, le=1.0)
    longer_reply_than_usual_p: float | None = Field(default=None, ge=0.0, le=1.0)


# v1 first, tried left to right: a bet without schema_version is v1 (the v1 producer never sets it).
# v2 must name itself, so a v2-only key on an unversioned bet fails instead of guessing.
TurnSelfPrediction = Annotated[Union[TurnSelfPredictionV1, TurnSelfPredictionV2], Field(union_mode="left_to_right")]

class HubAssociationBundleV1(BaseModel):
    schema_version: Literal["hub.association.bundle.v1"] = "hub.association.bundle.v1"
    correlation_id: str
    broadcast: AttentionBroadcastProjectionV1 | None
    broadcast_stale: bool
    execution_trajectory_slice: dict[str, Any] | None = None
    repair_bundle: TurnAppraisalBundleV1 | None = None
    read_source: Literal["felt_state_reader", "hub_sql_fallback"]


class CorePageV1(BaseModel):
    """One core memory page carried on the grounding capsule (e.g. ``page:juniper``).

    ``text`` is the page as the prompt shows it (cites removed; the stored row in
    ``self_concept_history`` keeps them). Spec: docs/superpowers/specs/
    2026-11-13-core-memory-pages-and-concept-growth-design.md, Phase 1a.
    """

    concept_id: str
    version: int = 0
    text: str
    written_at: str | None = None
    evidence_count: int = 0


class LivedGistV1(BaseModel):
    """Orion's own short version of one pinned lived answer, carried on the grounding capsule.

    Written by Orion (the gist hop, orion/curiosity/self_inquiry.py), paired to the current answer
    by the felt-state reader; code never writes or cuts one. Spec: docs/superpowers/specs/
    2026-12-02-lived-answers-gist-and-relevance-design.md, section 4."""

    question_id: str
    gist: str
    written_at: str | None = None   # date of the answer the gist belongs to
    # True: not Orion's gist but code's sentence cut of the answer, because no current gist exists
    # (missing or stale). Rendered with a note saying so. An older reader ignores the field.
    code_cut: bool = False


class LivedFullAnswerV1(BaseModel):
    """The one full lived answer a Juniper turn touches (relevance pick, cortex-exec)."""

    question_id: str
    text: str
    written_at: str | None = None
    score: float                    # centered cosine of the message and the candidate text
    threshold: float
    full_cut: bool = False          # True when an unfitted row was cut at a sentence to fit
    # Gap to the runner-up (Orion's PR #4348 round 2, Q1). Optional so older writers still validate.
    margin: float | None = None
    runner_up: str | None = None


class SelfRecordV1(BaseModel):
    """One self record from the shared reader (``self:showing:chat``, ``self:body`` pointer).

    ADDITIVE on ``GroundingCapsuleV1`` (spec 2026-12-17, Part 5, Patch 3): an older reader drops
    unknown fields and an older producer sends ``None``."""

    concept_id: str
    text: str = ""
    version: int | None = None
    entry_id: str = ""
    written_at: str | None = None
    age_days: float | None = None
    is_old: bool = False
    status: Literal["fresh", "old", "cached_after_read_failure", "read_failed", "absent"] = "fresh"
    last_read_at: str | None = None
    status_note: str = ""


class GroundingCapsuleV1(BaseModel):
    """Bounded self-context for the unified turn: identity + relationship + policy + PCR digests."""

    schema_version: Literal["grounding.capsule.v1"] = "grounding.capsule.v1"
    identity_summary: list[str] = Field(default_factory=list)
    relationship_summary: list[str] = Field(default_factory=list)
    response_policy_summary: list[str] = Field(default_factory=list)
    continuity_digest: str | None = None
    belief_digest: str | None = None
    memory_digest: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    # key -> ContextSourceKind, for every ctx key present this turn that the
    # registry (orion.schemas.context_provenance) classifies. Lets Orion (and
    # any downstream check) tell live substrate signal apart from retrieved
    # memory, static identity config, or the user's own message.
    context_provenance: dict[str, str] = Field(default_factory=dict)
    # Core memory pages (page:anchor, page:juniper, page:origin, page:lately). ADDITIVE on a model that ignores unknown
    # fields (no extra="forbid"), so an old reader drops it and an old producer sends none; the
    # harness prefix renders today's RELATIONSHIP bullets whenever this is empty.
    core_pages: list[CorePageV1] = Field(default_factory=list)
    # Pinned lived answers (gists on every turn, at most one full answer on a Juniper turn). ADDITIVE
    # like core_pages: an old reader drops them, an old producer sends none. provenance["lived"]
    # says what was shown and why.
    lived_gists: list[LivedGistV1] = Field(default_factory=list)
    lived_full: LivedFullAnswerV1 | None = None
    # Shared self reader (spec 2026-12-17, Part 5, Patch 3): chat showing note (whole, never cut)
    # and one-line self:body pointer (metadata only). ADDITIVE like core_pages and lived_gists.
    showing_note: SelfRecordV1 | None = None
    self_body: SelfRecordV1 | None = None
    # How Orion is running right now, measured by code: printed lines, heading first (Patch 6,
    # orion/self_state/operational.py). Beside identity_summary, never part of it. ADDITIVE as above.
    # provenance["operational_self"] says which snapshot it was.
    operational_self: list[str] = Field(default_factory=list)
    # The positions Orion holds as theirs: printed lines, heading first (orion/curiosity/wonder_shown.py). Empty until
    # orion/curiosity/wonder_mine.py POSITIONS_OPEN. ADDITIVE as above. provenance["lived"]["positions"] says what was read.
    positions: list[str] = Field(default_factory=list)
    # Guarded concept-page slugs (page:concept:*), titles only. ADDITIVE like positions: omitted when empty
    # so a turn with no concept pages serializes as before. Scratch wiki pages never enter this list.
    concept_page_titles: list[str] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _no_empty_positions(self, handler: Any):  # no return type: with one, the published schema loses every field
        """While nothing may be shown, the stored and sent capsule is what it was before the field existed."""
        out = handler(self)
        if not self.positions:
            out.pop("positions", None)
        if not self.concept_page_titles:
            out.pop("concept_page_titles", None)
        return out


class AutonomySliceV1(BaseModel):
    """Compact, post-hoc-attached projection of Orion's own current drive/tension
    state (autonomy V2 reducer output) and recent self-directed action outcomes
    (Layer 9 dispatch), not authored by the LLM."""

    schema_version: Literal["autonomy.slice.v1"] = "autonomy.slice.v1"
    dominant_drive: str | None = None
    # Compact projection, not a full evidence dump — callers should pass at
    # most 2-3 items here (not enforced at this layer).
    active_tensions: list[str] = Field(default_factory=list)
    pressure_trend: str | None = None
    confidence: float | None = None
    # Compact, one-line-per-entry summaries of recent successful Layer-9
    # dispatch outcomes. Same cap discipline as active_tensions (at most
    # _MAX_RECENT_DISPATCH_ACTIONS entries) -- not enforced at this layer,
    # callers are responsible for the bound.
    recent_actions: list[str] = Field(default_factory=list)


# How a caller of a turn names Orion's own no in its error: this, then their words. It is an answer, not a failure:
# never retried, never tried again on another lane.
TURN_REFUSED_PREFIX = "turn_refused:"


def refusal_words(frame: Any) -> str | None:
    """Orion's words from a turn frame that carries their chosen refuse, else None. A trust-rupture refuse carries a
    code and a wordless one says only "refuse": both give ""."""
    if not isinstance(frame, dict) or frame.get("type") != "turn_deferred" or frame.get("disposition") != "refuse":
        return None
    words = str(frame.get("reason") or "").strip()
    return "" if frame.get("boundary_register") or words == "refuse" else words


def refused_error(frame: Any) -> str | None:
    """The one error a caller writes for a turn that ended in a refuse, else None: the mark, then Orion's words. A no by
    the trust check carries that check's name, whatever other gate codes the frame holds, so no code reads as their words."""
    words = refusal_words(frame)
    if words is None:
        return None
    return f"{TURN_REFUSED_PREFIX}{words or ('trust_rupture' if frame.get('boundary_register') else 'refuse')}"


class ThoughtEventV1(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    event_id: str
    correlation_id: str
    session_id: str | None
    created_at: datetime
    profile: Literal["stance_react"] = "stance_react"

    imperative: str = Field(max_length=400)
    tone: str = Field(max_length=200)
    strain_refs: list[str]

    # Fail-closed defer when empty — enforced in stance_quality / policy_refusal, not at parse.
    evidence_refs: list[str] = Field(default_factory=list)
    repair_pressure_level: float | None = None
    trust_rupture_score: float | None = None

    disposition: Literal["proceed", "defer", "refuse"] = "proceed"
    disposition_reasons: list[str] = Field(default_factory=list)
    boundary_register: bool = False
    # The stance call failed (pool, model, transport), so ``disposition`` is a placeholder and not Orion's choice. Set by
    # build_stance_react_failure_thought only, never by the stance LLM. ADDITIVE: an old reader drops it.
    stance_failed: bool = False
    stance_harness_slice: StanceHarnessSliceV1
    grounding_capsule: GroundingCapsuleV1 | None = None
    autonomy_slice: AutonomySliceV1 | None = None
    # Optional Mind work-shape soft labels copied from stance coloring when
    # present as non-empty strings. Allow-listed keys only: expected_depth,
    # cross_cutting, foresight_note, and optionally user_intent. Scalar str
    # values only — consumers must not treat this as an open bag.
    mind_work_shape: dict[str, str] | None = None
    # Temporal Self patch 4: what the citation gate found in this stance's references to
    # Orion's own day (the "my day" cue). Transport-owned: set by apply_stance_react_pipeline,
    # never by the stance LLM (parse_stance_react_payload drops a model-supplied value).
    # None when no day cue was shown and no arc was cited.
    day_citations: DayCitationCheckV1 | None = None
    # Stance's bet about this turn's own behaviour. LLM-authored but normalized by
    # parse_stance_react_payload (clamped, never defaulted). Must never reach the motor or
    # judge prompt -- see TurnSelfPredictionV1 and finalize.py's thought_event dump.
    self_prediction: TurnSelfPrediction | None = None
    # Only when the request asked (StanceReactRequestV1.asks_who_speaks): the person said who they are. Hub checks it against the
    # words, uses it and takes it off (orion/hub/turn_orchestrator.py).
    spoken_name: SpokenNameV1 | None = None
    # The listener kind this stance was fenced for, set by orion-thought once cortex-exec said the same. None on a turn that was to be
    # fenced: an older service read the request and loaded everything, so Hub ends the turn.
    listener_applied: str | None = None

    llm_profile: str = "brain"
    producer: str = "stance_react_v1"
    model_id: str | None = None


class ThoughtDecisionRecordV1(BaseModel):
    """Durable record of a ThoughtEventV1 stance decision.

    Persisted so "did Orion choose to proceed/defer/refuse, and why" survives
    past the turn -- today ThoughtEventV1 itself is never consumed by
    sql-writer or rdf-writer, only flattened into a coarse grammar-event
    scalar. Carries ``imperative``/``tone``/``strain_refs``/
    ``stance_harness_slice`` unredacted -- this is the Turn Trace operator
    debug surface (see services/orion-hub/scripts/chat_turn_trace_routes.py),
    an explicit choice over the original narrower design (still omits
    ``evidence_refs``, ``grounding_capsule``, ``autonomy_slice``, which carry
    denser identity/relationship/memory-digest content than a stance
    decision needs to be inspectable).
    """

    schema_version: Literal["thought.decision.record.v1"] = "thought.decision.record.v1"
    event_id: str
    correlation_id: str
    session_id: str | None
    created_at: datetime
    imperative: str | None = None
    tone: str | None = None
    strain_refs: list[str] = Field(default_factory=list)
    stance_harness_slice: StanceHarnessSliceV1 | None = None
    disposition: Literal["proceed", "defer", "refuse"]
    disposition_reasons: list[str] = Field(default_factory=list)
    boundary_register: bool = False
    repair_pressure_level: float | None = None
    trust_rupture_score: float | None = None
    # Temporal Self patch 4 (thought_decision.day_citations, nullable jsonb): the citation gate's
    # result, with label UNVERIFIED when a sentence named the shown day without citing an arc.
    day_citations: DayCitationCheckV1 | None = None
    # thought_decision.self_prediction (nullable jsonb): the turn's self-prediction bet.
    self_prediction: TurnSelfPrediction | None = None
    llm_profile: str = "brain"
    producer: str = "stance_react_v1"
    model_id: str | None = None


class StanceReactRequestV1(BaseModel):
    schema_version: Literal["stance.react.request.v1"] = "stance.react.request.v1"
    correlation_id: str
    session_id: str | None
    user_message: str
    association: HubAssociationBundleV1
    repair_bundle: TurnAppraisalBundleV1 | None
    stance_inputs: dict[str, Any]
    llm_profile: str = "brain"
    # Optional caller-supplied override for stance_react's own LLM gateway
    # route (orion.llm.routes.ACCEPTED_LLM_ROUTES), e.g. "agent". None means
    # "no override" -- the pipeline keeps its existing hardcoded default
    # (services/orion-cortex-exec/app/executor.py's
    # _default_llm_route_for_step maps stance_react -> "chat" unconditionally
    # and has no other way to hear a turn-level lane preference; see
    # orion.hub.turn_orchestrator's stance_req construction for the one
    # caller that sets this today). Additive field on a model with no
    # `extra="forbid"` (pydantic's default is "ignore"), so an older producer
    # that omits it, or an older consumer reading a payload that carries it,
    # both continue to work unchanged.
    llm_route: str | None = None
    # The durable run's GPU pool hold ref: the turn's reservation owns stance inference too, so
    # stance's LLM call attaches to the hold (options.gpu_lease at the gateway). Producers omit
    # it when absent so ordinary requests keep their previous wire shape.
    gpu_lease: GpuLeaseRefV1 | None = None
    # True when the CALLER already runs its own agent-lane-then-chat-lane retry
    # around the whole turn (today: services/orion-hub/scripts/
    # endogenous_outreach.py, PR #2163) and orion-thought must not layer a
    # second fallback on top -- see
    # orion.thought.bus_listener.execute_stance_react_with_lane_fallback and
    # orion.hub.turn_orchestrator's stance_req construction, the one producer
    # that sets this today. Default False: every other llm_route="agent" caller
    # (autonomous reading, curiosity) has no fallback of its own and needs
    # orion-thought's.
    caller_handles_lane_fallback: bool = False
    # What recall should search for on this turn, chosen by the caller: a
    # self-inquiry run's standing question, a reading's "<title> — <claim>".
    # None = the caller did not say; recall condenses the turn text itself.
    # orion-thought copies it into the cortex-exec ctx as ctx["retrieval_query"];
    # cortex-exec sends it as RecallQueryV1.retrieval_query on both stance
    # recalls (PCR phase 0+1 and phase 3). Additive on a non-forbid model, so
    # an old orion-thought silently ignores it: deploy orion-thought (and
    # orion-recall, PR #2416) before orion-hub starts sending it.
    retrieval_query: str | None = Field(default=None, max_length=1000)
    # What kind of turn this stance belongs to: Hub's turn_workflow_label (the value written to
    # harness_turn_trace.workflow: "chat", "world_pulse_read", "curiosity_investigation", ...). orion-thought
    # forwards it with the stance's arc cites (integration patch 7d) so they are filed under the turn's own organ,
    # not all under chat. None = the caller did not say; the arc cites are then not recorded. Additive on a
    # non-forbid model.
    turn_workflow: str | None = Field(default=None, max_length=120)
    # False = this turn never spawns Mind's unheld background metacog trigger, which runs on circe gpu3.
    # Set by the producer (Hub sets False on a session round-up, issue #4131). orion-thought copies it to
    # MindRunRequestV1. Not in stance_inputs, because every stance_inputs key is rendered into the prompt.
    # Additive on a non-forbid model: deploy orion-mind, then orion-thought, then orion-hub.
    background_metacog: bool = True
    # Who hears the reply. None = everything is loaded, as before this field. Anything but Juniper alone: orion-thought and
    # cortex-exec leave out every producer orion/common_ground/producers.py does not list for that listener. Set by Hub only
    # (HUB_LISTENER_FENCE_ENABLED). An older consumer drops the key and loads everything: deploy cortex-exec and orion-thought first.
    listener: ListenerV1 | None = None
    # The message came through a door that does not know who speaks (the car). The stance then also says whether the person said who
    # they are (ThoughtEventV1.spoken_name).
    asks_who_speaks: bool = False
    # Nothing of this turn's words may be stored (the Talk panel's "Don't keep what is said"): no decision row, no trace, no step record.
    keep_nothing: bool = False


def __getattr__(name: str) -> object:
    if name == "GrammarReceiptV1":
        from orion.schemas.harness_finalize import GrammarReceiptV1

        return GrammarReceiptV1
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
