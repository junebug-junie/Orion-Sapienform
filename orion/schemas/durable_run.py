"""Durable cognition runs -- the contract between cortex, the runner, and Hub.

Design: docs/superpowers/specs/2026-09-06-durable-cognition-runs-from-cortex-design.md
(step 3 of the attention-schema-surface ordering, option A).

A curiosity investigation is Orion's longest single act of cognition (10-40
minutes) and, before this, lived entirely in one Hub process's memory: every
Hub redeploy killed it, burned a daily-cap slot, and left nothing to resume.
`orion-durable-runs` owns the run's state machine under a Postgres
checkpointer; Hub keeps owning what only Hub can do (scheduling, the material
and worldview reads, the prompt, executing the harness turn, outreach), and
cortex is where every run is kicked off, so cortex knows cognition is
happening.

Flow:

    Hub tick -> orion:cortex:request (context.metadata.durable_run = DurableRunRequestV1)
      -> orion-cortex-orch dispatches -> orion:durable:run:request (single consumer: the runner)
      -> runner graph: harness_turn (RPC back to Hub: orion:curiosity:turn:request)
                       -> read_turn_result -> publish_attention_row -> journal -> finish
      -> every transition: orion:durable:run:state -> orion-sql-writer -> substrate_durable_run_state
                                                   -> Hub (completed + reach_out -> outreach)

Every message here is additive-safe by construction: the runner is the only
consumer of the request, the state is consumed by extra="ignore"-tolerant
readers via `model_validate` on this exact model, and the turn RPC is Hub's
alone. No field on any existing schema changed (see the 2026-09-06 incident
on FieldGoalProvenanceV1 for why that matters).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_serializer, model_validator
from orion.core.bus.bus_schemas import AttachmentRefV1
from orion.schemas.chat_turn_run import CHAT_ORION_TURN_TAG, CHAT_ORION_TURN_WORKFLOW, ChatOrionTurnBriefV1, chat_turn_run_id
from orion.schemas.compactor_digest_run import COMPACTOR_DIGEST_WORKFLOW, CompactorDigestRunBriefV1
from orion.schemas.curiosity_focus import CuriosityFocusAnchorV1
from orion.schemas.curiosity_urgent import CuriosityUrgentSeedV1
from orion.schemas.journal_compose_run import JOURNAL_COMPOSE_WORKFLOW, JournalComposeRunBriefV1
from orion.schemas.memory_episode import MEMORY_EPISODE_DISTILL_WORKFLOW, EpisodeDistillBriefV1
from orion.schemas.reading_resonance import READING_RESONANCE_WORKFLOW, ReadingResonanceRunBriefV1
from orion.schemas.reading_turn import ReadingRunBriefV1, READING_WORKFLOW
from orion.schemas.reverie_visual_run import REVERIE_VISUAL_WORKFLOW, ReverieVisualRunBriefV1
from orion.schemas.curiosity_compaction import CURIOSITY_COMPACTION_WORKFLOW, CuriosityCompactionBriefV1
from orion.schemas.dream_carry import DREAM_CARRY_WORKFLOW, DreamCarryBriefV1
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.harness_step_run import HARNESS_ECHO_SMOKE_WORKFLOW, HarnessEchoSmokeBriefV1
from orion.schemas.orion_day import ORION_DAY_WORKFLOW, OrionDayRunBriefV1
from orion.schemas.pr_field_note_run import PR_FIELD_NOTE_WORKFLOW, PrFieldNoteBriefV1
from orion.schemas.integration_measure import INTEGRATION_MEASURE_WORKFLOW, IntegrationMeasureRunBriefV1, run_id_for as integration_measure_run_id
from orion.schemas.pr_review_brief_run import PR_REVIEW_BRIEF_WORKFLOW, PrReviewBriefRunBriefV1
from orion.schemas.reminiscence_run import REMINISCENCE_WORKFLOW, ReminiscenceRunBriefV1
from orion.schemas.consult_turn_run import CONSULT_ORION_TURN_WORKFLOW, ConsultOrionTurnBriefV1
from orion.schemas.intention import INTENTION_CARRY_WORKFLOW, IntentionCarryBriefV1
from orion.schemas.session_roundup_run import SESSION_ROUNDUP_WORKFLOW, SessionRoundupBriefV1
from orion.schemas.orion_pr_fix_run import ORION_PR_FIX_WORKFLOW, OrionPrFixBriefV1
from orion.schemas.dream_day import DREAM_DAY_WORKFLOW, DreamDayBriefV1
from orion.schemas.orion_pursuit import PURSUIT_TURN_WORKFLOW, PursuitTurnBriefV1, pursuit_turn_run_id
from orion.schemas.resource_admission import ResourceRequirementV1
from orion.schemas.understanding import UNDERSTANDING_WORKFLOW, UnderstandingRunBriefV1
from orion.schemas.chat_thread_night import THREAD_NIGHT_WORKFLOW, ThreadNightBriefV1
from orion.schemas.exploration_commission import EXPLORATION_COMMISSION_WORKFLOW, ExplorationCommissionBriefV1, commission_run_id

DURABLE_RUN_REQUEST_CHANNEL = "orion:durable:run:request"
DURABLE_RUN_STATE_CHANNEL = "orion:durable:run:state"
CURIOSITY_TURN_REQUEST_CHANNEL = "orion:curiosity:turn:request"
CURIOSITY_TURN_REPLY_PREFIX = "orion:curiosity:turn:reply"

DURABLE_RUN_REQUEST_KIND = "durable.run.request.v1"
DURABLE_RUN_STATE_KIND = "durable.run.state.v1"
DURABLE_RUN_RECEIPT_KIND = "durable.run.receipt.v1"
DURABLE_RUN_REPLY_PREFIX = "orion:durable:run:reply"
CURIOSITY_TURN_REQUEST_KIND = "curiosity.turn.request.v1"
CURIOSITY_TURN_RESULT_KIND = "curiosity.turn.result.v1"

# ADDITIVE VALUES on a Literal every durable-run reader validates: deploy orion-durable-runs
# (and anything else that parses DurableRunRequestV1/DurableRunStateV1) before a producer
# submits the new workflow. orion_day.letter: orion/schemas/orion_day.py.
DurableWorkflowV1 = Literal[
    "curiosity.investigate", "self_sense_eval", "reading.turn", "reading.resonance", "reverie.visual",
    # (A self-study reflect workflow was removed 2026-10-30 with the reflect loop; zero runs
    # of it ever reached durable_run_workflow, so no stored row carries it.)
    # ADDITIVE on extra="forbid"/Literal models: deploy orion-durable-runs before cortex-orch (orch
    # submits these), or an old validator rejects the request.
    "compactor.digest",
    # ADDITIVE on extra="forbid"/Literal models. Deploy orion-durable-runs first, then
    # orion-cortex-orch (validates the request) and orion-sql-writer (validates DurableRunStateV1
    # rows for this workflow), then the producer (orion-actions); an old validator rejects it.
    "journal.compose",
    "orion_day.letter",
    # Memory episode redesign Stage 1 (2026-10-02, shadow). ADDITIVE on Literal/forbid models,
    # consumer-first: deploy orion-sql-writer (validates DurableRunStateV1 rows) and
    # orion-llm-gateway + orion-gpu-pool (know the memory_distill route) BEFORE orion-durable-runs,
    # which both produces these runs (it subscribes orion:memory:episode:closed) and runs them.
    "memory.episode_distill",
    # Situation graph step 2 (2026-10-07, shadow): self-driven by its own driver in
    # orion-durable-runs, never submitted. ADDITIVE on Literal/forbid: deploy orion-sql-writer
    # (validates DurableRunStateV1 rows) BEFORE orion-durable-runs.
    "situation.update",
    # Dream carry-through (2026-10-10): submitted by orion-dream at the end of a sleep through
    # cortex-orch's durable ingress. ADDITIVE on Literal/forbid, consumer-first: deploy
    # orion-sql-writer, orion-hub, orion-actions (they validate state rows), orion-thought (accepts
    # dream_hop steps), orion-durable-runs, orion-cortex-orch, then orion-dream last.
    "dream.carry",
    "curiosity.compaction",
    # Durable-run -> harness step seam smoke (2026-10-29, orion/schemas/harness_step_run.py).
    # ADDITIVE on Literal/forbid, consumer-first: deploy orion-sql-writer, orion-hub, orion-actions
    # and orion-cortex-orch before orion-durable-runs runs the first (hand-triggered) smoke.
    "harness.echo_smoke",
    # PR field notes Patch 2 (2026-11-04, orion/schemas/pr_field_note_run.py): submitted by
    # orion-durable-runs' own GitHub poller. ADDITIVE on Literal/forbid, consumer-first: deploy
    # orion-sql-writer, orion-hub, orion-actions and orion-cortex-orch before orion-durable-runs.
    "pr.field_note",
    # Code-review body-change briefs Patch 1 (2026-12-05, orion/schemas/pr_review_brief_run.py):
    # submitted by Hub after a parsed round-up answer. Code-only (no harness turn). ADDITIVE on
    # Literal/forbid, consumer-first: deploy orion-sql-writer, orion-hub, orion-actions and
    # orion-cortex-orch before orion-durable-runs submits the first run.
    "pr.review_brief",
    # Daily reminiscence Patch 2 (2026-11-07, orion/schemas/reminiscence_run.py): submitted by
    # orion-durable-runs' own overnight tick. ADDITIVE on Literal/forbid, consumer-first: deploy
    # orion-sql-writer, orion-hub, orion-actions and orion-cortex-orch before orion-durable-runs.
    "reminiscence.episode",
    # Consults (2026-11-11, orion/schemas/consult_turn_run.py): one of Orion's consult turns, submitted
    # by Hub's consult loop. ADDITIVE on Literal/forbid, consumer-first: deploy orion-sql-writer,
    # orion-hub, orion-actions and orion-cortex-orch before orion-durable-runs.
    "consult.orion_turn",
    # Intentions Prime takes on (2026-11-13, orion/schemas/intention.py): one carry turn, submitted by Hub on Prime's
    # order. ADDITIVE on Literal/forbid, consumer-first: deploy orion-sql-writer, orion-hub, orion-actions and
    # orion-cortex-orch before orion-durable-runs, and orion-mind (the only orderer) last.
    "intention.carry",
    # Session threads (2026-11-15, orion/schemas/session_roundup_run.py): Orion's hourly read of the messages
    # coding sessions sent, submitted by Hub's round-up loop. ADDITIVE on Literal/forbid, consumer-first: deploy
    # orion-sql-writer, orion-actions and orion-cortex-orch, then orion-durable-runs, and orion-hub (the only
    # producer) last.
    "session_roundup.orion_turn",
    # Orion self-fix turn (2026-12-29, orion/schemas/orion_pr_fix_run.py): a fresh single-PR turn in
    # which Orion fixes their own PR after a review round-up raises questions. ADDITIVE on Literal/forbid,
    # consumer-first: deploy orion-sql-writer, orion-actions and orion-cortex-orch, then orion-durable-runs,
    # and orion-hub (the only producer) last.
    "orion_pr_fix.orion_turn",
    # The day dream Patch 2 (2026-11-18, orion/schemas/dream_day.py): one run a Denver night, submitted by
    # orion-durable-runs' own night tick (or POST /dream-day/run). ADDITIVE on Literal/forbid, consumer-first:
    # deploy orion-sql-writer, orion-hub, orion-actions and orion-cortex-orch before orion-durable-runs.
    "dream.day",
    # Durable chat turns Patch 1 (2026-12-20, orion/schemas/chat_turn_run.py): Juniper's Hub chat turns
    # submitted through cortex-orch's durable front door. ADDITIVE on Literal/forbid, consumer-first:
    # deploy orion-sql-writer, orion-hub, orion-actions and orion-cortex-orch, then orion-durable-runs;
    # Hub submits last behind HUB_CHAT_DURABLE_ENABLED.
    "chat.orion_turn",
    # The weekly integration measure (issue #3296, patch 3, orion/schemas/integration_measure.py): CPU only, no model and no
    # GPU, submitted by the cortex verb skills.integration.measure.v1. ADDITIVE on Literal/forbid, consumer-first: deploy
    # orion-sql-writer, orion-hub, orion-actions and orion-cortex-orch, then orion-durable-runs, then orion-cortex-exec.
    "integration.measure",
    # Understanding Step 1a (2026-12-23, orion/schemas/understanding.py, shadow): submitted by orion-durable-runs' own
    # poller. ADDITIVE on Literal/forbid, consumer-first: deploy orion-sql-writer, orion-hub, orion-actions and
    # orion-cortex-orch before orion-durable-runs.
    "mind.understanding",
    # Work Prime commissions (issue #5159, step 7b, orion/schemas/exploration_commission.py): submitted by orion-durable-runs' own
    # POST /exploration/commissions, off by default. ADDITIVE on Literal/forbid, consumer-first: deploy orion-sql-writer, orion-hub,
    # orion-actions and orion-cortex-orch before orion-durable-runs.
    "exploration.commission",
    # The next turn of a pursuit (2026-12-26, orion/schemas/orion_pursuit.py): submitted by orion-durable-runs' own loop when a choice
    # Orion stored is due. ADDITIVE on Literal/forbid, consumer-first: deploy orion-sql-writer, orion-hub, orion-actions and
    # orion-cortex-orch before orion-durable-runs.
    "pursuit.turn",
    # The night telling of conversation threads (2026-12-29, orion/schemas/chat_thread_night.py): submitted by orion-durable-runs' own
    # clock. ADDITIVE on Literal/forbid, consumer-first: deploy orion-sql-writer, orion-hub, orion-actions and orion-cortex-orch before
    # orion-durable-runs.
    "memory.thread_night",
]

# The runner's node names, in order. `attention_reason` on the surface lane
# walks this list for a run; `DurableRunStateV1.node` is always one of them.
CURIOSITY_NODES: tuple[str, ...] = (
    "harness_turn",
    "read_turn_result",
    "publish_attention_row",
    "journal",
    "finish",
)

# self_sense_eval's own graph (services/orion-durable-runs/app/self_sense_graph.py):
# no material/worldview read, no journal, no outreach -- ask the fixed
# self-sense questions, score and publish self_sense_eval_log rows, done.
# The brief's `questions` list is the count; its prompt is only a placeholder (run_story skips it).
SELF_SENSE_EVAL_NODES: tuple[str, ...] = ("ask_questions", "publish", "finish")

DurableRunStatusV1 = Literal[
    "accepted", "queued", "waiting_resource", "admitted", "running", "paused",
    "resumed", "retrying", "completed", "failed", "cancelled", "abandoned",
]


# Additive optional keys an older `forbid` reader would reject even as null.
_OPTIONAL_ADDITIVE_KEYS = (
    "retrieval_query", "focus", "parent_act_id", "require_lookup", "workdir", "rendered_prior_run_id",
    "self_question_id",
    "persist_as", "chat_correlation_id", "chat_mode", "chat_client_meta", "chat_attachments",
    "chat_user_id", "chat_surface_context", "chat_utterance_origin", "chat_turn_origin",
    "chat_history_source", "chat_caller_outside_docker", "chat_user_message", "chat_retry_remains",
    "chat_sent_at", "chat_max_attempts",
)


def _omit_none_keys(data: Any, keys: tuple[str, ...]) -> Any:
    if isinstance(data, dict):
        for key in keys:
            if key in data and data[key] is None:
                data.pop(key)
    return data


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class CuriosityMaterialBriefV1(BaseModel):
    """The five facts the journal entry reports about what Orion was shown.
    Counts only -- the cards themselves stay in Hub; the prompt already
    carries what Orion saw."""

    model_config = ConfigDict(extra="forbid")

    approved_total: int = 0
    approved_by_kind: dict[str, int] = Field(default_factory=dict)
    crystallization_count: int = 0
    relation_total: int = 0
    relation_count: int = 0


class CuriosityRunBriefV1(BaseModel):
    """Everything the runner needs to carry one curiosity run to completion
    without Hub's in-memory objects. Built by Hub at kickoff, checkpointed by
    the runner as the run's initial state."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1)
    session_id: str
    fcc_model_label: str | None = None
    timeout_sec: float = Field(gt=0.0)
    graph_configured: bool = False
    material: CuriosityMaterialBriefV1 = Field(default_factory=CuriosityMaterialBriefV1)
    source_tag: str = "curiosity_investigation"
    # Which curiosity line this run belongs to. `self_inquiry` runs are the
    # same graph with one extra read (`:SelfDefinition` or `:LivedAnswer`)
    # and a different journal title; Hub mirrors the write on the `finish`
    # event. `self_sense_eval` runs a DIFFERENT graph entirely (see
    # `DurableRunRequestV1.workflow`) -- this field still carries it for
    # the same reason `CuriosityTurnRequestV1.source_tag` does: a uniform
    # place a listener checks "which line is this" without branching on
    # workflow name. ADDITIVE FIELD ON A `forbid` MODEL: deploy
    # orion-durable-runs before orion-hub, or an old runner rejects the
    # brief and Hub falls back to running the turn in-process (logged as
    # curiosity_durable_dispatch_fell_back).
    line: Literal["investigate", "self_inquiry", "self_sense_eval", "wonder"] = "investigate"
    # self_sense_eval only, additive: the fixed (question_key, question_text)
    # pairs to ask, in order -- Hub owns `orion.schemas.self_sense.SELF_SENSE_QUESTIONS`
    # as the source of truth and just carries a copy here so the runner
    # doesn't need its own import of a Hub-side schema module.
    questions: list[tuple[str, str]] | None = None
    # self_sense_eval only, additive: read by Hub BEFORE dispatch (same
    # "Hub does the DB reads, runner just executes" split as `material`
    # above) so `build_row` can score each answer's self-report grounding.
    self_definition_version: int | None = None
    lived_answers: list[dict[str, Any]] | None = None
    llm_route: str | None = None
    # Additive, investigate only: set for an urgent run (orion/schemas/curiosity_urgent.py).
    # Producers dump with exclude_none=True, so an unset seed never reaches an old runner.
    urgent: CuriosityUrgentSeedV1 | None = None
    # Additive (body economy Patch D, 2026-10-30): True only on an operator's forced run (Hub
    # "Run now", tick(force=True)). Durable-runs never holds such a run on the economy: a forced run
    # is the operator's call, not curiosity's want. Producers dump with exclude_none=True, so a
    # scheduled run never carries the key and an old consumer never sees it from one.
    operator_forced: bool | None = None
    # Additive: what recall searches for during this run's turn -- the run's
    # standing question (self-inquiry: the picked question; urgent: the seed's
    # question; investigate: the continuation note). Carried on the brief so it
    # survives a Hub restart (the checkpointed brief is the durable copy); the
    # runner forwards it on CuriosityTurnRequestV1. ADDITIVE ON A `forbid`
    # MODEL: deploy orion-durable-runs before orion-hub.
    retrieval_query: str | None = Field(default=None, max_length=1000)
    # Additive, self-inquiry anatomy only: the run id `_previous_section` put in the
    # prompt ("WHAT YOU LAST WROTE ABOUT YOURSELF … run <id>"). Hub's completion
    # hook turns it into prior_entry_id. Omitted when None, so a run that showed
    # no prior stays valid for an older runner. ADDITIVE ON A `forbid` MODEL:
    # deploy orion-durable-runs before orion-hub, or a run that did show a prior
    # is rejected and Hub falls back in-process, which still has the id.
    rendered_prior_run_id: str | None = Field(default=None, max_length=200)
    # Additive, self-inquiry only: the picked question_id (e.g. "self.now" vs
    # "anatomy.as_one") so finish_detail carries which question was answered even
    # if Orion omitted s.question_id on :SelfDefinition. Omitted when None.
    # ADDITIVE ON A `forbid` MODEL: deploy orion-durable-runs before orion-hub.
    self_question_id: str | None = Field(default=None, max_length=120)
    # Additive, investigate only: the curiosity focus this run took (orion/schemas/curiosity_focus.py),
    # forwarded on CuriosityTurnRequestV1 so the governor anchors it through compaction. ADDITIVE ON
    # A `forbid` MODEL: deploy orion-cortex-orch and orion-durable-runs before orion-hub.
    focus: CuriosityFocusAnchorV1 | None = None
    # Additive, investigate only (issue #5590): the act that asked for this run, when the focus it took was
    # Prime's question (orion/curiosity/replica/answers.py question_act_id). The run's own act names it as
    # parent. Omitted when None. ADDITIVE ON A `forbid` MODEL: deploy orion-cortex-orch and
    # orion-durable-runs before orion-hub.
    parent_act_id: str | None = Field(default=None, pattern=r"^act_[0-9a-f]{8,64}$")

    @model_serializer(mode="wrap")
    def _omit_unset_retrieval_query(self, handler):
        # An older reader of this model forbids unknown keys, even null ones
        # (same rule as orion/schemas/reading.py's result selectors). Unset, the
        # key is absent from EVERY dump -- wire, stored request_json, checkpoint
        # -- so a new producer stays byte-compatible with an old consumer.
        return _omit_none_keys(handler(self), _OPTIONAL_ADDITIVE_KEYS)


class DurableRunRequestV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["durable.run.request.v1"] = "durable.run.request.v1"
    run_id: str = Field(min_length=6)
    workflow: DurableWorkflowV1
    correlation_id: str
    requested_at: datetime = Field(default_factory=_utc_now)
    brief: ReadingResonanceRunBriefV1 | CuriosityRunBriefV1 | ReadingRunBriefV1 | ReverieVisualRunBriefV1 | CompactorDigestRunBriefV1 | JournalComposeRunBriefV1 | OrionDayRunBriefV1 | EpisodeDistillBriefV1 | DreamCarryBriefV1 | CuriosityCompactionBriefV1 | HarnessEchoSmokeBriefV1 | PrFieldNoteBriefV1 | PrReviewBriefRunBriefV1 | ReminiscenceRunBriefV1 | ConsultOrionTurnBriefV1 | IntentionCarryBriefV1 | SessionRoundupBriefV1 | OrionPrFixBriefV1 | DreamDayBriefV1 | ChatOrionTurnBriefV1 | UnderstandingRunBriefV1 | IntegrationMeasureRunBriefV1 | ExplorationCommissionBriefV1 | PursuitTurnBriefV1 | ThreadNightBriefV1
    admission: ResourceRequirementV1 | None = None

    @model_validator(mode="after")
    def reading_requires_admission(self):
        if (self.workflow == READING_RESONANCE_WORKFLOW) != isinstance(self.brief, ReadingResonanceRunBriefV1):
            raise ValueError("reading.resonance requires ReadingResonanceRunBriefV1")
        if (self.workflow == READING_WORKFLOW) != isinstance(self.brief, ReadingRunBriefV1):
            raise ValueError("workflow and reading brief must agree")
        if (self.workflow == REVERIE_VISUAL_WORKFLOW) != isinstance(self.brief, ReverieVisualRunBriefV1):
            raise ValueError("workflow and reverie.visual brief must agree")
        if (self.workflow == COMPACTOR_DIGEST_WORKFLOW) != isinstance(self.brief, CompactorDigestRunBriefV1):
            raise ValueError("workflow and compactor.digest brief must agree")
        if (self.workflow == JOURNAL_COMPOSE_WORKFLOW) != isinstance(self.brief, JournalComposeRunBriefV1):
            raise ValueError("workflow and journal.compose brief must agree")
        if (self.workflow == ORION_DAY_WORKFLOW) != isinstance(self.brief, OrionDayRunBriefV1):
            raise ValueError("workflow and orion_day.letter brief must agree")
        if (self.workflow == MEMORY_EPISODE_DISTILL_WORKFLOW) != isinstance(self.brief, EpisodeDistillBriefV1):
            raise ValueError("workflow and memory.episode_distill brief must agree")
        if (self.workflow == DREAM_CARRY_WORKFLOW) != isinstance(self.brief, DreamCarryBriefV1):
            raise ValueError("dream.carry requires DreamCarryBriefV1")
        if (self.workflow == CURIOSITY_COMPACTION_WORKFLOW) != isinstance(self.brief, CuriosityCompactionBriefV1):
            raise ValueError("curiosity.compaction requires CuriosityCompactionBriefV1")
        if (self.workflow == HARNESS_ECHO_SMOKE_WORKFLOW) != isinstance(self.brief, HarnessEchoSmokeBriefV1):
            raise ValueError("harness.echo_smoke requires HarnessEchoSmokeBriefV1")
        if (self.workflow == PR_FIELD_NOTE_WORKFLOW) != isinstance(self.brief, PrFieldNoteBriefV1):
            raise ValueError("pr.field_note requires PrFieldNoteBriefV1")
        if (self.workflow == PR_REVIEW_BRIEF_WORKFLOW) != isinstance(self.brief, PrReviewBriefRunBriefV1):
            raise ValueError("pr.review_brief requires PrReviewBriefRunBriefV1")
        if (self.workflow == REMINISCENCE_WORKFLOW) != isinstance(self.brief, ReminiscenceRunBriefV1):
            raise ValueError("reminiscence.episode requires ReminiscenceRunBriefV1")
        if (self.workflow == CONSULT_ORION_TURN_WORKFLOW) != isinstance(self.brief, ConsultOrionTurnBriefV1):
            raise ValueError("consult.orion_turn requires ConsultOrionTurnBriefV1")
        if (self.workflow == INTENTION_CARRY_WORKFLOW) != isinstance(self.brief, IntentionCarryBriefV1):
            raise ValueError("intention.carry requires IntentionCarryBriefV1")
        if (self.workflow == SESSION_ROUNDUP_WORKFLOW) != isinstance(self.brief, SessionRoundupBriefV1):
            raise ValueError("session_roundup.orion_turn requires SessionRoundupBriefV1")
        if (self.workflow == ORION_PR_FIX_WORKFLOW) != isinstance(self.brief, OrionPrFixBriefV1):
            raise ValueError("orion_pr_fix.orion_turn requires OrionPrFixBriefV1")
        if (self.workflow == DREAM_DAY_WORKFLOW) != isinstance(self.brief, DreamDayBriefV1):
            raise ValueError("dream.day requires DreamDayBriefV1")
        if (self.workflow == CHAT_ORION_TURN_WORKFLOW) != isinstance(self.brief, ChatOrionTurnBriefV1):
            raise ValueError("chat.orion_turn requires ChatOrionTurnBriefV1")
        if (self.workflow == INTEGRATION_MEASURE_WORKFLOW) != isinstance(self.brief, IntegrationMeasureRunBriefV1):
            raise ValueError("integration.measure requires IntegrationMeasureRunBriefV1")
        if self.workflow == INTEGRATION_MEASURE_WORKFLOW and self.run_id != integration_measure_run_id(self.brief.window_end):
            raise ValueError(f"integration.measure run_id must be {integration_measure_run_id(self.brief.window_end)}")
        if (self.workflow == THREAD_NIGHT_WORKFLOW) != isinstance(self.brief, ThreadNightBriefV1):
            raise ValueError("memory.thread_night requires ThreadNightBriefV1")
        if (self.workflow == UNDERSTANDING_WORKFLOW) != isinstance(self.brief, UnderstandingRunBriefV1):
            raise ValueError("mind.understanding requires UnderstandingRunBriefV1")
        if (self.workflow == PURSUIT_TURN_WORKFLOW) != isinstance(self.brief, PursuitTurnBriefV1):
            raise ValueError("pursuit.turn requires PursuitTurnBriefV1")
        if self.workflow == PURSUIT_TURN_WORKFLOW:
            if self.run_id != pursuit_turn_run_id(self.brief.pursuit_id, self.brief.claim_no):
                raise ValueError(f"pursuit.turn run_id must be {pursuit_turn_run_id(self.brief.pursuit_id, self.brief.claim_no)}")
            if self.admission is not None and self.admission.deadline_at is None:
                raise ValueError("pursuit.turn runs require admission.deadline_at")
        if (self.workflow == EXPLORATION_COMMISSION_WORKFLOW) != isinstance(self.brief, ExplorationCommissionBriefV1):
            raise ValueError("exploration.commission requires ExplorationCommissionBriefV1")
        if self.workflow == EXPLORATION_COMMISSION_WORKFLOW:
            if self.run_id != commission_run_id(self.brief.request.request_id):
                raise ValueError(f"exploration.commission run_id must be {commission_run_id(self.brief.request.request_id)}")
            if self.admission is not None and self.admission.deadline_at is None:
                raise ValueError("exploration.commission runs require admission.deadline_at")
        if self.workflow == CHAT_ORION_TURN_WORKFLOW:
            expected_run_id = chat_turn_run_id(self.brief.chat_correlation_id)
            if self.run_id != expected_run_id:
                raise ValueError(f"chat.orion_turn run_id must be {expected_run_id}")
            if self.admission is not None and self.admission.deadline_at is None:
                # Nothing else ends a run whose attempts never get through.
                raise ValueError("chat.orion_turn runs require admission.deadline_at")
        if self.admission is not None and (self.admission.lease_scope == "call") != (self.workflow == CHAT_ORION_TURN_WORKFLOW):
            # Every other graph reads its hold's ref; a chat run that held a seat would wait behind a round-up's.
            raise ValueError("admission.lease_scope is 'call' for chat.orion_turn, and 'run' for every other workflow")
        if self.workflow in (THREAD_NIGHT_WORKFLOW, PURSUIT_TURN_WORKFLOW, EXPLORATION_COMMISSION_WORKFLOW, INTEGRATION_MEASURE_WORKFLOW, UNDERSTANDING_WORKFLOW, CHAT_ORION_TURN_WORKFLOW, DREAM_DAY_WORKFLOW, SESSION_ROUNDUP_WORKFLOW, ORION_PR_FIX_WORKFLOW, INTENTION_CARRY_WORKFLOW, CONSULT_ORION_TURN_WORKFLOW, READING_RESONANCE_WORKFLOW, REMINISCENCE_WORKFLOW, PR_FIELD_NOTE_WORKFLOW, PR_REVIEW_BRIEF_WORKFLOW, HARNESS_ECHO_SMOKE_WORKFLOW, CURIOSITY_COMPACTION_WORKFLOW, READING_WORKFLOW, REVERIE_VISUAL_WORKFLOW, COMPACTOR_DIGEST_WORKFLOW, JOURNAL_COMPOSE_WORKFLOW, ORION_DAY_WORKFLOW, MEMORY_EPISODE_DISTILL_WORKFLOW, DREAM_CARRY_WORKFLOW) and self.admission is None:
            raise ValueError(f"{self.workflow} runs require durable resource admission")
        return self


class DurableRunReceiptV1(BaseModel):
    """Runner acknowledgment emitted only after durable registration commits."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["durable.run.receipt.v1"] = DURABLE_RUN_RECEIPT_KIND
    run_id: str
    status: DurableRunStatusV1
    workflow_kind: DurableWorkflowV1
    requested_resource: str


class DurableRunStateV1(BaseModel):
    """One row per node transition. `thread_id` is the checkpointer thread
    (== run_id for this workflow). `resumed_from_node` is set on the first
    transition after a restart picked the run back up."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["durable.run.state.v1"] = "durable.run.state.v1"
    # Row identity for the writer (one row per transition; a republish of the
    # same event is an ON CONFLICT no-op, never a duplicate row).
    entry_id: str = Field(default_factory=lambda: uuid4().hex)
    run_id: str
    workflow: DurableWorkflowV1
    thread_id: str
    node: str
    next_node: str | None = None
    status: DurableRunStatusV1
    resumed_from_node: str | None = None
    correlation_id: str
    generated_at: datetime = Field(default_factory=_utc_now)
    # Small, bounded facts a listener needs without re-reading the checkpoint:
    # on `finish`: reach_out (bool), reach_out_why, finding_text (capped),
    # continue_line; on `failed`: error. Never the prompt, never the material.
    detail: dict[str, Any] = Field(default_factory=dict)


class CuriosityTurnRequestV1(BaseModel):
    """Runner -> Hub: execute the harness turn for this run. Hub is the only
    process that can (the unified-turn saga needs Hub's own clients), so the
    one node that cannot leave Hub is invoked over RPC and retried by the
    runner if Hub goes away mid-turn."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["curiosity.turn.request.v1"] = "curiosity.turn.request.v1"
    run_id: str
    correlation_id: str
    prompt: str = Field(min_length=1)
    fcc_model_label: str | None = None
    timeout_sec: float = Field(gt=0.0)
    source_tag: str = "curiosity_investigation"
    attempt: int = Field(default=1, ge=1)
    assigned_lane: str | None = None
    # The run's GPU pool hold. Hub validates it with the pool's ``status`` verb and runs the turn
    # under it (every LLM call attaches to the hold).
    gpu_lease: GpuLeaseRefV1 | None = None
    # Additive: an explicit session to run this turn under, distinct from
    # curiosity's own shared investigation session. self_sense_eval needs
    # this -- its answers must land in the SAME clean session
    # `make eval-self-sense` and the in-process scheduler line both use
    # (`orion.evals.self_sense_runner.SESSION_ID`), or scheduled and ad hoc
    # runs stop being comparable rows in the same table (the exact review
    # finding PR #2247 fixed for the in-process path; this closes the same
    # gap for the durable path). `None` keeps every existing caller's
    # behavior unchanged -- Hub's `_turn_result_for` falls back to its own
    # shared session when this is absent.
    session_id: str | None = None
    # Additive: the run brief's urgent seed, forwarded so Hub runs the investigation turn.
    # Omitted on the wire when None (runner dumps with exclude_none=True).
    urgent: CuriosityUrgentSeedV1 | None = None
    # Additive: the brief's retrieval_query (what recall searches for). Omitted
    # on the wire when None, so a runner only sends it once Hub put it on the brief.
    retrieval_query: str | None = Field(default=None, max_length=1000)
    # Additive: the brief's focus, set only when the run took one. Hub puts it on
    # HarnessRunRequestV1.curiosity_focus. Omitted on the wire when None. ADDITIVE ON A `forbid`
    # MODEL: Hub must accept it before a runner sends it; the runner sends it only when a new Hub
    # put it on the brief, so deploying Hub last is safe.
    focus: CuriosityFocusAnchorV1 | None = None
    # Additive (2026-11-11): False lets a writing-only turn succeed with fewer than Hub's
    # MIN_HARNESS_STEPS tool steps (consult.orion_turn: Orion may just reply to Claude). None keeps
    # Hub's default (lookup required). Omitted on the wire when None; only consult.orion_turn sends it,
    # and only Hub (deployed first) submits that workflow.
    require_lookup: bool | None = None
    # Additive: the carry brief's project folder. Hub copies it onto HarnessRunRequestV1.workspace.
    # Omitted on the wire when None. ADDITIVE ON A `forbid` MODEL: Hub must accept it before a runner
    # sends it; the runner sends it only when the brief carries it. Deploy the governor before Hub
    # sends workspace (an older governor ignores that key and stays on HARNESS_FCC_WORKSPACE).
    workdir: str | None = Field(default=None, max_length=500)
    # Additive (2026-12-20, durable chat turns Patch 1): when "chat", Hub runs the full chat turn
    # with writes ON (not no_write) and persists under `chat_correlation_id` (never the per-attempt
    # `correlation_id`). Absent/None keeps every existing caller's no_write behavior unchanged.
    # All chat_* fields below are omitted on the wire when None so older callers stay byte-identical.
    # ADDITIVE ON A `forbid` MODEL: deploy Hub before durable-runs runs any chat.orion_turn.
    persist_as: Literal["chat"] | None = None
    chat_correlation_id: str | None = Field(default=None, max_length=128)
    chat_mode: Literal["orion", "agent"] | None = None
    chat_client_meta: dict[str, Any] | None = None
    chat_attachments: list[AttachmentRefV1] | None = None
    chat_user_id: str | None = Field(default=None, max_length=128)
    chat_surface_context: dict[str, Any] | None = None
    chat_utterance_origin: Literal["juniper", "orion"] | None = None
    chat_turn_origin: str | None = Field(default=None, max_length=64)
    chat_history_source: str | None = Field(default=None, max_length=64)
    chat_caller_outside_docker: bool | None = None
    # Set only on a cut-short retry where `prompt` carries the continuation preamble: Hub persists
    # this original message to chat_history_log instead of the retry wrapper.
    chat_user_message: str | None = None
    # True when durable-runs will retry a cut-short reply from this attempt: Hub then saves nothing
    # for it, so the retry's finished reply is the one stored. False: the last attempt, keep it.
    chat_retry_remains: bool | None = None
    # The brief's ``sent_at``, the same on every attempt: the saved user row's time (issue #5805).
    chat_sent_at: AwareDatetime | None = None
    # How many attempts durable-runs gives this run, so the page can say "retry 2 of 3".
    chat_max_attempts: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _chat_persist_requires_chat_correlation_id(self):
        if self.persist_as == "chat":
            cleaned = str(self.chat_correlation_id or "").strip()
            if not cleaned:
                raise ValueError("persist_as='chat' requires a non-empty chat_correlation_id")
            UUID(cleaned)    # as ChatOrionTurnBriefV1
            self.chat_correlation_id = cleaned
            if self.chat_sent_at is None:
                raise ValueError("persist_as='chat' requires chat_sent_at")
            if self.gpu_lease is not None:
                raise ValueError("persist_as='chat' carries no gpu_lease: a chat run holds no GPU")
            # Only a chat.orion_turn run may write Juniper's chat rows. Its request model fixes this run id,
            # so a round-up, consult or curiosity run can never carry it.
            if self.run_id != chat_turn_run_id(cleaned) or self.source_tag != CHAT_ORION_TURN_TAG:
                raise ValueError("persist_as='chat' is only for the chat.orion_turn run of this chat_correlation_id")
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_retrieval_query(self, handler):
        # Same rule as CuriosityRunBriefV1: unset additive keys are absent from every dump.
        return _omit_none_keys(handler(self), _OPTIONAL_ADDITIVE_KEYS)


class CuriosityTurnResultV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["curiosity.turn.result.v1"] = "curiosity.turn.result.v1"
    run_id: str
    correlation_id: str
    text: str = ""
    debug: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    error: str | None = None
