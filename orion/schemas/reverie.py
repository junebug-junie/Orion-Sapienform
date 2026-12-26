"""Reverie schemas — the spontaneous-thought mode of orion-thought.

A `SpontaneousThoughtV1` is an *unprompted* narration of the current rung-3
winning coalition. It is the sibling of the *evoked* `ThoughtEventV1`
(`orion/schemas/thought.py`): same coalition grounding (`CoalitionSnapshotV1`),
different trigger (self-driven tick, no `user_message`) and destination
(`orion:reverie:thought`, later a `ProposalFrameV1`).

Governing constraint (§0A): this must never ship as hollow cognition. The
`is_hollow()` guard is load-bearing — a spontaneous thought with no user
question anchoring relevance is the real fail-fast risk, so the guard rejects
short *and* un-anchored text (interpretation not backed by coalition ids).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from orion.core.ids import stable_hash_id
from orion.schemas.thought import CoalitionSnapshotV1

# Minimum grounded interpretation length. Below this, a "thought" is drivel.
MIN_INTERPRETATION_CHARS = 40
# Cap on concern card human text (semantic lift v1).
MAX_CONCERN_HUMAN_TEXT = 500
# Cap on audit evidence refs (§ cap-all-collections).
MAX_EVIDENCE_REFS = 50
# Cites of Orion's now per thought (orion.schemas.temporal_self.NOW_MAX_CITES).
MAX_EXPERIENCE_CITES = 3


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SpontaneousThoughtV1(BaseModel):
    """Unprompted narration of the current winning coalition.

    Grounding is the *same* `CoalitionSnapshotV1` the evoked path uses, so dream
    and evals treat evoked and spontaneous thoughts as one evidence stream.
    """

    model_config = ConfigDict(protected_namespaces=())

    schema_version: Literal["reverie.thought.v1"] = "reverie.thought.v1"
    thought_id: str
    correlation_id: str
    created_at: datetime = Field(default_factory=_utc_now)

    # Grounding — shared vocabulary with the evoked path. Optional so an absent
    # coalition degrades to a hollow-marked thought instead of raising.
    coalition: CoalitionSnapshotV1 | None = None

    # Voice (latent — LLM writes these).
    interpretation: str = ""
    salience: float = Field(default=0.0, ge=0.0, le=1.0)

    # Audit.
    evidence_refs: list[str] = Field(default_factory=list, max_length=MAX_EVIDENCE_REFS)
    hollow: bool = False
    hollow_reason: str | None = None

    llm_profile: str = "brain"
    producer: str = "reverie_narrate_v1"
    model_id: str | None = None

    # Phase C chain linkage — additive, optional; set only when emitted inside a
    # chain. next_focus/drift are the LLM's forward pointer for the next step:
    # requested on every non-final chain step (reverie_narrate.j2), fed into the
    # next step's prompt, and a null next_focus ends the chain ("settled").
    chain_id: str | None = None
    thought_index: int | None = None
    next_focus: str | None = None
    drift: str | None = None

    # Phase D grounding — read-only refs to rung-4 episode ids (ORION_REVERIE_GROUND_EPISODES).
    # `motif_refs` (Layer 11 consolidation frame ids) was removed with that rung, 2026-11-04;
    # older stored thoughts carrying it still parse (extra keys are ignored).
    episode_summary_refs: list[str] = Field(default_factory=list, max_length=MAX_EVIDENCE_REFS)

    # Orion's now (integration patch 3, docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-
    # design.md A4): experience event ids from the now this reverie was shown that the thought used,
    # at most 3, only ids that were shown. Never grounding: the hollow guard reads evidence_refs only.
    # Posted to orion-durable-runs POST /temporal-self/now/use, which checks them again.
    experience_cites: list[str] = Field(default_factory=list, max_length=MAX_EXPERIENCE_CITES)

    # Phase E expectation scoring — additive, optional; set only when the thought
    # narrates from a real percept (ORION_REVERIE_PERCEPTION_ENABLED) and states one
    # concrete, falsifiable claim about the room (Movement III, docs/superpowers/
    # specs/2026-08-12-perception-frontier-design.md). `expectation_verdict` stays
    # None until a later scoring pass (ORION_REVERIE_EXPECTATION_SCORING_ENABLED)
    # resolves it against a fresh percept. Never fabricate confirmed/disconfirmed
    # once the checkable window has closed with no fresh percept available — write
    # "unscored" instead. Same honesty discipline as PerceptionContextV1's
    # staleness gate (P4).
    expectation: str | None = Field(default=None, max_length=200)
    expectation_checkable_by: datetime | None = None
    expectation_verdict: Literal["confirmed", "disconfirmed", "unscored"] | None = None
    expectation_scored_at: datetime | None = None

    def grounding_ids(self) -> set[str]:
        """The set of coalition ids that legitimately anchor this thought."""
        if self.coalition is None:
            return set()
        ids: set[str] = set(self.coalition.attended_node_ids)
        ids.update(self.coalition.open_loop_ids)
        if self.coalition.selected_open_loop_id:
            ids.add(self.coalition.selected_open_loop_id)
        return ids

    def is_hollow(self) -> bool:
        """True if this thought is empty-shell cognition (§0A).

        Rejects three failure modes:
          - no coalition (nothing to narrate);
          - too-short interpretation (drivel);
          - un-anchored — evidence_refs empty or not a subset of coalition ids
            (the harder bar now that there is no user question to anchor it).
        """
        return self.hollow_reason_for() is not None

    def hollow_reason_for(self, extra_grounding: set[str] | None = None) -> str | None:
        if self.coalition is None:
            return "absent_coalition"
        if len(self.interpretation.strip()) < MIN_INTERPRETATION_CHARS:
            return "interpretation_too_short"
        grounding = self.grounding_ids()
        if extra_grounding:
            grounding = grounding | set(extra_grounding)
        if not grounding:
            return "zero_grounding"
        if not self.evidence_refs:
            return "unanchored_no_evidence"
        if not set(self.evidence_refs).issubset(grounding):
            return "unanchored_evidence_outside_coalition"
        return None

    def marked_hollow(self, extra_grounding: set[str] | None = None) -> "SpontaneousThoughtV1":
        """Return a copy with the hollow flag + reason stamped from the guard.

        `extra_grounding` widens the accepted evidence anchor set. The semantic-
        lift path passes the coalition audit refs the prompt authorizes (loop
        `source_refs` / non-selected loops), which the base `grounding_ids()`
        deliberately excludes for the legacy coalition-narration path.
        """
        reason = self.hollow_reason_for(extra_grounding)
        return self.model_copy(update={"hollow": reason is not None, "hollow_reason": reason})


# --- Semantic lift: concern cards (v1) ----------------------------------------

ConcernSourceKind = Literal["harness_turn"]


class ConcernCardV1(BaseModel):
    """Deterministic human referent lifted from coalition pointers for reverie."""

    card_id: str
    coalition_ref: str
    source_kind: ConcernSourceKind = "harness_turn"
    human_text: str = Field(max_length=MAX_CONCERN_HUMAN_TEXT)
    thread_label: str = Field(default="", max_length=80)
    freshness_sec: float = Field(default=0.0, ge=0.0)

    @classmethod
    def from_harness_turn(
        cls,
        *,
        coalition_ref: str,
        user_message_excerpt: str,
        stance_imperative: str,
        created_at: datetime,
        now: datetime | None = None,
    ) -> "ConcernCardV1 | None":
        user = (user_message_excerpt or "").strip()
        stance = (stance_imperative or "").strip()
        if not user and not stance:
            return None
        human_text = (
            f'You said: "{user}"\n'
            f"I felt I should: {stance}\n"
            "(Surprise still open from that turn.)"
        )[:MAX_CONCERN_HUMAN_TEXT]
        if len(human_text.strip()) < 40 and len(user) < 10 and len(stance) < 10:
            return None
        ref_now = now or datetime.now(timezone.utc)
        age = max(0.0, (ref_now - created_at).total_seconds())

        return cls(
            card_id=stable_hash_id("concern", [coalition_ref]),
            coalition_ref=coalition_ref,
            human_text=human_text,
            thread_label=(user[:80] if user else stance[:80]),
            freshness_sec=age,
        )


# --- Phase C: reverie chain ---------------------------------------------------

# Cap the verbatim thought window per chain (§ cap-all-collections). The wide-n
# memory is the lossy EMA, never a growing verbatim window.
MAX_CHAIN_THOUGHTS = 50

TerminalReason = Literal[
    "pressure_discharged",
    "max_steps",
    "no_coalition",
    "refractory",
    "low_salience",
    # A step had nothing further: the model returned no next_focus, or its
    # thought restated the previous one (chain.py is_repeat_thought).
    "settled",
]


class ReverieRefractoryEntry(BaseModel):
    """A resolved theme suppressed as a chain trigger until a cooldown expires."""

    schema_version: Literal["reverie.refractory.entry.v1"] = "reverie.refractory.entry.v1"
    theme_key: str
    suppressed_until: datetime


class ReverieChainTriggerV1(BaseModel):
    pressure_kind: str = "unspecified"
    magnitude: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_payload: list[str] = Field(default_factory=list, max_length=MAX_EVIDENCE_REFS)


class ReverieChainV1(BaseModel):
    """Readout of one train of thought — successive climbs of the ladder.

    Continuity is the last-n verbatim `thought_ids`; the wide-n memory is the
    lossy `ema_salience` low-pass (never a verbatim wide window). A chain reads
    coalitions and prior thoughts; it never reads a dream (ouroboros safety).
    """

    model_config = ConfigDict(protected_namespaces=())

    schema_version: Literal["reverie.chain.v1"] = "reverie.chain.v1"
    chain_id: str
    created_at: datetime = Field(default_factory=_utc_now)
    theme_key: str | None = None
    trigger: ReverieChainTriggerV1 | None = None
    thought_ids: list[str] = Field(default_factory=list, max_length=MAX_CHAIN_THOUGHTS)
    ema_salience: float = Field(default=0.0, ge=0.0, le=1.0)
    ema_summary: str = ""
    terminal_reason: TerminalReason = "max_steps"
    committed_proposal_id: str | None = None
    # How many CONSECUTIVE prior chains for this theme also ended
    # "no_coalition" (never got a first grounded thought) -- written by
    # chain.py::resolve_reverie_chain_stuck_loop, read back from the latest
    # row for the theme on the next chain. Mirrors reverie-visual chain's
    # own chain_json.continuity_streak (visual_chain.py Patch 4). 0 for any
    # chain that isn't itself a no_coalition terminal.
    no_coalition_streak: int = 0


# --- Phase E: compaction request (reverie → dream queue, applied by nothing) ---

CompactionOpHint = Literal["consolidate", "downscale", "prune"]


class CompactionRequestV1(BaseModel):
    """A typed *ask* from the awake reverie (reasoning) to the offline dream
    (storage): "this theme feels settled — consider compacting it." A request,
    not an act — queued for a later, different process. Applied by nothing here.
    """

    schema_version: Literal["dream.compaction.request.v1"] = "dream.compaction.request.v1"
    request_id: str
    theme: str
    reason: str = ""
    op_hint: CompactionOpHint = "consolidate"
    evidence_refs: list[str] = Field(default_factory=list, max_length=MAX_EVIDENCE_REFS)
    origin_chain_id: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)


# --- Phase H: resonance (the automated ouroboros tripwire) --------------------

# Cap on the offending-timestamps sample carried on an alert (§cap-all-collections).
MAX_RESONANCE_SAMPLES = 50


class ResonanceAlertV1(BaseModel):
    """A theme re-igniting faster than its refractory bound allows — a runaway
    loop the habituation failed to damp (ouroboros risk). Observation only: the
    alert never mutates anything; it is the automated guard that licenses (or
    withholds licence for) turning the compaction applier's hot gate on.
    """

    model_config = ConfigDict(protected_namespaces=())

    schema_version: Literal["reverie.resonance.alert.v1"] = "reverie.resonance.alert.v1"
    alert_id: str
    theme_key: str
    # Number of consecutive recurrences that breached the refractory cooldown.
    violation_count: int = Field(default=0, ge=0)
    refractory_sec: float = Field(default=0.0, ge=0.0)
    min_gap_sec: float = Field(default=0.0, ge=0.0)
    occurrences: int = Field(default=0, ge=0)
    sample_ats: list[datetime] = Field(default_factory=list, max_length=MAX_RESONANCE_SAMPLES)
    created_at: datetime = Field(default_factory=_utc_now)


# --- Reveries that ask (docs/superpowers/specs/2026-11-18-reverie-questions-design.md) -------------
#
# In a quiet stretch, a reverie starts from ONE piece of real material (a seed, picked by code) and leaves
# one question for curiosity to dig, or a reason there is none. One `reverie_question` row per reverie
# (services/orion-sql-db/manual_migration_reverie_question.sql); the chronicle reads that table as the
# `reverie_question` experience (orion/temporal_self/sources.py). The old narration path (SpontaneousThoughtV1,
# ReverieChainV1, CompactionRequestV1, ResonanceAlertV1 above) is retired: those models stay only so the
# history in substrate_reverie_* still parses.

ReverieSeedKind = Literal[
    "absence", "lost_bet", "far_memory", "rehearse", "body_change", "contradiction", "agenda_thread", "dice"
]
# Patch 1: absence / lost_bet / far_memory. Patch 2: rehearse / body_change / contradiction.
# agenda_thread (mind design step 5): an open thread of Prime's agenda. Read only with ORION_REVERIE_AGENDA_THREADS_ENABLED.
# dice: the canary of 2026-12-25 (services/orion-thought/app/reverie_dice.py).
REVERIE_SEED_KINDS: tuple[str, ...] = (
    "absence", "lost_bet", "far_memory", "rehearse", "body_change", "contradiction", "agenda_thread", "dice"
)
# Where an accepted question is offered. Focus slot (investigate line) vs self-question pool (self-inquiry).
FOCUS_SEED_KINDS: frozenset[str] = frozenset({"absence", "lost_bet", "far_memory", "rehearse", "agenda_thread", "dice"})
SELF_QUESTION_SEED_KINDS: frozenset[str] = frozenset({"body_change", "contradiction"})

MAX_REVERIE_QUESTION_CHARS = 300
MAX_REVERIE_WHY_CHARS = 200
MAX_REVERIE_NONE_REASON_CHARS = 300
MAX_REVERIE_SEED_REFS = 8
MAX_REVERIE_SEED_MATERIAL_CHARS = 4000

ReverieRefusal = Literal[
    "no_refs",             # the question names none of the seed's refs
    "ref_not_in_seed",     # it names a ref the seed did not carry
    "near_duplicate",      # the same question is already open (focus, self-question, or a recent reverie)
    "machinery_words",     # it is about attention / substrate machinery, not the material
    "too_long",            # question or why over its cap
    "unparseable",         # the model's answer was not the JSON asked for
    "open_texts_unreadable",  # the open questions could not be read, so the duplicate check could not run
]


class ReverieSeedV1(BaseModel):
    """The one piece of real material a reverie starts from (code-picked, no LLM).

    ``thread_key`` names what the seed is about (a person's routine, a bet template and probability bin, a
    memory pair, an open promise, a commit, a self-definition version). Two reveries on the same
    thread_key within ORION_REVERIE_THREAD_LAPSE_DAYS share a ``thread_id``. Every ref resolves to a
    stored row or an immutable git object: ``vision_percept_expectation:<expectation_id>``,
    ``self_bet_bin:<faculty>:<lo>-<hi>``, ``episode_memory:<id>`` / ``stance:<id>`` / ``person_fact:<id>``,
    ``promise:<act_id>``, ``chat_turn:<correlation_id>``, ``commit:<sha>`` / ``path:<repo-relative>``,
    ``self_definition:<entry_id>``, ``thread:<thread_id>`` (Prime's agenda, orion/schemas/agenda.py). Body-change refs are SHA + paths only; reverie never reads the body atlas.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["reverie.seed.v1"] = "reverie.seed.v1"
    kind: ReverieSeedKind
    material: str = Field(min_length=1, max_length=MAX_REVERIE_SEED_MATERIAL_CHARS)
    refs: list[str] = Field(min_length=1, max_length=MAX_REVERIE_SEED_REFS)
    thread_key: str = Field(min_length=1, max_length=300)
    thread_id: str | None = None
    # Absence only: "clean" (the raw census saw no person in the window) or "unrecognised" (a person was
    # detected but not attributed to the named individual). An unrecognised miss is never "did not come".
    evidence: Literal["clean", "unrecognised"] | None = None


class ReverieQuestionV1(BaseModel):
    """One reverie's product: a question (with why and refs), or ``none_reason``. Code checks it before it
    is routed; a refused question keeps its text and ``refused_reason`` and is routed nowhere."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["reverie.question.v1"] = "reverie.question.v1"
    question_id: str
    thread_id: str
    thread_key: str
    seed_kind: ReverieSeedKind
    seed_refs: list[str] = Field(default_factory=list, max_length=MAX_REVERIE_SEED_REFS)
    seed_material: str = Field(default="", max_length=MAX_REVERIE_SEED_MATERIAL_CHARS)
    question: str | None = Field(default=None, max_length=MAX_REVERIE_QUESTION_CHARS)
    why: str | None = Field(default=None, max_length=MAX_REVERIE_WHY_CHARS)
    refs: list[str] = Field(default_factory=list, max_length=MAX_REVERIE_SEED_REFS)
    cites: list[str] = Field(default_factory=list, max_length=MAX_EXPERIENCE_CITES)
    # The subset of ``cites`` code wrote (a shown row the server matched by exact id to a ref the accepted question
    # names) that the model did not name itself. Stored in question_json; posted with citing_ref "...|seed:<ref>".
    seed_cites: list[str] = Field(default_factory=list, max_length=MAX_EXPERIENCE_CITES)
    none_reason: str | None = Field(default=None, max_length=MAX_REVERIE_NONE_REASON_CHARS)
    refused_reason: ReverieRefusal | None = None
    refused_detail: str | None = Field(default=None, max_length=300)
    # focus:<focus_id> | none. Set after the route; a question is written first with "none".
    routed_to: str = "none"
    route_note: str | None = Field(default=None, max_length=300)
    correlation_id: str | None = None
    model_id: str | None = None
    created_at: datetime = Field(default_factory=_utc_now)

    @property
    def accepted(self) -> bool:
        """A question code let through (it may still be routed nowhere, e.g. at the focus cap)."""
        return bool(self.question) and self.refused_reason is None and self.none_reason is None
