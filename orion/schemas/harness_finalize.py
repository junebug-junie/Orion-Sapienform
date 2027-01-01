from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, get_args

from pydantic import BaseModel, Field, field_validator

from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.carried import is_carried_line
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.pre_turn_appraisal import TurnWindowMessageV1
from orion.schemas.reading import ReadingRecommendationOutcomeV1, SourceFetchEvidenceV1
from orion.schemas.thought import CoalitionSnapshotV1, ThoughtEventV1

# How many recent messages a turn sees. 12 since 2026-12-22 (Juniper): chat, agent and deep turns now run at
# once and share one history, so the last 8 no longer reached back far enough. Separate from the pre-turn
# appraisal's own window (PreTurnAppraisalOptionsV1.max_turns, still 8). Enforced here too, not just at the
# call site, so the bound holds whoever builds the request. It is a max_length: a governor with a lower number
# REFUSES a longer list, so the governor deploys before Hub when this goes up.
HARNESS_RECENT_TURNS_MAX = 12
# How many unsettled autopilot lines one turn is told of. The rest wait for the next turn.
HARNESS_EARLIER_LINES_MAX = 5
FIRST_REPLY_MAX_CHARS = 2000


class GrammarReceiptV1(BaseModel):
    step_index: int
    tool_name: str | None = None
    summary: str
    grammar_event_id: str | None = None


class HarnessDraftMoleculeV1(BaseModel):
    schema_version: Literal["harness.draft.molecule.v1"] = "harness.draft.molecule.v1"
    correlation_id: str
    thought_event_id: str
    draft_text: str
    draft_hash: str
    thought_event: ThoughtEventV1
    grammar_receipts: list[GrammarReceiptV1] = Field(default_factory=list)
    coalition_snapshot: CoalitionSnapshotV1
    repair_overlay_mode: str | None = None
    # Set by orion.harness.tool_provenance_audit.detect_tool_provenance_mismatch
    # when draft_text uses live-immediacy language but grammar_receipts show a
    # fetch-shaped tool call this same turn. None on every normal turn.
    tool_provenance_audit: str | None = None


class SubstrateFinalizeAppraisalV1(BaseModel):
    schema_version: Literal["substrate.finalize.appraisal.v1"] = "substrate.finalize.appraisal.v1"
    correlation_id: str
    molecule_id: str
    draft_hash: str

    surprise_level: float = Field(ge=0.0, le=1.0)
    strain_shift_refs: list[str] = Field(default_factory=list)
    open_loop_pressure: float = Field(ge=0.0, le=1.0, default=0.0)
    prediction_error_refs: list[str] = Field(default_factory=list)
    learning_refs: list[str] = Field(min_length=1)
    alignment_hints: list[str] = Field(default_factory=list)

    tick_source: Literal["substrate_runtime_finalize_appraisal"] = (
        "substrate_runtime_finalize_appraisal"
    )


# reflection_source of a reflection the harness wrote because the 5b judge call failed (bad JSON,
# no GPU slot, gateway error). Its alignment_verdict is "misaligned" so the turn still degrades
# safely (response repair still runs), but it is not a judgment of the draft. Handled today: the
# metacog chat-turn gate (reports reflection_failed, no verdict) and response_repair_reason
# ("reflection_failed"). The turn-outcome molecule still carries alignment_verdict="misaligned".
REFLECTION_SOURCE_JUDGE_FAILED = "degraded_llm_failure_fallback"

# Intention ledger, step D0 (docs/superpowers/specs/2026-11-11-intention-ledger-design.md).
# Max promise items the judge may list per field.
PROMISE_ITEMS_MAX = 3
PROMISE_QUOTE_MAX_CHARS = 240
# Who carries out the future act a promise quote names. The judge fills it for every item;
# the gate keeps only PROMISE_DOER_ORION. The other three are what the 11-12 replay listed
# by mistake: an ask to Juniper, a hand-off to someone else, a forecast about a system.
PromiseDoer = Literal["orion", "juniper", "someone_else", "a_system"]
PROMISE_DOERS: tuple[str, ...] = get_args(PromiseDoer)
PROMISE_DOER_ORION = "orion"
# What the quoted line does, as a speech act (Searle's illocutionary point): binds Orion to
# a future act (commits; offers included), or states what was done (reports), what will
# happen (predicts), what someone should do (suggests), or what Orion feels or hopes
# (wishes). The gate keeps only PROMISE_FORCE_COMMITS.
PromiseForce = Literal["commits", "reports", "predicts", "suggests", "wishes"]
PROMISE_FORCES: tuple[str, ...] = get_args(PromiseForce)
PROMISE_FORCE_COMMITS = "commits"
# A done_when shorter than this is a placeholder ("n/a", "none"), not a completion test.
PROMISE_DONE_WHEN_MIN_CHARS = 12
# Where a promise's keep can be seen (#3595; intention ledger amendments 2026-11-18). The judge fills it
# for every item:
# - "chat": a later chat reply to Juniper can show it done (the only class the ledger grades in v1);
# - "run": a run or work outside chat delivers it (a queued curiosity run, a commit, a brief), so a chat
#   reply rarely quotes the delivery: unkept at the horizon it closes ``void:not_chat`` (censored);
# - "absence": keeping it means something does NOT happen ("I won't ... while you're asleep"): no reply
#   can show it kept, so unkept at the horizon it closes ``void:absence_unchecked`` until a breach
#   check exists.
# None (rows written before the field) reads as "chat", the v1 rule.
PromiseSettlesIn = Literal["chat", "run", "absence"]
PROMISE_SETTLE_CLASSES: tuple[str, ...] = get_args(PromiseSettlesIn)
PROMISE_SETTLES_CHAT = "chat"


class PromiseV1(BaseModel):
    """One forward promise Orion made in this reply, as the 5b judge found it.

    quote is an exact span of the reply. Plain code (orion.harness.promise_gate) drops any
    quote that is not literally in the reply, so the judge can name a promise but cannot
    invent one. offer=True marks a promise that waits for Juniper's yes ("if you want,
    I'll ..."): it is recorded, but it counts as a promise only after a later judge call
    lists it in offers_accepted (Juniper's 2026-11-12 answer 1).

    doer names who carries out the act. Only "orion" survives the gate: a forecast about a
    queue or deploy (a_system), an ask for Juniper to act (juniper) and a hand-off to someone
    else are not Orion's commitments (D0 replay, 2026-11-12: 5 of 8 false items).

    act / done_when name the act and how a later reply or run would show it done. A promise
    has a completion that could also fail to happen; a line nothing could break ("I'll be
    here when you get back": Orion is here anyway) commits to nothing, so the judge writes
    done_when null and the gate drops it (2026-11-15 rerun: 3 of 6 false items left after
    the doer rule were presence lines).
    """

    # Length caps are enforced by the judge's JSON schema and by the gate, not here: a
    # malformed promise list must never fail validation and sink the alignment verdict.
    quote: str
    offer: bool = False
    # Who does the act. None on rows written before the field existed (they were gated without
    # it). The gate drops every item whose doer is not "orion", so a stored promise is Orion's.
    doer: PromiseDoer | None = None
    # The line's speech act. None on rows written before the field existed. The gate drops
    # every item that does not commit (a recommendation, a wish, a report of an act already
    # done), so a stored promise commits.
    force: PromiseForce | None = None
    # What Orion will do, in the judge's words. None on rows written before the field existed.
    act: str | None = None
    # What a later reply or run would show when the act is done. None: the judge found no
    # completion that could fail; the gate drops those, so a stored promise has one (rows
    # written before the field existed have None and were gated without it).
    done_when: str | None = None
    # Where the keep can be seen (PROMISE_SETTLE_CLASSES). None on rows written before the field:
    # read as "chat". The resolver closes an unkept run or absence promise void, never 0 (#3595).
    settles_in: PromiseSettlesIn | None = None
    # The trigger a conditional promise waits on ("when the proposals appear"), in the judge's words;
    # None when the promise is unconditional (and on rows written before the field). A conditional
    # promise whose condition no judged reply inside the horizon saw arise closes ``void:not_due``.
    condition: str | None = None


# How many open promises the judge is shown (oldest first). Wider than PROMISE_ITEMS_MAX on
# purpose (intention ledger amendment 8): a promise the judge is never shown can never be marked
# kept, so a cap of 3 made a 4th open promise structurally un-closeable. Live rate ~1 promise per
# 12 judged turns with a 72 h horizon keeps this far above the usual open count.
PROMISE_JUDGE_VIEW_MAX = 8


class OpenPromiseRefV1(BaseModel):
    """An earlier promise shown to the judge so it can say this reply kept it.

    id is the promise's act id on the act ledger (orion/grammar/promise_acts.py); quote is read
    from the promising turn's own record (harness_turn_trace), never stored on the act."""

    id: str
    quote: str
    # The trigger the promise waits on (PromiseV1.condition), so the judge can say this turn saw it
    # arise (FinalizeReflectionV1.promise_conditions_met). None: unconditional. An older governor
    # ignores the key (this model ignores unknown keys).
    condition: str | None = None


class PromiseKeptV1(BaseModel):
    """One open promise this reply keeps, with the words of the reply that deliver it.

    quote must be literally in the reply (the same normalized substring test as a made
    promise; intention ledger amendment 5), so the judge can mark a promise kept but cannot
    invent the delivery."""

    id: str
    quote: str


class FinalizeReflectionV1(BaseModel):
    schema_version: Literal["finalize.reflection.v1"] = "finalize.reflection.v1"
    correlation_id: str
    thought_event_id: str
    substrate_appraisal_id: str
    draft_hash: str

    imperative: str
    tone: str
    strain_refs: list[str]

    alignment_verdict: Literal["aligned", "misaligned", "uncertain"]
    alignment_notes: list[str]
    strain_unresolved: bool

    reflection_source: Literal[
        "substrate_informed_pass",
        "deterministic_quick_gate",
        "degraded_llm_failure_fallback",
    ] = (
        "substrate_informed_pass"
    )
    quick_lane_skipped_llm: bool = False
    finalize_changed: bool = False

    # Loop-back tool-recall retry (see orion/harness/finalize.py::
    # maybe_run_finalize_tool_retry). Populated when alignment_verdict is
    # "misaligned" for a reason a specific, already-reviewed tool would fix,
    # OR when world_contact_opportunity is true (see below) -- the reflect
    # prompt is constrained to a small allowlist, so an unrecognized value
    # here is dropped by the harness, never dispatched.
    recommended_tool: str | None = None
    recommended_tool_reason: str | None = Field(default=None, max_length=300)

    # Independent of alignment_verdict: true when the user asked what is
    # currently visible/in the room right now, no matching tool was called
    # this turn, and the user did not instruct Orion not to use tools this
    # turn. An honest "I can't see, I'd need to check" draft can still set
    # this true -- honesty and having-a-live-tool-opportunity are unrelated
    # questions, and conflating them (the pre-2026-08-18 design) meant the
    # tool-recall retry could never fire for its own intended purpose: 3 live
    # turns confirmed a genuinely honest non-hallucinating draft is always
    # "aligned," so gating the retry on misalignment alone left it
    # structurally unreachable for a benign "what do you see" ask. See
    # orion/harness/finalize.py::maybe_run_finalize_tool_retry.
    world_contact_opportunity: bool = False

    # Intention ledger D0 (ORION_PROMISE_LEDGER_ENABLED). Judge-written, then gated by
    # orion.harness.promise_gate.gate_promises before anything reads them:
    # - promises_made: promises in THIS reply, each an exact quote of it.
    # - offers_accepted: quotes of offers from Orion's previous reply that THIS user
    #   message accepts; only quotes the harness showed the judge survive.
    # - promises_kept: ids of open promises THIS reply delivers; only ids the harness
    #   showed the judge survive.
    # No consumer validates this model with extra="forbid", so old readers drop the
    # fields. Empty lists on every reflection the judge did not write. Caps
    # (PROMISE_ITEMS_MAX, PROMISE_QUOTE_MAX_CHARS) live in the gate.
    # Source of truth: the run artifact (HarnessRunV1.reflection), gated against the final
    # text Juniper saw. The copy in HarnessVerdictMoleculeV1 is published before response
    # repair and is gated only against the draft; D1 must not open acts from it.
    promises_made: list[PromiseV1] = Field(default_factory=list)
    offers_accepted: list[str] = Field(default_factory=list)
    promises_kept: list[str] = Field(default_factory=list)
    # The delivering quote for each id in promises_kept, same order (amendment 5). A kept id
    # with no quote that passes the substring test is dropped by the gate, so every id in
    # promises_kept has exactly one entry here. Empty on rows written before the field.
    promises_kept_evidence: list[PromiseKeptV1] = Field(default_factory=list)
    # Ids of open conditional promises (shown with a condition) whose condition this turn saw arise
    # (#3595 option b). Only ids the harness showed the judge survive the gate. The resolver reads them
    # from the stored run artifacts: a conditional promise no judged reply in its horizon listed here
    # closes ``void:not_due`` (not due, censored), never a graded 0. Empty on rows written before the field.
    promise_conditions_met: list[str] = Field(default_factory=list)

    # Only when Orion already said something to this message (HarnessRunRequestV1.first_reply): does this reply take back or change
    # something the short one said? The judge's own answer. None: not asked, or the judge did not answer. Never guessed
    # from the two texts.
    revises_first_reply: bool | None = None
    # Does this reply give Juniper anything that the short one did not? False: Hub shows a small note in place of a second
    # bubble and speaks nothing. None: not asked or not answered, and the reply is shown as always.
    adds_to_first_reply: bool | None = None
    # Is every promise and claim of the short reply settled by this one: done, taken on in Orion's own words, or taken back? False:
    # something still stands, so the reply is always shown whole and the next turn in the thread is told of the line
    # (docs/superpowers/specs/2026-12-30-quick-ack-repair-design.md). None: not asked or not answered.
    settles_first_reply: bool | None = None
    # The same question about the lines from before in this thread (HarnessRunRequestV1.earlier_lines), all together.
    settles_earlier_lines: bool | None = None


class HarnessVerdictMoleculeV1(BaseModel):
    schema_version: Literal["harness.verdict.molecule.v1"] = "harness.verdict.molecule.v1"
    correlation_id: str
    reflection: FinalizeReflectionV1
    cortex_trace_id: str | None = None


class HarnessTurnOutcomeMoleculeV1(BaseModel):
    schema_version: Literal["harness.turn.outcome.v1"] = "harness.turn.outcome.v1"
    correlation_id: str
    thought_event_id: str
    substrate_appraisal_id: str
    reflection_id: str
    verdict_molecule_id: str
    draft_hash: str
    final_hash: str
    finalize_changed: bool
    response_repair_ran: bool = False
    response_repair_reason: str | None = None
    alignment_verdict: Literal["aligned", "misaligned", "uncertain"]
    surprise_level_at_draft: float
    surprise_resolved: bool
    grammar_event_ids: list[str] = Field(default_factory=list)
    final_text: str
    finalize_failed: bool = False
    failure_reason: str | None = Field(default=None, max_length=500)
    draft_text_excerpt: str | None = Field(default=None, max_length=300)

    # Loop-back tool-recall retry. When true, this turn's grammar_event_ids
    # legitimately includes one event from a finalize-stage correction, not
    # only motor-stage tool calls -- HarnessRunV1.step_count/grammar_event_ids
    # (published earlier, before finalize runs) do NOT reflect it, so a
    # retried turn's outcome-stage tool count can exceed its run-stage count.
    # That asymmetry is expected. Consumers reading grammar_event_ids as
    # evidence of deliberate motor tool-use (e.g. orion/memory/crystallization/
    # intake_autonomy_episode.py) should check this flag to tell "the motor
    # reached for this tool" apart from "finalize corrected a gap after the
    # fact" -- both are real evidence, but of different things.
    finalize_loop_retried: bool = False
    finalize_loop_tool: str | None = None


class HarnessPostTurnClosureV1(BaseModel):
    schema_version: Literal["harness.post_turn.closure.v1"] = "harness.post_turn.closure.v1"
    correlation_id: str
    outcome_molecule_id: str
    verdict_molecule_id: str
    grammar_event_ids: list[str] = Field(default_factory=list)
    surprise_unresolved: bool
    closure_source: Literal["harness_post_turn_appraisal"] = "harness_post_turn_appraisal"
    user_message_excerpt: str = Field(default="", max_length=300)
    stance_imperative: str = Field(default="", max_length=300)
    thought_event_id: str | None = None


class HarnessRepairOverlayV1(BaseModel):
    schema_version: Literal["harness.repair.overlay.v1"] = "harness.repair.overlay.v1"
    mode: Literal["default", "concrete_bias", "repair_concrete"] = "default"
    rule_lines: list[str] = Field(default_factory=list)
    prefix_overlay: str = ""


class HarnessAttachmentV1(BaseModel):
    """An image already staged into the FCC sandbox, addressed by path.

    Deliberately a *path*, not an ``AttachmentRefV1``: the harness-governor
    container cannot see ``/mnt/orion-chat-attachments`` at all (verified live
    2026-08-15 -- only the Hub mounts the attachment store), so a store
    reference would be unresolvable on the side that actually runs ``claude``.
    The Hub stages a copy into the shared sandbox and passes where it landed.

    The path is what lets Orion's *own* model look at the image with its own
    Read tool, first-person, rather than being handed a description produced by
    some other model. That distinction is the whole point -- see the rejected
    "captioner" option in
    ``docs/superpowers/specs/2026-08-14-hub-chat-vision-and-rendering-design.md``.
    """

    schema_version: Literal["harness.attachment.v1"] = "harness.attachment.v1"
    path: str = Field(..., description="Absolute path inside the FCC sandbox.")
    mime: str
    sha256: str
    filename: str | None = None
    # "game_screen": a still of a game screen staged from orion-percept-store (game company patch 3).
    # "daydream": a picture Orion's painting organ made, staged the same way. The prompt names each one.
    # None: a person's upload. Any other value is an image this build does not name, and the prompt
    # must not call it Juniper's. Optional; an older reader keeps the string and may mislabel a daydream
    # until it is restarted (this model does not forbid extra fields).
    source: str | None = None
    # Minutes between the painting and staging. Set for a daydream when painted_at was readable.
    # None otherwise, so the prompt never invents an age. Optional; an older governor drops it.
    painted_minutes_ago: int | None = None


from orion.schemas.reading import ReadingToolBindingV1
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.listener import AtTheDoorV1, ListenerV1
from orion.schemas.curiosity_focus import CuriosityFocusAnchorV1


class HarnessEarlierLineV1(BaseModel):
    """One line that Orion said on autopilot earlier in this thread and that no reply settled (table chat_autopilot_line)."""

    line: str = Field(..., min_length=1, max_length=2000)
    said_at: datetime
    # How its turn ended. 'answered': its reply left something of the line standing, or did not know of it.
    turn_end: Literal["answered", "stopped", "failed", "deferred", "dropped"]
    # Nobody saw that end: Hub found no reply and concluded it.
    end_inferred: bool = False
    # What is known about the reply or replies that came. 'unseen': its reply was written without knowing of the line. 'unknown': no
    # judge said. 'told_*': a later reply was told of the line, and the judge said it still stands, or no judge said. None: no reply came.
    settled: Literal["open", "unseen", "unknown", "told_open", "told_unknown"] | None = None
    # What Juniper had said, short. None when Hub kept no copy.
    her_message: str | None = Field(default=None, max_length=2000)


class HarnessRunRequestV1(BaseModel):
    # The durable run's GPU pool hold. Every LLM call of the turn (FCC via X-Orion-Gpu-Lease,
    # finalize via options.gpu_lease) attaches to it. The only run lease (stage 4.6).
    gpu_lease: GpuLeaseRefV1 | None = None
    # The durable run's own id. When set, a retry of this turn resumes the killed
    # `claude` session instead of starting over (orion/harness/session_resume.py).
    # None = every other caller, unchanged.
    resume_key: str | None = None
    inference_timeout_sec: float | None = Field(default=None, gt=0)
    # Seconds, from receipt, the caller still waits for the reply (held curiosity turns:
    # durable-runs releases the run's GPU hold at the same moment). When set, the governor
    # bounds the finalize chain to what is left and otherwise replies with the draft on the
    # failed-finalize path, rather than finalizing after nobody is listening. None = unbounded.
    reply_budget_sec: float | None = Field(default=None, gt=0)
    reading_binding: ReadingToolBindingV1 | None = None
    reading_only: bool = False
    # A wonder sitting: no built-in tools, only the wonder hands server.
    wonder_binding: dict[str, Any] | None = None
    schema_version: Literal["harness.run.request.v1"] = "harness.run.request.v1"
    correlation_id: str
    thought_event: ThoughtEventV1
    user_message: str
    permissions: ContextExecPermissionV1
    answer_contract: AnswerContract
    repair_pressure_contract: dict[str, Any] | None = None
    fcc_model_label: str | None = None
    # What Orion already said to this same message, before this turn. The motor reads it so that it does not say it again;
    # the 5b judge reads it to say whether this reply changes it. None: nothing was said. This model ignores unknown keys,
    # so an older governor drops it: deploy the governor before Hub.
    first_reply: str | None = Field(default=None, max_length=FIRST_REPLY_MAX_CHARS)
    # Autopilot lines from earlier in this thread that no reply settled (Hub: scripts/autopilot_lines.py). The motor settles them, and
    # the 5b judge reads them so that taking one back reads as grounded. An older governor drops the key and does not send earlier_lines_told.
    earlier_lines: list[HarnessEarlierLineV1] = Field(default_factory=list, max_length=HARNESS_EARLIER_LINES_MAX)
    # Which Hub chat mode ("orion" or "agent") initiated this run --
    # threaded through so orion-harness-governor's own grammar trace
    # (orion/harness/grammar_emit.py's HarnessGrammarCollector) can label
    # itself correctly instead of always saying "mode=orion" regardless of
    # caller. Optional/defaults to None (treated as "orion" downstream) so
    # a Hub build that predates this field doesn't break an older-vs-newer
    # rolling deploy against this schema, matching this model's existing
    # attachments/recent_turns/situation_prompt_fragment convention of
    # getattr(request, "...", None) at every read site.
    mode: str | None = None
    # Who the turn answers: "juniper" for a Hub chat reply (Juniper typed it),
    # "orion" for Orion's own curiosity/self-inquiry/urgent runs, None for
    # every other caller (outreach, collapse mirror, reading). Copied from
    # execute_unified_turn's utterance_origin. The governor uses it to keep
    # Claude Code auto-memory out of chat replies only
    # (HARNESS_FCC_CHAT_DISABLE_AUTO_MEMORY). None from an older Hub build
    # means "not a chat reply", i.e. today's behavior.
    utterance_origin: str | None = None
    # What kind of turn this is, in the caller's own words: the unified-turn payload's
    # ``source`` tag ("curiosity_investigation", "endogenous_outreach", ...), else "reading" or
    # "chat" (orion/hub/turn_orchestrator.py::turn_workflow_label). The governor copies it onto
    # HarnessRunV1.workflow and sql-writer stores it in harness_turn_trace.workflow, so turn
    # failures can be split by kind (#3255). None from an older Hub build means unknown. This
    # model ignores unknown keys, so an older governor drops it silently.
    workflow: str | None = None
    # Hub was asked to keep nothing of this turn (``no_write`` in the payload). A chat turn with it is an eval or a smoke
    # test, not Juniper: every eval that posts to /api/chat is labelled "chat". The governor shows it no noticed feeling.
    # Outreach and the curiosity runs set it too, because they store their own words, so it means "eval" for chat only.
    # This model ignores unknown keys, so an older governor drops it.
    no_write: bool = False
    # The chat message this durable attempt answers (issue #5655); its own correlation_id changes with every attempt.
    # Copied onto HarnessRunV1 like ``workflow``. None for live chat, whose turn id is the message id.
    chat_correlation_id: str | None = None
    # What Juniper typed, set only when ``user_message`` is not just that: a retry of a cut-short durable chat reply
    # puts Orion's own cut text around it (issue #5669). The checks that read HER words (did she decline tools, did she
    # say a former name, the turn-end record, the closure) read this; the motor and the judge read ``user_message``.
    # None: ``user_message`` is her message. An older governor ignores the key; deploy the governor first.
    heard_message: str | None = None
    # A curiosity run that took a focus (orion/curiosity/focus.py): the governor puts the focus and
    # the focus_disposition instruction in the system prompt, where CLI compaction cannot reach it
    # (orion/harness/task_anchor.py::build_focus_anchor). None for every other turn. This model
    # ignores unknown keys, so an older governor drops it silently; deploy the governor first.
    curiosity_focus: CuriosityFocusAnchorV1 | None = None
    attachments: list[HarnessAttachmentV1] = Field(
        default_factory=list,
        description=(
            "Images staged into the sandbox for this turn. Empty for every "
            "text-only turn, which keeps the harness prompt byte-identical to "
            "its pre-attachment form."
        ),
    )
    draft_preview: bool = Field(
        default=False,
        description=(
            "Draft-first display (spec L8, 2026-10-06). True asks the governor "
            "to publish the motor draft, after deterministic grounding only, on "
            "orion:harness:run:draft_preview before the finalize judge runs, so "
            "the caller can show it while the judge decides. Sensitive turns "
            "(orion/harness/finalize.py::draft_preview_hold_reason) are held "
            "back regardless. Only the Hub's interactive chat lane sets this; "
            "False keeps judge-before-display."
        ),
    )
    situation_prompt_fragment: str | None = Field(
        default=None,
        description=(
            "Compact, already-length-capped situational-awareness text "
            "(local time-of-day/day-phase, conversation-phase, presence; "
            "see orion.situational.context.SituationPromptFragmentV1.compact_text) "
            "resolved by orion-hub BEFORE this request is built -- "
            "orion/hub/turn_orchestrator.py::execute_unified_turn -- and "
            "rendered verbatim into the harness prompt (orion/harness/"
            "prefix.py::compile_harness_prefix). None when situation "
            "context is disabled or failed to build; the prompt then omits "
            "the block entirely rather than showing a placeholder."
        ),
    )
    prime_block: str | None = Field(
        default=None,
        description=(
            "Prime's present (living Prime design Part 1): concerns held now, last thought and its "
            "move, open asks/regulate signals, body read, each line cited. Rendered by code in "
            "orion-hub BEFORE this request is built (orion/prime/block.py::fetch_prime_block, capped "
            "at BLOCK_CAP chars) and placed verbatim after the situation fragment "
            "(orion/harness/prefix.py). None when HUB_PRIME_BLOCK_ENABLED is off; an older governor "
            "ignores the key (this model ignores unknown keys), so deploy the governor first."
        ),
    )
    # What Prime's block could not show in this turn: lines dropped, how many of those were concerns, and concerns shown with
    # their words cut short. The governor copies them onto HarnessRunV1. None: no block, or Prime was stale or absent.
    prime_block_dropped_lines: int | None = None
    prime_block_dropped_concerns: int | None = None
    prime_block_cut_concerns: int | None = None
    # HARNESS_RECENT_TURNS_MAX messages, and after each of hers at most one line with the words she brought from other people
    # (orion/schemas/carried.py). A governor that allows only the messages refuses more: deploy the governor first.
    recent_turns: list[TurnWindowMessageV1] = Field(
        default_factory=list,
        max_length=2 * HARNESS_RECENT_TURNS_MAX,
        description=(
            "Bounded recent user/assistant history for THIS session, oldest "
            "first, rendered into the harness prompt as a 'RECENT CONVERSATION' "
            "section (orion/harness/prefix.py::compile_harness_prefix). Empty "
            "for a genuinely fresh session -- never fabricated. Distinct from "
            "the single current `user_message` field: before this field "
            "existed, every unified-turn (mode='orion') `claude -p` prompt "
            "carried zero prior-turn history, so each turn was answered in "
            "isolation regardless of how long the conversation had run."
        ),
    )

    @field_validator("recent_turns")
    @classmethod
    def _messages_within_the_cap(cls, turns: list[TurnWindowMessageV1]) -> list[TurnWindowMessageV1]:
        if sum(not is_carried_line(t) for t in turns) > HARNESS_RECENT_TURNS_MAX:
            raise ValueError(f"more than {HARNESS_RECENT_TURNS_MAX} messages")
        return turns

    # Intention ledger D1 (docs/superpowers/specs/2026-11-11-intention-ledger-design.md). Read by
    # orion-hub before the turn (orion/hub/promise_ledger.py) for Juniper's own turns only, and
    # passed to the 5b judge ONLY (orion/harness/finalize.py). The motor prompt never reads them
    # (orion/harness/prefix.py, runner.py; test_motor_prompt_never_shows_open_promises). An older
    # governor ignores the keys (this model ignores unknown keys).
    open_promises: list[OpenPromiseRefV1] = Field(default_factory=list, max_length=PROMISE_JUDGE_VIEW_MAX)
    # Offers Orion made in the previous reply of this session (quotes), so the judge can say
    # whether this message accepts one. An offer opens no promise until it is accepted.
    pending_offers: list[str] = Field(default_factory=list, max_length=PROMISE_ITEMS_MAX)
    # Project-step carry (Swing B slice 2): FCC cwd for this turn. None keeps HARNESS_FCC_WORKSPACE.
    # ADDITIVE: this model ignores unknown keys, so an older governor drops the field and stays on
    # the env workspace. Deploy the governor before Hub sends a path, or the step runs in the shared
    # sandbox instead of the project folder. Only paths under /mnt/orion-fcc/projects/ are accepted
    # (orion.dig.project.assert_workdir_under_root in default_fcc_runner); anything else raises.
    workspace: str | None = Field(default=None, max_length=500)
    # Who hears the reply. None = everything is loaded, as before this field. Anything but Juniper alone: no tools, and only the
    # producers orion/common_ground/producers.py lists for that listener. Set by Hub only (HUB_LISTENER_FENCE_ENABLED). An older
    # governor drops the key and gives the turn everything: deploy the governor before Hub sets it.
    listener: ListenerV1 | None = None
    # The person at the car, as far as Hub knows (services/orion-hub/scripts/car_door.py). Read only when ``listener`` fences the turn.
    at_the_door: AtTheDoorV1 | None = None
    # Nothing of this turn's words may be stored: no run record with text, no step record, no closure excerpt. ``no_write`` stops the
    # chat rows only.
    keep_nothing: bool = False


class HarnessRunCancelV1(BaseModel):
    """Fire-and-forget cancel for an in-flight FCC motor turn (Hub disconnect / abort)."""

    schema_version: Literal["harness.run.cancel.v1"] = "harness.run.cancel.v1"
    correlation_id: str
    reason: str = "client_disconnect"


class HarnessInterjectionV1(BaseModel):
    """One message Juniper sent while a turn ran (docs/superpowers/specs/2026-12-29-quick-ack-design.md, part 4)."""

    id: str = Field(..., min_length=1, max_length=128)
    text: str = Field(..., min_length=1)
    said_at: str | None = None
    # What the small model already said to this message, on autopilot.
    ack: str | None = Field(default=None, max_length=2000)


class HarnessRunInterjectV1(BaseModel):
    """Hub asks the governor to put a message where the running turn reads it at its next step, or to take it back.

    keep_nothing: "Don't keep what is said" was pressed while this turn runs, or just before it starts. From here on the governor stores
    nothing of it. There is no way back within the turn. ``message_id`` is then the turn's own chat id."""

    schema_version: Literal["harness.run.interject.v1"] = "harness.run.interject.v1"
    # The chat message the running turn answers. A durable attempt has another turn id; this one stays the same.
    chat_correlation_id: str = Field(..., min_length=1)
    op: Literal["put", "withdraw", "keep_nothing"]
    message_id: str = Field(..., min_length=1, max_length=128)
    # Set for "put".
    message: HarnessInterjectionV1 | None = None


class HarnessRunInterjectResultV1(BaseModel):
    """put: accepted = the turn will be offered it. That it was READ is only known from HarnessRunV1.interjections.
    withdraw: accepted = the turn will not read it.
    keep_nothing: accepted = the governor knows; an older one says invalid."""

    schema_version: Literal["harness.run.interject.result.v1"] = "harness.run.interject.result.v1"
    chat_correlation_id: str
    message_id: str
    accepted: bool
    # not_started: no turn has a mailbox under this id (yet). closed: the turn reads nothing more. too_late: read already.
    reason: Literal["not_started", "closed", "too_late", "invalid", "error"] | None = None


class HarnessRunStepV1(BaseModel):
    schema_version: Literal["harness.run.step.v1"] = "harness.run.step.v1"
    correlation_id: str
    step_index: int
    step: dict[str, Any]


class HarnessRunDraftPreviewV1(BaseModel):
    """The reply writer's draft, published before the finalize judge runs.

    Producer: orion-harness-governor, only when HarnessRunRequestV1.draft_preview
    is True and the turn is not held as sensitive. Consumer: orion-hub, which
    shows it in chat and later replaces it with the final text. Not persisted
    as a turn (chat history, memory, TTS and outreach read HarnessRunV1.final_text);
    bus-mirror copies it like any other orion:harness:* event.
    """

    schema_version: Literal["harness.run.draft_preview.v1"] = "harness.run.draft_preview.v1"
    correlation_id: str
    text: str = Field(..., min_length=1, description="Draft after deterministic grounding; what the Hub shows.")


class HarnessRunV1(BaseModel):
    schema_version: Literal["harness.run.v1"] = "harness.run.v1"
    correlation_id: str
    final_text: str | None
    draft_text: str | None = None
    substrate_appraisal: SubstrateFinalizeAppraisalV1 | None = None
    reflection: FinalizeReflectionV1 | None = None
    verdict_molecule_id: str | None = None
    # finalize_ran=True means 5a/5b finalization completed (appraisal + reflection),
    # not that a voice/repair LLM rewrote the draft.
    finalize_ran: bool
    finalize_changed: bool = False
    response_repair_ran: bool = False
    response_repair_reason: str | None = None
    quick_lane_skipped_5b: bool = False
    # Set only when finalize (5a substrate appraisal) could not be reached due to an
    # infra failure (e.g. substrate RPC timeout) and draft_text was used as final_text
    # instead. finalize_ran stays False (the real chain did not run) so this is the
    # signal Hub uses to treat the turn as a degraded success rather than a hard error.
    finalize_degraded_reason: str | None = None
    step_count: int
    exit_code: int | None = None
    # Why the motor stopped (orion/harness/stop_reason.py): "cancel:<reason>" when a
    # harness cancel killed the process (user_stop, client_disconnect,
    # durable_attempt_stopped, ...), else the motor's error code (fcc_timeout,
    # fcc_stream_stalled, fcc_nonzero_exit, ...), else None. None also on records
    # from governors that predate this field: absent means unknown, never "outside".
    stop_reason: str | None = None
    # The listener kind the governor fenced this run for. Hub gives out no reply of a fenced turn without it.
    listener_applied: str | None = None
    # HarnessRunRequestV1.workflow, copied by the governor (bus_listener._reply_and_artifact).
    # None on records from a Hub or governor that predates the field: absent means unknown.
    # No consumer validates this model with extra="forbid", so old readers drop the key.
    workflow: str | None = None
    # HarnessRunRequestV1's fields of the same names, copied by the governor (bus_listener._reply_and_artifact).
    # None also on records from a Hub or governor that predates them: absent means unknown, never zero.
    prime_block_dropped_lines: int | None = None
    prime_block_dropped_concerns: int | None = None
    prime_block_cut_concerns: int | None = None
    # How many HarnessRunRequestV1.earlier_lines the motor's prompt held. None: a governor that does not know the field, so nobody
    # was told, and Hub gives the lines back to the next turn.
    earlier_lines_told: int | None = None
    # Did the request say apart what Juniper typed (HarnessRunRequestV1.heard_message), and does this governor quote only that as
    # the turn's request? None: a governor from before, which quotes the start of ``user_message``, brought words included.
    heard_message_read: bool | None = None
    # HarnessRunRequestV1.chat_correlation_id, copied by the governor in the same place. Stored in
    # harness_turn_trace.chat_correlation_id, so one query from the message id finds every attempt.
    chat_correlation_id: str | None = None
    # Turn-end review Stop hook (orion/fcc/turn_end_review_hook.py, issue #4769): this turn's decision
    # lines joined by correlation id (arm, Kev verdict, block, outcome). None when the hook did not run
    # for the turn (mode off, a refused request, or a governor that predates the hook). Free JSON:
    # sql-writer stores the payload as-is, and no consumer validates this model with extra="forbid".
    turn_end_review: dict[str, Any] | None = None
    # The outside sources the motor saw this turn take in (orion/harness/working_notes.py OutsideContent): web tools, most
    # MCP tools, shell fetches, helpers whose calls could not be verified. [] means it saw none. None means nobody knows (a cut turn,
    # or a governor that predates the field), and a reader must treat that as "may have". Hub passes it on for a pursuit's trail.
    outside_content: list[str] | None = None
    # Second-hand marks (orion/harness/working_notes.py OutsideContent): ordinary wiki pages written after outside content, or
    # notes/trails carrying a second-hand mark. Holds no notes back and marks no letter; travels with notes and pursuit trails so
    # pages/ways written in this turn wait for review. [] means judged and none; None means an older governor (unjudged).
    second_hand: list[str] | None = None
    compliance_verdict: Literal["completed", "partial", "failed", "refused"]
    grounding_status: str
    grammar_event_ids: list[str] = Field(default_factory=list)
    recall_debug: dict[str, Any] | None = None
    memory_digest: str | None = None
    # Real backend model discovered from the CLI's own stream-json "assistant"
    # events (see orion/harness/fcc_motor.py's _served_model_from_assistant),
    # distinct from HarnessRunRequestV1.fcc_model_label -- that's just the
    # ~/.fcc/.env route alias requested (e.g. "MODEL_SONNET"), which cannot
    # distinguish backends sharing one route. None when discovery never fired.
    fcc_served_model: str | None = None
    # What the governor's compiled motor prompt held of the lived block, beside what cortex-exec
    # sent (orion/substrate/relational/adapters/self_definition_ctx.py `lived_block_report`).
    # Counts and flags only. Absent from an old governor image, which the post-deploy check flags.
    lived_block: dict[str, Any] | None = None
    # Wall time for the FCC motor leg alone, seconds. The quantity
    # HARNESS_FCC_TIMEOUT_SEC (7200s) compares against, and therefore the one
    # that decides `grounding_status == "fcc_timeout"`. Optional because the
    # refusal/validation paths never run the motor -- absent there means "no
    # motor leg happened", NOT "it took no time".
    #
    # Hub previously had no way to see this: it could only time the whole
    # unified turn, which also spans the stance leg (<=400s) and the finalize
    # chain (<=1025s). See services/orion-hub/scripts/curiosity_investigation.py.
    fcc_elapsed_sec: float | None = None
    # Derived from raw FCC tool_use/tool_result IDs and validated queue
    # receipts. This is evidence about persistence, not model-authored prose.
    reading_receipts: list[ReadingRecommendationOutcomeV1] = Field(default_factory=list)
    # Fetch tool calls that returned usable source content this turn (see
    # SourceFetchEvidenceV1). ``None`` means the producing governor predates
    # this field -- distinct from ``[]`` ("reported, and nothing was fetched").
    # Consumers that gate on evidence must treat ``None`` as "no evidence",
    # never as "assume it was read".
    source_fetches: list[SourceFetchEvidenceV1] | None = None
    # Draft-first display (spec L8). The exact text published to the Hub
    # before the judge ran, or None when no draft was shown. Together with
    # final_text this records what Juniper saw first and what it became.
    draft_preview_text: str | None = None
    # Why a requested draft preview was held back (sensitive turn, structured
    # output, cut short). None when not requested or when it was published.
    draft_preview_held_reason: str | None = None
    # Epic 1b (cognition walls): the record-derived current-name check (orion/harness/lived_names.py).
    # Shape: orion.harness.lived_names.name_check_trace (status ran|empty|unavailable|user_named_former,
    # aliases, digest/reply rewrites with before/after spans, left, kept_name_subject, two_name_sentences,
    # fired). None on a refused request and on a governor that predates the field.
    # Query run_artifact->'lived_name_check'->>'fired'.
    lived_name_check: dict[str, Any] | None = None
    # Epic 3 (Orion r1 on PR #4680, q1/q9). The stance flag the motor ran under,
    # stamped on every chat turn the governor answers: True / False on a governor
    # with Epic 3, None (key null) on one that predates it. Readable by
    # orion_readonly via harness_turn_trace.run_artifact->>'invites_emergence'.
    invites_emergence: bool | None = None
    # Which motor instruction was composed (operator_brief.MOTOR_DISCIPLINES).
    motor_discipline: str | None = None
    # Orion r3 on PR #4680, q5: True when the stance JSON carried the flag key,
    # False when invites_emergence above is only the default.
    invites_emergence_supplied: bool | None = None
    # The self:definition entry_id this turn's ctx hydrated, copied from the
    # grounding capsule when the motor prompt was built. None when the lane was
    # empty or the governor predates the field. Query
    # run_artifact->>'self_definition_entry_id'. The version beside it is the
    # version on that same row, so a scorer can see a mid-turn move without
    # reading whichever definition is current at score time.
    self_definition_entry_id: str | None = None
    self_definition_hydrated_version: int | None = None
    # Issue #5600. How that read went, when it was degraded: old | cached_after_read_failure |
    # read_failed, and why (permission_denied | unreachable | error | reader_off). None means a
    # healthy read, or a governor that predates the field. Query run_artifact->>'self_definition_status'.
    # No consumer validates this model with extra="forbid", so old readers drop the keys.
    self_definition_status: str | None = None
    self_definition_read_error: str | None = None
    # Whether the CLI continued the session this drive passed to --resume.
    # requested_session_id is the id this drive passed to --resume or --session-id.
    # reported_session_id is the id on that drive's result event. continued is
    # true only when resume_requested is true and those two ids are present and
    # equal. A failed result stays continued true and sets result_is_error true.
    # result_is_error is null when no result arrived or the result omitted is_error.
    # plan_session_id, reason, resumes, and generation are the durable plan's.
    # drives is 1, or 2 when a held final was resumed in a second process.
    # On that second process, resume_requested is true because that process was
    # given --resume, even when the plan started fresh. continued true then means
    # the second process matched the first process's id, not that this attempt
    # resumed a previous one. resumes 0, with a fresh-start reason, is that case.
    # resumes of 1 or more is a plan that asked to resume. requested_session_id
    # on that second process is the first process's last session_id, and
    # plan_session_id is still the plan's. Join resume_key to
    # durable_run_workflow with starts_with(resume_key, run_id || ':'). That
    # holds when the run id itself contains colons, and for the self-fit and
    # self-gist keys, which also start with the run id. A key that starts with
    # "eval:" does not. A cut reply with a resume_key stores the key and leaves
    # generation and the ids null. That pairs the cut to the run, not to one
    # attempt: two cuts of one run store the same continuation record. The
    # request does not carry a generation. The field itself is null for chat,
    # including a chat reply that resumes a held final, and for a governor
    # that predates it.
    # Query run_artifact->'session_continuation'->>'continued'.
    # No consumer validates this model with extra="forbid", so old readers drop the key.
    session_continuation: dict[str, Any] | None = None
    # The output cap one model reply ran under, on a turn with its own cap (the day letter): {cap, window, window_known,
    # lane}, failed turns included, but not one a governor restart cut or one refused before the CLI starts. window_known false = the pool gave no window and the governor's own ceiling was used.
    # None on every other turn. Query run_artifact->'reply_cap'->>'cap'.
    reply_cap: dict[str, Any] | None = None
    # Messages Juniper sent while this turn ran and that Orion read in it (orion/fcc/interject.py), in the order she said them.
    # Hub gives them no turn of their own when this run has an answer. Empty also from a governor that predates the field.
    interjections: list[HarnessInterjectionV1] = Field(default_factory=list)
