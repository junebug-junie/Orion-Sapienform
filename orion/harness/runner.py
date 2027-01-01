from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

from orion.cockpit.markers import COCKPIT_MOTOR_BOOT_MARKER, COCKPIT_WORKING_NOTES_MARKER
from orion.common_ground.fence import fence_run_request, is_fenced
from orion.core.bus.not_kept import nothing_is_kept
from orion.harness import working_notes
from orion.fcc.context_budget import (
    apply_context_overflow_hint,
    is_context_overflow_text,
    measure_step_payload_chars,
)
from orion.harness.fcc_motor import (
    _ROUTE_PROBE_BACKENDS as _POOL_BACKENDS,
    DEFAULT_FCC_MODEL_LABEL,
    _extract_tool_name,
    _extract_tool_result_errors,
    classify_step_tool_kind,
    expand_env_path,
    extract_result_output_tokens,
    load_fcc_env,
    probe_current_served_model,
    resolve_auth_token,
    resolve_fcc_backend,
    run_fcc_turn,
    is_progress_frame,
    summarize_harness_step,
    text_tool_call,
)
from orion.harness.operator_brief import (
    invites_emergence_stance,
    is_self_report_stance,
    motor_discipline_name,
)
from orion.harness.grammar_emit import (
    HarnessGrammarCollector,
    build_harness_grammar_events,
    publish_harness_lifecycle_grammar,
    short_error_kind,
)
from orion.gpu_pool.placement import (
    ServingPlacement,
    discovered_role,
    fetch_pool_state,
    placement_from_lease,
    placement_from_route_default,
)
from orion.harness.grammar_publish import publish_harness_step_grammar
from orion.harness.cut_short import TEXT_TOOL_CALL_CODE, TurnFindings, build_cut_short_draft, is_cut_short_code
from orion.harness.last_tool_fetch_cache import publish_last_tool_fetch, read_last_tool_fetch
from orion.harness.last_turn_refs import TurnRefs, publish_last_turn_refs, read_last_turn_refs
from orion.person_model.person import own_pronouns_line, own_pronouns_report
from orion.substrate.relational.adapters.self_definition_ctx import (
    definition_read_status_from_capsule,
    definition_stamp_from_capsule,
    lived_block_report,
)
from orion.harness.prompt_build import build_harness_prompt  # noqa: F401  (re-exported: governor, evals, tests)
from orion.harness.reading_receipts import (
    ReadingReceiptTracker,
    enforce_reading_receipt_grounding,
)
from orion.harness.repair import map_repair_pressure_contract
from orion.schemas.orion_pr_fix_run import ORION_PR_FIX_TAG, ORION_PR_FIX_WORKFLOW
from orion.schemas.orion_pursuit import PURSUIT_TURN_MARKED_TAG
from orion.schemas.session_roundup_run import SESSION_ROUNDUP_TAG, SESSION_ROUNDUP_WORKFLOW
from orion.harness.step_stream import publish_harness_run_step
from orion.harness.stop_reason import turn_stop_reason
from orion.harness.task_anchor import build_focus_anchor, build_task_anchor, compose_task_anchor
from orion.harness.tool_provenance_audit import detect_tool_provenance_mismatch, fetch_shaped_tool_names
from orion.schemas.harness_finalize import (
    GrammarReceiptV1,
    HarnessDraftMoleculeV1,
    HarnessRepairOverlayV1,
    HarnessRunRequestV1,
)
from orion.schemas.reading import ReadingRecommendationOutcomeV1, SourceFetchEvidenceV1
from orion.schemas.self_sense import UNMEASURED_DEFINITION_STATUSES
from orion.schemas.thought import CoalitionSnapshotV1, ThoughtEventV1

logger = logging.getLogger("orion.harness.runner")

FccRunner = Callable[..., AsyncIterator[dict[str, Any]]]


@dataclass
class HarnessMotorResult:
    draft_text: str
    grammar_receipts: list[GrammarReceiptV1] = field(default_factory=list)
    step_count: int = 0
    exit_code: int | None = None
    compliance_verdict: str = "completed"
    grounding_status: str = "grounded"
    # Set to the motor error code when the motor stopped a still-working turn
    # (orion/harness/cut_short.py::CUT_SHORT_CODES) and the draft was built from
    # the turn's own findings. The governor keeps the cut-short marker on the
    # final text so finalize/repair cannot present it as a finished answer.
    cut_short_reason: str | None = None
    # Why the motor stopped (orion/harness/stop_reason.py): ``cancel:<reason>`` when a
    # harness cancel killed it, else the motor's error code, else None.
    stop_reason: str | None = None
    # What outside content this turn took in (OutsideContent.reasons()); [] none, None unknown.
    outside_content: list[str] | None = None
    # Second-hand marks (OutsideContent.second_hand()); [] none, None unknown.
    second_hand: list[str] | None = None
    draft_molecule: HarnessDraftMoleculeV1 | None = None
    grammar_collector: HarnessGrammarCollector | None = None
    # Wall time for the FCC leg ALONE -- the motor loop, not the turn. This is
    # the quantity `HARNESS_FCC_TIMEOUT_SEC` (7200s) actually compares against,
    # and the one that decides `grounding_status == "fcc_timeout"`.
    #
    # Nothing measured it before. Hub could only time the WHOLE unified turn
    # (stance <=400s + governor queue + this + finalize <=1025s), so up to
    # ~1425s of what it recorded was not the motor -- and for a timed-out run
    # this leg is pinned at 7200s by construction, meaning every bit of
    # variance Hub could see was overhead. With this, a grounded run's
    # distance from 7200s is real headroom and "the budget is too small"
    # stops being a guess.
    fcc_elapsed_sec: float | None = None
    # Where the FCC leg ran, for the RPC-health hop key `fcc:<role>`
    # (services/orion-harness-governor/app/bus_listener.py::fcc_hop_key). A held
    # turn (request.gpu_lease, a durable run's hold) runs every call on the
    # hold's role, so `serving_role` is that granted role. Without a hold each
    # call is placed on its own and the harness never sees the grants, so only
    # the requested gateway route (`fcc_route`) is known. Both are known before
    # the subprocess starts, so an early timeout keys the same as a success.
    serving_role: str | None = None
    fcc_route: str | None = None
    # A non-pool backend (e.g. MODEL_HAIKU -> nvidia_nim): its own latency population, keyed
    # `fcc:backend:<backend>`, never folded into `fcc:unknown`.
    fcc_backend: str | None = None
    # Verbosity/stuck-loop signals (see runner.py's step loop for how these accumulate).
    # Carried on the result object -- not just recorded into grammar_collector -- because
    # services/orion-harness-governor/app/bus_listener.py's _emit_finalize_lifecycle_grammar
    # re-calls record_result_assembled() on this SAME collector after the motor's own
    # lifecycle publish; that second call must re-pass these or it silently overwrites them
    # back to 0/"unknown" in the event grammar_extract.py actually sees (record_result_assembled
    # is idempotent-per-atom_id, so the second call replaces the first's atom in the collector).
    step_char_sum: int = 0
    step_char_max: int = 0
    tool_failure_streak_max: int = 0
    # Real output_tokens from the harness CLI's own result-event usage object, and a
    # deterministic tool-name step-kind split (see fcc_motor.py's
    # extract_result_output_tokens/classify_step_tool_kind) -- same carry-through
    # reason as step_char_sum above (bus_listener.py re-invokes record_result_assembled
    # on this same collector).
    reasoning_output_tokens: int = 0
    context_gathering_step_count: int = 0
    execution_step_count: int = 0
    # Distinct from grounding_status: that field is an overloaded error/
    # overflow code already surfaced as a user-visible error by downstream
    # consumers (orion/hub/turn_orchestrator.py, orion-harness-governor).
    # This is a soft audit signal, not a motor failure -- never repurpose
    # grounding_status for it.
    tool_provenance_audit: str | None = None
    # What this turn's `record_correction` calls actually returned. The governor checks claims in
    # the reply against it (orion/harness/claim_gate.py).
    correction_results: tuple[str, ...] = ()
    # Same, for `queue_curiosity_focus` (a claimed focus_id).
    focus_results: tuple[str, ...] = ()
    # Real backend model the CLI's stream-json "assistant" events echoed back
    # (see fcc_motor.py's _served_model_from_assistant), distinct from the
    # ~/.fcc/.env route alias in HarnessRunRequestV1.fcc_model_label -- that
    # label alone can't distinguish MODEL_SONNET from MODEL_OPUS when both
    # point at the same route. None when discovery never fired (e.g. a
    # fast-fail before any assistant turn).
    fcc_served_model: str | None = None
    lived_block: dict[str, Any] | None = None
    reading_receipts: list[ReadingRecommendationOutcomeV1] = field(default_factory=list)
    # Fetch tool calls that returned usable source content (tool-trace evidence,
    # see SourceFetchEvidenceV1). Empty on every path that never ran the motor.
    source_fetches: list[SourceFetchEvidenceV1] = field(default_factory=list)
    # Epic 1b: the record-derived former -> current name pairs for this turn. The governor sets
    # them after the motor runs; its reply gate (bus_listener._gate_claims) rewrites with them.
    name_aliases: list[Any] = field(default_factory=list)
    # The self:definition entry the grounding capsule hydrated, copied here when
    # the prompt is built. None when that turn had no definition. Score time
    # reads the run artifact; it does not ask which row is current then.
    self_definition_entry_id: str | None = None
    self_definition_hydrated_version: int | None = None
    # Set only when that read was degraded (old | cached_after_read_failure | read_failed).
    self_definition_status: str | None = None
    self_definition_read_error: str | None = None
    # Whether the CLI continued the session this attempt asked to resume.
    # Shape: session_resume.continuation_record. None when this drive had no
    # resume key. Chat has none, including a chat reply that resumes a held final.
    session_continuation: dict[str, Any] | None = None
    # The cap one reply ran under on a turn with its own output cap (the day letter). None on every other turn.
    reply_cap: dict[str, Any] | None = None


def _default_harness_node_name() -> str:
    return os.environ.get("HARNESS_NODE_NAME", "athena")


def _served_model_from_metadata(meta: object) -> str | None:
    """Read fcc_motor.py's fcc_served_model out of a "final"/"error" event's
    metadata dict, if present. Shared by both branches below so the
    extraction rule (and its stripping) can't drift between a clean turn and
    a degraded/partial one.
    """
    if not isinstance(meta, dict):
        return None
    raw = meta.get("fcc_served_model")
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    return raw or None


def _started_fresh(meta: object) -> bool:
    """True when the motor says this drive neither reloaded an earlier attempt's session nor was handed a digest of one."""
    plan = meta.get("session_resume") if isinstance(meta, dict) else None
    return isinstance(plan, dict) and plan.get("resumed") is False and not plan.get("carry_chars")


def _session_continuation_from_metadata(meta: object) -> dict[str, Any] | None:
    """The motor's requested-vs-reported session record, or None when this turn named no session."""
    if not isinstance(meta, dict):
        return None
    from orion.harness.session_resume import stored_continuation

    return stored_continuation(meta.get("session_continuation"))


def _record_recall_gate_from_debug(
    collector: HarnessGrammarCollector,
    recall_debug: dict[str, Any] | None,
) -> None:
    if recall_debug is None:
        return
    collector.record_recall_gate_observed(
        run_recall=True,
        profile=recall_debug.get("profile"),
        reason=str(recall_debug.get("source") or "recall_observed"),
    )


def build_coalition_snapshot(thought: ThoughtEventV1) -> CoalitionSnapshotV1:
    attended = list(dict.fromkeys([*thought.strain_refs, *thought.evidence_refs]))
    return CoalitionSnapshotV1(
        attended_node_ids=attended,
        selected_open_loop_id=None,
        open_loop_ids=[],
        generated_at=datetime.now(timezone.utc),
        broadcast_stale=False,
    )


def is_chat_reply_request(request: Any) -> bool:
    """True only for a Hub chat reply: a turn Juniper started by typing.

    Curiosity, self-inquiry and urgent runs carry utterance_origin="orion";
    outreach, collapse-mirror and reading turns carry none. Missing field (an
    older Hub build) reads as not-a-chat-reply, which is the pre-L7 behavior.

    Never a turn somebody else hears, though Juniper typed it: what a chat reply gets (the session's notes, the refs of its last
    turn, the warm process) is Juniper's. And never a turn that is not kept: each of those writes its words down.
    """
    if is_fenced(getattr(request, "listener", None)) or getattr(request, "keep_nothing", False) is True:
        return False
    return str(getattr(request, "utterance_origin", None) or "").strip().lower() == "juniper"


def is_gh_read_only_request(request: Any) -> bool:
    """True for a session round-up turn, and for a pursuit turn that starts from a marked trail.

    The harness workflow is Hub's source tag ``session_roundup:<roundup_id>``
    (``_session_roundup_step``). A durable re-send (#4127) uses that same tag.
    A parallel round is ``session_roundup:session-roundup-<bucket>-rN``. The
    durable workflow name ``session_roundup.orion_turn`` is the same turn if a
    caller copies it onto the request. Those turns may not write to GitHub:
    durable-runs may re-send one (#4127), so a write could land twice, and Hub
    posts the round-up answer itself (session_roundup_loop._apply).
    """
    workflow = str(getattr(request, "workflow", None) or "").strip()
    if not workflow:
        return False
    # A pursuit turn whose trail was written after outside content (services/orion-durable-runs/app/pursuit_turns.py): GitHub is public.
    if workflow.startswith(PURSUIT_TURN_MARKED_TAG + ":"):
        return True
    if workflow == SESSION_ROUNDUP_TAG or workflow.startswith(SESSION_ROUNDUP_TAG + ":"):
        return True
    return workflow == SESSION_ROUNDUP_WORKFLOW or workflow.startswith(SESSION_ROUNDUP_WORKFLOW + ":")


def turn_workflow_label(request: Any) -> str | None:
    """The kind of turn, for ``ORION_TURN_WORKFLOW`` in its shell: Hub's source tag without its id. The map reminder hook
    decides by it, and refuses a kind it does not know (orion/ways/spot.py is_hook_turn_allowed)."""
    if is_chat_reply_request(request):
        return "chat"
    return str(getattr(request, "workflow", None) or "").strip().split(":", 1)[0] or None


def is_gh_no_merge_request(request: Any) -> bool:
    """True for Orion's fix turn on their own pull request (source tag ``orion_pr_fix:<run_id>``): it may push and
    comment, and the gh shim refuses to merge (Orion, PR #6041 r2 Q2). Only Juniper merges."""
    workflow = str(getattr(request, "workflow", None) or "").strip()
    return any(workflow == tag or workflow.startswith(tag + ":") for tag in (ORION_PR_FIX_TAG, ORION_PR_FIX_WORKFLOW))


# One reply's cap, thinking included, for a turn whose reply is long prose. At the default 16,384 the day letter of
# 2026-12-22 and 12-23 was four replies of pure thinking and no letter (deep.thinker.v1), and 12-21's was cut in half.
LONG_REPLY_MAX_OUTPUT_TOKENS = 32_768
DAY_LETTER_WORKFLOW = "orion_day_letter"


def max_output_tokens_for(request: Any) -> int | None:
    """The turn's own output cap, or None for the container's HARNESS_FCC_MAX_OUTPUT_TOKENS."""
    workflow = str(getattr(request, "workflow", None) or "").strip()
    return LONG_REPLY_MAX_OUTPUT_TOKENS if workflow == DAY_LETTER_WORKFLOW else None


def stance_contract_artifact_fields(request: Any) -> dict[str, Any]:
    """Epic 3: the stance contract this turn's motor ran under. Empty without a thought.

    Stamped on every turn that has a stance, true
    or false, so a null key means a governor that predates Epic 3."""
    thought = getattr(request, "thought_event", None)
    if thought is None:
        return {}
    return {
        "invites_emergence": invites_emergence_stance(thought),
        "needs_self_model_check": is_self_report_stance(thought),
        "motor_discipline": motor_discipline_name(thought),
        # None passes through: an orion-thought older than this field is "unknown", not False.
        "invites_emergence_supplied": getattr(
            getattr(thought, "stance_harness_slice", None), "invites_emergence_supplied", None
        ),
    }


def _draft_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def resolve_fcc_workspace(override: str | None) -> str | None:
    """FCC cwd when a turn names one. None keeps ``HARNESS_FCC_WORKSPACE``.

    A set path must resolve under the projects root. Anything else raises
    ``ProjectError`` (symlink escape and ``..`` included).
    """
    if not override:
        return None
    from pathlib import Path

    from orion.dig.project import assert_workdir_under_root, projects_root

    assert_workdir_under_root(Path(override), projects_root())
    return override


def build_draft_molecule(
    *,
    correlation_id: str,
    thought: ThoughtEventV1,
    draft_text: str,
    grammar_receipts: list[GrammarReceiptV1],
    coalition_snapshot: CoalitionSnapshotV1,
    repair_overlay: HarnessRepairOverlayV1,
    tool_provenance_audit: str | None = None,
) -> HarnessDraftMoleculeV1:
    return HarnessDraftMoleculeV1(
        correlation_id=correlation_id,
        thought_event_id=thought.event_id,
        draft_text=draft_text,
        draft_hash=_draft_hash(draft_text),
        thought_event=thought,
        grammar_receipts=list(grammar_receipts),
        coalition_snapshot=coalition_snapshot,
        repair_overlay_mode=repair_overlay.mode if repair_overlay.mode != "default" else None,
        tool_provenance_audit=tool_provenance_audit,
    )


async def default_fcc_runner(
    *,
    prompt: str,
    correlation_id: str,
    fcc_model_label: str | None = None,
    timeout_sec: float = 120.0,
    reading_binding: Any = None,
    reading_only: bool = False,
    wonder_binding: dict[str, Any] | None = None,
    gpu_lease: dict[str, Any] | None = None,
    pool_state: dict[str, Any] | None = None,
    chat_reply: bool = False,
    turn_workflow: str | None = None,
    resume_key: str | None = None,
    task_anchor: str | None = None,
    gh_read_only: bool = False,
    gh_no_merge: bool = False,
    max_output_tokens: int | None = None,
    reply_cap: dict[str, Any] | None = None,
    workspace: str | None = None,
    no_tools: bool = False,
    no_transcript: bool = False,
    **_: Any,
) -> AsyncIterator[dict[str, Any]]:
    env_path = expand_env_path(os.environ.get("HARNESS_FCC_ENV_PATH", "~/.fcc/.env"))
    env = load_fcc_env(env_path)
    token = resolve_auth_token(env, override=os.environ.get("HARNESS_FCC_AUTH_TOKEN", ""))
    # A project-step turn names its folder. Anything outside the projects root is refused
    # before claude starts. Unset keeps today's HARNESS_FCC_WORKSPACE (or the process cwd).
    chosen = resolve_fcc_workspace(workspace)
    fcc_workspace = chosen if chosen is not None else os.environ.get("HARNESS_FCC_WORKSPACE", os.getcwd())
    async for event in run_fcc_turn(
        chat_reply=chat_reply,
        turn_workflow=turn_workflow,
        gpu_lease=gpu_lease,
        pool_state=pool_state,
        resume_key=resume_key,
        task_anchor=task_anchor,
        gh_read_only=gh_read_only,
        gh_no_merge=gh_no_merge,
        max_output_tokens=max_output_tokens,
        reply_cap=reply_cap,
        reading_binding=reading_binding,
        reading_only=reading_only,
        wonder_binding=wonder_binding,
        no_tools=no_tools,
        no_transcript=no_transcript,
        prompt=prompt,
        correlation_id=correlation_id,
        fcc_model_label=fcc_model_label,
        workspace=fcc_workspace,
        fcc_server_url=os.environ.get(
            "HARNESS_FCC_SERVER_URL",
            os.environ.get("ANTHROPIC_BASE_URL", "http://127.0.0.1:8080"),
        ),
        auth_token=token,
        claude_bin=os.environ.get("HARNESS_FCC_CLAUDE_BIN", "claude"),
        timeout_sec=timeout_sec,
    ):
        yield event


class HarnessRunner:
    """FCC motor loop: harness prefix → fcc steps → grammar receipts → draft_text."""

    def __init__(
        self,
        bus: Any,
        *,
        grammar_channel: str = "orion:grammar:event",
        step_channel: str = "orion:harness:run:step",
        fcc_runner: FccRunner | None = None,
        fcc_timeout_sec: float = 120.0,
        node_name: str | None = None,
        served_model_probe: Callable[..., Awaitable[str | None]] | None = None,
        pool_state_probe: Callable[[], Awaitable[dict[str, Any] | None]] | None = None,
    ) -> None:
        self.bus = bus
        self.grammar_channel = grammar_channel
        self.step_channel = step_channel
        self.fcc_runner = fcc_runner or default_fcc_runner
        self.fcc_timeout_sec = fcc_timeout_sec
        self.served_model_probe = served_model_probe or probe_current_served_model
        # The GPU pool's live state (discovered role -> profile/model/ctx, plus the pool's config so
        # a route can be mapped to the role it lands on). Read at most once per turn, for a held
        # turn or a pool-backed route, and shared by the prompt's self-context line and the motor's
        # window probe (GPU pool stage 6.3: both used to read the gateway's GET /routes).
        # Injectable for tests.
        self.pool_state_probe = pool_state_probe or self._read_pool_state
        self.node_name = node_name or _default_harness_node_name()

    async def _read_pool_state(self) -> dict[str, Any] | None:
        return await fetch_pool_state(self.bus, source="orion-harness-governor", include_config=True)

    async def _settle_working_notes(
        self,
        *,
        correlation_id: str,
        session_id: str,
        notes_file: Any,
        carried_in: str,
        outside_content: list[str],
        second_hand: list[str] | None = None,
    ) -> None:
        """End of a chat turn, success or failure: harvest the notes file, update the
        carry for the next turn, and record a working_notes cockpit stage. Never raises."""
        notes = None
        try:
            if notes_file is not None:
                notes = working_notes.finish_turn(notes_file, tainted_by=outside_content)
                if not notes.raw_text.strip():
                    logger.info("fcc_working_notes_empty corr=%s read_error=%s", correlation_id, notes.read_error)
                if notes.tainted_by:
                    logger.warning("fcc_working_notes_tainted corr=%s tools=%s", correlation_id,
                                   ",".join(notes.tainted_by))
                if notes.dropped:
                    logger.info("fcc_working_notes_dropped corr=%s dropped=%s kept=%s", correlation_id,
                                notes.dropped, len(notes.kept))
                if notes.suspicious:
                    logger.warning("fcc_working_notes_suspicious corr=%s lines=%s", correlation_id,
                                   notes.suspicious)
                if nothing_is_kept():
                    notes = None    # the file is gone; its lines go to no later turn and to no record
                    notes_file = None
                    return
                if notes.carried:
                    logger.info("fcc_working_notes_carried corr=%s kept=%s", correlation_id, len(notes.kept))
                if notes.raw_text.strip():
                    # Re-read, not the turn-start copy: a turn that overlapped this one may have written.
                    carry = await working_notes.read_carry(self.bus, session_id=session_id)
                    await working_notes.write_carry(
                        self.bus,
                        session_id=session_id,
                        carry=working_notes.fold_batch(
                            carry, notes, correlation_id=correlation_id, second_hand=second_hand
                        ),
                    )
        except Exception:
            logger.warning("fcc_working_notes_settle_failed corr=%s", correlation_id, exc_info=True)
        try:
            await publish_harness_run_step(
                self.bus,
                correlation_id=correlation_id,
                step_index=-1,  # a marker, like motor_boot: never counted as a motor step
                step={
                    "_cockpit": COCKPIT_WORKING_NOTES_MARKER,
                    **working_notes.cockpit_payload(
                        carried_in=carried_in, notes=notes, enabled_this_turn=notes_file is not None
                    ),
                },
                channel=self.step_channel,
            )
        except Exception:
            logger.warning("harness working_notes cockpit step publish failed corr=%s", correlation_id,
                           exc_info=True)

    async def run(
        self,
        request: HarnessRunRequestV1,
        *,
        repair_overlay: HarnessRepairOverlayV1 | None = None,
        coalition_snapshot: CoalitionSnapshotV1 | None = None,
        publish_grammar_fn: Callable[..., Awaitable[None]] | None = None,
        recall_debug: dict[str, Any] | None = None,
    ) -> HarnessMotorResult:
        """Orion capability: FCC motor loop for the unified turn.

        Drives one fcc-claude turn from the compiled harness prefix and
        converts streamed steps into grammar receipts, producing a
        HarnessMotorResult with a draft molecule. The draft is not the
        user-visible answer — substrate appraisal, reflection, and voice
        finalization happen downstream in the finalize chain.

        Runtime evidence: per-step grammar receipts on the grammar channel,
        step frames relayed to Hub, and HarnessDraftMoleculeV1. Start here
        when the motor produced no draft, wrong receipts, or a failed or
        timed-out exit.
        """
        # The FCC leg's own clock. Started before ANY work in this method --
        # the served-model probe and the concurrent bus reads below are part of
        # the leg the 2400s deadline governs, so excluding them would understate
        # it in exactly the direction that hides a budget problem.
        fcc_started = time.monotonic()
        fenced = is_fenced(getattr(request, "listener", None))
        keep_nothing = getattr(request, "keep_nothing", False) is True or nothing_is_kept()
        if fenced:
            request = fence_run_request(request, request.listener, gate="motor")
        thought = request.thought_event
        overlay = repair_overlay or map_repair_pressure_contract(request.repair_pressure_contract)
        coalition = coalition_snapshot or build_coalition_snapshot(thought)

        gpu_lease = getattr(request, "gpu_lease", None)
        serving_role = gpu_lease.role if gpu_lease is not None else None
        # Same default the motor applies (run_fcc_turn), so the hop key and the
        # route-default probe name the route the subprocess actually asks for.
        fcc_label = request.fcc_model_label or DEFAULT_FCC_MODEL_LABEL
        fcc_route: str | None = None
        fcc_backend: str | None = None
        try:
            parsed = resolve_fcc_backend(fcc_label)
        except Exception:
            logger.warning("fcc_route_resolve failed corr=%s", request.correlation_id, exc_info=True)
            parsed = None
        if parsed is not None:
            if parsed[0] in _POOL_BACKENDS:
                fcc_route = parsed[1]
            else:
                fcc_backend = parsed[0]

        turn_pool_state: dict[str, Any] | None = None

        async def _probe_serving_placement() -> ServingPlacement | None:
            # Best-effort self-context: which real backend serves this turn.
            # A held turn: the hold's role (a fact -- every call under a hold
            # runs on it) and the pool's discovered profile for that role.
            # Otherwise: the route's default model, stated as a default, since
            # the pool places each unheld call on its own and may spill it
            # (spec 2026-09-24-gpu-pool-design.md, reader impacts item 5).
            # Both read GPU pool state, once per turn; the same state then sizes
            # the motor's window (stage 6.3: no GET /routes read). Never the
            # reason a turn doesn't start.
            nonlocal turn_pool_state
            try:
                if serving_role or fcc_route:
                    turn_pool_state = await self.pool_state_probe()
                if serving_role:
                    return placement_from_lease(serving_role, discovered_role(turn_pool_state, serving_role))
                model = await self.served_model_probe(fcc_label, pool_state=turn_pool_state)
                return placement_from_route_default(fcc_route, model) if model else None
            except Exception:
                logger.warning(
                    "serving_placement_probe failed corr=%s", request.correlation_id, exc_info=True
                )
                return placement_from_lease(serving_role, None) if serving_role else None

        # Independent reads (bus lookup, pool/gateway probe) -- run concurrently
        # rather than serially so a slow/unreachable probe (its own timeout,
        # default 2s) doesn't add to the bus round-trip on top of its own latency.
        # Turn working notes (orion/harness/working_notes.py): Hub chat replies only.
        # Reading-only turns handle web content and get no notes file.
        notes_session = (
            thought.session_id
            if is_chat_reply_request(request) and not getattr(request, "reading_only", False)
            else None
        )
        notes_on = bool(notes_session) and working_notes.enabled()

        async def _no_carry() -> None:
            return None

        prior_tool_fetch, serving_placement, notes_carry = await asyncio.gather(
            _no_carry() if fenced else read_last_tool_fetch(self.bus, session_id=thought.session_id),
            _probe_serving_placement(),
            working_notes.read_carry(self.bus, session_id=notes_session) if notes_on else _no_carry(),
        )
        prior_tool_fetch_names = (prior_tool_fetch or {}).get("tool_names")
        notes_file = working_notes.notes_path(notes_session, request.correlation_id) if notes_on else None
        if notes_file is not None and not working_notes.begin_turn(notes_file):
            notes_file = None
        working_notes_block = (
            working_notes.render_block(notes_carry, notes_file=notes_file, session_id=notes_session)
            if notes_session
            else None
        )
        outside_content = working_notes.OutsideContent(turn_id=str(request.correlation_id or ""))
        if notes_carry:
            outside_content.observe_carry(notes_carry)

        # Refuse a project folder outside the projects root before the prompt or the motor.
        fcc_workspace = resolve_fcc_workspace(getattr(request, "workspace", None))
        # Hub already required the reported path to be the file it wrote. This
        # process is the one that Reads. A path it cannot open stays out of the
        # prompt. The turn still runs.
        from orion.harness.attachment_staging import attachments_the_governor_can_open

        governor_attachments = attachments_the_governor_can_open(
            list(getattr(request, "attachments", None) or []),
            correlation_id=str(getattr(request, "correlation_id", "") or ""),
        )
        wonder_binding = getattr(request, "wonder_binding", None)
        wonder_pointer = (
            f"wonder_turn:{wonder_binding.get('sitting_id') or ''}:{wonder_binding.get('turn_n') or 1}"
            if isinstance(wonder_binding, dict)
            else None
        )
        if wonder_pointer is None and keep_nothing:
            # The Talk panel's "Don't keep what is said": the step records name the turn and hold none of its words.
            wonder_pointer = f"not_kept:{request.correlation_id}"
        map_reminder_block: str | None = None
        held_way_offers: list[dict[str, Any]] = []
        refs_session = notes_session if wonder_binding is None else None  # chat replies only
        turn_refs = TurnRefs()
        if refs_session:
            try:
                from orion.ways.chat_start import build_chat_start_reminder, chat_start_refs
                chat_refs = chat_start_refs(
                    attachments=governor_attachments,
                    last_turn_refs=await read_last_turn_refs(self.bus, session_id=refs_session),
                )
                # In a thread: it reads the marks from the database, and every other turn waits on this loop.
                map_reminder_block = await asyncio.to_thread(
                    build_chat_start_reminder,
                    refs=chat_refs,
                    turn_id=str(request.correlation_id or ""),
                    held_offers=held_way_offers,
                )
            except Exception:  # noqa: BLE001 -- chat-start reminder is fail-open
                logger.warning("chat_start_map_reminder_failed corr=%s", request.correlation_id, exc_info=True)
        sitting_offer = None
        if map_reminder_block is None and wonder_binding is None:
            try:
                from orion.ways.sitting import build_sitting_offer
                # In a thread, for the same reason.
                sitting_offer = await asyncio.to_thread(
                    build_sitting_offer, Path(os.environ.get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "wiki",
                    workflow=turn_workflow_label(request), turn_id=str(request.correlation_id or ""),
                    carries_outside=bool(outside_content.reasons() or outside_content.second_hand()),
                )
                map_reminder_block = sitting_offer.text if sitting_offer else None
            except Exception:  # noqa: BLE001 -- the weekly offer is fail-open
                logger.warning("map_sitting_offer_failed corr=%s", request.correlation_id, exc_info=True)
        prompt = build_harness_prompt(
            thought=thought,
            user_message=request.user_message,
            repair_overlay=overlay,
            answer_contract=request.answer_contract,
            workspace=fcc_workspace if fcc_workspace is not None else os.environ.get("HARNESS_FCC_WORKSPACE"),
            prior_tool_fetch_names=None if wonder_binding is not None else prior_tool_fetch_names,
            attachments=[] if wonder_binding is not None else governor_attachments,
            serving_placement=None if wonder_binding is not None else serving_placement,
            recent_turns=[] if wonder_binding is not None else list(getattr(request, "recent_turns", None) or []),
            situation_prompt_fragment=None if wonder_binding is not None else getattr(request, "situation_prompt_fragment", None),
            reading_binding=None if wonder_binding is not None else getattr(request, "reading_binding", None),
            reading_only=False if wonder_binding is not None else getattr(request, "reading_only", False),
            wonder_binding=wonder_binding,
            working_notes_block=None if wonder_binding is not None else working_notes_block,
            map_reminder_block=None if wonder_binding is not None else map_reminder_block,
            prime_block=None if wonder_binding is not None else getattr(request, "prime_block", None),
            first_reply=None if wonder_binding is not None else getattr(request, "first_reply", None),
            earlier_lines=[] if wonder_binding is not None else list(getattr(request, "earlier_lines", None) or []),
            listener=getattr(request, "listener", None),
            at_the_door=getattr(request, "at_the_door", None),
        )

        lived_block: dict[str, Any] | None = None
        try:
            lived_block = lived_block_report(thought.grounding_capsule, prompt)
            log_lived = logger.warning if lived_block["skew"] else logger.info
            log_lived(
                "lived_block_turn corr=%s sent_gists=%s capsule_gists=%s block=%s sent_full=%s full=%s skew=%s",
                request.correlation_id, lived_block["sent_gists"], lived_block["capsule_gists"],
                str(lived_block["block_in_prompt"]).lower(), str(lived_block["sent_full"]).lower(),
                str(lived_block["full_in_prompt"]).lower(), str(lived_block["skew"]).lower(),
            )
        except Exception:  # noqa: BLE001 -- a report is never worth a failed turn
            logger.warning("lived_block_report_failed corr=%s", request.correlation_id, exc_info=True)
        # Its own try: a fault here must not cost the gist and skew report above, nor the other way round.
        try:
            own = own_pronouns_report(prompt, own_pronouns_line())
            lived_block = {**(lived_block or {}), **own}
            if own["own_pronouns"] not in ("in_prompt", "no_identity_block"):
                logger.error("own_pronouns_not_in_prompt corr=%s status=%s found=%s",
                             request.correlation_id, own["own_pronouns"], own["own_pronouns_line"])
        except Exception:  # noqa: BLE001 -- a report is never worth a failed turn
            logger.error("own_pronouns_report_failed corr=%s", request.correlation_id, exc_info=True)
        self_definition_entry_id, self_definition_hydrated_version = definition_stamp_from_capsule(
            thought.grounding_capsule
        )
        self_definition_status, self_definition_read_error = definition_read_status_from_capsule(
            thought.grounding_capsule
        )
        if self_definition_status in UNMEASURED_DEFINITION_STATUSES:
            # The reader logs the failed query and has no turn id. This names the turn (issue #5600).
            logger.warning("self_definition_read_degraded corr=%s status=%s error=%s",
                           request.correlation_id, self_definition_status, self_definition_read_error)

        try:
            boot_step = (
                {
                    "_cockpit": COCKPIT_MOTOR_BOOT_MARKER,
                    "prompt": wonder_pointer,
                    "wonder_turn_ref": wonder_pointer,
                    "prompt_char_len": len(prompt),
                }
                if wonder_pointer
                else {
                    "_cockpit": COCKPIT_MOTOR_BOOT_MARKER,
                    "prompt": prompt,
                    "prompt_char_len": len(prompt),
                }
            )
            await publish_harness_run_step(
                self.bus,
                correlation_id=request.correlation_id,
                step_index=-1,
                step=boot_step,
                channel=self.step_channel,
            )
        except Exception:
            logger.warning(
                "harness motor_boot cockpit step publish failed corr=%s",
                request.correlation_id,
                exc_info=True,
            )

        collector = HarnessGrammarCollector(
            node_name=self.node_name,
            correlation_id=request.correlation_id,
            observed_at=datetime.now(timezone.utc),
            # getattr default, not request.mode directly: HarnessRunRequestV1.mode
            # is a new, optional field (2026-09-03) -- a request built by a Hub
            # build that predates it must not crash this on a rolling deploy.
            mode=str(getattr(request, "mode", None) or "orion").strip().lower(),
        )
        collector.record_request_received()
        collector.record_plan_started(step_count=0)
        _record_recall_gate_from_debug(collector, recall_debug)

        receipts: list[GrammarReceiptV1] = []
        step_count = 0
        last_recorded_step_order = 0  # order of the last non-progress frame in the collector
        draft_text = ""
        exit_code: int | None = None
        stop_reason: str | None = None
        fcc_served_model: str | None = None
        session_continuation: dict[str, Any] | None = None
        reply_cap: dict[str, Any] = {}   # filled by the motor on a turn with its own output cap
        compliance_verdict = "completed"
        grounding_status = "grounded"
        motor_failed = False
        # Per-step verbosity (chars) and repeated-tool-failure streak (idea 2/3 of
        # docs/superpowers/specs/2026-07-23-fcc-motor-field-digester-signals-design.md).
        # Only the max streak is kept, not a growing list of every failure -- this
        # pipeline only ever sees a single end-of-run grammar flush per turn, so
        # "current streak" and "max streak" are the same observation in practice.
        step_char_sum = 0
        step_char_max = 0
        tool_failure_streak = 0
        tool_failure_streak_max = 0
        reasoning_output_tokens = 0
        context_gathering_step_count = 0
        execution_step_count = 0
        # Only updated inside the is_error loop below -- a step with zero tool_result
        # errors doesn't touch this state at all, so a streak persists across an
        # intervening clean step (e.g. fail/success/fail on the same error kind still
        # counts as a streak of 2, not reset by the successful step in between). This
        # matches "is Orion stuck repeating the same failure" better than a strict
        # consecutive-step definition would.
        _last_tool_failure_kind: str | None = None
        # Distinct from `motor_failed`: that's only True on a *fully* failed
        # turn (no partial text). This tracks the "error" event branch
        # regardless of whether a partial draft was salvaged, so a
        # timed-out/errored turn that still produced some visible text
        # doesn't get treated as clean for cross-turn continuity purposes.
        error_path_taken = False
        reading_tracker = ReadingReceiptTracker(
            getattr(request, "reading_binding", None),
            # Only a reading turn's fetched text is retained (Hub's reading pipeline);
            # chat/outreach/curiosity turns never ship page text over the bus.
            retain_text=bool(getattr(request, "reading_only", False)),
            # Epic 0b dig/self_model emission: HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED
            # (default off). Flip on after prediction's outside_web_fetch.v1 is live.
        )
        turn_findings = TurnFindings()
        cut_short_reason: str | None = None

        # Every durable run has a resume key, also on its first attempt. The motor's last frame says whether a session was
        # really resumed; a chat reply never resumes one.
        started_fresh = is_chat_reply_request(request)
        if getattr(request, "resume_key", None):
            # A resumed CLI session may already hold outside text the step stream never shows.
            outside_content.add("resume")
        outside_content.observe_prompt(prompt)
        try:
            if held_way_offers:
                # Only now does the motor start. A turn that died before this offered nothing.
                try:
                    from orion.ways.chat_start import record_held_offers
                    record_held_offers(held_way_offers)
                except Exception:  # noqa: BLE001 -- the record is fail-open
                    logger.warning("chat_start_way_offer_not_recorded corr=%s", request.correlation_id, exc_info=True)
            if sitting_offer:
                try:
                    from orion.ways.sitting import record_sitting_offer
                    record_sitting_offer(Path(os.environ.get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "wiki",
                                         turn_id=str(request.correlation_id or ""), counts=sitting_offer.counts)
                except Exception:  # noqa: BLE001 -- the record is fail-open
                    logger.warning("map_sitting_offer_not_recorded corr=%s", request.correlation_id, exc_info=True)
            async for event in self.fcc_runner(
                **({"gpu_lease": request.gpu_lease.model_dump(mode="json")}
                   if getattr(request, "gpu_lease", None) is not None else {}),
                **({"pool_state": turn_pool_state} if isinstance(turn_pool_state, dict) else {}),
                **({"resume_key": request.resume_key} if getattr(request, "resume_key", None) else {}),
                **({"no_tools": True} if fenced else {}),
                **({"no_transcript": True} if keep_nothing else {}),
                **({"task_anchor": anchor} if (wonder_binding is None and not fenced and (anchor := compose_task_anchor(
                    build_task_anchor(
                        # Her words alone: a thread she brought, or a retry's cut text, is not the request.
                        request.user_message if getattr(request, "heard_message", None) is None else request.heard_message,
                        reading_only=bool(getattr(request, "reading_only", False)),
                        utterance_origin=getattr(request, "utterance_origin", None)),
                    # A curiosity run that took a focus: the focus and its disposition instruction.
                    build_focus_anchor(getattr(request, "curiosity_focus", None)),
                ))) else {}),
                **({"reading_binding": request.reading_binding} if (wonder_binding is None and getattr(request, "reading_binding", None)) else {}),
                **({"reading_only": True} if (wonder_binding is None and getattr(request, "reading_only", False)) else {}),
                **({"wonder_binding": wonder_binding} if wonder_binding is not None else {}),
                # Only a Juniper-originated Hub chat reply. Passed only when true so
                # custom fcc_runner callables that predate it keep working.
                **({"chat_reply": True} if is_chat_reply_request(request) else {}),
                **({"turn_workflow": label} if (label := turn_workflow_label(request)) else {}),
                # Round-up turns are read-only on GitHub. Passed only when true, as above.
                **({"gh_read_only": True} if is_gh_read_only_request(request) else {}),
                **({"gh_no_merge": True} if is_gh_no_merge_request(request) else {}),
                # The day letter's larger output cap. Passed only when set, as above.
                **({"max_output_tokens": cap, "reply_cap": reply_cap} if (cap := max_output_tokens_for(request)) else {}),
                # Project-step cwd. Passed only when set, so older custom runners keep working.
                **({"workspace": fcc_workspace} if fcc_workspace else {}),
                prompt=prompt,
                correlation_id=request.correlation_id,
                fcc_model_label=request.fcc_model_label,
                timeout_sec=request.inference_timeout_sec or self.fcc_timeout_sec,
            ):
                etype = str(event.get("type") or "")
                if etype == "step":
                    step = event.get("step")
                    if not isinstance(step, dict):
                        continue
                    reading_tracker.observe(step)
                    turn_refs.observe(step)
                    outside_content.observe(step)  # every turn, not only one with a notes file: the turn record says what was seen
                    # Heartbeat frames stay in the live stream, receipts and step_count (unchanged)
                    # but are not grammar-recorded work: kept out of the collector atoms AND out
                    # of step_char_sum/max so avg_step_chars (= sum / completed atoms) keeps a
                    # numerator and denominator over the same population.
                    progress_frame = is_progress_frame(step)
                    if not progress_frame:
                        turn_findings.observe(step)
                        step_chars = measure_step_payload_chars(step)
                        step_char_sum += step_chars
                        step_char_max = max(step_char_max, step_chars)
                    for error_text in _extract_tool_result_errors(step):
                        kind = short_error_kind(error_text)
                        if kind == _last_tool_failure_kind:
                            tool_failure_streak += 1
                        else:
                            tool_failure_streak = 1
                            _last_tool_failure_kind = kind
                        tool_failure_streak_max = max(tool_failure_streak_max, tool_failure_streak)
                    # Asked at each step: "Don't keep" can be pressed while the motor runs.
                    step_pointer = wonder_pointer or (f"not_kept:{request.correlation_id}" if nothing_is_kept() else None)
                    summary = step_pointer if step_pointer else summarize_harness_step(step, index=step_count)
                    if not progress_frame:
                        last_recorded_step_order = step_count + 1
                        collector.record_step_started(order=step_count + 1, summary=summary)
                    tool_name = _extract_tool_name(step)
                    step_kind = classify_step_tool_kind(tool_name)
                    if step_kind == "context_gathering":
                        context_gathering_step_count += 1
                    elif step_kind == "execution":
                        execution_step_count += 1
                    result_tokens = extract_result_output_tokens(step)
                    if result_tokens is not None:
                        reasoning_output_tokens = max(reasoning_output_tokens, result_tokens)
                    receipt = await publish_harness_step_grammar(
                        self.bus,
                        correlation_id=request.correlation_id,
                        channel=self.grammar_channel,
                        step_index=step_count,
                        tool_name=tool_name,
                        summary=summary,
                        publish_fn=publish_grammar_fn,
                    )
                    receipts.append(receipt)
                    step_count += 1
                    if not progress_frame:
                        collector.record_step_completed(order=step_count)
                    try:
                        if step_pointer:
                            # Section 9: cockpit_turn_sighting and step bus messages carry only the pointer.
                            step_for_record = {
                                "type": tool_name or "step",
                                "wonder_turn_ref": step_pointer,
                                "summary": step_pointer,
                                "redacted": True,
                            }
                        else:
                            # Stamp summary the door/sql mirrors already look for (A2).
                            step_for_record = dict(step) if isinstance(step, dict) else {"raw": step}
                            step_for_record.setdefault("summary", summary)
                            if tool_name and "type" not in step_for_record:
                                step_for_record["type"] = tool_name
                        await publish_harness_run_step(
                            self.bus,
                            correlation_id=request.correlation_id,
                            step_index=step_count - 1,
                            step=step_for_record,
                            channel=self.step_channel,
                        )
                    except Exception:
                        logger.warning(
                            "harness run step publish failed corr=%s index=%s",
                            request.correlation_id,
                            step_count - 1,
                            exc_info=True,
                        )
                elif etype == "final":
                    draft_text = str(event.get("llm_response") or "").strip()
                    if is_context_overflow_text(draft_text):
                        draft_text = apply_context_overflow_hint(draft_text)
                    meta = event.get("metadata")
                    if isinstance(meta, dict):
                        raw_exit = meta.get("exit_code")
                        if isinstance(raw_exit, int):
                            exit_code = raw_exit
                    seen_served_model = _served_model_from_metadata(meta)
                    if seen_served_model:
                        fcc_served_model = seen_served_model
                    started_fresh = started_fresh or _started_fresh(meta)
                    seen_continuation = _session_continuation_from_metadata(meta)
                    if seen_continuation is not None:
                        session_continuation = seen_continuation
                    text_call = (
                        None if getattr(request, "reading_only", False) else text_tool_call(draft_text)
                    )
                    if text_call:
                        # The answer is a tool call that never ran (the motor already resumed once).
                        # Finalize would "repair" raw call syntax into a summary of work that never
                        # happened -- live 2026-11-03, 4bbaaf2a. Build the draft from what the turn
                        # actually recorded, marked cut short, so repair is skipped.
                        logger.warning(
                            "harness_text_tool_call_final corr=%s tool=%s steps=%s",
                            request.correlation_id,
                            text_call,
                            step_count,
                        )
                        # Treated like the error branch's cut-short path: no clean-final side effects
                        # (last-tool-fetch hint), and the last step is recorded as failed.
                        error_path_taken = True
                        turn_findings.drop_trailing_text_call()
                        cut_short_draft = build_cut_short_draft(
                            error_code=TEXT_TOOL_CALL_CODE,
                            step_count=step_count,
                            findings=turn_findings,
                        )
                        compliance_verdict = "partial"
                        grounding_status = TEXT_TOOL_CALL_CODE
                        if last_recorded_step_order > 0:
                            collector.record_step_failed(
                                order=last_recorded_step_order,
                                error_kind=short_error_kind(TEXT_TOOL_CALL_CODE),
                            )
                        if cut_short_draft:
                            draft_text = cut_short_draft
                            cut_short_reason = TEXT_TOOL_CALL_CODE
                        else:
                            # Nothing recorded to stand behind a draft: the motor failed.
                            draft_text = ""
                            compliance_verdict = "failed"
                            motor_failed = True
                elif etype == "error":
                    error_path_taken = True
                    partial = str(event.get("llm_response") or "").strip()
                    error_code = str(event.get("error_code") or "").strip()
                    error_msg = str(event.get("error") or "").strip()
                    err_meta = event.get("metadata")
                    seen_served_model = _served_model_from_metadata(err_meta)
                    if seen_served_model:
                        fcc_served_model = seen_served_model
                    started_fresh = started_fresh or _started_fresh(err_meta)
                    seen_continuation = _session_continuation_from_metadata(err_meta)
                    if seen_continuation is not None:
                        session_continuation = seen_continuation
                    # fcc_nonzero_exit carries the real exit code (negative = killed by a
                    # signal, e.g. a Hub cancel's SIGKILL); keep it instead of None.
                    if isinstance(err_meta, dict) and isinstance(err_meta.get("exit_code"), int):
                        exit_code = err_meta["exit_code"]
                    stop_reason = turn_stop_reason(
                        cancel_reason=err_meta.get("cancel_reason") if isinstance(err_meta, dict) else None,
                        error_code=error_code,
                    )
                    # Not cut short when the CLI already reported the turn complete
                    # (the process only hung on exit -- `partial` IS the answer), nor
                    # on reading-only machine turns: their consumer needs JSON and
                    # retries on a clean `turn_error:<code>`, which a findings draft
                    # would turn into a finalize parse failure.
                    result_seen = isinstance(err_meta, dict) and bool(err_meta.get("fcc_result_seen"))
                    use_cut_short = (
                        is_cut_short_code(error_code)
                        and not result_seen
                        and not getattr(request, "reading_only", False)
                    )
                    cut_short_draft = (
                        build_cut_short_draft(
                            error_code=error_code,
                            step_count=step_count,
                            findings=turn_findings,
                            last_text=partial,
                        )
                        if use_cut_short
                        else ""
                    )
                    if cut_short_draft:
                        # The motor stopped a still-working turn. Its `llm_response` is
                        # only the LAST text fragment -- on a long investigation, a
                        # lead-in like "Let me check X:". Build the draft from what the
                        # turn actually recorded instead, plainly marked as cut short.
                        draft_text = cut_short_draft
                        compliance_verdict = "partial"
                        grounding_status = error_code
                        cut_short_reason = error_code
                    elif use_cut_short:
                        # Cut short with nothing recorded: no findings to stand behind
                        # a draft, so the motor failed -- never a lone lead-in line.
                        compliance_verdict = "failed"
                        grounding_status = error_code
                        motor_failed = True
                    elif partial:
                        draft_text = apply_context_overflow_hint(partial)
                        compliance_verdict = "partial"
                        grounding_status = error_code or "partial"
                    else:
                        compliance_verdict = "failed"
                        # Prefer structured error_code (e.g. fcc_timeout) over the
                        # human message so Hub/tests can key off stable codes.
                        hinted = apply_context_overflow_hint(error_msg) if error_msg else ""
                        grounding_status = error_code or hinted or error_msg or "failed"
                        motor_failed = True
                    if last_recorded_step_order > 0:
                        # Not step_count: trailing progress frames have no started atom to
                        # link the failure to.
                        collector.record_step_failed(
                            order=last_recorded_step_order,
                            error_kind=short_error_kind(error_code or error_msg),
                        )
                    logger.warning(
                        "fcc motor error corr=%s code=%s err=%s",
                        request.correlation_id,
                        event.get("error_code"),
                        event.get("error"),
                    )
                    break
        finally:
            outside_content.observe_digs(str(request.correlation_id or ""))
            outside_seen = [r for r in outside_content.reasons() if not (r == "resume" and started_fresh)]
            second_hand_seen = outside_content.second_hand()
            could_answer = bool(
                draft_text
                and not motor_failed
                and compliance_verdict == "completed"
                # An overflow can arrive as a clean final: Orion never got to answer.
                and not is_context_overflow_text(draft_text)
            )
            sitting = "not_offered"
            if sitting_offer:
                try:
                    from orion.ways.sitting import settle_sitting_offer
                    sitting = settle_sitting_offer(
                        Path(os.environ.get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "wiki", turn_id=str(request.correlation_id or ""),
                        # A resumed attempt gets a short "you were interrupted" prompt, not the one with the offer in it.
                        # `continued` does not say this: it is also true for the second process of a fresh one.
                        could_answer=could_answer and not str((session_continuation or {}).get("reason") or "").startswith("resumed_after_"),
                    )
                except Exception:  # noqa: BLE001 -- never break turn finalization
                    sitting = "failed"
                    logger.warning("map_sitting_not_settled corr=%s", request.correlation_id, exc_info=True)
            try:
                from orion.ways.record import finalize_turn_offers, is_map_quiet, map_reminder_enabled, ways_enabled
                lane, closed = "off", 0
                if ways_enabled():
                    wiki_dir = Path(os.environ.get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "wiki"
                    lane = "read" if wiki_dir.is_dir() else "no_wiki"
                    if lane == "read":
                        closed = len(finalize_turn_offers(
                            wiki_dir, turn_id=str(request.correlation_id or ""), completed=could_answer,
                        ))
                reminder = "on" if map_reminder_enabled() else "off"
                if reminder == "on" and lane == "read" and is_map_quiet(wiki_dir):
                    reminder = "quiet"  # Orion's own `wiki map quiet`, not a switch
                # One line per turn, so "nothing to close" and "never ran" do not look the same.
                # `checked` is how many tool calls the reminder hook looked at; a kind off its list has 0.
                from orion.fcc.map_reminder_hook import take_turn_checks
                logger.info("ways_turn_end corr=%s lane=%s reminder=%s could_answer=%s closed=%s kind=%s checked=%s sitting=%s",
                            request.correlation_id, lane, reminder, str(could_answer).lower(), closed,
                            turn_workflow_label(request) or "none", take_turn_checks(str(request.correlation_id or "")), sitting)
            except Exception:  # noqa: BLE001 -- never break turn finalization
                logger.warning("ways_finalize_turn_offers_failed corr=%s", request.correlation_id, exc_info=True)
            if notes_on:
                # Success, error event, or an exception/cancel out of the loop: always harvest.
                await asyncio.shield(self._settle_working_notes(
                    correlation_id=request.correlation_id,
                    session_id=notes_session,
                    notes_file=notes_file,
                    carried_in=working_notes_block or "",
                    outside_content=outside_seen,
                    second_hand=second_hand_seen,
                ))
            # After the notes: a second cancel here must not cost them.
            await publish_last_turn_refs(self.bus, session_id=refs_session, refs=turn_refs.refs())

        reading_receipts = reading_tracker.outcomes()
        grounded_draft = enforce_reading_receipt_grounding(draft_text, reading_receipts)
        if grounded_draft != draft_text:
            logger.warning(
                "reading_receipt_grounding_applied corr=%s recommendations=%s "
                "accepted=%s unknown=%s",
                request.correlation_id,
                len(reading_receipts),
                sum(item.acceptance == "accepted" for item in reading_receipts),
                sum(item.acceptance == "unknown" for item in reading_receipts),
            )
            draft_text = grounded_draft

        # Post-hoc audit, not prevention: the fcc subprocess has already run
        # to completion by this point, so this can only flag a mismatch
        # between what the draft claims and this turn's own tool trace, not
        # stop it before generation. Computed once here (before either
        # _publish_motor_lifecycle call) so both the empty-draft and success
        # paths' grammar events pick it up via build_harness_grammar_events.
        tool_provenance_audit = detect_tool_provenance_mismatch(draft_text, receipts)
        if tool_provenance_audit:
            collector.record_tool_provenance_mismatch(mismatch=tool_provenance_audit)
            logger.warning(
                "harness_tool_provenance_mismatch corr=%s detail=%s",
                request.correlation_id,
                tool_provenance_audit,
            )

        async def _publish_motor_lifecycle(
            *, status: str, final_text_present: bool, compliance_verdict: str
        ) -> None:
            collector.record_result_assembled(
                status=status,
                final_text_present=final_text_present,
                step_count=step_count,
                grammar_receipt_count=len(receipts),
                reflection_ran=False,
                quick_lane_skipped_5b=True,
                compliance_verdict=compliance_verdict,
                step_char_sum=step_char_sum,
                step_char_max=step_char_max,
                tool_failure_streak_max=tool_failure_streak_max,
                reasoning_output_tokens=reasoning_output_tokens,
                context_gathering_step_count=context_gathering_step_count,
                execution_step_count=execution_step_count,
            )
            events = build_harness_grammar_events(collector)
            logger.info(
                "harness_motor_lifecycle_publish_begin corr=%s trace_id=%s events=%s",
                request.correlation_id,
                collector.trace_id,
                len(events),
            )
            try:
                await publish_harness_lifecycle_grammar(
                    self.bus,
                    channel=self.grammar_channel,
                    events=events,
                )
            except Exception:
                logger.warning(
                    "harness_motor_lifecycle_grammar_publish_failed corr=%s",
                    request.correlation_id,
                    exc_info=True,
                )

        if not draft_text:
            await _publish_motor_lifecycle(
                status="failed",
                final_text_present=False,
                # Same normalization as the return value below: an empty draft is
                # always a real failure even if the loop never took the "error"
                # branch (e.g. the fcc subprocess just produced nothing).
                compliance_verdict=(
                    compliance_verdict if compliance_verdict != "completed" else "failed"
                ),
            )
            logger.info(
                "harness_motor_complete corr=%s steps=%s grammar_receipts=%s verdict=%s grounding=%s draft_len=0",
                request.correlation_id,
                step_count,
                len(receipts),
                compliance_verdict if compliance_verdict != "completed" else "failed",
                grounding_status if grounding_status != "grounded" else "empty_draft",
            )
            return HarnessMotorResult(
                draft_text="",
                fcc_elapsed_sec=round(time.monotonic() - fcc_started, 3),
                grammar_receipts=receipts,
                step_count=step_count,
                exit_code=exit_code,
                stop_reason=stop_reason,
                outside_content=outside_seen,
                second_hand=second_hand_seen,
                compliance_verdict=compliance_verdict if compliance_verdict != "completed" else "failed",
                grounding_status=grounding_status if grounding_status != "grounded" else "empty_draft",
                grammar_collector=collector,
                tool_provenance_audit=tool_provenance_audit,
                step_char_sum=step_char_sum,
                step_char_max=step_char_max,
                tool_failure_streak_max=tool_failure_streak_max,
                reasoning_output_tokens=reasoning_output_tokens,
                context_gathering_step_count=context_gathering_step_count,
                execution_step_count=execution_step_count,
                fcc_served_model=fcc_served_model,
                lived_block=lived_block,
                serving_role=serving_role,
                fcc_route=fcc_route,
                fcc_backend=fcc_backend,
                reading_receipts=reading_receipts,
                source_fetches=reading_tracker.source_fetches(),
                self_definition_entry_id=self_definition_entry_id,
                self_definition_hydrated_version=self_definition_hydrated_version,
                self_definition_status=self_definition_status,
                self_definition_read_error=self_definition_read_error,
                session_continuation=session_continuation,
                reply_cap=reply_cap or None,
            )

        await _publish_motor_lifecycle(
            status="success", final_text_present=False, compliance_verdict=compliance_verdict
        )

        # Cross-turn continuity within this same session: only on a turn that
        # completed cleanly via the "final" event, not one that crashed/timed
        # out after using a fetch tool (error_path_taken) even if a partial
        # draft was salvaged -- a fetch tied to a turn the user may not have
        # fully seen isn't worth surfacing to the next one. (The `if not
        # draft_text` branch above already excludes the fully-empty-draft
        # case; error_path_taken additionally excludes the partial-draft
        # error case, which reaches this point with non-empty draft_text.)
        fetch_tool_names = fetch_shaped_tool_names(receipts) if not error_path_taken else []
        if fetch_tool_names:
            await publish_last_tool_fetch(
                self.bus,
                session_id=thought.session_id,
                correlation_id=request.correlation_id,
                tool_names=fetch_tool_names,
            )

        molecule = build_draft_molecule(
            correlation_id=request.correlation_id,
            thought=thought,
            draft_text=draft_text,
            grammar_receipts=receipts,
            coalition_snapshot=coalition,
            repair_overlay=overlay,
            tool_provenance_audit=tool_provenance_audit,
        )
        logger.info(
            "harness_motor_complete corr=%s steps=%s grammar_receipts=%s verdict=%s grounding=%s draft_len=%s",
            request.correlation_id,
            step_count,
            len(receipts),
            compliance_verdict,
            grounding_status,
            len(draft_text),
        )
        return HarnessMotorResult(
            draft_text=draft_text,
            fcc_elapsed_sec=round(time.monotonic() - fcc_started, 3),
            grammar_receipts=receipts,
            step_count=step_count,
            exit_code=exit_code,
            stop_reason=stop_reason,
            outside_content=outside_seen,
            second_hand=second_hand_seen,
            compliance_verdict=compliance_verdict,
            grounding_status=grounding_status,
            cut_short_reason=cut_short_reason,
            draft_molecule=molecule,
            grammar_collector=collector,
            tool_provenance_audit=tool_provenance_audit,
            correction_results=tuple(turn_findings.correction_results),
            focus_results=tuple(turn_findings.focus_results),
            step_char_sum=step_char_sum,
            step_char_max=step_char_max,
            tool_failure_streak_max=tool_failure_streak_max,
            reasoning_output_tokens=reasoning_output_tokens,
            context_gathering_step_count=context_gathering_step_count,
            execution_step_count=execution_step_count,
            fcc_served_model=fcc_served_model,
            lived_block=lived_block,
            serving_role=serving_role,
            fcc_route=fcc_route,
            fcc_backend=fcc_backend,
            reading_receipts=reading_receipts,
            source_fetches=reading_tracker.source_fetches(),
            self_definition_entry_id=self_definition_entry_id,
            self_definition_hydrated_version=self_definition_hydrated_version,
            self_definition_status=self_definition_status,
            self_definition_read_error=self_definition_read_error,
            session_continuation=session_continuation,
            reply_cap=reply_cap or None,
        )
