from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence

from orion.schemas.cognition.answer_contract import AnswerContract
from orion.hub.association import build_hub_association_bundle
from orion.hub.chat_route import CHAT_ROUTE_UNIFIED_TURN_HARNESS
from orion.hub.chat_turn_path import refused_for_no_gpu
from orion.hub.durable_chat_reply import ATTEMPT_RECORD_MISSING
from orion.cockpit.builders import extract_mind_quality_fields
from orion.cockpit.markers import COCKPIT_MOTOR_BOOT_MARKER, COCKPIT_WORKING_NOTES_MARKER
from orion.hub.cockpit_emit import (
    begin_cockpit_timeline,
    emit_association_hop,
    emit_mind_enrichment_hop,
    emit_motor_boot_hop,
    emit_motor_hop_from_claude_step,
    motor_boot_felt_state_read_failures,
    motor_boot_lived_summary,
    motor_boot_operational_self,
    emit_progress_hop,
    emit_situation_hop,
    emit_slice_a_finalize_hops,
    emit_stance_hops,
    publish_cockpit_frames,
    timeline_complete_frame,
)
from orion.hub import live_turns, turn_pictures
from orion.hub.turn_request import build_orion_turn_request
from orion.harness.cut_short import GOVERNOR_RESTART_CUT_CODE, GOVERNOR_RESTART_CUT_TEXT, is_cut_short_code
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.gpu_pool.placement import discovered_role, placement_from_lease
from orion.schemas.chat_turn_run import chat_turn_run_id
from orion.situational.context import build_situation_for_ctx, hub_settings_to_runtime_namespace, time_and_cabinet_text
from orion.harness.attachment_staging import (
    harness_attachment_fields,
    prune_staging,
    sweep_staging,
    stage_attachments,
    refs_to_stage,
)
from orion.harness.repair import map_repair_pressure_contract
from orion.harness.prompt_build import build_harness_prompt
from orion.harness.prefix import format_recent_turns
from orion.rest_mode.notes import SOURCE as REST_NOTE_SOURCE
from orion.schemas.harness_finalize import (
    HARNESS_RECENT_TURNS_MAX,
    HarnessAttachmentV1,
    HarnessRunRequestV1,
    HarnessRunV1,
)
from orion.prime.handback import PLAY_GUEST_SOURCE, PLAY_LINE_SOURCE
from orion.schemas.look_back_run import is_look_back_turn
from orion.common_ground.fence import (
    Fence, NobodyRunsFencedTurns, StoredIds, fence_run_request, fence_stance_request, their_lines, turn_listener)
from orion.schemas.listener import ListenerV1
from orion.common_ground.keep_nothing import quiet
from orion.schemas.carried import CARRIED_KEY, carried_block, carried_of, drop_last_message, is_carried_line, without_parts
from orion.schemas.said import SPEAKER_UNKNOWN, SaidV1, said_at_door, speaker_is_juniper
from orion.schemas.self_sense import SELF_SENSE_SESSION_ID
from orion.schemas.pre_turn_appraisal import (
    PreTurnAppraisalOptionsV1,
    PreTurnAppraisalRequestV1,
    TurnAppraisalBundleV1,
)
from orion.cognition.recall_query import cap_retrieval_query
from orion.schemas.thought import StanceReactRequestV1, ThoughtEventV1
from orion.llm.resource_lease import GPU_LEASE_ROUTE
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.substrate.appraisal.turn_window import build_turn_window
from orion.llm.routes import FCC_LLAMACPP_MODEL_PREFIX, fcc_model_for_route, turn_route_for_model_label
from orion.hub.runtime_activity import get_runtime_activity
from orion.fcc.context_budget import (
    apply_context_overflow_hint,
    is_context_overflow_text,
    max_context_tokens,
)

logger = logging.getLogger("orion.hub.turn_orchestrator")

# Per-message cap for the stance pass's copy of RECENT CONVERSATION: enough to
# follow the thread, not every word of a long reply.
STANCE_RECENT_TURN_MAX_CHARS = 400

DEFAULT_UNIFIED_TURN_FCC_MODEL_LABEL = "MODEL_SONNET"


def _voice_note_status(thought: Any) -> str | None:
    """The capsule's voice-note status (orion.personality.voice_mirror.voice_note_status), or None."""
    capsule = getattr(thought, "grounding_capsule", None)
    provenance = getattr(capsule, "provenance", None)
    if isinstance(provenance, dict) and provenance.get("voice_note"):
        return str(provenance["voice_note"])
    return None


def _motor_boot_voice_note(thought: Any, prompt: str) -> str | None:
    """The voice_note recorded on the motor_boot sighting. ``prompt_failed`` when the sighting has no
    prompt, so a turn is never credited with a note version over an empty prompt."""
    status = _voice_note_status(thought)
    if status is not None and not (prompt or "").strip():
        return "prompt_failed"
    return status


def _resolve_fcc_model_label(payload: dict[str, Any], mode_tag: str) -> str:
    """Which model this unified turn runs on, in strict precedence order.

    1. An explicit `fcc_model_label` on the payload wins, always. Hub's
       Mode=Orion always sends one (`applyOrionUnifiedPayloadFields` in
       app.js), so THIS BRANCH IS ORION MODE and its behaviour is unchanged
       by everything below -- deliberately, because Orion mode is the known-good
       reference path.
    2. Mode=Agent derives its model from the COMPUTE lane the operator picked.
       The payload has always carried that lane as `llm_route`; nothing read it.
       Confirmed live 2026-09-03: 132/132 harness turns in 7 days ran the
       `harness` lane's model no matter what COMPUTE said, because Agent mode
       sends no explicit label and fell straight through to the default below.
    3. Anything else -- Agent mode with no lane, an unrecognised lane, or a
       system-only lane that `fcc_model_for_route` refuses -- keeps today's
       default. Absent is not a guess.

    Deliberately NOT keyed on `llm_route` for every mode: COMPUTE defaults to
    `quick` (an 8B), so letting the dropdown steer Mode=Orion would silently
    demote the primary cognition lane the first time anyone loaded the page
    with a default-valued dropdown.
    """
    explicit = str(payload.get("fcc_model_label") or "").strip()
    if explicit:
        return explicit
    if mode_tag == "agent":
        lane_model = fcc_model_for_route(payload.get("llm_route"))
        if lane_model:
            return lane_model
    return DEFAULT_UNIFIED_TURN_FCC_MODEL_LABEL


EmitObservationFn = Callable[..., Any]


def recent_turns_before(
    message: str, continuity_messages: Sequence[dict[str, Any]] | None, *, max_messages: int = HARNESS_RECENT_TURNS_MAX,
) -> list[Any]:
    """The conversation before ``message``. Hub's own history ends with the message itself; a prompt that also shows
    it as "User message" must not carry it twice (live review 2026-08-20)."""
    history = drop_last_message(list(continuity_messages or []), message)
    return build_turn_window(history, max_turns=max_messages, keep_timestamps=True)


def build_stance_inputs(
    *, user_message: str, utterance_origin: str | None, turn_origin: str | None,
) -> dict[str, Any]:
    """What the stance reads beside the turn."""
    inputs: dict[str, Any] = {"user_message": user_message}
    if utterance_origin in ("juniper", "orion"):
        inputs["utterance_origin"] = utterance_origin
    if turn_origin:
        inputs["turn_origin"] = turn_origin    # car_clock / car_voice / typed; a browser turn has none
    return inputs


def add_recent_conversation(stance_inputs: dict[str, Any], recent_turns: list[Any]) -> None:
    """The stance writes the imperative and tone the motor follows, so it reads the message against the thread too.
    Without it, "That was on Sunday. Today is Monday" became "meet Juniper's Monday update" (live 2026-10-20)."""
    if recent_turns:
        stance_inputs["recent_conversation"] = format_recent_turns(
            recent_turns, now=datetime.now(timezone.utc), max_content_chars=STANCE_RECENT_TURN_MAX_CHARS)


def _attachment_meta_for_cockpit(raw_attachments: Any) -> list[dict[str, Any]]:
    """Names/types/sizes only — never binary blobs or data URLs."""
    if not isinstance(raw_attachments, list):
        return []
    out: list[dict[str, Any]] = []
    for att in raw_attachments:
        if not isinstance(att, dict):
            continue
        meta: dict[str, Any] = {}
        for key in ("filename", "name", "mime", "content_type", "media_type", "sha256"):
            val = att.get(key)
            if val is not None and val != "":
                meta[key] = val
        size = att.get("size")
        if size is None:
            raw_bytes = att.get("bytes")
            if isinstance(raw_bytes, (bytes, bytearray)):
                size = len(raw_bytes)
            elif isinstance(att.get("byte_len"), (int, float)):
                size = att.get("byte_len")
        if size is not None:
            try:
                meta["size"] = int(size)
            except (TypeError, ValueError):
                pass
        if meta:
            out.append(meta)
    return out


def _gather_role_teach_progress_lines(payload: Mapping[str, Any]) -> list[str]:
    """Build refusal + budget + FieldState queue progress for Orion-origin turns.

    Prefer prebuilt ``payload['role_teach_progress_lines']`` when present
    (tests / callers). Otherwise compose from hop notes + PeerBrief hint in
    the payload plus a fail-open FieldState score read. Each source is
    independent — never invent a Hub Redis EWMA fallback for the queue score.

    Sync on purpose (SQLAlchemy + pure formatters). Async callers must run
    this via ``asyncio.to_thread`` so Hub's event loop is not blocked — same
    contract as ``fetch_latest_outreach_provenance``.
    """
    prebuilt = payload.get("role_teach_progress_lines")
    if isinstance(prebuilt, (list, tuple)):
        cleaned = [str(x).strip() for x in prebuilt if str(x).strip()]
        if cleaned:
            return cleaned

    hop_raw = payload.get("role_teach_hop_notes") or ()
    hop_texts: list[str] = []
    if isinstance(hop_raw, (list, tuple)):
        for item in hop_raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                hop_texts.append(str(item[1]))
            else:
                hop_texts.append(str(item))

    brief = payload.get("role_teach_peer_brief") or {}
    if not isinstance(brief, Mapping):
        brief = {}
    peer_status = brief.get("status")
    peer_reason = brief.get("refusal_reason")
    next_hop_n = brief.get("next_hop_n")
    if next_hop_n is not None:
        try:
            next_hop_n = int(next_hop_n)
        except (TypeError, ValueError):
            next_hop_n = None

    queue_score: float | None = None
    queue_driver: str | None = None
    try:
        from orion.hub.queue_contention_field_read import read_latest_queue_contention

        queue_score, queue_driver = read_latest_queue_contention()
    except Exception:  # noqa: BLE001 — omit queue line only
        logger.debug("role_teach_queue_contention_read_failed", exc_info=True)

    try:
        from orion.curiosity.hire_progress import build_role_teach_progress_lines

        return build_role_teach_progress_lines(
            hop_note_texts=hop_texts,
            peer_brief_status=str(peer_status) if peer_status is not None else None,
            peer_brief_next_hop_n=next_hop_n,
            peer_brief_reason=str(peer_reason) if peer_reason else None,
            queue_score=queue_score,
            queue_driver=queue_driver,
        )
    except Exception:  # noqa: BLE001 — fail-open entire gather
        logger.debug("role_teach_progress_gather_failed", exc_info=True)
        return []


def _maybe_splice_role_teach_disclosure(
    user_message: str,
    *,
    utterance_origin: str | None,
    mind_work_shape: Mapping[str, Any] | None,
    enabled: bool,
    progress_lines: Sequence[str] = (),
) -> str:
    """Advisory Mind work-shape into the motor kickoff when Orion-origin.

    Only for ``utterance_origin == "orion"`` with a truthy work-shape or
    progress lines and the Hub flag on. Fail-open otherwise. Stance appraisal
    is untouched — callers must apply this to the motor ``user_message`` only.
    """
    if not enabled or utterance_origin != "orion":
        return user_message
    if not mind_work_shape and not progress_lines:
        return user_message
    from orion.curiosity.role_teach_disclosure import (
        format_role_teach_disclosure,
        splice_role_teach_disclosure,
    )

    lines = format_role_teach_disclosure(mind_work_shape, progress_lines=progress_lines)
    if not lines:
        return user_message
    return splice_role_teach_disclosure(user_message, lines)


def _cockpit_ingress_payload(
    *,
    user_message: str,
    session_id: str | None,
    payload: dict[str, Any],
    utterance_origin: str | None = None,
) -> dict[str, Any]:
    """Build the Soft HUD ingress bead payload from turn intake facts."""
    raw_attachments = payload.get("attachments") or []
    if not isinstance(raw_attachments, list):
        raw_attachments = []
    ingress: dict[str, Any] = {
        "user_message": user_message,
        "session_id": session_id,
        "attachment_count": len(raw_attachments),
        # emit_observation currently builds a molecule and discards the return;
        # do not invent a bus publish.
        "observation_published": False,
    }
    mode = payload.get("mode")
    if mode is not None and mode != "":
        ingress["mode"] = mode
    client_mode = payload.get("client_mode")
    if client_mode is not None and client_mode != "":
        ingress["client_mode"] = client_mode
    surface = payload.get("surface")
    if surface is not None and surface != "":
        ingress["surface"] = surface
    surface_context = payload.get("surface_context")
    if isinstance(surface_context, dict) and surface_context:
        ingress["surface_context"] = dict(surface_context)
    # Who the turn belongs to, for Prime's hand-back (orion/prime/handback.py classify_who): a line Orion says
    # to a person who plays (source retro_commentary) and a guest's chat-box turn (chat_history_source
    # retro_guest) are class ``play``, never Juniper's chat (game company patch 3, spec section 6 seam 3).
    for key in ("source", "chat_history_source"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            ingress[key] = value.strip()[:120]
    attachment_meta = _attachment_meta_for_cockpit(raw_attachments)
    if attachment_meta:
        ingress["attachments"] = attachment_meta
    # Hub's own word that the harness may pick up an old session here (orion/harness/fcc_motor.py; never for a typed reply).
    # temporal_self's name_told holds it against the harness's word: a record without its reason is then no proof.
    if payload.get("resume_key") and utterance_origin != "juniper":
        ingress["may_resume"] = True
    return ingress


class _WebSocketLike(Protocol):
    async def send_json(self, data: dict[str, Any]) -> None: ...


def _repair_pressure_contract(repair_bundle: TurnAppraisalBundleV1 | None) -> dict[str, Any] | None:
    if repair_bundle is None:
        return None
    contract = (repair_bundle.metadata_attachments or {}).get("repair_pressure_contract")
    if isinstance(contract, dict) and contract:
        return dict(contract)
    rp = repair_bundle.paradigms.get("repair_pressure")
    if rp is not None and rp.contract_delta:
        return dict(rp.contract_delta)
    return None


async def _publish_unified_turn_chat_grammar(
    *,
    bus: Any,
    correlation_id: str,
    session_id: str | None,
    user_message: str,
    repair_bundle: TurnAppraisalBundleV1 | None,
    stance_disposition: str,
    stance_disposition_reasons: list[str],
    stance_boundary_register: bool,
    settings: Any,
) -> None:
    """Orion capability: unified-turn conversational-envelope grammar trace.

    Publishes the same hub.chat: trace the classic websocket_handler chat path
    already produces (session, utterance word count, repair signal), extended
    with the Thought stance decision (proceed/defer/refuse + reasons +
    boundary register) -- a fact with no representation anywhere else in the
    substrate ladder. Fires once per turn, right after the stance decision is
    known, regardless of whether the turn goes on to the harness or stops
    here on defer/refuse. Awaited directly (matches this file's other publish
    calls, e.g. publish_chat_history/publish_chat_turn in
    _publish_unified_turn_chat_history) rather than scheduled as a background
    task -- this is a single lightweight bus publish, not a network round
    trip to an LLM, so the added latency ahead of the harness dispatch is
    negligible next to the harness call itself. Fail-open: chat must work
    whether grammar publishing is on or off, or this call fails outright.
    """
    if bus is None or not getattr(settings, "PUBLISH_HUB_CHAT_GRAMMAR", False):
        return
    try:
        from scripts.grammar_emit import build_chat_turn_grammar_events
        from scripts.grammar_publish import publish_hub_chat_grammar_trace
        from scripts.pre_turn_appraisal_wiring import repair_pressure_grammar_scalars

        from orion.substrate.appraisal.contract import is_repair_signal

        repair_pressure_level, repair_pressure_confidence = repair_pressure_grammar_scalars(
            pre_turn_bundle=repair_bundle,
            substrate_summary=None,
        )
        events = build_chat_turn_grammar_events(
            turn_id=correlation_id,
            session_id=str(session_id or "anonymous"),
            node_id=settings.NODE_NAME,
            word_count=len((user_message or "").split()),
            repair_pressure_level=repair_pressure_level,
            repair_pressure_confidence=repair_pressure_confidence,
            # Real repair pressure only (the level at which the repair
            # contract steers the reply), not "an appraisal ran" -- that
            # was true for ~96% of turns and fed nearly every chat window
            # into memory as a "repair". The sub-floor reading still
            # travels on its own atom.
            has_repair_signal=is_repair_signal(repair_pressure_level),
            # A reading exists only if the paradigm measured one. A bundle whose
            # repair_pressure failed (e.g. probe shed by heat) has no level (None):
            # no atom, rather than a 0.0 "calm" reading.
            has_repair_pressure_reading=repair_pressure_level is not None,
            stance_disposition=stance_disposition,
            stance_disposition_reasons=stance_disposition_reasons,
            stance_boundary_register=stance_boundary_register,
        )
        await publish_hub_chat_grammar_trace(
            bus,
            events,
            correlation_id=correlation_id,
            channel=settings.GRAMMAR_EVENT_CHANNEL,
            enabled=True,
        )
    except Exception:
        logger.warning("unified_turn_chat_grammar_publish_failed corr=%s", correlation_id, exc_info=True)


async def _publish_turn_timeout_grammar(
    *, bus: Any, correlation_id: str, settings: Any
) -> None:
    """Orion capability: liveness marker for a turn whose HarnessGovernorClient.run()
    call did not yield a usable result (the `run is None` case below).

    Most commonly a true harness-governor RPC timeout -- the ONE case in the
    unified-turn saga where no governor-side grammar event is ever published at all
    (HarnessGrammarCollector only flushes at the end of a run, a point a true timeout
    never reaches). `run is None` also covers a rarer reply-failed-to-decode sub-case
    where the governor's reply did arrive -- see build_turn_timeout_grammar_events'
    own docstring for the full caveat. Reuses PUBLISH_HUB_CHAT_GRAMMAR (no new env
    key, see services/orion-hub/README.md's note on this coupling) since this is still
    Hub-side grammar publishing onto the same channel. Fail-open, same shape as
    _publish_unified_turn_chat_grammar above.
    """
    if bus is None or not getattr(settings, "PUBLISH_HUB_CHAT_GRAMMAR", False):
        return
    try:
        from scripts.grammar_emit import build_turn_timeout_grammar_events
        from scripts.grammar_publish import publish_hub_chat_grammar_trace

        events = build_turn_timeout_grammar_events(
            correlation_id=correlation_id,
            node_id=settings.NODE_NAME,
        )
        await publish_hub_chat_grammar_trace(
            bus,
            events,
            correlation_id=correlation_id,
            channel=settings.GRAMMAR_EVENT_CHANNEL,
            enabled=True,
        )
    except Exception:
        logger.warning("turn_timeout_grammar_publish_failed corr=%s", correlation_id, exc_info=True)


def _thought_deferred_frame(thought: ThoughtEventV1, *, correlation_id: str) -> dict[str, Any]:
    frame: dict[str, Any] = {
        "type": "turn_deferred",
        "correlation_id": correlation_id,
        # Orion's own choice. A stance that timed out or failed has the same frame type and no disposition.
        **({} if thought.stance_failed else {"disposition": thought.disposition}),
        "reason": (
            thought.disposition_reasons[0]
            if thought.disposition_reasons
            else thought.disposition
        ),
    }
    if thought.boundary_register:
        frame["boundary_register"] = True
    return frame


_PARTIAL_DRAFT_MAX_LEN = 2000


def _status_error_text(status: str) -> str:
    """The error Hub shows for a harness grounding_status: a code's own sentence, else the status."""
    if status == GOVERNOR_RESTART_CUT_CODE:
        return GOVERNOR_RESTART_CUT_TEXT
    return _with_overflow_hint(status) or status


def _with_overflow_hint(text: str | None) -> str | None:
    if not text:
        return text
    if not is_context_overflow_text(text):
        return text
    return apply_context_overflow_hint(text, n_ctx=max_context_tokens())


# Urgent curiosity turns hand the draft to the incident report as Orion's words
# (durable-runs `FINDING_TEXT_CAP`), so their frames carry the same length.
_URGENT_PARTIAL_DRAFT_MAX_LEN = 8000
# Seconds kept between the harness's reply budget and the caller's own deadline:
# bus transit of the reply plus durable-runs' timer starting a moment before Hub's.
_REPLY_TRANSIT_SLACK_SEC = 10.0


def _held_turn_budgets(
    payload: dict[str, Any], correlation_id: str | None = None
) -> tuple[float | None, float | None]:
    """(inference_timeout_sec, reply_budget_sec) for the harness request.

    The caller (curiosity's held turns) may stamp a monotonic deadline at which it
    stops waiting. Measured here, after stance/recall, so the harness learns how long
    it really has; the motor's budget is never allowed past it. A held turn logs one
    ``held_turn_budget`` line: with the harness governor's ``reply received elapsed_sec``
    it shows how much of the finalize reserve a turn really used."""
    inference = payload.get("inference_timeout_sec")
    deadline = payload.get("harness_reply_deadline_monotonic")
    if deadline is None:
        return inference, None
    reply_budget = max(1.0, float(deadline) - time.monotonic() - _REPLY_TRANSIT_SLACK_SEC)
    if inference is not None:
        inference = min(float(inference), reply_budget)
        # Optional: keep this much of what is really left for finalize/reply, measured
        # here (after stance/recall), not when the caller stamped the request. Reading
        # turns set it; curiosity's held turns reserve up front and do not.
        reserve = float(payload.get("harness_finalize_reserve_sec") or 0.0)
        if reserve > 0 and reply_budget - reserve > 0:
            inference = min(inference, reply_budget - reserve)
    logger.info(
        "held_turn_budget corr=%s motor_sec=%s reply_budget_sec=%.1f finalize_gap_sec=%s",
        correlation_id or "-",
        "-" if inference is None else f"{float(inference):.1f}",
        reply_budget,
        "-" if inference is None else f"{reply_budget - float(inference):.1f}",
    )
    return inference, reply_budget


def _partial_draft_from_run(run: HarnessRunV1, max_len: int = _PARTIAL_DRAFT_MAX_LEN) -> str | None:
    draft = run.draft_text
    if not draft:
        return None
    if len(draft) <= max_len:
        return draft
    return draft[:max_len]


def _finalize_phase_error(run: HarnessRunV1) -> bool:
    if not run.draft_text:
        return False
    if run.finalize_ran and run.final_text:
        return False
    if run.substrate_appraisal is not None or run.reflection is not None:
        return True
    status = run.grounding_status or ""
    return "orion_response_repair" in status or "orion_voice_finalize" in status


def _harness_error_frame(
    run: HarnessRunV1, *, correlation_id: str, partial_max_len: int = _PARTIAL_DRAFT_MAX_LEN
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "type": "turn_error",
        "correlation_id": correlation_id,
        "finalize_ran": bool(run.finalize_ran),
        "model_answered": bool(run.fcc_served_model),    # chat_turn_path.refused_for_no_gpu
    }
    if run.grounding_status:
        base["error"] = _status_error_text(run.grounding_status)
        if is_context_overflow_text(run.grounding_status or ""):
            base["error_code"] = "context_overflow"
            base["context_overflow"] = True
    if run.draft_text and run.substrate_appraisal is None and not _finalize_phase_error(run):
        base["phase"] = "harness" if (run.compliance_verdict or "").strip().lower() in {
            "partial",
            "failed",
        } else "substrate_appraisal"
        partial = _partial_draft_from_run(run, partial_max_len)
        if partial:
            base["partial_draft"] = _with_overflow_hint(partial) or partial
        return base
    if _finalize_phase_error(run) or (
        run.substrate_appraisal is not None and (run.reflection is None or not run.final_text)
    ):
        base["phase"] = "finalize"
        partial = _partial_draft_from_run(run, partial_max_len)
        if partial:
            base["partial_draft"] = _with_overflow_hint(partial) or partial
        if run.grounding_status:
            base["error"] = _status_error_text(run.grounding_status)
            if is_context_overflow_text(run.grounding_status or ""):
                base["error_code"] = "context_overflow"
                base["context_overflow"] = True
        return base
    base["phase"] = "harness"
    if run.step_count:
        base["partial"] = run.step_count
    partial = _partial_draft_from_run(run, partial_max_len)
    if partial:
        base["partial_draft"] = _with_overflow_hint(partial) or partial
    if run.grounding_status:
        base["error"] = _status_error_text(run.grounding_status)
        if is_context_overflow_text(run.grounding_status or ""):
            base["error_code"] = "context_overflow"
            base["context_overflow"] = True
    return base


def reply_extras(run: HarnessRunV1 | None) -> dict[str, Any]:
    """What the final frame says about the reply beside its words, also when a saved reply is shown again."""
    interjections = list(getattr(run, "interjections", None) or [])
    if interjections:
        # Messages of hers that this reply answers too. Hub starts no turn for them (scripts/interjections.py).
        return {"interjections": [m.model_dump(mode="json") for m in interjections]}
    if getattr(getattr(run, "reflection", None), "adds_to_first_reply", None) is False:
        # The judge says that the quick ack was enough. The page shows a small note, and nothing is spoken.
        return {"adds_to_first_reply": False}
    return {}


def _success_frames(
    run: HarnessRunV1,
    *,
    correlation_id: str,
    fcc_model_label: str | None = None,
    mode_tag: str = "orion",
    retain_fetch_text: bool = False,
    prompt_felt_lane: list[str] | None = None,
    outgoing: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    if run.substrate_appraisal is not None:
        frames.append(
            {
                "type": "substrate_appraisal",
                "correlation_id": correlation_id,
                "appraisal": run.substrate_appraisal.model_dump(mode="json"),
            }
        )
    if run.reflection is not None:
        frames.append(
            {
                "type": "reflection",
                "correlation_id": correlation_id,
                "reflection": run.reflection.model_dump(mode="json"),
            }
        )
    final_text = _with_overflow_hint(run.final_text) or run.final_text
    final_frame: dict[str, Any] = {
        "type": "final",
        "correlation_id": correlation_id,
        "mode": mode_tag,
        "llm_response": final_text,
        "finalize_ran": run.finalize_ran,
        "finalize_changed": run.finalize_changed,
        "response_repair_ran": run.response_repair_ran,
        "response_repair_reason": run.response_repair_reason,
        "harness_step_count": run.step_count,
        "harness_grounding_status": run.grounding_status,
        # The FCC leg's own duration. Distinct from any wall time Hub can
        # measure itself, which necessarily includes the stance and finalize
        # legs on either side of this one.
        "harness_fcc_elapsed_sec": run.fcc_elapsed_sec,
    }
    final_frame.update(reply_extras(run))
    if outgoing is not None:
        final_frame["outgoing"] = outgoing
    if run.self_definition_entry_id:
        final_frame["self_definition_entry_id"] = run.self_definition_entry_id
    if run.self_definition_hydrated_version is not None:
        final_frame["self_definition_hydrated_version"] = run.self_definition_hydrated_version
    if run.self_definition_status:
        final_frame["self_definition_status"] = run.self_definition_status
    if run.self_definition_read_error:
        final_frame["self_definition_read_error"] = run.self_definition_read_error
    if run.source_fetches is not None:
        # Tool-trace evidence of which sources this turn actually fetched
        # (SourceFetchEvidenceV1). Absent from the frame when the governor
        # predates the field, so a consumer can tell "not reported" from
        # "reported, nothing fetched" -- world_pulse_read_pipeline.py gates
        # a Stage 1 `done` on this.
        # The fetched text rides only on a reading turn's frame, whose
        # consumer retains it (orion/world_pulse_read/fetch_text.py); a chat
        # frame never carries page text to the browser.
        final_frame["harness_source_fetches"] = [
            item.model_dump(mode="json", exclude=None if retain_fetch_text else {"content_text"})
            for item in run.source_fetches
        ]
    if fcc_model_label:
        # The identity that actually produced this response -- previously not
        # exposed on the frame at all, so callers that consume frames
        # directly instead of relying on _publish_unified_turn_chat_history's
        # own persistence (e.g. endogenous_outreach.py, which sets
        # no_write=True and does its own publish from the frame) had no
        # identity to report at all.
        #
        # NOTE this key is dual-purpose by caller intent, not by accident:
        # callers of _success_frames pass execute_unified_turn's
        # `resolved_model_label` (run.fcc_served_model when discovery fired,
        # else harness_req.fcc_model_label as fallback -- see that
        # computation above), so this value is USUALLY the real backend
        # model, not the small fixed set of ~/.fcc/.env route aliases
        # (e.g. "MODEL_SONNET") that HarnessRunRequestV1.fcc_model_label
        # itself always holds. Any new consumer reading this key off a frame
        # must not assume it is one of those aliases.
        final_frame["fcc_model_label"] = fcc_model_label
    if is_context_overflow_text(run.final_text or ""):
        final_frame["context_overflow"] = True
    if run.recall_debug is not None:
        final_frame["recall_debug"] = run.recall_debug
    if run.memory_digest:
        final_frame["memory_digest"] = run.memory_digest
    if prompt_felt_lane is not None:
        final_frame["prompt_felt_lane"] = prompt_felt_lane
    frames.append(final_frame)
    return frames


def _prompt_felt_lane(session_id: str | None, prompt: str) -> list[str] | None:
    """The felt-lane records a self-sense turn's own prompt already names, so the eval row can tell
    a looked-up name from an echo (PR #6023, Orion's review 2). None for any other turn, and when
    the prompt could not be built or the scorer could not be loaded: nobody looked. Never raises."""
    if session_id != SELF_SENSE_SESSION_ID or not prompt:
        return None
    try:
        from orion.evals.self_sense import felt_lane_records

        return list(felt_lane_records(prompt))
    except Exception:  # noqa: BLE001 -- a note on an eval row never costs the turn
        logger.warning("prompt_felt_lane_unread", exc_info=True)
        return None


async def _run_pre_turn_appraisal(
    *,
    bus: Any,
    correlation_id: str,
    session_id: str | None,
    user_message: str,
    continuity_messages: list[dict[str, Any]] | None,
    settings: Any,
    gpu_lease: GpuLeaseRefV1 | None = None,
) -> tuple[TurnAppraisalBundleV1 | None, dict[str, Any]]:
    """Run pre-turn appraisal and return (bundle, cockpit_texture).

    ``gpu_lease`` is the turn's GPU pool hold (durable/background turns). It rides the request so
    cortex-exec runs the probe on that seat, not on the small ``quick_turn`` lane (Juniper,
    2026-11-12: world-pulse work never goes to the fast or metacog lane). None for Juniper's turns.

    Texture is honest Hub-boundary detail for Soft HUD progress hops — never
    fabricated cognition. Keys: status, error, failed_paradigms, failure_reasons,
    elapsed_ms, skipped_reason. A failed paradigm (e.g. its probe shed by heat:
    failure_reasons={"repair_pressure": "shed:cabinet_hot"}) makes the status
    ``failed``: its level is unknown, never reported as ``ok``.
    """
    texture: dict[str, Any] = {
        "status": "skipped",
        "error": None,
        "failed_paradigms": [],
        "failure_reasons": {},
        "elapsed_ms": None,
        "skipped_reason": None,
    }
    if bus is None:
        texture["skipped_reason"] = "bus_unavailable"
        return None, texture
    if not getattr(settings, "ENABLE_PRE_TURN_APPRAISAL", False):
        texture["skipped_reason"] = "disabled"
        return None, texture
    from scripts.pre_turn_appraisal_client import PreTurnAppraisalClient

    # How things are between the two of them. A quarrel in a thread she brought is not one of theirs.
    theirs = [m for m in continuity_messages or [] if not is_carried_line(m)]
    turn_window = build_turn_window(theirs or [{"role": "user", "content": user_message}])
    paradigms = str(getattr(settings, "PRE_TURN_APPRAISAL_PARADIGMS", "repair_pressure"))
    timeout_ms = int(getattr(settings, "PRE_TURN_APPRAISAL_TIMEOUT_MS", 180000))
    started = asyncio.get_running_loop().time()
    try:
        bundle = await PreTurnAppraisalClient(bus).appraise(
            PreTurnAppraisalRequestV1(
                correlation_id=correlation_id,
                session_id=str(session_id or "anonymous"),
                turn_window=turn_window,
                paradigms_requested=[p.strip() for p in paradigms.split(",") if p.strip()],
                contract_before={"mode": "default"},
                options=PreTurnAppraisalOptionsV1(timeout_ms=timeout_ms),
                gpu_lease=gpu_lease,
            ),
            correlation_id=correlation_id,
        )
    except Exception as exc:  # noqa: BLE001 — appraisal must not abort the turn
        texture["status"] = "failed"
        texture["error"] = f"{type(exc).__name__}: {exc}"
        texture["elapsed_ms"] = int((asyncio.get_running_loop().time() - started) * 1000)
        logger.warning(
            "pre_turn_appraisal raised corr=%s err=%s",
            correlation_id,
            texture["error"],
            exc_info=True,
        )
        return None, texture

    texture["elapsed_ms"] = int((asyncio.get_running_loop().time() - started) * 1000)
    if bundle is None:
        # Client returns None on RPC timeout OR decode / empty payload — Hub
        # cannot honestly claim TimeoutError without a typed client reason.
        texture["status"] = "failed"
        texture["error"] = "appraisal_unavailable"
        return None, texture

    failed = list(bundle.failed_paradigms or [])
    reasons = dict(getattr(bundle, "failure_reasons", None) or {})
    texture["failed_paradigms"] = failed
    texture["failure_reasons"] = reasons
    if failed:
        texture["status"] = "failed"
        texture["error"] = "failed_paradigms=" + ",".join(
            f"{name}:{reasons[name]}" if reasons.get(name) else name for name in failed
        )
        logger.warning(
            "pre_turn_appraisal_failed corr=%s failed=%s reasons=%s",
            correlation_id,
            failed,
            reasons,
        )
    else:
        texture["status"] = "ok"

    # Unified-turn (mode="orion"/harness-governor) is a second, independent
    # caller of PreTurnAppraisalClient alongside pre_turn_appraisal_wiring's
    # websocket/HTTP "brain" path. Both must publish, or
    # orion-equilibrium-service's relational metacog gate silently never
    # sees appraisals from whichever caller skips it -- confirmed live
    # 2026-07-21: this path was the one skipping it, so every real
    # orion-mode/journal turn since deploy had a computed repair_pressure
    # result that never reached the bus.
    await _publish_appraisal(bus, correlation_id=correlation_id, bundle=bundle)
    return bundle, texture


async def _publish_appraisal(bus: Any, *, correlation_id: str, bundle: TurnAppraisalBundleV1 | None) -> None:
    from scripts.pre_turn_appraisal_wiring import _publish_repair_pressure_appraisal, build_repair_pressure_summary

    summary = build_repair_pressure_summary(bundle)
    if summary is not None:
        await _publish_repair_pressure_appraisal(bus, correlation_id=correlation_id, summary=summary)


def fetch_latest_outreach_provenance(
    session_id: str | None,
    *,
    max_age_hours: float = 12.0,
) -> dict[str, Any] | None:
    """Module-level re-export so tests can monkeypatch the DB lookup."""
    from scripts.outreach_provenance import (
        fetch_latest_outreach_provenance as _impl,
    )

    return _impl(session_id, max_age_hours=max_age_hours)


async def _situation_with_game_sitting(
    situation_prompt_fragment: str | None,
    bus: Any,
    *,
    settings: Any,
    correlation_id: str | None = None,
) -> str | None:
    """Append one line when someone is playing on the Retro service right now (game company design,
    patch 1; services/orion-hub/scripts/retro_sitting.py). The line says only what the controller's
    input shows: the game, how long, and who only when the game page was told. Not part of the cached
    situation brief: a sitting changes by the minute. Fail-open: never raise into the turn.

    Runtime evidence: the "Play:" line in the motor prompt's Situation block, and this log line.
    """
    if not bool(getattr(settings, "HUB_RETRO_SITTING_ENABLED", True)):
        return situation_prompt_fragment
    try:
        from scripts.retro_sitting import open_sitting_line

        line = await open_sitting_line(bus)
        if not line:
            return situation_prompt_fragment
        logger.info("game_sitting_line corr=%s chars=%d", correlation_id, len(line))
        block = f"Play: {line}"
        return f"{situation_prompt_fragment}\n{block}" if situation_prompt_fragment else block
    except Exception:
        logger.warning("game_sitting_inject_failed corr=%s", correlation_id, exc_info=True)
        return situation_prompt_fragment


async def _situation_with_wants(
    situation_prompt_fragment: str | None, session_id: str | None, *, settings: Any, payload: Mapping[str, Any] | None,
    utterance_origin: str | None, correlation_id: str | None = None,
) -> str | None:
    """Append the held wants that a stored link ties to this session (The way round, part 6b; services/orion-hub/scripts/way_round_lists.py).
    Only on a message Juniper sent from a Hub page: a guest, the car's microphone and Orion's own turns get none. Never raises."""
    if not bool(getattr(settings, "WAY_ROUND_SEATS_ENABLED", False)) or utterance_origin != "juniper":
        return situation_prompt_fragment
    try:
        from orion.regulation.juniper_turns import is_browser_surface_turn

        if not is_browser_surface_turn(payload):
            return situation_prompt_fragment
        from scripts.way_round_lists import chat_wants_block

        block = await chat_wants_block(session_id, correlation_id=correlation_id)
    except Exception:
        logger.warning("way_round_chat_wants_failed corr=%s", correlation_id, exc_info=True)
        return situation_prompt_fragment
    if not block:
        return situation_prompt_fragment
    logger.info("way_round_chat_wants corr=%s chars=%d", correlation_id, len(block))
    return f"{situation_prompt_fragment}\n{block}" if situation_prompt_fragment else block


async def _situation_with_outreach_provenance(
    situation_prompt_fragment: str | None,
    session_id: str | None,
    *,
    correlation_id: str | None = None,
) -> str | None:
    """Append still-relevant outreach provenance to the situation fragment.

    Fail-open: never raise into the turn. Uses DB lookup (not continuity
    messages) because unsolicited rows are excluded from rehydrate.
    Sync SQLAlchemy fetch runs via asyncio.to_thread so Hub's event loop
    is not blocked.
    """
    try:
        from scripts.outreach_provenance import (
            format_outreach_provenance_block,
            merge_situation_with_outreach_provenance,
        )

        capsule = await asyncio.to_thread(
            fetch_latest_outreach_provenance, session_id
        )
        block = format_outreach_provenance_block(capsule)
        return merge_situation_with_outreach_provenance(
            situation_prompt_fragment, block or None
        )
    except Exception:
        logger.warning(
            "outreach_provenance_inject_failed corr=%s",
            correlation_id,
            exc_info=True,
        )
        return situation_prompt_fragment


def _turn_gpu_placement(payload: dict[str, Any]) -> dict[str, Any] | None:
    """The model this turn runs on, from the GPU pool lease it carries (a durable run's hold).

    Every call under a hold runs on the hold's role, so the role is a fact about the turn; the
    model is the pool's discovered profile for that role, read from Hub's own live pool feed
    (orion:gpu_pool:state, every few seconds -- no extra RPC). Without a hold there is nothing
    turn-specific to say and the situation brief falls back to the route's default. Fail-open:
    no feed yet -> role without a model, which the brief renders as "do not name one"."""
    raw = payload.get("gpu_lease")
    if not isinstance(raw, dict):
        return None
    role = str(raw.get("role") or "").strip()
    if not role:
        return None
    state = None
    try:
        from scripts.gpu_pool_routes import feed as gpu_pool_feed

        state = gpu_pool_feed.state
    except Exception:
        state = None
    if not _pool_state_is_fresh(state):
        # The feed keeps its last snapshot when the bus drops or the pool dies; naming a model
        # from an hours-old snapshot would be the same false claim this replaces.
        state = None
    placement = placement_from_lease(role, discovered_role(state, role))
    return {"role": placement.role, "model": placement.model, "profile": placement.profile,
            "status": placement.role_status}


# The pool broadcasts state every GPU_POOL_STATE_PUBLISH_SEC (5s); a snapshot older than a few
# broadcasts means the feed is not hearing the pool.
_POOL_STATE_MAX_AGE_SEC = 30.0


def _pool_state_is_fresh(state: Any) -> bool:
    if not isinstance(state, dict):
        return False
    try:
        generated = datetime.fromisoformat(str(state.get("generated_at")).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return False
    if generated.tzinfo is None:
        generated = generated.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - generated).total_seconds() <= _POOL_STATE_MAX_AGE_SEC


def _with_staged_count(frames: list[dict[str, Any]], staged: Any) -> list[dict[str, Any]]:
    """Stamp the final frame with how many attachments the turn really staged (``staged`` None: the turn carried
    none). A caller that named its attachments in the prompt (a game line: "Attached: 4 frames") checks it, so a
    turn never stands on frames it did not carry (game company patch 3)."""
    if staged is not None:
        for frame in frames:
            if isinstance(frame, dict) and frame.get("type") == "final":
                frame["staged_attachment_count"] = len(staged)
    return frames


# The pages that draw a reply's pictures (static/js/orion-picture.js, called by app.js). A page that learns to
# draw them is added here; any other surface, and a caller that names none, cannot show one. The Embodiment panel is a
# window over the Hub page, and its turns are drawn in the same Hub thread.
_SURFACES_THAT_DRAW_PICTURES = frozenset({"hub_desktop", "hub_embodiment"})


def _reply_can_draw_a_picture(payload: dict[str, Any], turn_origin: str | None) -> bool:
    """True only for a page known to draw one, so a receipt never says "shown" where nothing was drawn. The
    car sends no page of its own and speaks the reply, so it is refused by its origin too."""
    surface = payload.get("surface_context")
    name = surface.get("surface") if isinstance(surface, dict) else None
    return isinstance(name, str) and name in _SURFACES_THAT_DRAW_PICTURES and not str(turn_origin or "").startswith("car")


def _with_shown_pictures(frames: list[dict[str, Any]], shown: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Put the pictures Orion chose to show on the final frame, where the page draws them (orion-picture.js)."""
    if shown:
        for frame in frames:
            if isinstance(frame, dict) and frame.get("type") == "final":
                frame["attachments"] = list(shown)
    return frames


_BACKGROUND: set["asyncio.Task[Any]"] = set()


def _spawn_background(work: Any) -> None:
    task = asyncio.create_task(work)
    _BACKGROUND.add(task)    # the loop itself keeps only a weak reference
    task.add_done_callback(_BACKGROUND.discard)


def _meta_with_pictures(client_meta: dict[str, Any] | None, shown: list[dict[str, str]]) -> dict[str, Any] | None:
    """A copy: the caller's dict is its own reply stamp. Every envelope of the turn gets this one, because
    orion-sql-writer keeps the last client_meta it sees, it does not merge them."""
    if not shown:
        return client_meta
    return {**(client_meta or {}), "attachments": [*((client_meta or {}).get("attachments") or []), *shown]}


def _with_withheld_mark(frames: list[dict[str, Any]], run: HarnessRunV1, *, durable: bool, retry_remains: bool) -> list[dict[str, Any]]:
    """Say on a durable chat attempt's final frame that its text is not the reply (``_durable_chat_withhold_reason``),
    so the page is never shown a text that was not saved. Live chat frames are unchanged."""
    reason = _durable_chat_withhold_reason(run, str(run.final_text or ""), retry_remains=retry_remains) if durable else None
    if reason:
        for frame in frames:
            if frame.get("type") == "final":
                frame["chat_withheld"] = reason
    return frames


def _harness_owns_model_line(payload: dict[str, Any]) -> bool:
    """A unified turn without a lease: the harness prompt already states the default of the
    route the motor actually asks for, so the situation brief's own route-default line (always
    ``ORION_SITUATION_RUNTIME_ROUTE``) would name a second route and model next to it."""
    return not isinstance(payload.get("gpu_lease"), dict)


async def _build_situation_prompt_fragment(
    *,
    session_id: str | None,
    user_message: str,
    payload: dict[str, Any],
    settings: Any,
    correlation_id: str,
    record_user_turn: bool = False,
) -> dict[str, Any]:
    """Orion capability: local time-of-day/day-phase/conversation-phase/presence
    context for the unified-turn prompt.

    Root cause of the "Orion asked how my evening was going at 12:45pm"
    report (2026-08-22): this data was already fully built by
    `orion.situational.context.build_situation_for_ctx` -- correctly, hour
    12 buckets to `midday` not `evening` -- but that builder was only ever
    called from services/orion-cortex-exec's own legacy chat-verb dispatch
    lane, a DIFFERENT chat path from the one `execute_unified_turn`
    actually serves. Fail-open by design, same contract as every other
    situation provider: any failure here degrades to no situation context
    for this turn, never an exception into turn assembly.

    Runtime evidence: `HarnessRunRequestV1.situation_prompt_fragment` on the
    request this builds, and the "Situation:" block it produces in the
    compiled harness prefix (orion/harness/prefix.py::compile_harness_prefix).

    Returns a dict for both the harness fragment and the Cockpit situation hop:
    compact_text, status (ok|empty|failed|skipped), provider_status,
    source_summary, perception_enabled, diagnostics.
    """
    empty: dict[str, Any] = {
        "compact_text": None,
        "status": "empty",
        "provider_status": {},
        "source_summary": {},
        "perception_enabled": None,
        "diagnostics": {},
    }
    try:
        situation_runtime_ns = hub_settings_to_runtime_namespace(settings)
        perception_enabled = bool(
            getattr(situation_runtime_ns, "orion_situation_perception_enabled", False)
        )
        empty["perception_enabled"] = perception_enabled
        situation_ctx: dict[str, Any] = {
            "session_id": session_id or "anonymous",
            "raw_user_text": user_message,
            # Only Juniper's own messages stamp "the user just spoke" into
            # the conversation-phase store; Orion-authored turns in her
            # session (endogenous outreach) read the phase without moving it.
            # See orion.situational.context._records_user_turn.
            "record_user_turn": bool(record_user_turn),
        }
        # Carry the browser's surface_context through so a SPOKEN turn is
        # distinguishable from a typed one. Confirmed live 2026-08-25: Hub
        # already transcribes Juniper's microphone and feeds the transcript
        # into this turn (websocket_handler's STT block runs before the
        # Orion-mode branch), and app.js already sends
        # `surface_context: {input_modality: "spoken"}` on the audio payload
        # -- but this builder never passed it on, so
        # `_build_surface_context` fell through to its "typed" default on
        # EVERY unified turn. Orion received the words and had no way to
        # know they had been said out loud rather than typed.
        surface_context = payload.get("surface_context")
        if isinstance(surface_context, dict) and surface_context:
            # build_situation_for_ctx reads this from ctx["metadata"], not
            # from the top level -- see _build_surface_context's own `md`
            # lookup in orion/situational/context.py.
            situation_ctx["metadata"] = {"surface_context": dict(surface_context)}
        presence_context = payload.get("presence_context")
        if not isinstance(presence_context, dict):
            # Fall back to the same stored per-session presence
            # (`/api/presence`'s PresenceContextStore) the classic
            # websocket_handler.py chat lane already merges in via
            # `inject_session_presence` -- confirmed live 2026-08-22 that the
            # unified-turn branch returns before that call ever runs, so a
            # presence set via `/api/presence` was silently invisible to
            # every Orion-mode turn. Best-effort: a stale/unimportable store
            # degrades to "no stored presence", not a failed turn.
            try:
                from scripts.presence_session import inject_session_presence
                import scripts.main as hub_main

                enriched = inject_session_presence(
                    payload, str(session_id or "anonymous"), getattr(hub_main, "presence_context_store", None)
                )
                presence_context = enriched.get("presence_context")
            except Exception:
                presence_context = None
        if isinstance(presence_context, dict):
            situation_ctx["presence_context"] = presence_context
        # A game line, or a guest's message on the game page: whoever plays reads the reply, so no names from the cameras.
        if payload.get("source") == PLAY_LINE_SOURCE or payload.get("chat_history_source") == PLAY_GUEST_SOURCE:
            situation_ctx["leave_names_out"] = True
        gpu_placement = _turn_gpu_placement(payload)
        if gpu_placement is not None:
            situation_ctx["gpu_placement"] = gpu_placement
        elif _harness_owns_model_line(payload):
            situation_ctx["runtime_line_owner"] = "harness"
        # This turn's wall-clock reading, persisted on the chat turn as
        # spark_meta.conversation_phase (memory episode boundary, Fix 1).
        # Filled on a cache hit too -- see _phase_stamp_from_cached_brief.
        phase_stamp: dict[str, Any] = {}
        situation_brief, situation_fragment = await build_situation_for_ctx(
            situation_ctx, situation_runtime_ns, phase_stamp_out=phase_stamp
        )
        if not situation_brief and not situation_fragment:
            return {
                **empty,
                "status": "skipped",
                "diagnostics": {"reason": "situation_disabled_or_empty"},
            }
        compact_text = (
            situation_fragment.get("compact_text") if isinstance(situation_fragment, dict) else None
        )
        text = str(compact_text) if compact_text else None
        diagnostics = {}
        provider_status: dict[str, Any] = {}
        source_summary: dict[str, Any] = {}
        if isinstance(situation_brief, dict):
            source_summary = (
                dict(situation_brief.get("source_summary") or {})
                if isinstance(situation_brief.get("source_summary"), dict)
                else {}
            )
            brief_diag = situation_brief.get("diagnostics")
            if isinstance(brief_diag, dict):
                diagnostics = dict(brief_diag)
                ps = brief_diag.get("provider_status")
                if isinstance(ps, dict):
                    provider_status = dict(ps)
        return {
            "compact_text": text,
            "status": "ok" if (text and text.strip()) else "empty",
            "provider_status": provider_status,
            "source_summary": source_summary,
            "perception_enabled": perception_enabled,
            "diagnostics": diagnostics,
            "conversation_phase": dict(phase_stamp) if phase_stamp else None,
        }
    except Exception:
        logger.warning("unified_turn_situation_context_failed corr=%s", correlation_id, exc_info=True)
        return {
            **empty,
            "status": "failed",
            "diagnostics": {"reason": "situation_build_exception"},
        }


def _thought_as_cockpit_dict(
    thought: ThoughtEventV1 | None,
    *,
    fallback_disposition: str,
    fallback_reasons: list[str] | None = None,
) -> dict[str, Any]:
    if thought is not None:
        return thought.model_dump(mode="json")
    return {
        "disposition": fallback_disposition,
        "disposition_reasons": list(fallback_reasons or []),
    }


async def _deliver_cockpit_frames(
    frames: list[dict[str, Any]],
    *,
    bus: Any,
    cockpit_sink: Callable[[list[dict[str, Any]]], Awaitable[None]] | None,
) -> None:
    """Deliver cockpit frames without aborting the chat turn."""
    try:
        if cockpit_sink is not None:
            await cockpit_sink(frames)
            return
        await publish_cockpit_frames(bus, frames)
    except Exception:
        logger.warning("cockpit frame deliver failed", exc_info=True)


PRIME_TENDING_TIMEOUT_SEC = 1.0


async def _read_prime_tending(settings: Any) -> tuple[list[Any], str | None]:
    """The Prime block's personality ``tending`` lines (orion/prime/tending.py): one GET on durable-runs
    ``/personality/frame``. (tendencies, skip reason). Fail-open and bounded: off, no URL, unreachable,
    slow, non-200 or a stale/invalid frame -> no lines, never raises."""
    if not bool(getattr(settings, "PRIME_PERSONALITY_LINE_ENABLED", False)):
        return [], "disabled"
    root = str(getattr(settings, "HUB_CURIOSITY_DURABLE_RUNS_URL", "") or "").strip().rstrip("/")
    if not root:
        return [], "no_url"
    try:
        import httpx

        from orion.prime.tending import FRAME_PATH, tendencies_from_frame

        async with httpx.AsyncClient(timeout=PRIME_TENDING_TIMEOUT_SEC) as client:
            resp = await asyncio.wait_for(client.get(f"{root}{FRAME_PATH}"), timeout=PRIME_TENDING_TIMEOUT_SEC)
        if resp.status_code != 200:
            return [], f"http_{resp.status_code}"
        tends, why = tendencies_from_frame(resp.json())
        return tends, why
    except Exception as exc:  # noqa: BLE001 -- the tending lines must never break the block
        return [], f"fetch_failed:{type(exc).__name__}"


async def _build_prime_block(bus: Any, *, settings: Any, correlation_id: str) -> Any:
    """Prime's present for this turn (orion/prime/block.py, living Prime design Part 1), or None
    when HUB_PRIME_BLOCK_ENABLED is off. Fail-open: an unreadable Prime renders a labelled absent
    block; anything unexpected here returns None and the turn goes on without it."""
    if not bool(getattr(settings, "HUB_PRIME_BLOCK_ENABLED", True)):
        return None
    try:
        from orion.prime.block import fetch_prime_block

        try:
            redis = bus.redis
        except Exception:  # noqa: BLE001 -- bus not connected: same as unreadable
            from orion.prime.block import absent_block

            block = absent_block("Hub's bus is not connected, so Prime's state could not be read")
        else:
            stale_min = float(getattr(settings, "HUB_PRIME_BLOCK_STALE_MIN", 10.0) or 10.0)

            async def _tending() -> list[Any]:
                tends, skip = await _read_prime_tending(settings)
                if skip:
                    logger.info("prime_block_tending_skipped corr=%s reason=%s", correlation_id, skip)
                return tends

            # Started first so the HTTP read runs alongside the two Redis GETs (worst case ~1 s, not ~2 s).
            tending_task = asyncio.create_task(_tending())
            block = await fetch_prime_block(redis, stale_after=timedelta(minutes=stale_min), tending=tending_task)
        logger.info("prime_block corr=%s %s", correlation_id, block.log_fields())
        return block
    except Exception:  # noqa: BLE001 -- the Prime block must never break a turn
        logger.warning("prime_block_failed corr=%s", correlation_id, exc_info=True)
        return None


def _prime_block_counts(prime_block: Any) -> dict[str, int]:
    """What the block left out, for harness_turn_trace. Empty (unknown) when Prime was not really shown."""
    if prime_block is None or getattr(prime_block, "status", None) != "ok":
        return {}
    return {"prime_block_dropped_lines": prime_block.dropped_lines,
            "prime_block_dropped_concerns": prime_block.dropped_concerns,
            "prime_block_cut_concerns": prime_block.cut_concerns}


def _log_prime_citations(prime_block: Any, final_text: Any, *, correlation_id: str) -> None:
    """Count the reply's Prime refs against the block it was shown (orion/prime/block.py
    check_prime_citations): one log line per turn, like temporal_self_day_citations. Never raises."""
    if prime_block is None:
        return
    try:
        from orion.prime.block import check_prime_citations

        # A stale or absent block showed no refs: any Prime ref in the reply then is invented, and counted.
        status = getattr(prime_block, "status", None)
        shown = prime_block.refs if status == "ok" else ()
        check = check_prime_citations(str(final_text or ""), shown)
        logger.info("prime_block_citations corr=%s block=%s %s rejected_examples=%s", correlation_id,
                    status, check.log_fields(), list(check.examples))
    except Exception:  # noqa: BLE001
        logger.warning("prime_block_citations_failed corr=%s", correlation_id, exc_info=True)


def turn_workflow_label(
    payload: dict[str, Any] | None, *, reading_only: bool = False, utterance_origin: str | None = None
) -> str | None:
    """What kind of turn this is, for harness_turn_trace.workflow (#3255).

    "chat" when Juniper typed it, checked first: a chat turn's payload is the client's own frame,
    so a ``source`` key in it is not Hub's label. Else the caller's own ``source`` tag when it set
    one (every curiosity, outreach, consult and day-letter turn does), else "reading" for a reading
    turn. None when nothing says (a relayed external-room turn, for one): unknown stays unknown
    rather than being guessed.
    """
    if utterance_origin == "juniper":
        return "chat"
    source = str((payload or {}).get("source") or "").strip()
    if source:
        return source[:120]
    if reading_only:
        return "reading"
    return None


async def dispatch_unified_harness_run(
    harness_bus: Any,
    harness_req: HarnessRunRequestV1,
    *,
    correlation_id: str,
    liveness_check: Any,
    utterance_origin: str | None = None,
    turn_source: str | None = None,
) -> HarnessRunV1 | None:
    """One span around the governor RPC for every unified turn that reaches it.

    That includes a typed chat, the car clock, endogenous outreach, reading,
    and curiosity. ``utterance_origin`` and ``turn_source`` stay on the span
    so a turn nobody sent is not labeled as one. Other callers of the client
    do not use this.
    """
    from orion.observability.turn_span import chat_turn_span
    from scripts.harness_governor_client import HarnessGovernorClient

    with chat_turn_span(
        correlation_id=correlation_id,
        utterance_origin=utterance_origin,
        turn_source=turn_source,
    ) as (otel_trace_id, otel_span_id):
        return await HarnessGovernorClient(harness_bus).run(
            harness_req,
            correlation_id=correlation_id,
            liveness_check=liveness_check,
            otel_trace_id=otel_trace_id,
            otel_span_id=otel_span_id,
        )


class _AnotherListener(Exception):
    """The message says that somebody else is speaking, and the turn was already started for one person. It starts again from nothing."""


def _said_in(fenced_for: ListenerV1 | None, *, at_the_door: Any, said: SaidV1 | None, source: str | None, turn_origin: str | None,
             client_meta: Mapping[str, Any] | None) -> SaidV1 | None:
    """The Said fields of the turn's rows, from the decision that fenced it. None: Juniper's turn, and the row says what it always did.
    A fenced turn whose door names no speaker is somebody's: never Juniper's by default."""
    if at_the_door is not None:
        return at_the_door.said
    if fenced_for is None or said is not None:
        return said
    door = said_at_door(source=source, prompt="said", turn_origin=turn_origin, client_meta=client_meta)
    return door if not speaker_is_juniper(door.speaker) else SaidV1(speaker=SPEAKER_UNKNOWN, speaker_basis="none", door=door.door)


async def _their_recent_lines(listener: ListenerV1, correlation_id: str, stored_ids: StoredIds | None,
                              only_session: str | None = None) -> list[Any]:
    """What the one known person listening said to Orion before, in any session. A read that fails gives no lines, and says so.
    ``only_session``: at the car a name is only a name, and the next drive's person with that name may be somebody else."""
    if listener.kind != "someone":
        return []
    from scripts.chat_history_rehydrate import fetch_exchange_rows

    person = listener.people[0]
    try:
        rows = await asyncio.to_thread(
            fetch_exchange_rows, [person, *(stored_ids(person) if stored_ids else ())],
            max_turns=HARNESS_RECENT_TURNS_MAX // 2, exclude_correlation_id=correlation_id, only_session=only_session or "")
    except Exception:  # noqa: BLE001
        logger.warning("their_exchanges_unread corr=%s", correlation_id, exc_info=True)
        return []
    return their_lines(rows, listener, stored_ids=stored_ids, limit=HARNESS_RECENT_TURNS_MAX)


async def _execute_unified_turn_body(
    *,
    bus: Any,
    correlation_id: str,
    session_id: str | None,
    user_message: str,
    payload: dict[str, Any] | None = None,
    continuity_messages: list[dict[str, Any]] | None = None,
    emit_observation_fn: EmitObservationFn | None = None,
    settings: Any | None = None,
    harness_rpc_bus: Any | None = None,
    harness_step_relay: Any | None = None,
    harness_step_queue: asyncio.Queue | None = None,
    cockpit_sink: Callable[[list[dict[str, Any]]], Awaitable[None]] | None = None,
    cockpit_run_holder: dict[str, Any] | None = None,
    reading_context: str | None = None,
    reading_parent_run_id: str | None = None,
    reading_only: bool = False,
    utterance_origin: str | None = None,
    mind_appraisal_text: str | None = None,
    client_meta: dict[str, Any] | None = None,
    urgent: bool = False,
    retrieval_query: str | None = None,
    workspace: str | None = None,
    draft_preview: bool = False,
    stance_view_message: str | None = None,
    turn_origin: str | None = None,
    picture_origin_trusted: bool = False,
    persist_correlation_id: str | None = None,
    stored_user_message: str | None = None,
    chat_retry_remains: bool = False,
    persist_attempt: int | None = None,
    user_sent_at: str | None = None,
    listener: ListenerV1 | None = None,
    door: str | None = None,
    stored_ids: StoredIds | None = None,
    at_the_door: Any = None,
    said: SaidV1 | None = None,
    reply_gate: Callable[[str], Awaitable[dict[str, str]]] | None = None,
    again: bool = False,
) -> list[dict[str, Any]]:
    """Orion capability: unified Hub chat turn.

    ``at_the_door``: the car's own decision about this message (services/orion-hub/scripts/car_door.py CarTurn), in place of ``listener``.
    The stance may find that the person said who they are; then this object says who hears the reply from there on. ``said``: who spoke
    and how we know, from a door that knows it.

    ``listener``: who hears the reply (orion/schemas/listener.py decide_listener). With HUB_LISTENER_FENCE_ENABLED, a turn anybody but
    Juniper hears loads only what orion/common_ground/producers.py lists for them, and has no tools. A caller that gives none, and
    is neither Juniper's (``utterance_origin="juniper"``) nor Orion's own, is taken as ``unknown``. ``door``: names a door of
    ``FULL_CONTEXT_DOORS``, which is never fenced. ``stored_ids``: every id a person's rows may be stored under.

    Owns the Hub-side saga: surface observation, optional pre-turn appraisal,
    association-bundle construction, the Thought stance RPC, defer/refuse
    admission, the HarnessRunRequestV1 handoff to the harness governor over
    bus RPC (with step-relay liveness), and the final WebSocket frames. It
    delegates the FCC motor and finalize chain to the governor; the returned
    frames never include draft_text.

    Runtime evidence: correlation_id-linked harness steps, turn_deferred /
    turn_error / success frames, HarnessRunV1 from the governor, and
    unified-turn chat envelopes. Start here when an Orion-mode turn never
    reached the governor (harness_rpc_timeout) or a finalized result was not
    handed back or persisted.

    `urgent=True` is an operator-assigned run (a typed `CuriosityUrgentSeedV1`
    on the turn request, never inferred from message text): a stance defer is
    overridden to proceed with an `urgent_override:defer` reason, and an
    unavailable stance is a `turn_error` (the run fails), never a deferral. A
    refuse is Orion's no and ends an urgent turn like any other (Juniper,
    2026-12-26).

    `retrieval_query` is what recall should search for on this turn (a
    self-initiated turn's standing question, a reading's source and claim).
    None keeps today's behavior: recall condenses the turn text itself. It
    rides StanceReactRequestV1.retrieval_query to cortex-exec's recall calls.

    `stance_view_message` is the task as the stance pass should read it, when
    that differs from what the motor gets. A reading turn passes its prompt
    with the reader's JSON output contract cut out
    (orion/world_pulse_read/reader_contract.py): with both contracts in view
    the stance model wrote the reader's keys instead of its own. The motor
    still gets `user_message` in full. None keeps today's behavior.

    `draft_preview=True` (interactive chat only, via run_unified_turn) asks the
    governor to publish the draft before the finalize judge (spec L8). The
    draft reaches the client through the step relay; this function's returned
    frames still carry only the final text, which is all that is persisted.

    ``user_sent_at`` (ISO, UTC): when the message reached Hub. It becomes the saved
    user row's time; the reply row keeps the time the reply ended (issue #5797).
    None means the start of this call.

    ``reply_gate``: for a reply that leaves the house. It gets the final text before anything is stored and answers
    ``{verdict: post|hold|no_reply, text, reason}``, which rides on the last frame as ``outgoing``. What it let out is
    the reply from then on. A reply it did not let out is not stored as said, and its text is in no frame.
    """
    if user_sent_at is None:
        user_sent_at = datetime.now(timezone.utc).isoformat()
        if utterance_origin == "juniper":
            logger.warning("unified_turn_send_time_missing corr=%s: her row gets the turn's start (issue #5797)", correlation_id)
    from scripts.settings import settings as hub_settings

    cfg = settings or hub_settings
    payload = dict(payload or {})
    if at_the_door is not None:
        at_the_door.refresh()
        listener = at_the_door.listener
        utterance_origin = None if at_the_door.fenced or at_the_door.own_line else "juniper"
        bus = quiet(bus, when=at_the_door.not_kept)

    def not_kept() -> bool:
        """The panel's "Don't keep what is said", asked again before each thing that stores: it can be pressed while the turn runs."""
        off = at_the_door is not None and at_the_door.not_kept()
        if off:
            payload["no_write"] = True
        return off

    fenced_for = turn_listener(listener, utterance_origin=utterance_origin, door=door,
                               fence_on=getattr(cfg, "HUB_LISTENER_FENCE_ENABLED", False) is True)
    fence: Fence | None = None
    if fenced_for is not None:
        fence = Fence(fenced_for, "hub", correlation_id)
        continuity_messages = fence.keep("hub:continuity_messages", continuity_messages)
        mind_appraisal_text = fence.keep("hub:mind_appraisal_text", mind_appraisal_text)
        stance_view_message = fence.keep("hub:stance_view_message", stance_view_message)
        retrieval_query = fence.keep("hub:retrieval_query", retrieval_query)
        reading_context = fence.keep("hub:reading_context", reading_context)
        workspace = fence.keep("hub:workspace", workspace)
        # Not read at all, so there is nothing to drop: these are named so the log says what this turn went without.
        for slot in ("hub:pre_turn_appraisal", "hub:situation", "hub:prime", "hub:outreach_provenance", "hub:game_sitting"):
            fence.drop(slot)

    # Resolved once, here, rather than at the two places that used to each
    # compute it independently (the stance_react RPC below, and
    # HarnessRunRequestV1's fcc_model_label further down) -- see
    # is_agent_route_model_label's own docstring for the exact live
    # divergence (2026-09-03) a second independently-computed "is this turn
    # on the agent lane" copy already caused once before. mode_tag used to
    # be computed just above HarnessRunRequestV1 instead; moved up because
    # both it and resolved_fcc_model_label only depend on `payload`, which is
    # already final by this point.
    mode_tag = str(payload.get("mode") or "orion").strip().lower()
    resolved_fcc_model_label = _resolve_fcc_model_label(payload, mode_tag)
    if payload.get("gpu_lease") is not None:
        # Every call of a held turn attaches to the hold's role; name the hold's
        # work-class route once here so no caller's chat label can send a chat-class attach.
        resolved_fcc_model_label = f"{FCC_LLAMACPP_MODEL_PREFIX}{GPU_LEASE_ROUTE}"

    # What Juniper said. On a durable chat retry of a cut-short reply, ``user_message`` also carries the retry note
    # and Orion's own cut text: that must never be read as her words (her tone, her word count).
    heard_message = user_message if stored_user_message is None else stored_user_message
    # Other people's words she brought with it (orion/schemas/carried.py). Orion reads them beside her message, never as it.
    brought_words = carried_block(carried_of(client_meta))
    if fence and not (brought_words := fence.keep("stance_inputs:words_juniper_brought", brought_words, "")) and client_meta:
        # Nor does the row of a turn that somebody else hears say that Juniper brought them.
        client_meta = {k: v for k, v in client_meta.items() if k != CARRIED_KEY}
    # A durable chat message can take several attempts. It is heard once (issue #5669).
    from orion.hub.chat_turn_idempotency import (
        EFFECT_HEARD_TRACE, EFFECT_HEARD_TURN, FACT_CONVERSATION_PHASE,
        FACT_FIRST_REPLY, FACT_SHOWN_PICTURES, chat_turn_effect_done, chat_turn_fact, claim_chat_turn_effect,
        keep_chat_turn_fact, shown_pictures_of,
    )

    heard_before = bool(persist_correlation_id) and await chat_turn_effect_done(
        bus, effect=EFFECT_HEARD_TURN, chat_correlation_id=persist_correlation_id)
    if heard_before:
        logger.info("chat_message_already_heard corr=%s attempt_corr=%s", persist_correlation_id, correlation_id)
    elif not_kept():
        pass
    elif emit_observation_fn is not None:
        try:
            emit_observation_fn(surface_text=heard_message, source_id=session_id or "anonymous")
        except Exception:
            logger.debug("emit_observation hook failed corr=%s", correlation_id, exc_info=True)
    else:
        try:
            from orion.mind.substrate_emit import emit_observation

            emit_observation(surface_text=heard_message, source_id=session_id or "anonymous")
        except Exception:
            logger.debug("emit_observation failed corr=%s", correlation_id, exc_info=True)

    # The page's surface on the first line, and the turn's trace, are read as "Juniper spoke" (orion/regulation/juniper_turns.py, the
    # chat reducer). Neither is written for somebody else's words.
    hers = fence is None or utterance_origin == "juniper"
    await _deliver_cockpit_frames(
        begin_cockpit_timeline(
            correlation_id,
            ingress={
                **_cockpit_ingress_payload(user_message=heard_message, session_id=session_id,
                                           payload=payload if hers else {k: v for k, v in payload.items() if k != "surface_context"},
                                           utterance_origin=utterance_origin),
                # An attempt has its own id and starts later than she sent: the act resolver counts messages, not attempts.
                **({"chat_correlation_id": persist_correlation_id, "sent_at": user_sent_at}
                   if persist_correlation_id else {}),
            },
            again=again,
        ),
        bus=bus,
        cockpit_sink=cockpit_sink,
    )

    await _deliver_cockpit_frames(
        [
            emit_progress_hop(
                correlation_id,
                stage="pre_turn_appraisal",
                status="started",
                visor_line="appraisal · started",
                summary={"phase": "started"},
                raw={"phase": "started"},
            )
        ],
        bus=bus,
        cockpit_sink=cockpit_sink,
    )
    # The durable run's GPU pool hold ref rides the whole turn (pre-turn check + stance + harness).
    turn_gpu_lease = (
        GpuLeaseRefV1.model_validate(payload["gpu_lease"])
        if payload.get("gpu_lease") is not None
        else None
    )
    repair_bundle, appraisal_texture = (None, {"status": "skipped", "skipped_reason": "listener_fence"}) if fence else await _run_pre_turn_appraisal(
        bus=bus,
        correlation_id=correlation_id,
        session_id=session_id,
        user_message=heard_message,
        continuity_messages=continuity_messages,
        settings=cfg,
        gpu_lease=turn_gpu_lease,
    )
    appraisal_status = str(appraisal_texture.get("status") or "skipped")
    appraisal_error = appraisal_texture.get("error")
    if appraisal_status == "failed":
        err_label = str(appraisal_error or "failed")
        appraisal_visor = f"appraisal · FAILED {err_label}"
    elif appraisal_status == "skipped":
        reason = appraisal_texture.get("skipped_reason") or "skipped"
        appraisal_visor = f"appraisal · skipped ({reason})"
    else:
        appraisal_visor = "appraisal · ok"
    await _deliver_cockpit_frames(
        [
            emit_progress_hop(
                correlation_id,
                stage="pre_turn_appraisal",
                status=appraisal_status,  # type: ignore[arg-type]
                visor_line=appraisal_visor[:512],
                summary={
                    "phase": "done",
                    "status": appraisal_status,
                    "failed_paradigms": list(appraisal_texture.get("failed_paradigms") or []),
                    "failure_reasons": dict(appraisal_texture.get("failure_reasons") or {}),
                    "elapsed_ms": appraisal_texture.get("elapsed_ms"),
                    "error": appraisal_error,
                    "skipped_reason": appraisal_texture.get("skipped_reason"),
                },
                raw={
                    "phase": "done",
                    **dict(appraisal_texture),
                    "bundle": (
                        repair_bundle.model_dump(mode="json")
                        if repair_bundle is not None and hasattr(repair_bundle, "model_dump")
                        else None
                    ),
                },
            )
        ],
        bus=bus,
        cockpit_sink=cockpit_sink,
    )
    build_orion_turn_request(
        correlation_id=correlation_id,
        session_id=session_id,
        user_message=user_message,
        repair_bundle=repair_bundle,
    )
    association = build_hub_association_bundle(
        correlation_id=correlation_id,
        repair_bundle=repair_bundle,
    )
    association_dump = (
        association.model_dump(mode="json")
        if hasattr(association, "model_dump")
        else dict(association or {})
    )
    await _deliver_cockpit_frames(
        [emit_association_hop(correlation_id, association_dump)],
        bus=bus,
        cockpit_sink=cockpit_sink,
    )

    if bus is None:
        return [
            {
                "type": "turn_error",
                "phase": "config",
                "correlation_id": correlation_id,
                "error": "bus_unavailable",
            }
        ]

    from scripts.thought_client import ThoughtClient

    # Reuses build_turn_window (already the appraisal call above's normalizer)
    # rather than passing continuity_messages through raw -- caps to the last
    # HARNESS_RECENT_TURNS_MAX messages regardless of what the caller already
    # capped, so HarnessRunRequestV1.recent_turns's own bound holds even if a
    # future caller forgets to cap. No synthetic single-message fallback here
    # (unlike _run_pre_turn_appraisal's turn_window above): an empty
    # continuity_messages should render as a genuinely empty recent_turns, not
    # a fabricated one-line "history".
    #
    # Real callers (services/orion-hub/scripts/api_routes.py's build_continuity_
    # messages(history=user_messages, ...) and websocket_handler.py's history
    # list) both include THIS turn's own message as the trailing entry --
    # confirmed live review 2026-08-20: without stripping it here, recent_turns'
    # last item duplicates user_message, so compile_harness_prefix would render
    # the current question twice (once under RECENT CONVERSATION, once as
    # "User message: ..."). _run_pre_turn_appraisal's turn_window above is left
    # alone -- that RPC may legitimately want the current message included.
    recent_turns = (await _their_recent_lines(fenced_for, persist_correlation_id or correlation_id, stored_ids,
                                              session_id if at_the_door is not None else None) if fence
                    else recent_turns_before(heard_message, continuity_messages))
    if any(is_carried_line(t) for t in recent_turns):
        # A governor put back to an older version refuses the whole turn over such a line. Rare, so it is asked only here.
        from scripts.carried_words import governor_reads_them

        if not await governor_reads_them(cfg):
            logger.error("carried_words_left_out corr=%s: orion-harness-governor does not say it can read them", correlation_id)
            recent_turns = without_parts(recent_turns)

    appraisal = (mind_appraisal_text or "").strip()
    # stance_inputs["harness_user_message"] below also takes the stance view:
    # every stance_inputs key is rendered into the stance prompt, and the full
    # message is exactly what a stance view leaves out.
    stance_view = (stance_view_message or stored_user_message or "").strip()    # a chat retry: judge her message
    stance_user_message = appraisal or stance_view or user_message
    # Every stance_inputs key is rendered into the stance prompt (services/orion-thought "stance_react.j2 renders every
    # stance_inputs key"), so a clock line reaches stance as Orion's own speaking, not as her request.
    stance_inputs = build_stance_inputs(
        user_message=stance_user_message, utterance_origin=utterance_origin, turn_origin=turn_origin)
    if appraisal:
        # The task the motor gets, as the stance may read it (the stance view when one
        # was given). stance_inputs["user_message"] must match
        # StanceReactRequestV1.user_message (Mind snapshot user_text).
        stance_inputs["harness_user_message"] = stance_view or user_message
    add_recent_conversation(stance_inputs, recent_turns)
    if brought_words:
        stance_inputs["words_juniper_brought"] = brought_words
    # Not copied into stance_inputs: stance_react.j2 renders every stance_inputs
    # key into the stance LLM prompt as "additional context". This is recall's
    # search text, not something stance should read (PR #2423 review).
    stance_retrieval_query = cap_retrieval_query(retrieval_query)
    stance_req = StanceReactRequestV1(
        correlation_id=correlation_id,
        session_id=session_id,
        user_message=stance_user_message,
        association=association,
        repair_bundle=repair_bundle,
        stance_inputs=stance_inputs,
        # Admission owns the lane for the whole turn. Without a hold, preserve
        # the resolved motor preference: the agent or deep thinker route, or Exec's chat default.
        llm_route=(
            GPU_LEASE_ROUTE if turn_gpu_lease is not None
            else turn_route_for_model_label(resolved_fcc_model_label)
        ),
        gpu_lease=turn_gpu_lease,
        # endogenous_outreach.py (OUTREACH_TAG="endogenous_outreach") already runs
        # its OWN agent-lane-then-chat-lane fallback around this whole call (PR
        # #2163) -- it re-invokes execute_unified_turn a second time on a fresh
        # correlation_id, which means a second stance_react from scratch. Letting
        # orion-thought's own fallback (services/orion-thought/app/bus_listener.py's
        # execute_stance_react_with_lane_fallback) ALSO retry here would let one
        # outreach tick spend up to 4 stance attempts instead of 2. Every other
        # agent-preferring caller (autonomous reading, curiosity) has no
        # caller-side fallback and needs orion-thought's.
        caller_handles_lane_fallback=payload.get("source") == "endogenous_outreach",
        retrieval_query=stance_retrieval_query,
        # Integration patch 7d: the stance's arc cites are filed under this turn's organ.
        turn_workflow=turn_workflow_label(payload, reading_only=reading_only, utterance_origin=utterance_origin),
        # Only an explicit False turns it off (a session round-up, set by Hub's _generate, issue #4131).
        background_metacog=payload.get("background_metacog", True) is not False and not not_kept(),
        asks_who_speaks=at_the_door is not None and not at_the_door.own_line,
        keep_nothing=not_kept(),
    )
    if fence:
        stance_req = fence_stance_request(stance_req, fenced_for, gate="hub_stance_request")
    await _deliver_cockpit_frames(
        [
            emit_progress_hop(
                correlation_id,
                stage="thought_rpc",
                status="started",
                visor_line="thought_rpc · started",
                summary={"phase": "started"},
                raw={"phase": "started"},
            )
        ],
        bus=bus,
        cockpit_sink=cockpit_sink,
    )
    thought_started = asyncio.get_running_loop().time()
    react_result = await ThoughtClient(bus).react(stance_req, correlation_id=correlation_id)
    thought_elapsed_ms = int((asyncio.get_running_loop().time() - thought_started) * 1000)
    thought = react_result.thought
    if fence and thought is not None and not thought.stance_failed and thought.listener_applied != fenced_for.kind:
        # An orion-thought from before the fence: it wrote this from everything it knows of Juniper.
        logger.error("listener_fence_not_applied corr=%s service=orion-thought listener=%s", correlation_id, fenced_for.kind)
        return [{"type": "turn_error", "phase": "stance", "correlation_id": correlation_id, "finalize_ran": False,
                 "error": "listener_fence_not_applied"}]
    if at_the_door is not None and thought is not None:
        claim, before = thought.spoken_name, at_the_door.listener
        thought = thought.model_copy(update={"spoken_name": None})
        if await at_the_door.heard(claim, heard_message):
            if before.kind != "unknown":
                raise _AnotherListener    # what was read for the one before is in this stance
            fenced_for = at_the_door.listener
            fence = fence.moved_to(fenced_for)
            recent_turns = await _their_recent_lines(fenced_for, persist_correlation_id or correlation_id, stored_ids, session_id)
    thought_dump = _thought_as_cockpit_dict(
        thought,
        fallback_disposition=react_result.failure_reason or "stance_timeout",
        fallback_reasons=[react_result.failure_reason] if react_result.failure_reason else [],
    )
    if thought is None:
        thought_visor = f"thought_rpc · FAILED {react_result.failure_reason or 'failed'}"
        thought_status = "failed"
    else:
        thought_visor = f"thought_rpc · ok · {thought_elapsed_ms}ms"
        thought_status = "ok"
    thought_raw: dict[str, Any] = {
        "phase": "done",
        "elapsed_ms": thought_elapsed_ms,
        "failure_reason": react_result.failure_reason,
        "mind_details_unavailable": True,
    }
    # ThoughtEventV1 currently carries no Mind quality fields; scan anyway so
    # a future mirror lands here without inventing details Hub never saw.
    mind_fields = extract_mind_quality_fields(thought_dump if thought is not None else None)
    if mind_fields is not None:
        thought_raw["mind_details_unavailable"] = False
        thought_raw["mind"] = mind_fields
    await _deliver_cockpit_frames(
        [
            emit_progress_hop(
                correlation_id,
                stage="thought_rpc",
                status=thought_status,  # type: ignore[arg-type]
                visor_line=thought_visor[:512],
                summary={
                    "phase": "done",
                    "elapsed_ms": thought_elapsed_ms,
                    "failure_reason": react_result.failure_reason,
                    "mind_details_unavailable": thought_raw["mind_details_unavailable"],
                },
                raw=thought_raw,
            )
        ],
        bus=bus,
        cockpit_sink=cockpit_sink,
    )

    async def _record_heard_trace(*, disposition: str, reasons: list[str], boundary_register: bool) -> None:
        """This message's one ``hub.chat`` trace. Published before it is marked, so a killed Hub sends it again; the
        event ids come from the message id, so the second copy is the same rows."""
        if not hers:
            return
        if persist_correlation_id and await chat_turn_effect_done(
                bus, effect=EFFECT_HEARD_TRACE, chat_correlation_id=persist_correlation_id):
            return
        await _publish_unified_turn_chat_grammar(
            bus=bus,
            correlation_id=persist_correlation_id or correlation_id,
            session_id=session_id,
            user_message=heard_message,
            repair_bundle=repair_bundle,
            stance_disposition=disposition,
            stance_disposition_reasons=reasons,
            stance_boundary_register=boundary_register,
            settings=cfg,
        )
        if persist_correlation_id:
            await claim_chat_turn_effect(bus, effect=EFFECT_HEARD_TRACE, chat_correlation_id=persist_correlation_id)

    async def _emit_stance_cockpit(
        thought_obj: ThoughtEventV1 | None,
        *,
        disposition: str,
        reasons: list[str],
        close: bool = False,
    ) -> None:
        payload_thought = _thought_as_cockpit_dict(
            thought_obj,
            fallback_disposition=disposition,
            fallback_reasons=reasons,
        )
        await _deliver_cockpit_frames(
            [emit_mind_enrichment_hop(correlation_id, payload_thought if thought_obj is not None else None)],
            bus=bus,
            cockpit_sink=cockpit_sink,
        )
        await _deliver_cockpit_frames(
            emit_stance_hops(
                correlation_id,
                payload_thought,
                stance_inputs={
                    "user_message": user_message,
                    "session_id": session_id,
                    "llm_profile": getattr(stance_req, "llm_profile", "brain"),
                    "stance_inputs": dict(stance_req.stance_inputs or {}),
                },
            ),
            bus=bus,
            cockpit_sink=cockpit_sink,
        )
        if close and cockpit_sink is None:
            await publish_cockpit_frames(bus, [timeline_complete_frame(correlation_id)])

    if thought is None:
        timeout_reason = react_result.failure_reason or "stance_react_timeout"
        # An attempt that comes after this one has a stance of its own to record.
        if not (persist_correlation_id and (chat_retry_remains or refused_for_no_gpu(timeout_reason))):
            await _record_heard_trace(disposition="stance_timeout", reasons=[timeout_reason], boundary_register=False)
        await _emit_stance_cockpit(
            None,
            disposition="stance_timeout",
            reasons=[timeout_reason],
            close=True,
        )
        if urgent:
            return [
                {
                    "type": "turn_error",
                    "phase": "stance",
                    "correlation_id": correlation_id,
                    "finalize_ran": False,
                    "error": "urgent_stance_unavailable",
                    "stance_failure_reason": timeout_reason,
                }
            ]
        return [
            {
                "type": "turn_deferred",
                "correlation_id": correlation_id,
                "reason": timeout_reason,
            }
        ]
    if urgent and thought.disposition == "defer":    # never a refuse: that is Orion's no
        logger.info("urgent_stance_override correlation_id=%s original=defer", correlation_id)
        thought = thought.model_copy(
            update={
                "disposition": "proceed",
                "disposition_reasons": [*thought.disposition_reasons, "urgent_override:defer"],
            }
        )
    if thought.disposition in ("defer", "refuse"):
        if not (thought.stance_failed and persist_correlation_id and (    # as for a timed-out stance
                chat_retry_remains or refused_for_no_gpu(next(iter(thought.disposition_reasons), None)))):
            await _record_heard_trace(disposition=thought.disposition, reasons=thought.disposition_reasons,
                                      boundary_register=bool(thought.boundary_register))
        await _emit_stance_cockpit(
            thought,
            disposition=thought.disposition,
            reasons=list(thought.disposition_reasons),
            close=True,
        )
        return [_thought_deferred_frame(thought, correlation_id=correlation_id)]

    await _record_heard_trace(disposition=thought.disposition, reasons=thought.disposition_reasons,
                              boundary_register=bool(thought.boundary_register))
    await _emit_stance_cockpit(
        thought,
        disposition=thought.disposition,
        reasons=list(thought.disposition_reasons),
    )

    # The Prime read (two Redis GETs plus the tending GET, concurrent, each <= 1 s) runs alongside the situation build, not after it.
    # Left out of a look-back: it says how Prime's bets and asks did, and the question is what one act was worth.
    look_back_turn = is_look_back_turn(turn_workflow_label(payload, utterance_origin=utterance_origin))
    prime_task = None if fence or look_back_turn else asyncio.create_task(
        _build_prime_block(bus, settings=cfg, correlation_id=correlation_id))
    situation_bundle = {"compact_text": await time_and_cabinet_text(
        hub_settings_to_runtime_namespace(cfg), cabinet=fenced_for.kind in ("someone", "several"))} if fence else await _build_situation_prompt_fragment(
        session_id=session_id,
        user_message=heard_message,
        payload=payload,
        settings=cfg,
        correlation_id=correlation_id,
        record_user_turn=utterance_origin == "juniper" and not heard_before,
    )
    conversation_phase = situation_bundle.get("conversation_phase")
    if heard_before:
        # Read now, the clock would say she is mid-conversation because of this very message.
        conversation_phase = await chat_turn_fact(
            bus, fact=FACT_CONVERSATION_PHASE, chat_correlation_id=persist_correlation_id) or conversation_phase
    elif persist_correlation_id:
        await keep_chat_turn_fact(
            bus, fact=FACT_CONVERSATION_PHASE, chat_correlation_id=persist_correlation_id, value=conversation_phase)
        await claim_chat_turn_effect(bus, effect=EFFECT_HEARD_TURN, chat_correlation_id=persist_correlation_id)
    situation_prompt_fragment = situation_bundle.get("compact_text")
    if isinstance(situation_prompt_fragment, str) and not situation_prompt_fragment.strip():
        situation_prompt_fragment = None
    if not fence:
        situation_prompt_fragment = await _situation_with_outreach_provenance(
            situation_prompt_fragment,
            session_id,
            correlation_id=correlation_id,
        )
        situation_prompt_fragment = await _situation_with_game_sitting(
            situation_prompt_fragment, bus, settings=cfg, correlation_id=correlation_id
        )
        situation_prompt_fragment = await _situation_with_wants(
            situation_prompt_fragment, session_id, settings=cfg, payload=payload, utterance_origin=utterance_origin,
            correlation_id=correlation_id,
        )
        # A look-back asks what one act was worth. Untold with-you events wait for the next full turn.
        if not look_back_turn:
            try:
                from orion.with_you.turn import situation_with_with_you

                situation_prompt_fragment = await situation_with_with_you(
                    situation_prompt_fragment, correlation_id=correlation_id,
                    bus=bus, persist_id=persist_correlation_id or correlation_id,
                )
            except Exception:  # noqa: BLE001 -- fail open: a missing with-you read must not stop the turn
                logger.warning("with_you_situation_failed corr=%s", correlation_id, exc_info=True)
    prime_block = await prime_task if prime_task is not None else None
    # Map builder statuses onto CockpitHopStatusV1 (no "empty" in the schema).
    situation_hop_status = str(situation_bundle.get("status") or "ok")
    if situation_hop_status == "empty":
        situation_hop_status = "ok"
    elif situation_hop_status not in {"ok", "failed", "skipped", "started", "gap"}:
        situation_hop_status = "ok"
    await _deliver_cockpit_frames(
        [
            emit_situation_hop(
                correlation_id,
                compact_text=situation_bundle.get("compact_text"),
                status=situation_hop_status,  # type: ignore[arg-type]
                provider_status=situation_bundle.get("provider_status")
                if isinstance(situation_bundle.get("provider_status"), dict)
                else None,
                source_summary=situation_bundle.get("source_summary")
                if isinstance(situation_bundle.get("source_summary"), dict)
                else None,
                perception_enabled=situation_bundle.get("perception_enabled"),
                diagnostics=situation_bundle.get("diagnostics")
                if isinstance(situation_bundle.get("diagnostics"), dict)
                else None,
            )
        ],
        bus=bus,
        cockpit_sink=cockpit_sink,
    )

    # Stage any attached images into the FCC sandbox BEFORE dispatch. The Hub is
    # the only container that mounts both the attachment store and the sandbox --
    # the harness-governor, which actually runs `claude`, cannot see the store at
    # all. So if this does not happen here, it cannot happen at all. The write
    # goes to HUB_ATTACHMENT_STAGING_DIR, a mount of the attachments directory
    # that is not under /mnt/orion-fcc. The sandbox tree stays read-only
    # (issue #4358). The path on the request is still the governor's path.
    staged_attachments: list[HarnessAttachmentV1] = []
    # Tracked separately from the list above: if model construction throws after
    # the copies already landed, `staged_attachments` is empty but there ARE
    # files on disk, and pruning on the empty list would leak them forever.
    staging_attempted = False
    # Default-deny on picture origin: only a server lane that passes
    # picture_origin_trusted=True in code keeps origin/painted_at on its refs.
    raw_attachments = refs_to_stage(payload, picture_origin_trusted=picture_origin_trusted)
    if fence:
        raw_attachments = fence.keep("run_request:attachments", raw_attachments, [])
    if raw_attachments:
        staging_attempted = True
        try:
            # to_thread: shutil.copyfile of up to HUB_CHAT_ATTACHMENT_MAX_PER_TURN
            # x HUB_CHAT_ATTACHMENT_MAX_BYTES is real blocking I/O, and this Hub
            # serves every WebSocket client from one event loop.
            staged = await asyncio.to_thread(
                stage_attachments, raw_attachments, correlation_id=correlation_id
            )
            staged_attachments = [
                HarnessAttachmentV1(**harness_attachment_fields(item))
                for item in staged
            ]
        except Exception:  # noqa: BLE001 -- staging must never take the turn down
            logger.exception("attachment staging failed corr=%s", correlation_id)
            staged_attachments = []
        if not staged_attachments:
            # Say it out loud. A turn that quietly loses the image Juniper
            # attached is the exact failure this feature exists to prevent.
            logger.error(
                "attachments present but none staged corr=%s count=%s",
                correlation_id,
                len(raw_attachments),
            )
        else:
            logger.info(
                "unified turn carrying %s attachment(s) corr=%s",
                len(staged_attachments),
                correlation_id,
            )


    # "orion" or "agent" -- computed once, up near the top of this function
    # (alongside resolved_fcc_model_label; see that block's own comment) so
    # it can also ride on HarnessRunRequestV1.mode: without this,
    # orion-harness-governor's own grammar trace (orion/harness/grammar_emit.py)
    # has no way to know which Hub mode started the run at all and always
    # says "mode=orion" -- caught live 2026-09-03 via Hub's own
    # /api/chat/turn/{corr}/trace endpoint on a real Mode: Agent turn.

    from orion.schemas.reading import ReadingToolBindingV1
    reading_binding = (
        ReadingToolBindingV1(invocation_context=reading_context,
                             parent_run_id=reading_parent_run_id or correlation_id, parent_trace_id=correlation_id)
        if reading_context is not None else None
    )
    # Curiosity hire role teach: soft Mind work-shape into motor kickoff only
    # (stance already used appraisal/subject). Resume preamble stays in
    # curiosity_investigation._prompt_for_attempt — do not duplicate here.
    # Progress lines (denials / budget / official FieldState queue score) are
    # gathered only for Orion-origin turns; each source fails open alone.
    # Sync FieldState SQL runs via to_thread (outreach_provenance pattern).
    progress_lines: Sequence[str] = ()
    if utterance_origin == "orion":
        try:
            progress_lines = await asyncio.to_thread(
                _gather_role_teach_progress_lines, payload
            )
        except Exception:  # noqa: BLE001
            logger.debug(
                "role_teach_progress_lines_failed corr=%s",
                correlation_id,
                exc_info=True,
            )
            progress_lines = ()
    shape_for_splice = thought.mind_work_shape
    if utterance_origin == "orion":
        from orion.curiosity.role_teach_disclosure import ensure_orion_hire_depth

        shape_for_splice = ensure_orion_hire_depth(thought.mind_work_shape)
    user_message = _maybe_splice_role_teach_disclosure(
        user_message,
        utterance_origin=utterance_origin,
        mind_work_shape=shape_for_splice,
        enabled=not fence and bool(getattr(cfg, "HUB_CURIOSITY_ROLE_TEACH_DISCLOSURE", True)),
        progress_lines=progress_lines,
    )
    # What the motor and its judge read. Hers alone stay ``heard_message``, and only those are stored as her prompt.
    motor_message = f"{user_message}\n\n{brought_words}\n(End of the words she brought.)" if brought_words else user_message
    inference_timeout_sec, reply_budget_sec = _held_turn_budgets(payload, correlation_id)
    # Intention ledger D1 (shadow): the 5b judge sees Orion's open promises and the previous reply's
    # offers, so it can mark one kept or accepted. Judge only, never the motor. Only a turn that gets
    # this view can open promise acts (``_publish_promise_acts``), so this one test is the act-opening
    # rule too: Juniper's own turn, from a Hub browser surface or said at the car (``_promise_ledger_applies``).
    promise_view = None
    if not fence and _promise_ledger_applies(utterance_origin, payload, cfg, turn_origin=turn_origin):
        from orion.hub.promise_ledger import promise_view_for_turn

        promise_view = await promise_view_for_turn(session_id, persist_correlation_id or correlation_id)
        _promise_turn_mark("viewed", correlation_id)
    # What Orion said to this message on autopilot (orion/hub/quick_ack.py). Read here and not at the start: the line comes
    # some seconds after the turn began. Kept under the message's own id, so every attempt reads it.
    first_reply = None
    earlier_lines = []
    if utterance_origin == "juniper" or fence:
        first_reply = await chat_turn_fact(
            bus, fact=FACT_FIRST_REPLY, chat_correlation_id=persist_correlation_id or correlation_id)
        if not fence and _settles_earlier_lines(payload, turn_origin):
            # What Orion said on autopilot before in this thread and no reply settled. This turn settles it.
            from scripts.autopilot_lines import autopilot_lines

            earlier_lines = await autopilot_lines.to_settle(session_id=session_id, message_id=persist_correlation_id or correlation_id)
    harness_req = HarnessRunRequestV1(
        gpu_lease=payload.get("gpu_lease"),
        resume_key=payload.get("resume_key"),
        # Only a curiosity run that took a focus (curiosity_investigation._generate). Honored on
        # Orion's own turns only: a chat client's payload never reaches the system prompt.
        curiosity_focus=payload.get("curiosity_focus") if utterance_origin == "orion" else None,
        inference_timeout_sec=inference_timeout_sec,
        reply_budget_sec=reply_budget_sec,
        reading_binding=reading_binding,
        reading_only=reading_only,
        correlation_id=correlation_id,
        thought_event=thought,
        user_message=motor_message,
        attachments=staged_attachments,
        recent_turns=recent_turns,
        permissions=ContextExecPermissionV1(
            read_memory=True,
            read_graph=True,
            read_recall=True,
            read_repo=True,
            read_runtime_logs=True,
            read_redis_traces=True,
        ),
        answer_contract=AnswerContract(),
        repair_pressure_contract=_repair_pressure_contract(repair_bundle),
        # HarnessGovernorClient.run() reads this same field back off the request
        # to pick its governor dispatch queue (orion.llm.routes.is_agent_route_model_label)
        # -- one fact, not two independently-computed ones that could disagree.
        # (resolved_fcc_model_label computed once, near the top of this
        # function -- also what stance_req.llm_route above was derived from.)
        fcc_model_label=resolved_fcc_model_label,
        mode=mode_tag,
        utterance_origin=utterance_origin,
        workflow=turn_workflow_label(payload, reading_only=reading_only, utterance_origin=utterance_origin),
        keep_nothing=not_kept(),
        no_write=bool(payload.get("no_write") or payload.get("x_no_write")),
        chat_correlation_id=persist_correlation_id,
        heard_message=heard_message if brought_words else stored_user_message,
        first_reply=first_reply,
        earlier_lines=earlier_lines,
        situation_prompt_fragment=situation_prompt_fragment,
        prime_block=prime_block.text if prime_block is not None else None,
        **_prime_block_counts(prime_block),
        draft_preview=bool(draft_preview),
        open_promises=list(promise_view.open_promises) if promise_view is not None else [],
        pending_offers=promise_view.offer_quotes if promise_view is not None else [],
        # Only the curiosity path sets this (a project-step workdir). A chat payload cannot.
        workspace=workspace,
        at_the_door=at_the_door.facts() if fence and at_the_door is not None else None,
    )
    if fence:
        harness_req = fence_run_request(harness_req, fenced_for, gate="hub_run_request")
        thought = harness_req.thought_event
        fence.log()
    harness_bus = harness_rpc_bus or bus
    if harness_step_relay is not None and harness_step_queue is not None:
        harness_step_relay.register_queue(correlation_id, harness_step_queue)
    liveness_check = (
        (lambda within_sec: harness_step_relay.seen_recently(correlation_id, within_sec=within_sec))
        if harness_step_relay is not None
        else None
    )
    _harness_run_completed = False
    # Soft HUD motor_boot: assemble the same prompt function the governor uses,
    # from the same HarnessRunRequestV1 fields, BEFORE RPC. Pub/sub relay has
    # been dropping motor hops live (2026-09-07); Hub-owned emit keeps the
    # boot bead inspectable even when the step channel is quiet.
    try:
        motor_boot_prompt = build_harness_prompt(
            thought=thought,
            user_message=motor_message,
            repair_overlay=map_repair_pressure_contract(harness_req.repair_pressure_contract),
            answer_contract=harness_req.answer_contract,
            attachments=list(harness_req.attachments or []),
            recent_turns=list(harness_req.recent_turns or []),
            situation_prompt_fragment=harness_req.situation_prompt_fragment,
            prime_block=harness_req.prime_block,
            first_reply=harness_req.first_reply,
            earlier_lines=harness_req.earlier_lines,
            listener=harness_req.listener,
            at_the_door=harness_req.at_the_door,
        )
    except Exception:
        logger.warning(
            "hub motor_boot prompt assemble failed corr=%s",
            correlation_id,
            exc_info=True,
        )
        motor_boot_prompt = ""
    # A sighting with no prompt says so in voice_note too, so a turn is never recorded as carrying a
    # note version over an empty prompt (Orion's review of PR #4346, Q2).
    motor_boot_voice_note = _motor_boot_voice_note(thought, motor_boot_prompt)
    await _deliver_cockpit_frames(
        [
            emit_progress_hop(
                correlation_id,
                stage="harness_dispatch",
                status="ok",
                visor_line="harness_dispatch · contacting governor",
                summary={"phase": "contacted", "mode": mode_tag},
                raw={"phase": "contacted", "mode": mode_tag},
            ),
            emit_motor_boot_hop(
                correlation_id,
                prompt=motor_boot_prompt,
                producer="orion-hub",
                assembled_by="hub_pre_dispatch",
                voice_note=motor_boot_voice_note,
                lived=motor_boot_lived_summary(thought),
                felt_state_read_failures=motor_boot_felt_state_read_failures(thought),
                operational_self=motor_boot_operational_self(thought),
            ),
        ],
        bus=bus,
        cockpit_sink=cockpit_sink,
    )
    if cockpit_run_holder is not None:
        cockpit_run_holder["motor_boot_recorded"] = True
    prompt_felt_lane = _prompt_felt_lane(session_id, motor_boot_prompt)
    # Hub's "what is running right now" surface (orion/hub/runtime_activity.py):
    # the turn is *queued* on its governor lane from here until the first
    # harness step arrives, and finished when this RPC returns or is torn
    # down. Lane is derived inside the reducer from the SAME fcc_model_label
    # HarnessGovernorClient.run() reads, so it cannot disagree with the queue.
    activity = get_runtime_activity()
    activity.turn_requested(
        correlation_id=correlation_id,
        mode=harness_req.mode,
        model_label=harness_req.fcc_model_label,
        source=payload.get("source"),
    )
    activity_outcome: dict[str, Any] = {"run": None, "error": "interrupted"}
    # While the run is open, Orion's daydream_pictures tool can open an old painting for this turn, and on
    # a saved chat turn of Juniper's it can also put that painting under the reply (issue #5432).
    # A durable message's reply carries what every attempt showed: Orion was told each one is on it.
    earlier_pictures = await shown_pictures_of(bus, chat_correlation_id=persist_correlation_id) if persist_correlation_id else []

    def _keep_pictures(shown: list[dict[str, str]]) -> None:
        # Kept when it is shown, not when the attempt ends: Hub can die in between.
        _spawn_background(keep_chat_turn_fact(
            bus, fact=FACT_SHOWN_PICTURES, chat_correlation_id=persist_correlation_id, value=shown))

    picture_turn = (
        turn_pictures.begin(correlation_id, message_id=persist_correlation_id, earlier=earlier_pictures, on_show=_keep_pictures if persist_correlation_id else None, from_juniper=(
            reading_context == "unified_chat" and utterance_origin == "juniper"
        ), can_show=(
            reading_context == "unified_chat" and utterance_origin == "juniper"
            and not (payload.get("no_write") or payload.get("x_no_write"))
            and _reply_can_draw_a_picture(payload, turn_origin)
            and (client_meta or {}).get("audio_origin") != "car"))
        if reading_binding is not None else None
    )
    no_run = "harness_rpc_timeout"
    try:
        run = await dispatch_unified_harness_run(
            harness_bus,
            harness_req,
            correlation_id=correlation_id,
            liveness_check=liveness_check,
            utterance_origin=utterance_origin,
            turn_source=str((payload or {}).get("source") or "").strip() or None,
        )
        live_turns.saw_run(correlation_id, run)
        activity_outcome = {"run": run, "error": None if run is not None else "rpc_timeout"}
        # `run is None` means an RPC timeout with no cancel published -- the
        # motor may still be mid-turn, so this stays False and we leave the
        # staged files alone rather than yanking them from a live reader.
        _harness_run_completed = run is not None
    except NobodyRunsFencedTurns as exc:
        logger.error("no_governor_for_fenced_turn corr=%s why=%s", correlation_id, exc)
        run, no_run, _harness_run_completed = None, "no_governor_for_fenced_turn", True    # nobody ever took it
        activity_outcome = {"run": None, "error": no_run}
    finally:
        activity.turn_finished(correlation_id=correlation_id, **activity_outcome)
        if picture_turn is not None:
            turn_pictures.end(picture_turn)
        # Do NOT unregister the step queue here. Governor may still be publishing
        # trailing motor hops (and Soft HUD needs them) until run_unified_turn
        # finishes draining. Unregister + forget happen there after drain flush.
        # Staged images are per-turn scratch; without cleanup they accumulate in
        # the sandbox forever. The bytes still live in the content-addressed
        # store, so a follow-up turn about the same image just re-stages it.
        #
        # Only prune when the run actually COMPLETED. This finally also fires on
        # an RPC timeout (HarnessGovernorClient.run returns None without
        # publishing a cancel) and on CancelledError from
        # Hub shutting down -- in both cases the governor's
        # claude process is still going, and deleting the directory out from
        # under it turns a not-yet-issued Read into file-not-found.
        if (staging_attempted or (picture_turn is not None and picture_turn.staged)) and _harness_run_completed:
            await asyncio.to_thread(prune_staging, correlation_id)
            await asyncio.to_thread(sweep_staging)  # what earlier turns that never completed left behind

    async def _finish_cockpit(run_obj: HarnessRunV1 | None, *, success: bool) -> None:
        if run_obj is not None and cockpit_run_holder is not None:
            cockpit_run_holder["run"] = run_obj.model_dump(mode="json")
        if cockpit_sink is not None:
            return
        if success and run_obj is not None:
            await publish_cockpit_frames(
                bus,
                emit_slice_a_finalize_hops(
                    correlation_id,
                    run_obj.model_dump(mode="json"),
                ),
            )
            return
        await publish_cockpit_frames(bus, [timeline_complete_frame(correlation_id)])

    if brought_words and run is not None and run.heard_message_read is not True:
        # A governor from before this field takes the start of the thread for the request (orion/harness/runner.py, task anchor).
        # scripts/check_who_said_memories.py finds the stored run and says so at the next coding session.
        logger.error("carried_words_governor_too_old corr=%s: it may have read the thread as her request", correlation_id)

    if run is None:
        # HarnessGovernorClient.run returns None on a timeout AND on an error/undecodable reply.
        _log_promise_ledger_skip(promise_view, correlation_id, "no_run")
        await _publish_turn_timeout_grammar(bus=bus, correlation_id=correlation_id, settings=cfg)
        await _finish_cockpit(None, success=False)
        return [
            {
                "type": "turn_error",
                "phase": "harness",
                "correlation_id": correlation_id,
                "finalize_ran": False,
                "error": no_run,
            }
        ]
    if fence and run.final_text and run.listener_applied != fenced_for.kind:
        logger.error("listener_fence_not_applied corr=%s service=orion-harness-governor listener=%s", correlation_id, fenced_for.kind)
        await _finish_cockpit(None, success=False)
        return [{"type": "turn_error", "phase": "harness", "correlation_id": correlation_id, "finalize_ran": False,
                 "error": "listener_fence_not_applied"}]
    decided = _said_in(fenced_for, at_the_door=at_the_door, said=said, source=str(payload.get("chat_history_source") or "hub_orion"),
                       turn_origin=turn_origin, client_meta=client_meta)
    # Prefer the real backend model HarnessRunner discovered from the CLI's own
    # stream-json events (run.fcc_served_model -- see orion/harness/fcc_motor.py's
    # _served_model_from_assistant) over the requested ~/.fcc/.env route alias
    # (harness_req.fcc_model_label, e.g. "MODEL_SONNET"). The alias is the only
    # thing known before dispatch, but confirmed live 2026-08-19 that MODEL_SONNET
    # and MODEL_OPUS both point at the identical llamacpp/chat route, so it can't
    # tell backends apart. Falls back to the alias when discovery never fired
    # (e.g. the motor failed before any assistant turn).
    resolved_model_label = run.fcc_served_model or harness_req.fcc_model_label
    # mode_tag computed once, above, before harness_req -- reused here for
    # _success_frames/_publish_unified_turn_chat_history so the final frame,
    # the persisted chat_history_log row, AND HarnessRunRequestV1.mode
    # (consumed by orion-harness-governor's own grammar trace) all agree.
    shown_pictures = list(picture_turn.shown) if picture_turn is not None else earlier_pictures
    client_meta = _meta_with_pictures(client_meta, shown_pictures)
    outgoing: dict[str, str] | None = None
    if reply_gate is not None and run.final_text and (run.finalize_ran or run.finalize_degraded_reason):
        outgoing = await reply_gate(str(run.final_text))
        if outgoing.get("verdict") != "post":
            _log_promise_ledger_skip(promise_view, correlation_id, "not_let_out")
            await _finish_cockpit(run, success=True)
            return [{"type": "final", "correlation_id": correlation_id, "mode": mode_tag, "outgoing": outgoing}]
        run = run.model_copy(update={"final_text": outgoing["text"]})
    not_kept()    # the rows below read it from the payload
    if run.final_text:
        _log_prime_citations(prime_block, run.final_text, correlation_id=correlation_id)
    if run.finalize_degraded_reason and run.final_text:
        await _publish_unified_turn_chat_history(
            bus=bus,
            correlation_id=correlation_id,
            session_id=session_id,
            user_message=user_message,
            response_text=str(run.final_text),
            payload=payload,
            run=run,
            source_label=str(payload.get("chat_history_source") or "hub_orion"),
            fcc_model_label=resolved_model_label,
            client_meta=client_meta,
            conversation_phase=conversation_phase,
            promise_view=promise_view,
            turn_origin=turn_origin,
            persist_correlation_id=persist_correlation_id,
            stored_user_message=stored_user_message,
            chat_retry_remains=chat_retry_remains,
            persist_attempt=persist_attempt,
            user_sent_at=user_sent_at,
            knew_first_reply=bool(first_reply),
            decided=decided, open_say_act=fence is None and not look_back_turn,
        )
        degraded_frame = {
            "type": "turn_degraded",
            "correlation_id": correlation_id,
            "reason": run.finalize_degraded_reason,
        }
        await _finish_cockpit(run, success=True)
        return _with_withheld_mark(_with_shown_pictures(_with_staged_count([
            degraded_frame,
            *_success_frames(
                run,
                correlation_id=correlation_id,
                fcc_model_label=resolved_model_label,
                mode_tag=mode_tag,
                retain_fetch_text=reading_only,
                prompt_felt_lane=prompt_felt_lane,
                outgoing=outgoing,
            ),
        ], staged_attachments if staging_attempted else None), shown_pictures),
            run, durable=persist_correlation_id is not None, retry_remains=chat_retry_remains)
    if not run.finalize_ran or not run.final_text:
        _log_promise_ledger_skip(promise_view, correlation_id, "harness_error")
        await _finish_cockpit(run, success=False)
        return [_harness_error_frame(
            run, correlation_id=correlation_id,
            partial_max_len=_URGENT_PARTIAL_DRAFT_MAX_LEN if urgent else _PARTIAL_DRAFT_MAX_LEN,
        )]
    await _publish_unified_turn_chat_history(
        bus=bus,
        correlation_id=correlation_id,
        session_id=session_id,
        user_message=user_message,
        response_text=str(run.final_text),
        payload=payload,
        run=run,
        source_label=str(payload.get("chat_history_source") or "hub_orion"),
        fcc_model_label=resolved_model_label,
        client_meta=client_meta,
        conversation_phase=conversation_phase,
        promise_view=promise_view,
        turn_origin=turn_origin,
        persist_correlation_id=persist_correlation_id,
        stored_user_message=stored_user_message,
        chat_retry_remains=chat_retry_remains,
        persist_attempt=persist_attempt,
        user_sent_at=user_sent_at,
        knew_first_reply=bool(first_reply),
        decided=decided, open_say_act=fence is None and not look_back_turn,
    )
    await _finish_cockpit(run, success=True)
    return _with_withheld_mark(_with_shown_pictures(_with_staged_count(_success_frames(
        run,
        correlation_id=correlation_id,
        fcc_model_label=resolved_model_label,
        mode_tag=mode_tag,
        retain_fetch_text=reading_only,
        prompt_felt_lane=prompt_felt_lane,
        outgoing=outgoing,
    ), staged_attachments if staging_attempted else None), shown_pictures),
        run, durable=persist_correlation_id is not None, retry_remains=chat_retry_remains)


def _durable_chat_withhold_reason(run: HarnessRunV1, text: str, *, retry_remains: bool) -> str | None:
    """Why a durable chat attempt's text must not be saved as the reply, else None.

    Hub saves inside the attempt, before durable-runs judges it. Text the caller rejects outright
    (``CuriosityInvestigation._generate``: context overflow, error-shaped) is never a reply. A
    cut-short reply is saved only when no retry is left: otherwise the retry's finished reply would
    find its effects already claimed by the cut one."""
    from orion.cognition.cortex_payload_extract import looks_like_error_text

    if is_context_overflow_text(text):
        return "context_overflow"
    if looks_like_error_text(text):
        return "error_shaped_text"
    if retry_remains and is_cut_short_code(run.grounding_status):
        return "cut_short_will_retry"
    return None


def _settles_earlier_lines(payload: Mapping[str, Any], turn_origin: str | None) -> bool:
    """Is this turn an answer to Juniper in her chat, so that it can settle what was said on autopilot before in the thread? Not a
    clock line, a rest note, the game panel, or a turn that is not saved."""
    from orion.rest_mode.notes import note_meta

    surface = payload.get("surface_context")
    return not (turn_origin == "car_clock" or payload.get("no_write") or payload.get("x_no_write") or note_meta(payload)
                or (isinstance(surface, Mapping) and surface.get("surface") == "retro"))


async def _publish_unified_turn_chat_history(
    *,
    bus: Any,
    correlation_id: str,
    session_id: str | None,
    user_message: str,
    response_text: str,
    payload: dict[str, Any],
    run: HarnessRunV1,
    source_label: str = "hub_orion",
    fcc_model_label: str | None = None,
    client_meta: dict[str, Any] | None = None,
    conversation_phase: dict[str, Any] | None = None,
    promise_view: Any = None,
    turn_origin: str | None = None,
    persist_correlation_id: str | None = None,
    stored_user_message: str | None = None,
    chat_retry_remains: bool = False,
    persist_attempt: int | None = None,
    user_sent_at: str | None = None,
    open_say_act: bool = True,
    knew_first_reply: bool = False,
    decided: SaidV1 | None = None,
) -> None:
    """Orion capability: unified-turn persistence after successful handoff.

    ``promise_view`` (intention ledger, shadow): the open promises and pending offers read before this
    turn (``orion/hub/promise_ledger.py``), set only on Juniper's own turns. The promise acts are
    published in a background task from that same view, so the final frame never waits on them.

    ``conversation_phase`` (2026-10-02, memory episode boundary Fix 1): this
    turn's wall-clock stamp from the situation build, persisted as
    ``spark_meta.conversation_phase`` so orion-memory-consolidation's boundary
    rule can read it. Before this, 0 of 3,586 window turns carried a phase.

    ``client_meta`` (2026-09-22): the reply stamp (`in_reply_to`,
    `in_reply_to_source`) computed by `websocket_handler` before the lane
    split. Until this argument existed the unified lane -- the live default
    for every one of Juniper's turns -- published its history rows with no
    `client_meta` at all (checked live: `jsonb_typeof(client_meta) = 'null'`
    on every solicited row), so anything stamped on the legacy lane's
    `turn_client_meta` never reached a real row. Applied to BOTH envelopes:
    sql-writer merges user+assistant into one `chat_history_log` row and only
    writes `client_meta` when the event carries one.

    ``persist_correlation_id`` (durable chat turns): when a durable chat turn
    runs under a per-attempt ``correlation_id``, all persisted chat rows, turn
    envelopes, and ledger acts still key on the single ``chat_correlation_id``
    so retries stay idempotent. ``stored_user_message`` preserves Juniper's
    original text when a cut-short retry wraps ``user_message`` with a retry
    preamble. ``chat_retry_remains``: see ``_durable_chat_withhold_reason``.
    ``persist_attempt``: the run's attempt number. It and the run id are stamped on every envelope, so
    orion-sql-writer can refuse to replace a reply another writer saved (issue #5683).

    ``user_sent_at``: the user row's time. This runs after the reply is final, so without it her message
    was stored minutes to two hours late (issue #5797).

    Persists the finalized turn only after the governor returned final text:
    chat-history envelopes (so sql-writer lands chat_history_log rows) and a
    chat-turn envelope, honoring no_write. When earlier phases fail none of
    this exists — the governor's run artifact is the evidence trail instead.

    Runtime evidence: chat_history_log rows and chat-turn envelopes. Start
    here when a finalized answer reached the client but is missing from
    history.

    2026-07-28 (spark-introspector retirement): the Spark introspection
    candidate publish this function used to also send was removed. Its sole
    purpose was feeding orion-spark-introspector's Cognitive EKG; the
    chat-turn envelope published just above already feeds
    orion-vector-host's real OrionTissue physics feed
    (services/orion-vector-host/app/tissue_feed.py) in-process, so no
    separate candidate event is needed anymore.
    """
    persist_id = str(persist_correlation_id or correlation_id).strip() or correlation_id
    early = ("no_bus" if bus is None
             else "no_write" if (payload.get("no_write") or payload.get("x_no_write"))
             else "empty_reply" if not str(response_text or "").strip() else None)
    if early is None and persist_correlation_id:
        early = _durable_chat_withhold_reason(run, str(response_text), retry_remains=chat_retry_remains)
        if early is not None:
            logger.info("durable_chat_reply_withheld corr=%s attempt_corr=%s reason=%s",
                        persist_id, correlation_id, early)
    if early is not None:
        # The turn got a promise view (it logged ``promise_view``) but is not persisted, so no promise
        # act can open: still one ``promise_ledger`` line (live 2026-11-17: a no_write eval turn,
        # d449db8c, left a view line and no ledger line).
        _log_promise_ledger_skip(promise_view, persist_id, early)
        return

    from orion.hub.chat_turn_idempotency import (
        EFFECT_CHAT_TURN,
        FACT_SAVED_TURN,
        chat_turn_effect_done,
        claim_chat_turn_effect,
        keep_chat_turn_fact,
    )
    from scripts.chat_history import (
        build_chat_history_envelope,
        build_chat_turn_envelope,
        publish_chat_history,
        publish_chat_turn,
    )
    from scripts.settings import settings as hub_settings

    session = str(session_id or "anonymous")
    user_id = payload.get("user_id")
    # "orion" or "agent" -- was hardcoded "orion" until 2026-09-02, which
    # permanently mislabeled every Agent-mode turn's persisted
    # chat_history_log row. See execute_unified_turn's own mode_tag comment
    # above this function's two call sites for the full context.
    mode_tag = str(payload.get("mode") or "orion").strip().lower()
    spark_meta = {
        "mode": mode_tag,
        "unified_turn": True,
        "harness_step_count": run.step_count,
        "harness_grounding_status": run.grounding_status,
        "chat_route": CHAT_ROUTE_UNIFIED_TURN_HARNESS,
    }
    if persist_correlation_id and stored_user_message is not None:
        # Set only on a retry of a cut-short reply: this text was written on top of one Juniper never saw.
        spark_meta["continued_from_cut_short"] = True
    if isinstance(conversation_phase, dict) and conversation_phase.get("phase_change"):
        spark_meta["conversation_phase"] = dict(conversation_phase)

    reasoning_trace: dict[str, Any] | None = None
    if run.reflection is not None:
        reflection_bits = [
            str(run.reflection.imperative or "").strip(),
            *[str(note).strip() for note in (run.reflection.alignment_notes or []) if str(note).strip()],
        ]
        reflection_text = "\n".join(bit for bit in reflection_bits if bit)
        if reflection_text:
            reasoning_trace = {
                "trace_role": "reflection",
                "trace_stage": "post_answer",
                "content": reflection_text,
                "correlation_id": persist_id,
                "session_id": session,
            }

    # A clock line's instruction is not something Juniper said. Do not store
    # it as the user half. The spoken reply is the assistant half. The model
    # still received the instruction as this turn's user_message.
    clock_line = turn_origin == "car_clock"
    reply_writer: dict[str, Any] = (
        {"reply_run_id": chat_turn_run_id(persist_id), "reply_attempt": persist_attempt,
         "reply_turn_id": correlation_id}
        if persist_correlation_id else {}
    )
    persisted_user_message = user_message if stored_user_message is None else stored_user_message
    # What she said while the turn ran and Orion read in it: one row, her messages under each other.
    later = [] if clock_line else list(getattr(run, "interjections", None) or [])
    asked_in_all = "\n\n".join([persisted_user_message, *(m.text for m in later)])
    client_meta = dict(client_meta or {})
    if reply_extras(run).get("adds_to_first_reply") is False:
        client_meta["note_only"] = True    # the page showed a small note in place of this reply, and spoke nothing
    if later:
        # Where each of them stands in ``prompt``, counted in characters from 0. What was said to it on autopilot is in
        # chat_autopilot_line under its id.
        starts, at = [], len(persisted_user_message)
        for message in later:
            starts.append(at + 2)
            at += 2 + len(message.text)
        client_meta["interjections"] = [
            {"id": m.id, "said_at": m.said_at, "prompt_start": start, "prompt_chars": len(m.text)}
            for m, start in zip(later, starts)]
    stored_prompt = "" if clock_line else asked_in_all
    envelopes = []
    if not clock_line:
        envelopes.append(
            build_chat_history_envelope(
                content=persisted_user_message,
                role="user",
                session_id=session,
                correlation_id=persist_id,
                speaker=str(user_id or "user"),
                tags=[mode_tag],
                message_id=f"{persist_id}:user",
                memory_status="accepted",
                memory_tier="ephemeral",
                client_meta=dict(client_meta) if client_meta else None,
                timestamp=user_sent_at,
                turn_origin=turn_origin, source_label=source_label, decided=decided,
                **reply_writer,
            )
        )
    for message in later:
        # Its own line in the message log. Under this turn's id, so that no row without a reply is made for it.
        envelopes.append(
            build_chat_history_envelope(
                content=message.text, role="user", session_id=session, correlation_id=persist_id,
                speaker=str(user_id or "user"), tags=[mode_tag], message_id=f"{message.id}:user",
                memory_status="accepted", memory_tier="ephemeral", client_meta=dict(client_meta) if client_meta else None,
                timestamp=message.said_at, turn_origin=turn_origin, source_label=source_label, decided=decided, **reply_writer))
    envelopes.append(
        build_chat_history_envelope(
            content=response_text,
            role="assistant",
            session_id=session,
            correlation_id=persist_id,
            speaker=hub_settings.SERVICE_NAME,
            model=fcc_model_label,
            tags=[mode_tag],
            message_id=f"{persist_id}:assistant",
            reasoning_trace=reasoning_trace,
            client_meta=dict(client_meta) if client_meta else None,
            **reply_writer,
        )
    )
    env_turn = build_chat_turn_envelope(
        prompt=stored_prompt,
        response=response_text,
        session_id=session,
        correlation_id=persist_id,
        user_id=str(user_id) if user_id else None,
        response_identity=fcc_model_label,
        source_label=source_label,
        spark_meta=spark_meta,
        turn_id=persist_id,
        memory_status="accepted",
        memory_tier="ephemeral",
        reasoning_trace=reasoning_trace,
        thinking_source="orion_unified_turn",
        turn_origin=turn_origin,
        decided=decided,
        # Who spoke is read from it. Only an outside room's: Juniper's own rows get theirs from the two messages above.
        client_meta=dict(client_meta) if client_meta.get("external_room") else None,
        **reply_writer,
    )
    # A durable turn (persist_correlation_id) can be sent again after Hub died or a publish failed. It is
    # marked done only AFTER both publishes, so a failed or cancelled one is written by the retry, never
    # lost. Once done, the first saved reply stays: the history row and the turn envelope never disagree.
    saved_now = True
    if not persist_correlation_id:
        await publish_chat_history(bus, envelopes)
        await publish_chat_turn(bus, env_turn)
    elif await chat_turn_effect_done(bus, effect=EFFECT_CHAT_TURN, chat_correlation_id=persist_id):
        logger.info("unified_turn chat_history_skipped_already_done corr=%s", persist_id)
        # The saved reply is an earlier attempt's. This one is never shown, so it must not open promises.
        saved_now = False
        _log_promise_ledger_skip(promise_view, persist_id, "reply_already_saved")
        promise_view = None
    else:
        # A publish error fails the attempt: a run must not complete with an unsaved reply.
        await publish_chat_history(bus, envelopes, raise_on_error=True)
        await publish_chat_turn(bus, env_turn, raise_on_error=True)
        await keep_chat_turn_fact(bus, fact=FACT_SAVED_TURN, chat_correlation_id=persist_id, value=correlation_id)
        await claim_chat_turn_effect(bus, effect=EFFECT_CHAT_TURN, chat_correlation_id=persist_id)

    # Not from this run when an earlier attempt's reply was saved: its judge spoke about another text. A quick ack that came after
    # the motor was asked was never settled: this reply did not know of it.
    _close_autopilot_lines(run, later, persist_id=persist_id, session_id=session_id, saved_now=saved_now, knew_first_reply=knew_first_reply)

    # 2026-08-14: the third, raw-dict legacy publish to `chat_history_channel`
    # was deleted here (the WS twin of the one in
    # services/orion-hub/scripts/api_routes.py). Published with no `kind`, so
    # `orion/core/bus/codec.py:72` stamped it `legacy.message` -- no sql-writer
    # route matched, so every one landed in `bus_fallback_log` and was written
    # nowhere else. The calls above already carry this turn as registered
    # envelopes: `publish_chat_history` sends two `chat.history.message.v1` on
    # this same log channel, and `publish_chat_turn` sends one `chat.history` on
    # the separate *turn* channel (`orion:chat:history:turn`). Note the log
    # channel therefore no longer carries a prompt/response pairing at all --
    # only the two independent message envelopes. The turn channel is where
    # paired turn data lives.
    # Note: do NOT "fix" this by flipping PUBLISH_CHAT_HISTORY_LOG -- that flag
    # also gates those two real publishes (services/orion-hub/scripts/
    # chat_history.py:288 and :392), so turning it off kills real persistence.

    logger.info(
        "unified_turn chat_history published corr=%s session=%s source=%s",
        persist_id,
        session,
        source_label,
    )
    # A fenced turn is not shown the untold block, so it must not use those events up.
    if open_say_act:
        try:
            from orion.with_you.turn import mark_told_after_reply

            # A retry that finds the reply already stored still marks the ids that reply was shown.
            await mark_told_after_reply(
                correlation_id=persist_id, saved_now=saved_now or bool(persist_correlation_id), bus=bus,
            )
        except Exception:  # noqa: BLE001 -- a failed mark leaves the events untold; the next turn can still see them
            logger.warning("with_you_mark_told_failed corr=%s", persist_id, exc_info=True)
    if open_say_act:
        await _publish_reply_say_act(
            bus,
            correlation_id=persist_id,
            session_id=session,
            source_label=source_label,
            prompt=stored_prompt,
            turn_origin=turn_origin,
            client_meta=client_meta,
            durable=bool(persist_correlation_id),
        )
    if promise_view is not None:
        task = asyncio.create_task(_publish_promise_acts(
            bus,
            correlation_id=persist_id,
            session_id=session,
            source_label=source_label,
            client_meta=client_meta,
            reflection=run.reflection,
            promise_view=promise_view,
            durable=bool(persist_correlation_id),
            turn_id=correlation_id,
        ), name=f"promise-acts-{persist_id}")
        _PROMISE_ACT_TASKS.add(task)
        task.add_done_callback(_PROMISE_ACT_TASKS.discard)
        _promise_turn_mark("logged")  # the task logs this turn's one promise_ledger line


def _close_autopilot_lines(
    run: HarnessRunV1, later: Sequence[Any], *, persist_id: str, session_id: str | None, saved_now: bool = True, knew_first_reply: bool = False,
) -> None:
    """The reply is saved: say what became of the lines that its turn knew of. A repeat of the same reply changes nothing."""
    from scripts.autopilot_lines import autopilot_lines

    # Without the attempt's record nobody knows if the motor was told of the earlier lines. It counts as told and not checked.
    told = 1 if run.grounding_status == ATTEMPT_RECORD_MISSING else run.earlier_lines_told or 0
    autopilot_lines.answered(
        [persist_id, *(m.id for m in later)], answered_in=persist_id, session_id=session_id,
        seen=[*([persist_id] if knew_first_reply or not saved_now else []), *(m.id for m in later if m.ack)],
        settled=getattr(run.reflection, "settles_first_reply", None) if saved_now else None,
        told=told if saved_now else None,
        told_settled=getattr(run.reflection, "settles_earlier_lines", None))


async def settle_saved_reply(
    *,
    bus: Any,
    run: HarnessRunV1 | None,
    turn_id: str,
    persist_correlation_id: str,
    in_history: bool,
    session_id: str | None,
    user_message: str,
    payload: dict[str, Any],
    utterance_origin: str | None,
    client_meta: dict[str, Any] | None,
    turn_origin: str | None,
    persist_attempt: int | None,
    user_sent_at: str | None,
    open_acts: bool = True,
) -> None:
    """Finish what the attempt ``turn_id`` began, without a model: its reply is the message's reply (issue #5664).

    Hub can die after it published the reply and before its acts were opened, or before orion-sql-writer stored it.
    ``run``: that attempt's own record (``harness_turn_trace``); None when it can not be read, and then only the reply
    act is opened, because the promises are known only from it. ``in_history``: the reply is in chat_history_log.
    Every write is the one the attempt itself makes, under the same keys, so none lands twice.
    ``open_acts`` False: only the reply is saved, no act is opened."""
    from orion.hub.chat_turn_idempotency import (
        EFFECT_CHAT_TURN, FACT_CONVERSATION_PHASE, chat_turn_fact, release_chat_turn_effect, shown_pictures_of,
    )
    from scripts.settings import settings as hub_settings

    source_label = str(payload.get("chat_history_source") or "hub_orion")
    promise_view = None
    if open_acts and run is not None and _promise_ledger_applies(utterance_origin, payload, hub_settings, turn_origin=turn_origin):
        from orion.hub.promise_ledger import promise_view_for_turn

        promise_view = await promise_view_for_turn(session_id, persist_correlation_id)
    if not in_history:
        if run is None:
            raise ValueError("a reply that is not in history needs its attempt's record")
        # Marked as published, but it never reached the table: say it again, as the same attempt.
        await release_chat_turn_effect(bus, effect=EFFECT_CHAT_TURN, chat_correlation_id=persist_correlation_id)
        await _publish_unified_turn_chat_history(
            bus=bus, correlation_id=turn_id, session_id=session_id, user_message=user_message,
            response_text=str(run.final_text or ""), payload=payload, run=run, source_label=source_label,
            fcc_model_label=run.fcc_served_model, promise_view=promise_view,
            client_meta=_meta_with_pictures(
                client_meta, await shown_pictures_of(bus, chat_correlation_id=persist_correlation_id)),
            conversation_phase=await chat_turn_fact(
                bus, fact=FACT_CONVERSATION_PHASE, chat_correlation_id=persist_correlation_id),
            turn_origin=turn_origin, persist_correlation_id=persist_correlation_id, persist_attempt=persist_attempt,
            user_sent_at=user_sent_at, open_say_act=open_acts,
            # If that attempt knew of the quick ack is not known here. Then "not checked" is true, and "did not know of it" may be false.
            knew_first_reply=True)
        return
    if run is not None:
        # The attempt can have died between its publish and this.
        _close_autopilot_lines(run, run.interjections or [], persist_id=persist_correlation_id, session_id=session_id, knew_first_reply=True)
    # The reply is in history. The attempt may have died before it marked the with-you events it was shown.
    try:
        from orion.with_you.turn import mark_told_after_reply

        await mark_told_after_reply(correlation_id=persist_correlation_id, saved_now=True, bus=bus)
    except Exception:  # noqa: BLE001 -- a failed mark leaves the events untold; the next turn can still see them
        logger.warning("with_you_mark_told_failed corr=%s", persist_correlation_id, exc_info=True)
    session = str(session_id or "anonymous")
    await _publish_reply_say_act(bus, correlation_id=persist_correlation_id, session_id=session,
                                 source_label=source_label, prompt=user_message, turn_origin=turn_origin,
                                 client_meta=client_meta, durable=True)
    if promise_view is not None:
        await _publish_promise_acts(
            bus, correlation_id=persist_correlation_id, session_id=session, source_label=source_label,
            client_meta=client_meta, reflection=run.reflection, promise_view=promise_view, durable=True, turn_id=turn_id)


async def _publish_reply_say_act(
    bus: Any,
    *,
    correlation_id: str,
    session_id: str | None,
    source_label: str,
    prompt: str,
    turn_origin: str | None,
    client_meta: Mapping[str, Any] | None,
    durable: bool = False,
) -> bool:
    """Act ledger (rung 2): Orion's chat reply to Juniper is a ``say`` act.

    Opened once the reply is persisted. It expects Juniper to send another
    chat turn within JUNIPER_REPLY_HORIZON_SEC; orion-sql-writer's resolver
    closes it from chat_history_log (this turn's own row excluded by
    correlation id). Only Juniper's own hub turns: other chat_history sources
    and rows somebody else spoke (Orion too) are not replies to her. Best-effort, never raises.
    Gated by HUB_ACT_LEDGER_ENABLED. ``durable`` (chat.orion_turn): the turn can be sent again, so it is
    marked done AFTER the publish. A Hub killed in between opens the act twice, and the ledger keeps the
    first open of an act id; claimed first, the act would be lost. Live chat never touches the claims.
    """
    from orion.hub.chat_turn_idempotency import (
        EFFECT_REPLY_SAY_ACT,
        chat_turn_effect_done,
        claim_chat_turn_effect,
    )
    from scripts.settings import settings as hub_settings

    if not bool(getattr(hub_settings, "HUB_ACT_LEDGER_ENABLED", True)):
        return False
    said = said_at_door(source=source_label, prompt=prompt, turn_origin=turn_origin, client_meta=client_meta)
    if bus is None or source_label != "hub_orion" or not speaker_is_juniper(said.speaker):
        return False
    if durable and await chat_turn_effect_done(bus, effect=EFFECT_REPLY_SAY_ACT, chat_correlation_id=correlation_id):
        logger.info("reply_say_act_skipped_already_done corr=%s", correlation_id)
        return False
    try:
        from orion.grammar.acts import (
            JUNIPER_REPLY_BASIS,
            JUNIPER_REPLY_HORIZON_SEC,
            act_opened_event,
            build_act,
        )
        from orion.grammar.publish import publish_grammar_event

        act = build_act(
            actor="hub.chat_reply",
            verb="say",
            key=str(correlation_id),
            signal_id="juniper_replied",
            horizon_sec=JUNIPER_REPLY_HORIZON_SEC,
            basis=JUNIPER_REPLY_BASIS,
            object_ref="juniper",
            test_before=f"juniper_turn:{correlation_id}",
        )
        event = act_opened_event(
            act,
            source_service="orion-hub",
            source_component="unified_turn.reply_act",
            correlation_id=str(correlation_id),
            session_id=session_id,
        )
        await publish_grammar_event(bus, event, source_name="orion-hub")
        if durable:
            await claim_chat_turn_effect(bus, effect=EFFECT_REPLY_SAY_ACT, chat_correlation_id=correlation_id)
        return True
    except Exception as exc:  # noqa: BLE001 -- the reply is already delivered; the act is a trace
        logger.warning("reply_say_act_publish_failed corr=%s error=%s", correlation_id, exc)
        return False


# What Hub stamps on a message of hers from the car's checked socket: spoken, or typed there. Not ``car_clock``: Orion's own line.
_HER_WORDS_AT_THE_CAR = frozenset({"car_voice", "typed"})


def _promise_ledger_applies(utterance_origin: str | None, payload: Mapping[str, Any] | None, cfg: Any,
                            *, turn_origin: str | None = None) -> bool:
    """Whether this turn gets the pre-turn promise view, and so whether its reply can open promise acts.

    Juniper's own turn (``utterance_origin == "juniper"``) sent from a Hub browser surface
    (``is_browser_surface_turn``: the payload carries ``surface_context``, the rule the report's guard
    counts by, ``JUNIPER_INGRESS_PREDICATE``), with both ledger flags on. Orion's own turns (curiosity,
    session round-ups, Prime's ``intention.carry``) are ``utterance_origin="orion"``; ``/api/chat`` turns
    (a coding session's note, an eval) carry no surface. Neither is a promise made to Juniper.

    What she says at the car counts too (Orion's third review, PR #6001): the car names no surface, but Hub stamps
    ``turn_origin`` on that socket only. This gives the turn no right over the car or a pursuit: those are
    ``live_turns.LiveTurn``, where such a turn stays ``at_the_car``."""
    from orion.regulation.juniper_turns import is_browser_surface_turn

    return (utterance_origin == "juniper" and (is_browser_surface_turn(payload) or turn_origin in _HER_WORDS_AT_THE_CAR)
            and bool(getattr(cfg, "HUB_PROMISE_LEDGER_ENABLED", True))
            and bool(getattr(cfg, "HUB_ACT_LEDGER_ENABLED", True)))


def _log_promise_ledger_skip(promise_view: Any, correlation_id: str, reason: str) -> None:
    """One ``promise_ledger ... outcome=skipped`` line for a turn that read the view and ends before the
    ledger step (not persisted, harness timeout or error, interrupted). No view: no line."""
    if promise_view is not None:
        logger.info("promise_ledger corr=%s outcome=skipped reason=%s", correlation_id, reason)
        _promise_turn_mark("logged")


# Per-turn promise-ledger bookkeeping for ``execute_unified_turn``: whether the turn read the view and
# whether its one ``promise_ledger`` line is already written (or handed to the background task).
_PROMISE_TURN: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("promise_turn", default=None)


def _promise_turn_mark(key: str, correlation_id: str | None = None) -> None:
    state = _PROMISE_TURN.get()
    if state is not None:
        state[key] = True
        if correlation_id is not None:
            state["corr"] = correlation_id


async def execute_unified_turn(**kwargs: Any) -> list[dict[str, Any]]:
    """The unified turn (``_execute_unified_turn_body``, same keyword arguments) plus one promise-ledger guarantee: a
    turn that read the promise view and ends by a raise or a cancel anywhere before its ledger line (the
    browser left, Hub shut down, a request that fails validation) logs ``outcome=skipped
    reason=interrupted``, so no viewed turn ends silent (Orion's PR #3598 third-round question 1)."""
    from orion.regulation.juniper_turns import is_browser_surface_turn

    state: dict[str, Any] = {"viewed": False, "logged": False, "corr": None}
    token = _PROMISE_TURN.set(state)
    # Listed while it runs, so POST /api/body/move can ask "is this id a live turn Juniper typed?" (issue #4932).
    # surface_context is written by the client, so it is not enough alone: Orion's sandbox (harness governor,
    # a Docker network) can post /api/chat with one. The ingress decides caller_outside_docker from the
    # caller's address (scripts/docker_caller_guard.py); any caller that does not pass it is not Juniper's.
    caller_outside_docker = bool(kwargs.pop("caller_outside_docker", False))
    payload = kwargs.get("payload")
    surface = (payload or {}).get("surface_context") if isinstance(payload, Mapping) else None
    # The retro game panel's chat box is a game sitting, not a chat about the car (Orion's review, PR #4960).
    retro = isinstance(surface, Mapping) and surface.get("surface") == "retro"
    # Only a turn of the car's socket has a turn_origin (Hub stamps it there). What was said at the car moves nothing,
    # whatever surface the message claims.
    at_the_car = bool(kwargs.get("turn_origin"))
    browser_turn_outside_docker = (caller_outside_docker and kwargs.get("utterance_origin") == "juniper"
                                   and is_browser_surface_turn(payload) and not retro and not at_the_car)
    frames: list[dict[str, Any]] = []
    try:
        with live_turns.opened(kwargs.get("correlation_id"), browser_turn_outside_docker=browser_turn_outside_docker,
                               at_the_car=at_the_car, origin=kwargs.get("utterance_origin")):
            try:
                frames = await _execute_unified_turn_body(**kwargs)
            except _AnotherListener:
                # The second start is fenced from its first line, so nothing that was read for Juniper goes on. It is heard only once.
                logger.info("unified_turn_started_again corr=%s reason=another_listener", kwargs.get("correlation_id"))
                kwargs["emit_observation_fn"] = lambda **_kw: None
                frames = await _execute_unified_turn_body(**kwargs, again=True)
            return frames
    except BaseException:
        if state["viewed"] and not state["logged"]:
            logger.info("promise_ledger corr=%s outcome=skipped reason=interrupted", state["corr"])
        raise
    finally:
        _PROMISE_TURN.reset(token)
        message_id = kwargs.get("persist_correlation_id") or kwargs.get("correlation_id")
        if kwargs.get("utterance_origin") == "juniper" and message_id and not any(f.get("type") == "final" for f in frames):
            # On every way in, also one that keeps no quick ack of its own (the page's HTTP way): the next turn is told instead.
            from scripts.autopilot_lines import autopilot_lines

            autopilot_lines.give_back(str(message_id))


# Background promise-act publishes (held so a task is not garbage-collected mid-flight).
_PROMISE_ACT_TASKS: set[asyncio.Task] = set()


async def _publish_promise_acts(
    bus: Any,
    *,
    correlation_id: str,
    session_id: str | None,
    source_label: str,
    client_meta: Mapping[str, Any] | None,
    reflection: Any,
    promise_view: Any = None,
    durable: bool = False,
    turn_id: str | None = None,
) -> dict[str, int] | None:
    """Intention ledger D2 (shadow until #3531): the promise acts of the reply Juniper just got.

    Only Juniper's own turns: the caller passes the pre-turn ``promise_view`` only when
    ``_promise_ledger_applies`` (Juniper's turn from a Hub browser surface or the car, the same rule as the judge's
    view and the report's guard), and the reply act's guards
    (hub_orion, not unsolicited) apply too, except that a rest note's reply counts (orion/rest_mode/notes.py). Opens one ``hub.promise``
    act per firm promise in this reply and one per earlier offer this message accepted; closes each
    promise the judge marked kept with a delivering quote (orion/hub/promise_ledger.py). Best-effort,
    never raises. Runs as a background task, so the reply never waits on it. Gated by
    HUB_PROMISE_LEDGER_ENABLED and HUB_ACT_LEDGER_ENABLED. ``durable``: as in ``_publish_reply_say_act``.
    ``turn_id``: the attempt that made the promises, when it is not the message id; its turn record holds the quotes.
    """
    from scripts.settings import settings as hub_settings

    if not (bool(getattr(hub_settings, "HUB_PROMISE_LEDGER_ENABLED", True))
            and bool(getattr(hub_settings, "HUB_ACT_LEDGER_ENABLED", True))):
        skip = "flag_off"
    elif bus is None:
        skip = "no_bus"
    elif promise_view is None:
        skip = "no_view"
    elif source_label not in ("hub_orion", REST_NOTE_SOURCE):  # a promise made before a rest is still a promise to her
        skip = "not_hub_orion"
    elif str((client_meta or {}).get("unsolicited") or "").lower() == "true" or (client_meta or {}).get("unsolicited") is True:
        skip = "unsolicited"
    elif reflection is None:
        skip = "no_reflection"
    else:
        skip = None
    if skip is not None:
        # One line per skipped turn too (Orion's PR #3561 question 1): a turn the ledger skipped
        # says why, so "skipped" and "never ran" are told apart.
        logger.info("promise_ledger corr=%s outcome=skipped reason=%s", correlation_id, skip)
        return None
    from orion.hub.chat_turn_idempotency import (
        EFFECT_PROMISE_ACTS,
        chat_turn_effect_done,
        claim_chat_turn_effect,
    )

    # Per attempt, unlike the reply act: each attempt's promises are its own, and only the saved attempt's count. Per
    # message, an attempt that was replaced would keep the saved reply's promises from opening (PR #5763 review).
    done_key = turn_id or correlation_id
    if durable and await chat_turn_effect_done(bus, effect=EFFECT_PROMISE_ACTS, chat_correlation_id=done_key):
        logger.info("promise_ledger corr=%s outcome=skipped reason=already_done", correlation_id)
        return None
    try:
        from orion.hub.promise_ledger import publish_promise_acts

        # The offers the judge was shown come from the same pre-turn read: one read, so an accepted
        # quote always maps to the ref the judge saw.
        counts = await publish_promise_acts(bus, correlation_id=str(correlation_id), session_id=session_id,
                                            reflection=reflection, prior_offers=list(promise_view.offers),
                                            open_promises=[(p.id, p.quote) for p in promise_view.open_promises],
                                            turn_id=turn_id, offers_reply=getattr(promise_view, "offers_reply", None))
        if durable and not counts.get("failed"):
            await claim_chat_turn_effect(bus, effect=EFFECT_PROMISE_ACTS, chat_correlation_id=done_key)
        return counts
    except Exception as exc:  # noqa: BLE001 -- a background trace; never fails the turn
        logger.warning("promise_acts_failed corr=%s error=%s", correlation_id, exc)
        logger.info("promise_ledger corr=%s outcome=failed reason=%s", correlation_id, type(exc).__name__)
        return None


# Draft-first display (spec L8). The relay queue item the governor's draft
# preview becomes (services/orion-hub/scripts/harness_step_relay.py), and the
# WebSocket frame type the browser renders as a provisional Orion message.
# The frame carries the text under `draft_text`, never `llm_response`/`text`,
# so a browser running older JS ignores it instead of rendering a second bubble.
DRAFT_PREVIEW_ITEM_KIND = "draft_preview"
DRAFT_PREVIEW_FRAME_TYPE = "draft_preview"


def draft_preview_frame(item: Mapping[str, Any], *, correlation_id: str) -> dict[str, Any] | None:
    text = item.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    return {
        "type": DRAFT_PREVIEW_FRAME_TYPE,
        "correlation_id": correlation_id,
        "draft_text": _with_overflow_hint(text) or text,
    }


def annotate_frames_after_draft(
    frames: list[dict[str, Any]], *, shown_draft_text: str
) -> dict[str, Any]:
    """Tell the browser how the turn's outcome relates to the draft it shows.

    Mutates the final / turn_error frames in place and returns a summary for
    logging. `revised` is computed from the text actually shown versus the
    text actually delivered, not from the governor's own flags, so it can only
    claim a revision the person could see.
    """
    summary: dict[str, Any] = {"revised": False, "revised_reason": None, "outcome": "none"}
    for frame in frames:
        ftype = frame.get("type")
        if ftype == "final":
            final_text = str(frame.get("llm_response") or "")
            revised = final_text.strip() != shown_draft_text.strip()
            reason = None
            if revised:
                # A repair reason names the edit only when the repair ran; a skip reason
                # (strain_only_not_repaired, #3618) never explains a changed text.
                ran = frame.get("response_repair_ran") is not False
                reason = str((ran and frame.get("response_repair_reason")) or "finalize_changed")
            frame["replaces_draft"] = True
            frame["revised"] = revised
            frame["revised_reason"] = reason
            summary = {"revised": revised, "revised_reason": reason, "outcome": "final"}
        elif ftype in ("turn_error", "turn_deferred"):
            frame["draft_shown"] = True
            if summary["outcome"] == "none":
                summary = {"revised": False, "revised_reason": None, "outcome": str(ftype)}
    return summary


async def run_unified_turn(
    websocket: _WebSocketLike,
    *,
    bus: Any,
    correlation_id: str,
    session_id: str | None,
    user_message: str,
    payload: dict[str, Any] | None = None,
    continuity_messages: list[dict[str, Any]] | None = None,
    with_biometrics: Callable[[dict[str, Any], Any], Awaitable[dict[str, Any]]] | None = None,
    biometrics_cache: Any = None,
    harness_rpc_bus: Any | None = None,
    harness_step_relay: Any | None = None,
    client_meta: dict[str, Any] | None = None,
    utterance_origin: str | None = "juniper",
    caller_outside_docker: bool = False,
    turn_origin: str | None = None,
    user_sent_at: str | None = None,
    persist_correlation_id: str | None = None,
    stored_user_message: str | None = None,
    chat_retry_remains: bool = False,
    persist_attempt: int | None = None,
    listener: ListenerV1 | None = None,
    door: str | None = None,
    stored_ids: StoredIds | None = None,
    at_the_door: Any = None,
    said: SaidV1 | None = None,
) -> list[dict[str, Any]]:
    """Execute unified turn and emit WS frames. ``listener``, ``door``, ``stored_ids``, ``at_the_door``, ``said``: as for
    ``execute_unified_turn``.

    The last four are for one attempt of a durable chat message (scripts/durable_chat_delivery.py): see
    ``_publish_unified_turn_chat_history``.

    ``user_sent_at``: when her message came off the socket, which is before any wait for its lane.

    ``utterance_origin``: "juniper" for her own turn (the default). None for a speaker who is not known to be
    her: a guest typing in the game page's chat box (game company patch 3), like a relayed third-party room
    turn on the HTTP path (scripts/api_routes.py).

    ``turn_origin`` (issue #5034): car_clock / car_voice / typed on a car-session
    turn, persisted on the chat_history_log row. Leave None for browser turns.

    With HUB_UNIFIED_DRAFT_FIRST_ENABLED (spec L8) the governor's pre-judge
    draft is forwarded as a `draft_preview` frame the moment it arrives, and
    the final frame is annotated (`replaces_draft`/`revised`/`revised_reason`)
    so the browser swaps it in place. Logs `unified_turn_first_visible` and
    `unified_turn_final_visible` (corr, elapsed_ms) as the before/after
    measure, plus `unified_turn_revision` when the shown text changed.
    """
    from scripts.settings import settings as hub_settings

    if at_the_door is not None:
        bus = quiet(bus, when=at_the_door.not_kept)    # the step frames below are published from here
    turn_started = time.monotonic()
    draft_first = bool(getattr(hub_settings, "HUB_UNIFIED_DRAFT_FIRST_ENABLED", False)) and (
        harness_step_relay is not None
    )
    shown_draft: dict[str, Any] = {}
    step_queue: asyncio.Queue | None = None
    drain_task: asyncio.Task | None = None
    cockpit_run_holder: dict[str, Any] = {}

    def _elapsed_ms() -> int:
        return int((time.monotonic() - turn_started) * 1000)

    async def _send_ws(frame: dict[str, Any]) -> None:
        outbound = frame
        if with_biometrics is not None:
            outbound = await with_biometrics(frame, cache=biometrics_cache)
        await websocket.send_json(outbound)

    async def cockpit_sink(frames: list[dict[str, Any]]) -> None:
        await publish_cockpit_frames(bus, frames)
        for frame in frames:
            try:
                await _send_ws(frame)
            except Exception:
                logger.warning(
                    "cockpit ws send failed corr=%s kind=%s",
                    correlation_id,
                    frame.get("kind"),
                    exc_info=True,
                )

    async def _emit_relay_frame(frame: dict[str, Any]) -> None:
        if frame.get("kind") == DRAFT_PREVIEW_ITEM_KIND:
            draft_frame = draft_preview_frame(frame, correlation_id=correlation_id) if draft_first else None
            if draft_frame is None or shown_draft:
                return
            await _send_ws(draft_frame)
            shown_draft["text"] = draft_frame["draft_text"]
            shown_draft["elapsed_ms"] = _elapsed_ms()
            logger.info(
                "unified_turn_first_visible corr=%s kind=draft_preview elapsed_ms=%s chars=%s",
                correlation_id,
                shown_draft["elapsed_ms"],
                len(shown_draft["text"]),
            )
            return
        if frame.get("kind") == "claude_step":
            step = frame.get("step")
            step_dict = step if isinstance(step, dict) else {}
            is_motor_boot = step_dict.get("_cockpit") == COCKPIT_MOTOR_BOOT_MARKER
            # Marker steps are cockpit records, not motor steps: never shown as a step in chat.
            if not is_motor_boot and step_dict.get("_cockpit") != COCKPIT_WORKING_NOTES_MARKER:
                await _send_ws(frame)
            try:
                # Hub already recorded motor_boot pre-dispatch; ignore governor's
                # duplicate marker step so Soft HUD does not get two boot beads.
                hop_frame = emit_motor_hop_from_claude_step(
                    correlation_id,
                    frame,
                    motor_boot_already_recorded=bool(
                        cockpit_run_holder.get("motor_boot_recorded")
                    ),
                )
                if hop_frame is not None:
                    await cockpit_sink([hop_frame])
            except Exception:
                logger.warning(
                    "cockpit hop emit failed corr=%s",
                    correlation_id,
                    exc_info=True,
                )
            return
        await _send_ws(frame)

    drain_stop = asyncio.Event()
    if harness_step_relay is not None:
        step_queue = asyncio.Queue(maxsize=256)

        async def _drain_harness_steps() -> None:
            assert step_queue is not None
            while True:
                if drain_stop.is_set() and step_queue.empty():
                    return
                try:
                    frame = await asyncio.wait_for(step_queue.get(), timeout=0.05)
                except asyncio.TimeoutError:
                    continue
                # Await on the drain task itself so stop+flush finishes the
                # current hop (including next_seq) before finalize. Do not
                # shield: a drain cancel would otherwise leave next_seq
                # running in the background racing finalize hops.
                await _emit_relay_frame(frame)

        drain_task = asyncio.create_task(
            _drain_harness_steps(),
            name=f"harness-steps-{correlation_id}",
        )

    turn_exc: BaseException | None = None
    frames: list[dict[str, Any]] = []
    try:
        frames = await execute_unified_turn(
            bus=bus,
            reading_context="unified_chat",
            correlation_id=correlation_id,
            session_id=session_id,
            user_message=user_message,
            payload=payload,
            continuity_messages=continuity_messages,
            harness_rpc_bus=harness_rpc_bus,
            harness_step_relay=harness_step_relay,
            harness_step_queue=step_queue,
            cockpit_sink=cockpit_sink,
            cockpit_run_holder=cockpit_run_holder,
            utterance_origin="juniper" if utterance_origin == "juniper" else None,
            client_meta=client_meta,
            draft_preview=draft_first,
            caller_outside_docker=caller_outside_docker,
            turn_origin=turn_origin,
            user_sent_at=user_sent_at,
            persist_correlation_id=persist_correlation_id,
            stored_user_message=stored_user_message,
            chat_retry_remains=chat_retry_remains,
            persist_attempt=persist_attempt,
            listener=listener,
            door=door,
            stored_ids=stored_ids,
            at_the_door=at_the_door,
            said=said,
        )
    except Exception as exc:  # noqa: BLE001 -- re-raised below, after the drain flush
        # Held until the step drain has flushed, so a draft still queued is
        # sent before (not after) the error frame that settles it.
        turn_exc = exc
    finally:
        if harness_step_relay is not None and step_queue is not None:
            drain_stop.set()
            if drain_task is not None:
                try:
                    await asyncio.wait_for(drain_task, timeout=2.0)
                except asyncio.TimeoutError:
                    drain_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await drain_task
                except Exception:
                    logger.warning(
                        "harness step drain failed corr=%s",
                        correlation_id,
                        exc_info=True,
                    )
            while True:
                try:
                    frame = step_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                try:
                    await _emit_relay_frame(frame)
                except Exception:
                    logger.warning(
                        "harness step leftover emit failed corr=%s",
                        correlation_id,
                        exc_info=True,
                    )
            # Unregister only AFTER drain flush so late governor steps that
            # arrived while RPC was returning still land in Soft HUD.
            harness_step_relay.unregister_queue(correlation_id, step_queue)
            harness_step_relay.forget(correlation_id)
    if turn_exc is not None:
        if shown_draft:
            # Otherwise the browser's draft bubble would read "still being
            # checked" forever: no final/turn_error ever names this turn.
            with contextlib.suppress(Exception):
                await _send_ws(
                    {
                        "type": "turn_error",
                        "correlation_id": correlation_id,
                        "phase": "hub",
                        "error": "hub_turn_failed",
                        "finalize_ran": False,
                        "draft_shown": True,
                    }
                )
        raise turn_exc
    has_final = any(frame.get("type") == "final" for frame in frames)
    if shown_draft:
        draft_outcome = annotate_frames_after_draft(frames, shown_draft_text=str(shown_draft["text"]))
        if draft_outcome["revised"]:
            logger.info(
                "unified_turn_revision corr=%s reason=%s draft_visible_ms=%s",
                correlation_id,
                draft_outcome["revised_reason"],
                _elapsed_ms() - int(shown_draft["elapsed_ms"]),
            )
    elif has_final:
        logger.info(
            "unified_turn_first_visible corr=%s kind=final elapsed_ms=%s",
            correlation_id,
            _elapsed_ms(),
        )
    for frame in frames:
        await _send_ws(frame)
    if has_final:
        logger.info(
            "unified_turn_final_visible corr=%s elapsed_ms=%s draft_shown=%s revised=%s",
            correlation_id,
            _elapsed_ms(),
            bool(shown_draft),
            any(bool(frame.get("revised")) for frame in frames),
        )
    try:
        run_dump = cockpit_run_holder.get("run")
        if isinstance(run_dump, dict) and any(frame.get("type") == "final" for frame in frames):
            await cockpit_sink(emit_slice_a_finalize_hops(correlation_id, run_dump))
        else:
            await cockpit_sink([timeline_complete_frame(correlation_id)])
    except Exception:
        logger.warning(
            "cockpit finalize emit failed corr=%s",
            correlation_id,
            exc_info=True,
        )
    # Mirror the classic lane contract (websocket_handler emits {"state": "idle"} at end of
    # turn): the Hub status line is set to "Sent..." on send and only resets to "Ready." when
    # a frame carries state 'idle'. The unified terminal frames omit state, so emit a trailing
    # idle-state frame to unstick the status after the turn completes.
    idle_frame: dict[str, Any] = {"state": "idle"}
    if with_biometrics is not None:
        idle_frame = await with_biometrics(idle_frame, cache=biometrics_cache)
    await websocket.send_json(idle_frame)
    return frames
