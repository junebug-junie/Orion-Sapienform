"""The thin turn: a short answer from Orion in seconds, with a real stance and a working no.

Design: docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md. Two doors use this one path: the car's clock
lines and Fluid in Hub (``services/orion-hub/scripts/websocket_handler.py``). A door calls ``run_thin_turn`` and, when it
answers ``escalate``, runs the unified turn exactly as it did before this existed.

1. The normal ``stance_react``, on the ``thin_turn`` route: Orion's main model, as every other stance of a chat turn.
2. ``choose_depth`` reads that stance and typed fields. It never reads her words.
3. The ``thin_reply`` verb writes one or two sentences, or says no, or asks for the full turn.
4. The door shows and speaks it. Then the turn is recorded once, with ``client_meta.turn_depth``.

Nothing is shown, spoken or recorded before the path is settled, so an escalated turn leaves no trace here. The two
services that work on the stance hold what they would store as Orion's until ``_keep_stance`` says that it was answered with
(orion/cognition/thin_turn_hold.py): one thrown away after an escalate, a timeout or a Stop never counts. The decision
itself this module publishes, a no before it is shown. Anything that fails, times out or is unclear escalates. Only a chosen
refuse is Orion's no; a failed stance is not.
The main model answers one call at a time and never cuts one short. So orion-mind is told that a turn of hers is on
(``POST /turns/live``), and Orion Prime starts no thought until this path is done. A thought that was already running keeps the
card, and orion-mind throws its result away.
This path has no motor and no entry in ``live_turns``, so it can not move the car.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

import httpx
from pydantic import ValidationError

from orion.cognition.thin_turn_hold import THIN_STANCE_WAIT_SEC, THIN_TURN_KEPT_CHANNEL, THIN_TURN_KEPT_KIND
from orion.harness.finalize import sensitive_turn_reason
from orion.harness.prefix import format_recent_turns
from orion.harness.repair import map_repair_pressure_contract
from orion.hub import turn_orchestrator as unified
from orion.hub.association import build_hub_association_bundle
from orion.hub.chat_route import CHAT_ROUTE_THIN_TURN
from orion.hub.chat_turn_idempotency import FACT_CONVERSATION_PHASE, FACT_FIRST_REPLY, keep_chat_turn_fact
from orion.hub.cockpit_emit import begin_cockpit_timeline, emit_stance_hops, publish_cockpit_frames, timeline_complete_frame
from orion.hub.turn_depth import depth_meta, turn_depth_hop
from orion.llm.routes import THIN_STANCE_ROUTE
from orion.schemas.pre_turn_appraisal import TurnAppraisalBundleV1
from orion.schemas.thin_turn import (
    ESCALATE, THIN_REPLY, THIN_REPLY_VERB, THIN_THEN_DEEP, ThinReplyV1, ThinSurface, ThinTurnKeptV1, TurnDepthV1,
)
from orion.schemas.thought import StanceReactRequestV1, ThoughtEventV1, refusal_words

logger = logging.getLogger("orion.hub.thin_turn")

EXEC_REQUEST_CHANNEL = "orion:cortex:exec:request:chat"
EXEC_RESULT_PREFIX = "orion:exec:result"
THOUGHT_ARTIFACT_CHANNEL = "orion:thought:artifact"
# THIN_STANCE_WAIT_SEC, 60 s: the pre-turn check, the context and the stance call together. After it the unified turn answers.
# Both from docs/superpowers/specs/2026-12-29-fluid-main-model-test.md: the shortest multiple of 5 s that at most 5% of the turns pass.
# Usually it is 17 s and 7 s. The rest is a card that somebody else has: the full turn would wait for the same card.
THIN_REPLY_WAIT_SEC = 60.0
THIN_REPLY_MAX_TOKENS = 220
LIVE_TURN_ROUTE = "/turns/live"    # orion-mind
LIVE_MARK_TIMEOUT_SEC = 2.0
# Both waits, and time to start the deeper turn. A mark whose end is lost runs out by itself.
LIVE_MARK_SEC = THIN_STANCE_WAIT_SEC + THIN_REPLY_WAIT_SEC + 10.0
# After an escalate her turn goes on: the full turn marks itself, but only after its own pre-turn check (3 s, p90 6 s).
LIVE_MARK_ESCALATED_SEC = 15.0
RECENT_MESSAGES = 8    # the last four turns
RECENT_MESSAGE_MAX_CHARS = 400
MEMORY_MAX_CHARS = 1200

_REPLY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"disposition": {"type": "string", "enum": ["speak", "refuse", "escalate"]}, "text": {"type": "string"}},
    "required": ["disposition", "text"],
    "additionalProperties": False,
}


@dataclass
class ThinTurn:
    """One message, as its door has it."""

    message_id: str
    surface: ThinSurface
    user_message: str
    session_id: Optional[str]
    sent_at: str
    # This conversation, ending with the message itself.
    continuity: Sequence[dict[str, Any]] = ()
    payload: Mapping[str, Any] = field(default_factory=dict)
    client_meta: Mapping[str, Any] = field(default_factory=dict)
    # "juniper" for her own message. None for a clock line: Orion's own, and the instruction is nobody's words.
    utterance_origin: Optional[str] = None
    turn_origin: Optional[str] = None
    mode: str = "fluid"

    @property
    def clock_line(self) -> bool:
        return self.turn_origin == "car_clock"


@dataclass
class ThinOutcome:
    depth: TurnDepthV1
    # What the page got; empty when the turn escalates or was stopped.
    frames: list[dict[str, Any]] = field(default_factory=list)
    text: str = ""
    stopped: bool = False

    @property
    def escalates(self) -> bool:
        return self.depth.depth == ESCALATE and not self.stopped


@dataclass
class _Thinking:
    """What the turn has so far. It is filled in as it goes, so a timeout still leaves what was known."""

    bundle: Optional[TurnAppraisalBundleV1] = None
    thought: Optional[ThoughtEventV1] = None
    stance_request: Optional[StanceReactRequestV1] = None
    failure: Optional[str] = None
    stance_ms: Optional[int] = None
    reply_ms: Optional[int] = None


def deep_correlation_id(message_id: str) -> str:
    """The id of the deeper reply behind ``message_id``. The same message always gets the same one."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"orion:thin_then_deep:{message_id}"))


def _rpc_correlation_id(message_id: str) -> str:
    """The thin calls' own id. cortex-exec keeps a turn's prepared stance context by correlation id, and an escalated
    turn asks again under ``message_id``: it must not be handed the thin turn's context."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"orion:thin_turn:{message_id}"))


_MARKS: set["asyncio.Task[Any]"] = set()    # asyncio holds a task only weakly


def _mind_transport() -> Optional[httpx.AsyncBaseTransport]:
    """Seam for tests. None in production."""
    return None


async def _tell_mind(turn: ThinTurn, settings: Any, seconds: float, held_s: float = 0.0) -> bool:
    """Never raises. Under the thin id: the full turn after an escalate marks itself under the message's own.
    One log line per mark, taken or not: a first mark not told means Prime was not held back, and ``held_s`` of the last one is what
    the turn cost Prime."""
    base = str(getattr(settings, "HUB_MIND_URL", "") or "").rstrip("/")
    if not base:
        return False
    try:
        async with httpx.AsyncClient(base_url=base, timeout=LIVE_MARK_TIMEOUT_SEC, transport=_mind_transport()) as client:
            answer = await client.post(LIVE_TURN_ROUTE, json={"correlation_id": _rpc_correlation_id(turn.message_id), "seconds": seconds})
        why = "" if answer.status_code == 200 else f"status={answer.status_code}"
    except Exception as exc:  # noqa: BLE001 -- the turn goes on; Prime may take the card beside it
        why = f"err={type(exc).__name__}"
    if why:
        logger.warning("thin_turn_live_mark_not_told corr=%s seconds=%s %s", turn.message_id, seconds, why)
    else:
        logger.info("thin_turn_live_mark_told corr=%s seconds=%s held_s=%.1f", turn.message_id, seconds, held_s)
    return not why


def _hold_prime_back(turn: ThinTurn, settings: Any) -> Callable[[float], None]:
    """Mark the turn beside its first step, never waited for. The returned call sets what is left of the mark in seconds
    (0: it is over), after the start has landed."""
    over, left = asyncio.Event(), [0.0]

    async def mark() -> None:
        told, since = await _tell_mind(turn, settings, LIVE_MARK_SEC), time.monotonic()
        await over.wait()
        # What is over, if the first mark was taken, and what this one adds.
        await _tell_mind(turn, settings, left[0], (min(time.monotonic() - since, LIVE_MARK_SEC) if told else 0.0) + left[0])

    def end(seconds: float) -> None:
        left[0] = seconds
        over.set()

    task = asyncio.create_task(mark(), name=f"thin-turn-live-{turn.message_id}")
    _MARKS.add(task)
    task.add_done_callback(_MARKS.discard)
    return end


def choose_depth(
    thought: Optional[ThoughtEventV1], *, clock_line: bool, failure: Optional[str] = None,
    repair_contract: Optional[dict[str, Any]] = None, can_go_deep: bool = True,
) -> tuple[str, str]:
    """(path, reason code). Typed fields only; every doubt is ``escalate``."""
    if thought is None or failure:
        return ESCALATE, failure or "stance_unavailable"
    if thought.stance_failed:
        return ESCALATE, "stance_failed"
    if thought.disposition == "refuse":
        return THIN_REPLY, "stance_refused"
    if thought.disposition != "proceed":
        return ESCALATE, "stance_defer"
    sensitive = sensitive_turn_reason(thought=thought, repair_overlay=map_repair_pressure_contract(repair_contract))
    if sensitive:
        return ESCALATE, f"sensitive_{sensitive}"
    needs = thought.stance_harness_slice.needs
    if needs is None:
        return ESCALATE, "needs_unknown"
    for need in ("move", "look"):
        if need in needs:
            return ESCALATE, f"needs_{need}"
    if needs and not clock_line:
        return (THIN_THEN_DEEP if can_go_deep else ESCALATE), f"needs_{'_'.join(sorted(needs))}"
    return THIN_REPLY, "clock_line" if clock_line else "needs_nothing"


async def _ask_stance(turn: ThinTurn, state: _Thinking, *, bus: Any, settings: Any) -> None:
    from scripts.thought_client import ThoughtClient

    if not turn.clock_line:
        state.bundle, texture = await unified._run_pre_turn_appraisal(
            bus=bus, correlation_id=turn.message_id, session_id=turn.session_id, user_message=turn.user_message,
            continuity_messages=list(turn.continuity), settings=settings, publish=False)
        if texture.get("status") == "failed":    # whether the turn is sensitive is not known
            state.failure = "appraisal_failed"
            return
    rpc_id = _rpc_correlation_id(turn.message_id)
    stance_inputs = unified.build_stance_inputs(
        user_message=turn.user_message, utterance_origin=turn.utterance_origin, turn_origin=turn.turn_origin)
    unified.add_recent_conversation(stance_inputs, unified.recent_turns_before(turn.user_message, turn.continuity))
    state.stance_request = StanceReactRequestV1(
        correlation_id=rpc_id, session_id=turn.session_id, user_message=turn.user_message,
        association=build_hub_association_bundle(correlation_id=rpc_id, repair_bundle=state.bundle),
        repair_bundle=state.bundle, stance_inputs=stance_inputs,
        llm_route=THIN_STANCE_ROUTE,
        turn_workflow=unified.turn_workflow_label(
            dict(turn.payload), reading_only=False, utterance_origin=turn.utterance_origin))
    result = await ThoughtClient(bus).react(state.stance_request, correlation_id=rpc_id, timeout_sec=THIN_STANCE_WAIT_SEC)
    state.thought, state.failure = result.thought, result.failure_reason if result.thought is None else None
    if state.thought is not None and not (state.thought.recorded_by_caller or state.thought.stance_failed):
        # An orion-thought from before the thin turn: it has stored this stance as a decision under the thin id. The
        # unified turn answers, so no decision is stored twice and no no is stored as a go-ahead.
        state.failure = "stance_worker_too_old"


def _reply_context(turn: ThinTurn, thought: ThoughtEventV1, *, deeper: bool) -> dict[str, Any]:
    brief = thought.stance_harness_slice
    recent = format_recent_turns(
        unified.recent_turns_before(turn.user_message, turn.continuity, max_messages=RECENT_MESSAGES),
        now=datetime.now(timezone.utc), max_content_chars=RECENT_MESSAGE_MAX_CHARS)
    capsule = thought.grounding_capsule
    # What this stance's own recall found, without lived memory (orion-cortex-exec leaves it out on this route).
    memory = str(getattr(capsule, "memory_digest", None) or "").strip()[:MEMORY_MAX_CHARS]
    return {
        "user_message": turn.user_message,
        "raw_user_text": turn.user_message,
        "session_id": turn.session_id,
        "turn_kind": "clock" if turn.clock_line else "juniper",
        "thin_stance": {
            "imperative": thought.imperative, "tone": thought.tone, "answer_strategy": brief.answer_strategy,
            "response_hazards": "; ".join(brief.response_hazards[:4]),
        },
        "recent_conversation": "\n".join(recent),
        "memory_digest": memory,
        "deeper_reply_follows": deeper,
        "max_tokens": THIN_REPLY_MAX_TOKENS,
        "structured_output_schema": _REPLY_SCHEMA,
        "structured_output_schema_name": "ThinReplyV1",
        "structured_output_method": "json_object_schema",
        "structured_output_thinking_policy": "disabled_for_artifact",
        "chat_template_kwargs": {"enable_thinking": False},
    }


async def _ask_reply(turn: ThinTurn, thought: ThoughtEventV1, *, deeper: bool, bus: Any, settings: Any) -> ThinReplyV1:
    """Orion's short reply. Raises on anything that is not one."""
    from orion.cognition.cortex_payload_extract import extract_cortex_answer_text, looks_like_error_text
    from orion.cognition.plan_loader import build_plan_for_verb
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest

    rpc_id = _rpc_correlation_id(turn.message_id)
    request = PlanExecutionRequest(
        plan=build_plan_for_verb(THIN_REPLY_VERB, mode="quick"),
        args=PlanExecutionArgs(request_id=rpc_id, trigger_source=settings.SERVICE_NAME,
                               extra={"lane": "quick", "llm_route": THIN_STANCE_ROUTE}),
        context={**_reply_context(turn, thought, deeper=deeper), "metadata": {"correlation_id": rpc_id, "surface": turn.surface}})
    reply_channel = f"{EXEC_RESULT_PREFIX}:{uuid.uuid4()}"
    message = await bus.rpc_request(
        EXEC_REQUEST_CHANNEL,
        BaseEnvelope(kind=request.kind, correlation_id=rpc_id, reply_to=reply_channel, payload=request.model_dump(mode="json"),
                     source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION, node=settings.NODE_NAME)),
        reply_channel=reply_channel, timeout_sec=THIN_REPLY_WAIT_SEC)
    decoded = bus.codec.decode(message.get("data"))
    if not decoded.ok:
        raise ValueError("thin_reply_undecodable")
    payload = decoded.envelope.payload if isinstance(decoded.envelope.payload, dict) else {}
    result = payload.get("result")
    text = str(extract_cortex_answer_text(result if isinstance(result, dict) else payload) or "").strip()
    if not text or looks_like_error_text(text):
        raise ValueError("thin_reply_empty")
    answer = json.loads(text)
    reply = ThinReplyV1(disposition=answer["disposition"], text=answer.get("text") or "", stance_ref=thought.event_id)
    if looks_like_error_text(reply.text):
        raise ValueError("thin_reply_error_text")
    return reply


def _refuse_frame(turn: ThinTurn, thought: ThoughtEventV1, words: Optional[str]) -> dict[str, Any]:
    """Orion's no, in the frame the unified turn already uses for it. ``words``: said by the short reply, not the stance."""
    frame = unified._thought_deferred_frame(thought, correlation_id=turn.message_id)
    return frame if words is None else {**frame, "disposition": "refuse", "reason": words}


async def run_thin_turn(
    turn: ThinTurn,
    *,
    bus: Any,
    settings: Any,
    show: Callable[[list[dict[str, Any]], str], Awaitable[None]],
    start_deep: Optional[Callable[[str, str], Awaitable[bool]]] = None,
    stopped: Callable[[], bool] = lambda: False,
    send_hops: Optional[Callable[[list[dict[str, Any]]], Awaitable[None]]] = None,
) -> ThinOutcome:
    """Answer ``turn`` on the short path, or say that the unified turn must.

    ``show(frames, text)`` puts the reply on the page and speaks ``text``. ``start_deep(deep_id, first_reply)`` starts the
    deeper turn and says whether it did; without it a turn that needs a tool or memory escalates. ``stopped()``: she took
    the message back."""
    # A clock line is Orion's own: it is no turn of hers, and Prime does not step back for it.
    done = (lambda _seconds: None) if turn.clock_line else _hold_prime_back(turn, settings)
    left = 0.0
    try:
        outcome = await _run_thin_turn(turn, bus=bus, settings=settings, show=show, start_deep=start_deep, stopped=stopped,
                                       send_hops=send_hops)
        if outcome.escalates:
            left = LIVE_MARK_ESCALATED_SEC
        return outcome
    finally:
        done(left)


async def _run_thin_turn(
    turn: ThinTurn, *, bus: Any, settings: Any, show: Callable[[list[dict[str, Any]], str], Awaitable[None]],
    start_deep: Optional[Callable[[str, str], Awaitable[bool]]], stopped: Callable[[], bool],
    send_hops: Optional[Callable[[list[dict[str, Any]]], Awaitable[None]]],
) -> ThinOutcome:
    state = _Thinking()
    started = time.monotonic()

    def decided(path: str, reason: str) -> TurnDepthV1:
        logger.info("thin_turn corr=%s surface=%s depth=%s reason=%s stance_ms=%s reply_ms=%s", turn.message_id, turn.surface,
                    path, reason, state.stance_ms, state.reply_ms)
        return TurnDepthV1(correlation_id=turn.message_id, depth=path, reason=reason[:120], surface=turn.surface)

    if bus is None:
        return ThinOutcome(decided(ESCALATE, "bus_unavailable"))
    if turn.payload.get("attachments"):    # neither call here can look at a picture
        return ThinOutcome(decided(ESCALATE, "has_attachments"))
    try:
        await asyncio.wait_for(_ask_stance(turn, state, bus=bus, settings=settings), timeout=THIN_STANCE_WAIT_SEC)
    except (asyncio.TimeoutError, TimeoutError):
        state.failure = "stance_timeout"
    except Exception:  # noqa: BLE001 -- the unified turn answers
        logger.warning("thin_turn_stance_failed corr=%s", turn.message_id, exc_info=True)
        state.failure = "stance_error"
    state.stance_ms = int((time.monotonic() - started) * 1000)
    path, reason = choose_depth(
        state.thought, clock_line=turn.clock_line, failure=state.failure, can_go_deep=start_deep is not None,
        repair_contract=unified._repair_pressure_contract(state.bundle))
    if stopped():
        return ThinOutcome(decided(ESCALATE, "stopped"), stopped=True)
    if path == ESCALATE:
        return ThinOutcome(decided(path, reason))

    thought = state.thought
    assert thought is not None    # choose_depth escalates without one
    if reason == "stance_refused":
        frame = _refuse_frame(turn, thought, None)
        text = refusal_words(frame) or ""    # no words: the page still says that Orion declined
    else:
        asked = time.monotonic()
        try:
            reply = await asyncio.wait_for(
                _ask_reply(turn, thought, deeper=path == THIN_THEN_DEEP, bus=bus, settings=settings), timeout=THIN_REPLY_WAIT_SEC)
        except (asyncio.TimeoutError, TimeoutError):
            return ThinOutcome(decided(ESCALATE, "reply_timeout"))
        except (ValueError, KeyError, TypeError, AttributeError, ValidationError) as exc:
            logger.warning("thin_reply_unusable corr=%s err=%s", turn.message_id, type(exc).__name__)
            return ThinOutcome(decided(ESCALATE, "reply_unusable"))
        except Exception:  # noqa: BLE001 -- the unified turn answers
            logger.warning("thin_reply_failed corr=%s", turn.message_id, exc_info=True)
            return ThinOutcome(decided(ESCALATE, "reply_error"))
        state.reply_ms = int((time.monotonic() - asked) * 1000)
        if stopped():
            return ThinOutcome(decided(ESCALATE, "stopped"), stopped=True)
        if reply.disposition == "escalate":
            return ThinOutcome(decided(ESCALATE, "reply_escalated"))
        text = reply.text
        if reply.disposition == "refuse":
            path, reason = THIN_REPLY, "reply_refused"    # a no starts nothing
            frame = _refuse_frame(turn, thought, text)
        else:
            frame = {"type": "final", "correlation_id": turn.message_id, "mode": turn.mode, "llm_response": text,
                     "finalize_ran": False}
    if path == THIN_THEN_DEEP:
        # The deeper turn runs before the reply that may mention it is heard. It reads the reply from here, also after a
        # Hub restart.
        assert start_deep is not None
        await keep_chat_turn_fact(bus, fact=FACT_FIRST_REPLY, chat_correlation_id=turn.message_id, value=text)
        if stopped():    # her Stop can land during that write, and it does not reach the deeper turn's own id
            return ThinOutcome(decided(ESCALATE, "stopped"), stopped=True)
        try:
            running = await start_deep(deep_correlation_id(turn.message_id), text)
        except Exception:  # noqa: BLE001
            logger.warning("thin_turn_deep_not_started corr=%s", turn.message_id, exc_info=True)
            running = False
        if not running:
            return ThinOutcome(decided(ESCALATE, "deep_not_started"))

    outcome = ThinOutcome(decided(path, reason), frames=[{**frame, "turn_depth": path}], text=text)
    # A no is on its way to the table before she hears it. It is one publish, and tried again when it failed.
    recorded = refused(outcome) and await _record_decision(turn, outcome, thought, bus=bus, settings=settings)
    await show(outcome.frames, text)
    if not recorded:
        await _record_decision(turn, outcome, thought, bus=bus, settings=settings)
    await _keep_stance(turn, bus=bus, settings=settings)
    try:
        await _record(turn, outcome, state, bus=bus, settings=settings, send_hops=send_hops)
    except Exception:  # noqa: BLE001 -- she has the reply; what is missing is in the log
        logger.error("thin_turn_record_failed corr=%s", turn.message_id, exc_info=True)
    return outcome


async def _record(turn: ThinTurn, outcome: ThinOutcome, state: _Thinking, *, bus: Any, settings: Any,
                  send_hops: Optional[Callable[[list[dict[str, Any]]], Awaitable[None]]]) -> None:
    """What the unified turn writes for a turn it answers, once. The row first: it is Orion's memory of having said it."""
    thought, depth = state.thought, outcome.depth
    assert thought is not None
    conversation_phase = None
    if turn.utterance_origin == "juniper":
        situation = await unified._build_situation_prompt_fragment(
            session_id=turn.session_id, user_message=turn.user_message, payload=dict(turn.payload), settings=settings,
            correlation_id=turn.message_id, record_user_turn=True)
        conversation_phase = situation.get("conversation_phase")
        await keep_chat_turn_fact(bus, fact=FACT_CONVERSATION_PHASE, chat_correlation_id=turn.message_id, value=conversation_phase)
    meta = {**turn.client_meta, **depth_meta(depth)}
    no = refused(outcome)
    if outcome.text and not (turn.payload.get("no_write") or turn.payload.get("x_no_write")):
        await _save_row(turn, outcome.text, bus=bus, settings=settings, meta=meta, refused=no,
                        conversation_phase=conversation_phase)
        if not no:
            await unified._publish_reply_say_act(
                bus, correlation_id=turn.message_id, session_id=turn.session_id, source_label="hub_orion", client_meta=meta)

    if turn.utterance_origin == "juniper":
        try:
            from orion.mind.substrate_emit import emit_observation

            emit_observation(surface_text=turn.user_message, source_id=turn.session_id or "anonymous")
        except Exception:  # noqa: BLE001 -- as in the unified turn
            logger.debug("emit_observation failed corr=%s", turn.message_id, exc_info=True)
        await unified.publish_appraisal(bus, correlation_id=turn.message_id, bundle=state.bundle)
    await unified._publish_unified_turn_chat_grammar(
        bus=bus, correlation_id=turn.message_id, session_id=turn.session_id, user_message=turn.user_message,
        repair_bundle=state.bundle, stance_disposition="refuse" if no else thought.disposition,
        stance_disposition_reasons=list(thought.disposition_reasons), stance_boundary_register=bool(thought.boundary_register),
        settings=settings)

    hops = [
        *begin_cockpit_timeline(turn.message_id, ingress={
            **unified._cockpit_ingress_payload(
                user_message=turn.user_message, session_id=turn.session_id, payload=dict(turn.payload),
                utterance_origin=turn.utterance_origin),
            "chat_correlation_id": turn.message_id, "sent_at": turn.sent_at}),
        turn_depth_hop(depth, stance_ms=state.stance_ms, reply_ms=state.reply_ms),
        *emit_stance_hops(turn.message_id, unified._thought_as_cockpit_dict(thought, fallback_disposition=thought.disposition), stance_inputs={
            "user_message": turn.user_message, "session_id": turn.session_id,
            "llm_route": getattr(state.stance_request, "llm_route", None),
            "stance_inputs": dict(getattr(state.stance_request, "stance_inputs", None) or {})}),
        timeline_complete_frame(turn.message_id),
    ]
    await publish_cockpit_frames(bus, hops)
    if send_hops is not None:
        await send_hops(hops)


def refused(outcome: ThinOutcome) -> bool:
    return outcome.depth.reason in ("stance_refused", "reply_refused")


async def _send(channel: str, kind: str, payload: Any, turn: ThinTurn, *, bus: Any, settings: Any) -> None:
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    await bus.publish(channel, BaseEnvelope(
        kind=kind, correlation_id=turn.message_id, payload=payload.model_dump(mode="json"),
        source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION, node=settings.NODE_NAME)))


async def _record_decision(turn: ThinTurn, outcome: ThinOutcome, thought: ThoughtEventV1, *, bus: Any, settings: Any) -> bool:
    """The stance behind this answer is Orion's decision on this message: on the channel, and as the row, of any other.
    Hub does it because only Hub knows, and a wait in a worker's memory could lose Orion's no. Also for a no without words."""
    changes: dict[str, Any] = {"correlation_id": turn.message_id, "recorded_by_caller": False}
    if outcome.depth.reason == "reply_refused":    # the short reply said no after the stance had said go on
        changes |= {"disposition": "refuse", "disposition_reasons": [outcome.text]}
    try:
        await _send(THOUGHT_ARTIFACT_CHANNEL, "thought.event.v1", thought.model_copy(update=changes), turn, bus=bus, settings=settings)
        return True
    except Exception:  # noqa: BLE001 -- she gets the answer
        logger.error("thin_turn_decision_not_recorded corr=%s refused=%s", turn.message_id, refused(outcome), exc_info=True)
        return False


async def _keep_stance(turn: ThinTurn, *, bus: Any, settings: Any) -> None:
    """She has this answer, so the stance behind it is Orion's: orion-thought and cortex-exec now store what they held."""
    try:
        await _send(THIN_TURN_KEPT_CHANNEL, THIN_TURN_KEPT_KIND, ThinTurnKeptV1(
            correlation_id=turn.message_id, thin_correlation_id=_rpc_correlation_id(turn.message_id)), turn, bus=bus, settings=settings)
    except Exception:  # noqa: BLE001 -- the rest of the turn is still recorded
        logger.warning("thin_turn_keep_not_sent corr=%s", turn.message_id, exc_info=True)


async def _save_row(turn: ThinTurn, text: str, *, bus: Any, settings: Any, meta: dict[str, Any], refused: bool,
                    conversation_phase: Optional[dict[str, Any]]) -> None:
    from scripts.chat_history import (
        build_chat_history_envelope, build_chat_turn_envelope, publish_chat_history, publish_chat_turn,
    )

    session, user_id = str(turn.session_id or "anonymous"), turn.payload.get("user_id")
    common = {"session_id": session, "correlation_id": turn.message_id, "tags": [turn.mode], "client_meta": dict(meta)}
    envelopes = []
    if not turn.clock_line:    # a clock line's instruction is not something Juniper said
        envelopes.append(build_chat_history_envelope(
            content=turn.user_message, role="user", speaker=str(user_id or "user"), message_id=f"{turn.message_id}:user",
            memory_status="accepted", memory_tier="ephemeral", timestamp=turn.sent_at, **common))
    envelopes.append(build_chat_history_envelope(
        content=text, role="assistant", speaker=settings.SERVICE_NAME, message_id=f"{turn.message_id}:assistant", **common))
    spark_meta: dict[str, Any] = {
        "mode": turn.mode, "unified_turn": False, "chat_route": CHAT_ROUTE_THIN_TURN, "llm_route": THIN_STANCE_ROUTE}
    if refused:
        spark_meta["refused"] = True
    if isinstance(conversation_phase, dict) and conversation_phase.get("phase_change"):
        spark_meta["conversation_phase"] = dict(conversation_phase)
    await publish_chat_history(bus, envelopes)
    await publish_chat_turn(bus, build_chat_turn_envelope(
        prompt="" if turn.clock_line else turn.user_message, response=text, session_id=session, correlation_id=turn.message_id,
        user_id=str(user_id) if user_id else None, source_label="hub_orion", spark_meta=spark_meta, turn_id=turn.message_id,
        memory_status="accepted", memory_tier="ephemeral", thinking_source="orion_thin_turn", turn_origin=turn.turn_origin,
        client_meta=dict(meta)))
    logger.info("thin_turn chat_history published corr=%s session=%s", turn.message_id, session)


__all__ = ["ThinOutcome", "ThinTurn", "choose_depth", "deep_correlation_id", "run_thin_turn"]
