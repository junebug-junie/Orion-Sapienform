"""Orion on autopilot: one short line at once, and a mutter now and then while the real turn runs.

Design: docs/superpowers/specs/2026-12-29-quick-ack-design.md. The words come from the small model (route quick_turn) with
no stance, no recall and no tools. They can be wrong. Nothing here checks them: the full turn reads what was said and
corrects it. Every failure is no line and a log line, never a failed or a later turn. What was said is kept in a table of its own
(services/orion-hub/scripts/autopilot_lines.py); only the ack's hand-over to its running turn goes through Redis here.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, Mapping, Optional, Sequence

from orion.cognition.autopilot import QUICK_ACK_VERB, QUICK_MUTTER_VERB
from orion.common_ground.fence import fence_context, is_fenced
from orion.hub.chat_turn_idempotency import FACT_FIRST_REPLY, keep_chat_turn_fact
from orion.schemas.listener import ListenerV1

logger = logging.getLogger("orion.hub.quick_ack")

ACK_VERB, MUTTER_VERB = QUICK_ACK_VERB, QUICK_MUTTER_VERB
QUICK_ROUTE = "quick_turn"
EXEC_REQUEST_CHANNEL = "orion:cortex:exec:request:chat"
EXEC_RESULT_PREFIX = "orion:exec:result"
WAIT_SEC = 5.0
MAX_TOKENS = 80
LINE_MAX_CHARS = 300
BEFORE_MESSAGES, BEFORE_MAX_CHARS = 4, 240
MESSAGE_MAX_CHARS = 2000
NOT_KEPT_TTL_SEC = 15 * 60
# The id its speech runs under. A report about it is never a report about the reply.
SPEECH_ID_PREFIX = "quick-"

_LINE_SCHEMA: dict[str, Any] = {
    "type": "object", "properties": {"line": {"type": "string"}}, "required": ["line"], "additionalProperties": False}


def speech_id() -> str:
    return f"{SPEECH_ID_PREFIX}{uuid.uuid4()}"


def is_speech_id(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(SPEECH_ID_PREFIX)


def before_lines(history: Sequence[Mapping[str, Any]]) -> str:
    """The end of the thread, short. The small model needs to know what "that" is, and no more."""
    said = [(m.get("role"), " ".join(str(m.get("content") or "").split())) for m in history
            if m.get("role") in ("user", "assistant")]
    return "\n".join(f"{'Juniper' if role == 'user' else 'You'}: {text[:BEFORE_MAX_CHARS]}"
                     for role, text in said[-BEFORE_MESSAGES:] if text)


async def _line(verb: str, context: Mapping[str, Any], *, message_id: str, bus: Any, settings: Any) -> tuple[Optional[str], Optional[str]]:
    """The line, or None and why there is none (chat_autopilot_line.miss_reason)."""
    from orion.cognition.cortex_payload_extract import extract_cortex_answer_text, looks_like_error_text
    from orion.cognition.plan_loader import build_plan_for_verb
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest

    if bus is None:
        return None, "no_bus"
    # Its own id: cortex-exec keeps what it prepared for a turn by correlation id, and the full turn runs under the message's.
    rpc_id = str(uuid.uuid4())
    try:
        request = PlanExecutionRequest(
            plan=build_plan_for_verb(verb, mode="quick"),
            args=PlanExecutionArgs(request_id=rpc_id, trigger_source=settings.SERVICE_NAME,
                                   extra={"lane": "quick", "llm_route": QUICK_ROUTE}),
            context={
                **context, "raw_user_text": context.get("user_message") or "", "llm_route": QUICK_ROUTE,
                "max_tokens": MAX_TOKENS, "structured_output_schema": _LINE_SCHEMA,
                "structured_output_schema_name": "QuickLine", "structured_output_method": "json_object_schema",
                "structured_output_thinking_policy": "disabled_for_artifact", "chat_template_kwargs": {"enable_thinking": False},
                "metadata": {"correlation_id": rpc_id, "chat_correlation_id": message_id}})
        reply_channel = f"{EXEC_RESULT_PREFIX}:{uuid.uuid4()}"
        message = await asyncio.wait_for(bus.rpc_request(
            EXEC_REQUEST_CHANNEL,
            BaseEnvelope(kind=request.kind, correlation_id=rpc_id, reply_to=reply_channel, payload=request.model_dump(mode="json"),
                         source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION, node=settings.NODE_NAME)),
            reply_channel=reply_channel, timeout_sec=WAIT_SEC), timeout=WAIT_SEC)
        decoded = bus.codec.decode(message.get("data"))
        if not decoded.ok:
            raise ValueError("undecodable")
        payload = decoded.envelope.payload if isinstance(decoded.envelope.payload, dict) else {}
        result = payload.get("result")
        text = str(extract_cortex_answer_text(result if isinstance(result, dict) else payload) or "").strip()
        if not text:
            return None, "empty"
        if looks_like_error_text(text):
            raise ValueError("error_text")
        line = " ".join(str(json.loads(text)["line"]).split())[:LINE_MAX_CHARS]
        if not line:
            return None, "empty"
        if looks_like_error_text(line):
            raise ValueError("error_text")
        return line, None
    except Exception as exc:  # noqa: BLE001 -- no line; the turn goes on
        logger.warning("quick_line_failed verb=%s corr=%s err=%s", verb, message_id, type(exc).__name__)
        return None, "too_slow" if isinstance(exc, TimeoutError) else "failed"


async def ack_line(*, user_message: str, before: str, doing: str, message_id: str, bus: Any,
                   settings: Any, listener: Optional[ListenerV1] = None, keep_nothing: bool = False) -> tuple[Optional[str], Optional[str]]:
    """``listener``: set for a turn somebody other than Juniper hears (orion/common_ground/fence.py turn_listener). That line is
    written from the message alone."""
    context: Mapping[str, Any] = {"user_message": user_message[:MESSAGE_MAX_CHARS], "before": before, "doing": doing}
    if is_fenced(listener):
        context = fence_context(context, listener, space="quick", correlation_id=message_id)
    if keep_nothing:
        context = {**context, "keep_nothing": True}    # cortex-exec then sends no trace of the call
    return await _line(ACK_VERB, context, message_id=message_id, bus=bus, settings=settings)


async def mutter_line(*, user_message: str, steps: Sequence[str], said: Sequence[str], message_id: str, bus: Any,
                      settings: Any, listener: Optional[ListenerV1] = None) -> Optional[str]:
    """None for a turn somebody other than Juniper hears: a mutter is about the steps, and those are not for them."""
    if is_fenced(listener):
        return None
    line, _why = await _line(MUTTER_VERB, {"user_message": user_message[:MESSAGE_MAX_CHARS], "steps": "\n".join(steps),
                                           "said": "\n".join(said)}, message_id=message_id, bus=bus, settings=settings)
    return line


async def keep_ack(bus: Any, message_id: str, line: str, *, not_kept: bool = False) -> None:
    """Under the message's own id: the full turn reads it just before its motor starts, in every attempt. ``not_kept``: a turn whose words
    may not be stored. Its line waits for that turn and is gone after a quarter of an hour."""
    await keep_chat_turn_fact(bus, fact=FACT_FIRST_REPLY, chat_correlation_id=message_id, value=line,
                              **({"ttl_sec": NOT_KEPT_TTL_SEC} if not_kept else {}))
