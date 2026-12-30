"""Orion on autopilot: one short line at once, and a mutter now and then while the real turn runs.

Design: docs/superpowers/specs/2026-12-29-quick-ack-design.md. The words come from the small model (route quick_turn) with
no stance, no recall and no tools. They can be wrong. Nothing here checks them: the full turn reads what was said and
corrects it. Every failure is None and a log line, never a failed or a later turn.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

from orion.cognition.autopilot import QUICK_ACK_VERB, QUICK_MUTTER_VERB
from orion.hub.chat_turn_idempotency import FACT_FIRST_REPLY, FACT_MUTTERS, chat_turn_fact, keep_chat_turn_fact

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
MUTTERS_KEPT = 40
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


async def _line(verb: str, context: Mapping[str, Any], *, message_id: str, bus: Any, settings: Any) -> Optional[str]:
    from orion.cognition.cortex_payload_extract import extract_cortex_answer_text, looks_like_error_text
    from orion.cognition.plan_loader import build_plan_for_verb
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest

    if bus is None:
        return None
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
        if not text or looks_like_error_text(text):
            raise ValueError("empty")
        line = " ".join(str(json.loads(text)["line"]).split())[:LINE_MAX_CHARS]
        if not line or looks_like_error_text(line):
            raise ValueError("empty_line")
        return line
    except Exception as exc:  # noqa: BLE001 -- no line; the turn goes on
        logger.warning("quick_line_failed verb=%s corr=%s err=%s", verb, message_id, type(exc).__name__)
        return None


async def ack_line(*, user_message: str, before: str, doing: str, message_id: str, bus: Any, settings: Any) -> Optional[str]:
    return await _line(ACK_VERB, {"user_message": user_message[:MESSAGE_MAX_CHARS], "before": before, "doing": doing},
                       message_id=message_id, bus=bus, settings=settings)


async def mutter_line(*, user_message: str, steps: Sequence[str], said: Sequence[str], message_id: str, bus: Any,
                      settings: Any) -> Optional[str]:
    return await _line(MUTTER_VERB, {"user_message": user_message[:MESSAGE_MAX_CHARS], "steps": "\n".join(steps),
                                     "said": "\n".join(said)}, message_id=message_id, bus=bus, settings=settings)


async def keep_ack(bus: Any, message_id: str, line: str) -> None:
    """Under the message's own id: the full turn reads it just before its motor starts, in every attempt."""
    await keep_chat_turn_fact(bus, fact=FACT_FIRST_REPLY, chat_correlation_id=message_id, value=line)


async def keep_mutter(bus: Any, message_id: str, line: str) -> None:
    kept = await chat_turn_fact(bus, fact=FACT_MUTTERS, chat_correlation_id=message_id)
    kept = list(kept) if isinstance(kept, list) else []
    kept.append({"line": line, "at": datetime.now(timezone.utc).isoformat()})
    await keep_chat_turn_fact(bus, fact=FACT_MUTTERS, chat_correlation_id=message_id, value=kept[-MUTTERS_KEPT:])


async def quick_ack_meta(bus: Any, message_id: str) -> dict[str, Any]:
    """For the saved row: what was said on autopilot, marked so that nobody reads it as something Orion weighed."""
    ack = await chat_turn_fact(bus, fact=FACT_FIRST_REPLY, chat_correlation_id=message_id)
    mutters = await chat_turn_fact(bus, fact=FACT_MUTTERS, chat_correlation_id=message_id)
    ack = ack if isinstance(ack, str) and ack.strip() else None
    mutters = mutters if isinstance(mutters, list) else []
    return {"quick_ack": {"autopilot": True, "line": ack, "mutters": mutters}} if ack or mutters else {}
