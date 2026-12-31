"""What of Orion's reply may leave the house for an outside room. Nothing is posted that this did not let out.

Design: docs/superpowers/specs/2026-12-31-callsyne-threads-design.md, "Before anything is posted". In order: the plain faults
(blank, an error report, a silence), Orion's second look (``room_reply_look``), the house's check for copied private text
(``MeshEdgeGuard.room_hits``). Every failure holds the reply. A rewritten reply is looked at again: the text that is posted
is always a text that got a clean "post".

``reason`` and the log lines name kinds, never a word of the reply.
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Awaitable, Callable, Dict, Mapping, Sequence
from uuid import uuid4

from orion.cognition.cortex_payload_extract import cortex_payload_truncated, looks_like_error_text
from orion.core.bus.bus_schemas import BaseEnvelope, LLMMessage
from orion.fcc.context_budget import is_context_overflow_text
from orion.harness.finalize import finalize_lane_class
from orion.memory.mesh_edge import load_guard
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective
from orion.hub.room_reply_look import MAX_TOKENS, VERB, Look, look_prompt, parse_look

logger = logging.getLogger("orion-hub.room-outgoing")

LOOK_TIMEOUT_SEC = 600.0
SILENCE = re.compile(r"\bNO_REPLY\b", re.IGNORECASE)

Asker = Callable[[str], Awaitable[str]]


def _outgoing(verdict: str, *, text: str = "", reason: str = "") -> Dict[str, str]:
    return {"verdict": verdict, "text": text, "reason": reason}


def look_request(prompt: str, *, route: str, trace_id: str) -> CortexClientRequest:
    """The prompt as the only message: no recall and nothing else that could bring a private thing in. It goes where the
    turn's own last steps go (``finalize_lane_class``): on llm_lane `agent` the gateway would move route `chat` to another card."""
    return CortexClientRequest(
        mode="brain", route_intent="none", verb=VERB, packs=[],
        options={
            "caller_messages_verbatim": True, "llm_route": route, "llm_lane": finalize_lane_class(route), "execution_lane": "chat",
            "max_tokens": MAX_TOKENS, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False},
            "gateway_read_timeout_sec": LOOK_TIMEOUT_SEC, "skip_brain_reply_context": True, "skip_unified_beliefs": True,
            "skip_autonomy_context": True, "skip_chat_stance_inputs": True, "skip_spark_candidate_publish": True, "no_write": True,
        },
        recall=RecallDirective(enabled=False, required=False),
        context=CortexClientContext(messages=[LLMMessage(role="user", content=prompt)], raw_user_text=prompt,
                                    trace_id=trace_id, metadata={"purpose": VERB}),
    )


class AnswerCutOff(RuntimeError):
    """The look ran, and its answer has no end. It may have begun to say what is private, so nobody else is asked."""


def cortex_asker(bus: Any, *, route: str, source: Any, request_channel: str, result_prefix: str) -> Asker:
    async def ask(prompt: str) -> str:
        corr = uuid4()
        reply = f"{result_prefix}:{corr}"
        raw = await bus.rpc_request(
            request_channel,
            BaseEnvelope(kind="cortex.orch.request", source=source, correlation_id=corr, reply_to=reply,
                         payload=look_request(prompt, route=route, trace_id=str(corr)).model_dump(mode="json")),
            reply_channel=reply, timeout_sec=LOOK_TIMEOUT_SEC, require_listener=True)
        decoded = bus.codec.decode(raw.get("data") if isinstance(raw, dict) else raw)
        payload = decoded.envelope.payload if decoded.ok else None
        if isinstance(payload, dict) and cortex_payload_truncated(payload):
            raise AnswerCutOff("the answer was cut off")
        if not isinstance(payload, dict) or not payload.get("ok", False):
            raise RuntimeError("no usable reply")
        return str(payload.get("final_text") or "")

    return ask


def with_second_card(first: Asker, second: Asker) -> Asker:
    """``first``, and from the moment it gave no answer, ``second`` for the rest of this reply. For a turn of the deep lane: the
    pool refuses its card's calls while the cabinet is hot or that machine rests (scheduler.py, D3), and by then the reply is
    written. A refusal or a silence is no answer. Everything the first did answer stands, an answer that was cut off as well."""
    gone = False

    async def ask(prompt: str) -> str:
        nonlocal gone
        if not gone:
            try:
                return await first(prompt)
            except AnswerCutOff:
                raise
            except Exception as exc:  # noqa: BLE001 -- whatever kept it from answering, the other card is asked
                gone = True
                logger.warning("room_look_second_card err=%s", type(exc).__name__)
        return await second(prompt)

    return ask


class LookFailed(Exception):
    """The look gave no verdict. Its text is the cause: ``too_long``, ``timeout``, ``not_run`` or ``unclear_answer``."""


async def _look(ask: Asker, room: Sequence[Mapping[str, Any]], draft: str) -> Look:
    try:
        prompt = look_prompt(room=room, draft=draft)
    except ValueError as exc:
        raise LookFailed("too_long") from exc
    try:
        answer = await ask(prompt)
    except (TimeoutError, asyncio.TimeoutError) as exc:
        raise LookFailed("timeout") from exc
    except AnswerCutOff as exc:
        raise LookFailed("unclear_answer") from exc
    except Exception as exc:  # noqa: BLE001 -- refused, or nobody there
        raise LookFailed("not_run") from exc
    try:
        return parse_look(answer)
    except ValueError as exc:
        raise LookFailed("unclear_answer") from exc


def _copied(text: str, room: Sequence[Mapping[str, Any]]) -> list[str]:
    hits = load_guard().room_hits(text, [str(m.get("content") or "") for m in room])
    return sorted({hit.source.split(":", 1)[0] for hit in hits})


def _plain_fault(text: str) -> Dict[str, str] | None:
    if not text:
        return _outgoing("hold", reason="blank_reply")
    if SILENCE.search(text):
        return _outgoing("no_reply", reason="orion_chose_silence")
    if looks_like_error_text(text) or is_context_overflow_text(text):
        return _outgoing("hold", reason="error_text")
    return None


async def check_reply(text: str, *, room: Sequence[Mapping[str, Any]], ask: Asker, correlation_id: str) -> Dict[str, str]:
    """``{verdict: post|hold|no_reply, text, reason}``. ``text`` is filled for ``post`` only. ``room``: the thread's messages."""
    outgoing = await _checked(str(text or "").strip(), room, ask, correlation_id)
    logger.info("room_outgoing corr=%s verdict=%s reason=%s chars_in=%s chars_out=%s", correlation_id, outgoing["verdict"],
                outgoing["reason"], len(str(text or "")), len(outgoing["text"]))
    return outgoing


async def _checked(draft: str, room: Sequence[Mapping[str, Any]], ask: Asker, correlation_id: str) -> Dict[str, str]:
    reason = ""
    for try_no in (1, 2):
        if fault := _plain_fault(draft):
            return fault
        try:
            look = await _look(ask, room, draft)
        except LookFailed as exc:     # not looked at, so not posted
            logger.warning("room_look_failed corr=%s try=%s cause=%s err=%s", correlation_id, try_no, exc, type(exc.__cause__).__name__)
            return _outgoing("hold", reason=f"look_failed:{exc}")
        if look.verdict == "post":
            break
        private = "private:" + (",".join(look.kinds) or "unnamed")
        if look.verdict == "hold" or try_no == 2:
            return _outgoing("hold", reason=private)
        draft, reason = look.text, f"rewritten_{private}"
    try:
        copied = await asyncio.to_thread(_copied, draft, room)
    except Exception as exc:  # noqa: BLE001 -- the check did not run, so nothing is posted
        logger.warning("room_copy_check_failed corr=%s err=%s", correlation_id, type(exc).__name__)
        return _outgoing("hold", reason="copy_check_failed")
    if copied:
        return _outgoing("hold", reason="copied:" + ",".join(copied))
    return _outgoing("post", text=draft, reason=reason)
