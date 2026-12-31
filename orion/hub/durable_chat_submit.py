"""Submit a Hub chat turn as an admitted durable run through cortex-orch's durable front door.

Design: docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md.

* Every message gets a deterministic ``run_id`` (``chat-<chat_correlation_id>``).
* Admission uses ``priority="interactive"`` on the turn's own logical lane (``chat`` by default,
  ``agent`` for Agent-mode/Agent-compute chat, ``deep.thinker.v1`` for Deep Thinker chat), so
  ordinary chat never queues behind curiosity or session round-ups. The run holds no GPU
  (``lease_scope="call"``): each model call takes its own lease, as in live chat.
* Submission goes through ``orion:cortex:request`` (``context.metadata.durable_run``) so
  ``orion-cortex-orch`` records ``verb=durable:chat.orion_turn`` and obtains the durable-runs
  registration receipt.
* The message is claimed for the run first (``orion/hub/chat_turn_path.py``), and every outcome says
  whether live chat may answer it instead (``live_may_answer``), so it never gets two replies.
* If ``orion-cortex-orch`` is briefly restarting, Hub retries the exact same request (same run id,
  same serialized bytes) up to ``max_attempts``.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Awaitable, Callable
from uuid import NAMESPACE_URL, uuid4, uuid5

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.hub.chat_turn_path import REFUSED_EXPIRED, claim_durable, take_over_for_live
from orion.llm.routes import turn_route_for_model_label
from orion.schemas.chat_turn_run import (
    CHAT_ORION_TURN_WORKFLOW,
    ChatOrionTurnBriefV1,
    chat_turn_run_id,
)
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.resource_admission import ResourceRequirementV1

logger = logging.getLogger("orion.hub.durable_chat_submit")

DEFAULT_CORTEX_REQUEST_CHANNEL = "orion:cortex:request"
DEFAULT_CORTEX_RESULT_PREFIX = "orion:cortex:result"
DEFAULT_SUBMIT_MAX_ATTEMPTS = 4
DEFAULT_SUBMIT_RETRY_DELAY_SEC = 1.0
DEFAULT_SUBMIT_RPC_TIMEOUT_SEC = 15.0


def chat_turn_preferred_lane(mode: str, fcc_model_label: str | None = None) -> str:
    """Logical GPU pool route for a durable chat turn.

    Uses ``turn_route_for_model_label`` (single source of truth in ``orion/llm/routes.py``) so
    explicit Agent or Deep Thinker model labels land on their own pool lanes; plain Agent mode
    without an explicit label lands on ``agent``; ordinary Orion chat lands on ``chat``.
    """
    from_label = turn_route_for_model_label(fcc_model_label)
    if from_label:
        return from_label
    if str(mode or "").strip().lower() == "agent":
        return "agent"
    return "chat"


def chat_turn_admission(
    mode: str,
    fcc_model_label: str | None = None,
    *,
    deadline_at: datetime,
) -> ResourceRequirementV1:
    """Interactive-priority admission requirement for a durable chat turn, which holds no GPU."""
    lane = chat_turn_preferred_lane(mode, fcc_model_label)
    return ResourceRequirementV1(
        resource=f"llm.route.{lane}",
        preferred_lane=lane,
        priority="interactive",
        lease_scope="call",
        deadline_at=deadline_at,
    )


def build_durable_chat_run_request(
    brief: ChatOrionTurnBriefV1,
    *,
    deadline_at: datetime,
) -> DurableRunRequestV1:
    """Build the deterministic ``DurableRunRequestV1`` for one chat message."""
    return DurableRunRequestV1(
        run_id=chat_turn_run_id(brief.chat_correlation_id),
        workflow=CHAT_ORION_TURN_WORKFLOW,
        correlation_id=brief.chat_correlation_id,
        brief=brief,
        admission=chat_turn_admission(brief.mode, brief.fcc_model_label, deadline_at=deadline_at),
    )


async def _live_takes_over(pool: Any, chat_correlation_id: str, run_id: str) -> bool:
    try:
        return await take_over_for_live(pool, chat_correlation_id=chat_correlation_id)
    except Exception:  # noqa: BLE001 -- unknown: the run may still answer, so live chat must not
        logger.warning("durable_chat_take_over_failed run=%s", run_id, exc_info=True)
        return False


async def submit_durable_chat_turn(
    bus: Any,
    pool: Any,
    brief: ChatOrionTurnBriefV1,
    *,
    source: ServiceRef,
    cortex_request_channel: str = DEFAULT_CORTEX_REQUEST_CHANNEL,
    cortex_result_prefix: str = DEFAULT_CORTEX_RESULT_PREFIX,
    deadline_at: datetime,
    max_attempts: int = DEFAULT_SUBMIT_MAX_ATTEMPTS,
    retry_delay_sec: float = DEFAULT_SUBMIT_RETRY_DELAY_SEC,
    rpc_timeout_sec: float = DEFAULT_SUBMIT_RPC_TIMEOUT_SEC,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> dict[str, Any]:
    """Submit ``brief`` through cortex-orch's durable front door, retrying on restart.

    ``deadline_at`` ends the run even if no attempt gets through. Take it from the message's own time, never from
    the clock at submit: a re-submit is the same run, and the first submission's deadline stays.
    ``brief.sent_at`` is the time the message came off the socket (``LaneMessage.received_at``), for the same reason:
    a re-submit with another value is not the same request and is refused as a conflict (issue #5805).

    ``live_may_answer`` in the result is the only permission to fall back to live chat (issue #5683). It is True
    when this call sent nothing, or when nobody confirmed the run and no turn of it had begun (it is refused from
    then on). It is False when the run was accepted, when its turn already began, when the message already has an
    answer, or when the database could not say. "This call sent nothing" says nothing about an earlier call:
    submit a message once.

    Built once before the retry loop so every retry sends the exact same ``run_id`` and identical
    serialized request dict (idempotent at durable-runs).
    """
    request = build_durable_chat_run_request(brief, deadline_at=deadline_at)
    run_id = request.run_id
    if bus is None:
        return {"accepted": False, "run_id": run_id, "attempts": 0, "error": "no_bus", "live_may_answer": True}
    chat_corr = brief.chat_correlation_id
    try:
        refused = await claim_durable(pool, chat_correlation_id=chat_corr, session_id=brief.session_id,
                                      message=brief.message)
    except Exception as exc:  # noqa: BLE001 -- nothing was sent, so live chat can not collide with this run
        logger.warning("durable_chat_claim_failed run=%s err=%s", run_id, exc, exc_info=True)
        return {"accepted": False, "run_id": run_id, "attempts": 0,
                "error": f"claim_failed: {type(exc).__name__}: {exc}", "live_may_answer": True}
    if refused is not None:
        logger.info("durable_chat_claim_refused run=%s reason=%s", run_id, refused)
        # Hub would refuse a turn on an expired claim, so live chat gets the message, unless a turn already began.
        live_may_answer = refused == REFUSED_EXPIRED and await _live_takes_over(pool, chat_corr, run_id)
        return {"accepted": False, "run_id": run_id, "attempts": 0,
                "error": refused, "live_may_answer": live_may_answer}

    # Serialized once before retrying: same run_id, same bytes across retries.
    serialized_request = request.model_dump(mode="json", exclude_none=True)
    payload = {
        "mode": "brain",
        "context": {
            "messages": [{"role": "user", "content": "chat.orion_turn"}],
            "user_message": "chat.orion_turn",
            "session_id": brief.session_id,
            "metadata": {"durable_run": serialized_request},
        },
    }
    kickoff_corr = uuid5(NAMESPACE_URL, f"durable_chat_kickoff:{run_id}")
    attempts = max(1, int(max_attempts))
    last_error = "no_reply"

    for attempt in range(1, attempts + 1):
        reply_channel = f"{cortex_result_prefix}:{brief.chat_correlation_id}:{uuid4().hex[:8]}"
        envelope = BaseEnvelope(
            kind="cortex.orch.request",
            source=source,
            correlation_id=kickoff_corr,
            reply_to=reply_channel,
            payload=payload,
        )
        try:
            raw = await bus.rpc_request(
                cortex_request_channel,
                envelope,
                reply_channel=reply_channel,
                timeout_sec=rpc_timeout_sec,
            )
            decoded = bus.codec.decode(raw.get("data") if isinstance(raw, dict) else raw)
            result = decoded.envelope.payload if decoded.ok else None
        except Exception as exc:  # noqa: BLE001 -- cortex-orch restarting / transient RPC failure
            last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "durable_chat_submit_rpc_failed run=%s corr=%s attempt=%s/%s err=%s",
                run_id,
                brief.chat_correlation_id,
                attempt,
                attempts,
                last_error,
            )
            result = None

        if isinstance(result, dict) and str(result.get("status") or "") == "accepted":
            logger.info(
                "durable_chat_submitted run=%s corr=%s lane=%s attempt=%s",
                run_id,
                brief.chat_correlation_id,
                request.admission.preferred_lane if request.admission else "chat",
                attempt,
            )
            return {
                "accepted": True,
                "live_may_answer": False,
                "run_id": run_id,
                "attempts": attempt,
                "verb": result.get("verb"),
                "metadata": result.get("metadata") or {},
            }

        if isinstance(result, dict):
            err = result.get("error")
            if isinstance(err, dict) and err.get("message"):
                last_error = f"{err.get('type') or 'error'}: {err['message']}"
            else:
                last_error = str(result.get("status") or "rejected")
            logger.warning(
                "durable_chat_submit_not_accepted run=%s corr=%s attempt=%s/%s err=%s",
                run_id,
                brief.chat_correlation_id,
                attempt,
                attempts,
                last_error,
            )

        if attempt < attempts and retry_delay_sec > 0:
            await sleep_fn(retry_delay_sec)

    # No receipt is not proof of no run: it may be queued, or its turn may be running. The row decides.
    live_may_answer = await _live_takes_over(pool, chat_corr, run_id)
    return {
        "accepted": False,
        "run_id": run_id,
        "attempts": attempts,
        "error": last_error,
        "live_may_answer": live_may_answer,
    }
