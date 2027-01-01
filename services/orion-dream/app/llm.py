"""One cortex verb RPC for REM recombination.

The call is verb ``dream_recombine`` on ``orion:cortex:request``. Caller messages
stay verbatim. Background lane, no chat fallback: a dream must never compete
with a live turn. Cortex carries a durable-run GPU hold on ``options.gpu_lease``.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from orion.cognition.cortex_payload_extract import (
    cortex_exec_failure_detail,
    gateway_chat_fields_from_cortex_payload,
)
from orion.core.bus.bus_schemas import BaseEnvelope, LLMMessage, ServiceRef
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective

from app.act_emit import current_lease_correlation
from app.settings import settings

# The gateway stops at the caller's timeout. The caller waits this much longer
# because the hop now crosses orch and exec.
CORTEX_HOP_MARGIN_SEC = 5.0
_VERB = "dream_recombine"


class GatewayRefused(RuntimeError):
    """The gateway answered with an error instead of text (e.g. the GPU pool shed the call).

    Raised, not returned as "", so recombination counts it as a failed call: an empty
    string would read as an unparseable answer and mark a sleep with no model work
    'completed', which advances the replay window past items nothing looked at.
    """


async def complete(
    bus: Any,
    prompt: str,
    *,
    max_tokens: int = 320,
    purpose: str = "dream_recombine",
    route: str | None = None,
    gpu_lease: dict[str, Any] | None = None,
    timeout_sec: float | None = None,
) -> str:
    """Return the model's text. Raises on transport/decode failure or a gateway error reply.

    `gpu_lease` (a GpuLeaseRefV1 dump) attaches the call to a durable run's existing hold
    (options.gpu_lease) instead of the gateway taking a lease of its own: the dream.carry text
    hop runs under its run's LLM hold."""
    reply_corr = str(uuid4())
    rpc_corr = current_lease_correlation() or reply_corr
    result_prefix = str(getattr(settings, "CHANNEL_CORTEX_RESULT_PREFIX", "orion:cortex:result"))
    reply_channel = f"{result_prefix}:{reply_corr}"
    route = route or settings.DREAM_LLM_ROUTE
    timeout = float(timeout_sec if timeout_sec is not None else settings.DREAM_LLM_TIMEOUT_SEC)
    options: dict[str, Any] = {
        "max_tokens": int(max_tokens),
        "llm_route": route,
        "llm_lane": "background",
        "execution_lane": "background",
        "allow_chat_fallback": False,
        "purpose": purpose,
        "caller_messages_verbatim": True,
        "skip_brain_reply_context": True,
        "skip_unified_beliefs": True,
        "skip_autonomy_context": True,
        "skip_chat_stance_inputs": True,
        "no_write": True,
        "skip_spark_candidate_publish": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "gateway_read_timeout_sec": timeout,
        "timeout_sec": timeout + CORTEX_HOP_MARGIN_SEC,
    }
    if gpu_lease is not None:
        options["gpu_lease"] = gpu_lease
    payload = CortexClientRequest(
        mode="brain",
        route_intent="none",
        verb=_VERB,
        packs=[],
        options=options,
        recall=RecallDirective(enabled=False),
        context=CortexClientContext(
            messages=[LLMMessage(role="user", content=prompt)],
            trace_id=rpc_corr,
            metadata={"purpose": purpose},
        ),
    )
    env = BaseEnvelope(
        kind="cortex.orch.request",
        source=ServiceRef(
            name=settings.SERVICE_NAME,
            version=settings.SERVICE_VERSION,
            node=settings.NODE_NAME,
        ),
        correlation_id=rpc_corr,
        reply_to=reply_channel,
        payload=payload.model_dump(mode="json"),
    )
    msg = await bus.rpc_request(
        settings.CHANNEL_CORTEX_REQUEST,
        env,
        reply_channel=reply_channel,
        timeout_sec=timeout + CORTEX_HOP_MARGIN_SEC,
    )
    decoded = bus.codec.decode(msg.get("data"))
    if not decoded.ok:
        raise RuntimeError(decoded.error)
    result = decoded.envelope.payload or {}
    if isinstance(result, str):
        result = json.loads(result)
    if not isinstance(result, dict):
        raise RuntimeError("dream cortex reply was not an object")
    fields = gateway_chat_fields_from_cortex_payload(result)
    text = str(fields.get("content") or "")
    raw = fields.get("raw") if isinstance(fields.get("raw"), dict) else {}
    # Exec drops "[Error: ...]" from the extracted content. The same text on
    # final_text is still an upstream failure, not an empty sleep.
    final = str(result.get("final_text") or "")
    if text.startswith("[Error:") or final.startswith("[Error:"):
        raise GatewayRefused("upstream_error:")
    if raw.get("error") or not text.strip():
        details = raw.get("details") if isinstance(raw.get("details"), dict) else {}
        reason = raw.get("error") or "empty_content"
        raise GatewayRefused(f"{reason}:{details.get('reason') or ''}")
    if not text.strip():
        detail = cortex_exec_failure_detail(result)
        if detail:
            raise RuntimeError(detail)
        raise GatewayRefused("empty_content:")
    return text
