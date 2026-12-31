from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import re
from threading import Thread, local
from typing import Any, Dict, Optional
from uuid import uuid4

from orion.cognition.cortex_payload_extract import (
    cortex_exec_failure_detail,
    gateway_chat_fields_from_cortex_payload,
)
from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ChatResultPayload, LLMMessage, ServiceRef
from orion.gpu_pool.shed_backoff import ShedBackoff, gateway_error_reason, gateway_shed_refusal
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective

from app.settings import settings


logger = logging.getLogger("topic-foundry.llm")

# The training run's act correlation id while _run_training works (app/services/training.py sets it),
# sent as the gateway's lease turn id (options["gateway_lease_turn_id"], issue #4740), so the run's
# `maintain` act is charged the GPU leases of every LLM call the run makes. Each call keeps its own
# envelope id (act_emit.py: one shared envelope id was rejected for the bus mirror's hop baselines).
# None outside a run (a manual enrichment pass, a probe): the lease carries the envelope id as before.
RUN_LEASE_TURN: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("topic_foundry_run_lease_turn",
                                                                                default=None)
LEASE_TURN_OPTION = "gateway_lease_turn_id"


def _run_blocking(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: Dict[str, Any] = {}

    def _runner() -> None:
        try:
            result["value"] = asyncio.run(coro)
        except Exception as exc:  # noqa: BLE001
            result["error"] = exc

    thread = Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")


def _extract_json(content: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            return None

    brace_match = re.search(r"\{.*\}", content, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            return None
    return None


class TopicFoundryLLMClient:
    def __init__(self) -> None:
        self._service_ref = ServiceRef(
            name=settings.service_name,
            node=settings.node_name,
            version=settings.service_version,
        )
        # A batch run makes one LLM call per topic/boundary. While the GPU pool sheds the route
        # (shed:cabinet_hot), skip the calls (each returns None, exactly as a refused call did)
        # instead of sending hundreds of refusals a minute; one log line per episode with the
        # skip count (orion/gpu_pool/shed_backoff.py).
        self._shed_backoff = ShedBackoff(name="topic-foundry", log=logger.warning)
        # Why the last request_json on this thread returned None (Orion's review of #4265, Q5): a pool
        # refusal, a shed skip, a transport error and a reply that would not parse used to look the same.
        self._why = local()

    def last_failure(self) -> Optional[str]:
        """Why this thread's last request_json returned None; None after a parsed answer."""
        return getattr(self._why, "reason", None)

    def _fail(self, reason: str) -> None:
        self._why.reason = reason

    def _shed_key(self) -> str:
        return str(settings.topic_foundry_llm_bus_route or "llm")

    def _use_bus(self) -> bool:
        return bool(settings.topic_foundry_llm_use_bus and settings.orion_bus_enabled)

    def request_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        use_bus = self._use_bus()
        shed_key = self._shed_key()
        probe = None
        self._why.reason = None
        try:
            if not use_bus:
                logger.warning("LLM request skipped; bus transport disabled")
                self._fail("bus_disabled")
                return None
            wait, probe = self._shed_backoff.admit(shed_key)
            if wait is not None:
                logger.debug("LLM request skipped; GPU pool shedding (%s)", self._shed_backoff.reason(shed_key))
                self._fail(f"shed_skip:{self._shed_backoff.reason(shed_key)}")
                return None
            result = self._bus_chat_result(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                lease_turn_id=RUN_LEASE_TURN.get(),
            )
        except Exception as exc:  # noqa: BLE001
            self._shed_backoff.abandon(shed_key, token=probe)
            logger.warning("LLM request failed: %s", exc)
            message = str(exc)
            if message.startswith("cortex_fail:"):
                self._fail(message[:240])
            else:
                self._fail(f"transport_error:{type(exc).__name__}")
            return None
        except BaseException:
            self._shed_backoff.abandon(shed_key, token=probe)
            raise

        if result is None:   # the worker thread died without a stored exception
            self._shed_backoff.abandon(shed_key, token=probe)
            self._fail("no_result")
            return None
        shed = gateway_shed_refusal(result)
        if shed is not None:
            self._shed_backoff.resolve(shed_key, shed[0], token=probe, hint_sec=shed[1])
            self._fail(f"pool_refused:{shed[0]}")
            return None
        error = gateway_error_reason(result)
        self._shed_backoff.resolve(shed_key, error, token=probe)
        content = str(result.content or result.text or "")

        if not content:
            self._fail(f"pool_refused:{error}" if error else "empty_reply")
            return None
        parsed = _extract_json(content)
        if parsed is None:
            self._fail("unparseable_reply")
        return parsed

    def probe(self) -> Dict[str, Any]:
        if not settings.topic_foundry_llm_enable:
            return {"ok": True, "detail": "disabled"}
        if self._use_bus():
            return self._probe_bus()
        return {"ok": True, "detail": "bus_disabled"}

    def _probe_bus(self) -> Dict[str, Any]:
        async def _ping() -> Dict[str, Any]:
            bus = OrionBusAsync(url=settings.orion_bus_url, enabled=settings.orion_bus_enabled)
            await bus.connect()
            await bus.close()
            return {"ok": True, "detail": "bus_ok"}

        try:
            return _run_blocking(_ping())
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM bus probe failed: %s", exc)
            return {"ok": False, "detail": str(exc)}

    def _bus_chat_result(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: Optional[int],
        lease_turn_id: Optional[str] = None,
    ) -> ChatResultPayload:
        async def _call() -> ChatResultPayload:
            bus = OrionBusAsync(url=settings.orion_bus_url, enabled=settings.orion_bus_enabled)
            await bus.connect()
            try:
                correlation_id = str(uuid4())
                reply_channel = f"{settings.topic_foundry_cortex_result_prefix}:{correlation_id}"
                # The gateway's upstream read timeout defaults to READ_TIMEOUT_SEC (700s)
                # unless told otherwise, so without this it kept generating for up to
                # 700s after this RPC gave up at timeout_sec -- confirmed 2026-09-05 as
                # the feedback loop behind a 20-minute gateway backlog. Same field
                # orion-mind and orion-cortex-exec already send.
                options: Dict[str, Any] = {
                    "temperature": temperature,
                    "return_json": True,
                    "execution_lane": "background",
                    "caller_messages_verbatim": True,
                    "skip_brain_reply_context": True,
                    "skip_unified_beliefs": True,
                    "skip_autonomy_context": True,
                    "skip_chat_stance_inputs": True,
                    "no_write": True,
                    "gateway_read_timeout_sec": float(settings.topic_foundry_llm_timeout_secs),
                }
                route = settings.topic_foundry_llm_bus_route
                if route:
                    options["llm_route"] = route
                if max_tokens is not None:
                    options["max_tokens"] = max_tokens
                if lease_turn_id:
                    options[LEASE_TURN_OPTION] = lease_turn_id
                payload = CortexClientRequest(
                    mode="brain",
                    route_intent="none",
                    verb="topic_foundry_extract",
                    packs=[],
                    options=options,
                    recall=RecallDirective(enabled=False),
                    context=CortexClientContext(
                        messages=[
                            LLMMessage(role="system", content=system_prompt),
                            LLMMessage(role="user", content=user_prompt),
                        ],
                        trace_id=correlation_id,
                        metadata={"purpose": "topic_foundry"},
                    ),
                )
                env = BaseEnvelope(
                    kind="cortex.orch.request",
                    source=self._service_ref,
                    correlation_id=correlation_id,
                    reply_to=reply_channel,
                    payload=payload.model_dump(mode="json"),
                )
                msg = await bus.rpc_request(
                    settings.topic_foundry_cortex_request_channel,
                    env,
                    reply_channel=reply_channel,
                    timeout_sec=settings.topic_foundry_llm_timeout_secs,
                )
                decoded = bus.codec.decode(msg.get("data"))
                if not decoded.ok:
                    raise RuntimeError(f"LLM bus decode failed: {decoded.error}")
                body = decoded.envelope.payload
                if isinstance(body, str):
                    body = json.loads(body)
                if not isinstance(body, dict):
                    raise RuntimeError("topic foundry cortex reply was not an object")
                fields = gateway_chat_fields_from_cortex_payload(body)
                if not fields["content"] and not fields["raw"]:
                    detail = cortex_exec_failure_detail(body)
                    if detail:
                        raise RuntimeError(f"cortex_fail:{detail}")
                return ChatResultPayload(content=fields["content"] or None, raw=fields["raw"])
            finally:
                await bus.close()

        return _run_blocking(_call())


_llm_client: Optional[TopicFoundryLLMClient] = None


def get_llm_client() -> TopicFoundryLLMClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = TopicFoundryLLMClient()
    return _llm_client
