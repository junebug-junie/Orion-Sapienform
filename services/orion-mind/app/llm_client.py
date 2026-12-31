"""Mind LLM client via Orion bus → LLM gateway (Exec/topic-foundry pattern)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from threading import Thread
from typing import Any, Callable, Dict, Optional, Protocol
from uuid import uuid4

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ChatRequestPayload, ChatResultPayload, LLMMessage, ServiceRef
from orion.core.bus.rpc_health import SharedRpcHealthSink
from orion.llm.resource_lease import GPU_LEASE_OPTION

from .llm_context import MindLLMRequestContext
from .settings import settings

logger = logging.getLogger("orion-mind.llm")

# Process-wide landing spot for RPC-health stats. _bus_chat opens a short-lived
# OrionBusAsync per LLM call (inside asyncio.run, often on a helper Thread because
# run_mind blocks the request's event loop); without this, each call's
# orion:exec:request:LLMGatewayService outcome was discarded with its bus. app.main's
# RpcHealthPublisher drains this sink into a long-lived bus.
RPC_HEALTH_SINK = SharedRpcHealthSink()

# A call that also waits for a GPU pool seat (request_json ``pool_wait_sec``): the bus RPC waits for
# the seat, the generation, and this margin, so the gateway's own answer always lands first.
POOL_WAIT_RPC_MARGIN_SEC = 15.0
# meta key holding the gateway's typed error on an empty reply: {"error", "reason", "retry_after_sec"}.
GATEWAY_ERROR_KEY = "gateway_error"

# llm_call_usage.verb for a direct gateway call. Phase wins when the run named one
# (semantic_synthesis, stance_handoff, active_frontier_judge). Otherwise the route
# is the honest name (agent, prime, metacog, metacog_turn, prime_consent, prime_starved).
# Naming the verb does not move the call onto cortex.
_MIND_VERB_PREFIX = "mind_"


def mind_llm_verb(*, route: str, context: MindLLMRequestContext | None) -> str:
    phase = str(context.phase_name or "").strip() if context is not None else ""
    if phase:
        return f"{_MIND_VERB_PREFIX}{phase}"
    named = str(route or "").strip()
    return f"{_MIND_VERB_PREFIX}{named}" if named else "mind_llm"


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


def gateway_error_of(raw: Any) -> Optional[Dict[str, Any]]:
    """The gateway's typed error from a reply's ``raw`` (llm-gateway main._pool_unavailable_result,
    _deadline_result, _revoked_result, upstream failures), or None when it carries none."""
    if not isinstance(raw, dict) or not raw.get("error"):
        return None
    details = raw.get("details") if isinstance(raw.get("details"), dict) else {}
    return {"error": str(raw["error"]), "reason": details.get("reason"),
            "retry_after_sec": details.get("retry_after_sec")}


def extract_json(content: str) -> Optional[Dict[str, Any]]:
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


class MindLLMClientProtocol(Protocol):
    def request_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        route: str,
        max_tokens: int,
        temperature: float = 0.2,
        # thinking=False (default): actively disables the model's chain-of-thought
        # via chat_template_kwargs.enable_thinking. thinking=True: leaves the
        # model's own default behavior alone (used by appraisal, which budgets
        # enough tokens to survive unsuppressed reasoning). See the concrete
        # implementation below for why this must actually set the option now.
        thinking: bool = False,
        context: MindLLMRequestContext | None = None,
        timeout_sec: float | None = None,
        extra_options: dict[str, Any] | None = None,
        pool_wait_sec: float | None = None,
    ) -> tuple[Optional[Dict[str, Any]], str | None, dict[str, Any]]: ...


class MindLLMClient:
    def __init__(self, *, rpc_health: bool = True) -> None:
        self._service_ref = ServiceRef(
            name=settings.SERVICE_NAME,
            node=settings.NODE_NAME,
            version=settings.SERVICE_VERSION,
        )
        # False for Orion Prime (app/prime_loop.py): its calls ride a background route that waits for
        # slot slack by design, so its waits and timeouts are not transport health and must not land
        # in the window the transport metrics read.
        self._rpc_health = rpc_health

    def _bus_enabled(self) -> bool:
        return bool(settings.MIND_LLM_USE_BUS and settings.ORION_BUS_ENABLED)

    def request_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        route: str,
        max_tokens: int,
        temperature: float = 0.2,
        thinking: bool = False,
        context: MindLLMRequestContext | None = None,
        timeout_sec: float | None = None,
        extra_options: dict[str, Any] | None = None,
        pool_wait_sec: float | None = None,
    ) -> tuple[Optional[Dict[str, Any]], str | None, dict[str, Any]]:
        """``timeout_sec`` is the generation budget. ``pool_wait_sec`` (Orion Prime, 2026-11-03): how
        long the call may also wait for a GPU pool seat first, sent as the gateway's
        ``gateway_pool_wait_sec`` option; the bus RPC then waits for both plus a margin, so the
        gateway's own answer ("no seat", or the reply) always arrives before this side gives up.

        On an empty reply the gateway's typed error (``raw.error`` / ``raw.details``) is copied to
        ``meta["gateway_error"]`` so a caller can tell "never got a seat" from "the model failed"."""
        meta: dict[str, Any] = {"route": route, "phase": context.phase_name if context else None}
        if not self._bus_enabled():
            return None, "bus_disabled", meta
        effective_timeout = float(timeout_sec if timeout_sec is not None else settings.MIND_LLM_TIMEOUT_SEC)
        if effective_timeout <= 0:
            return None, "phase_timeout_budget_exhausted", meta
        options: Dict[str, Any] = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "return_json": True,
            "gateway_read_timeout_sec": effective_timeout,
        }
        if extra_options:
            options.update(extra_options)
        options.setdefault("verb", mind_llm_verb(route=route, context=context))
        rpc_timeout = effective_timeout
        if pool_wait_sec is not None and pool_wait_sec > 0:
            options["gateway_pool_wait_sec"] = float(pool_wait_sec)
            rpc_timeout = effective_timeout + float(pool_wait_sec) + POOL_WAIT_RPC_MARGIN_SEC
        if not thinking:
            # 2026-09-08: `options["thinking"] = True` (the old body of this branch)
            # was a pure no-op -- confirmed nothing in orion-llm-gateway ever reads a
            # plain "thinking" option (only chat_template_kwargs.enable_thinking,
            # llm_backend.py:1142, and the narrower structured_output_thinking_policy
            # gate actually toggle model behavior). Every metacog-model caller that
            # left `thinking` at its False default was silently getting the model's
            # own thinking-enabled default instead, which is how semantic_synthesis
            # and stance_handoff burned their whole max_tokens budget on unsuppressed
            # reasoning and never reached the JSON (json_parse_failed on every
            # metacog-routed call after the 2026-09-07 quick->metacog route move).
            # `thinking=False` now actually means what it says. `extra_options` is
            # applied first (above), so a caller that already supplies its own
            # chat_template_kwargs is respected via setdefault, not clobbered.
            ctk = dict(options.get("chat_template_kwargs") or {})
            ctk.setdefault("enable_thinking", False)
            options["chat_template_kwargs"] = ctk
        if context is not None:
            options["mind_run_id"] = context.mind_run_id
            options["mind_phase"] = context.phase_name
            options["mind_router_profile_id"] = context.router_profile_id
            if context.gpu_lease is not None:
                # The gateway attaches this call to the turn's hold (llm-gateway gpu_lease_from_options).
                options[GPU_LEASE_OPTION] = context.gpu_lease
        try:
            content, usage, model_used, result_meta = self._bus_chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                route=route,
                options=options,
                context=context,
                timeout_sec=rpc_timeout,
            )
            meta["model_used"] = model_used
            meta["usage"] = usage
            if isinstance(result_meta, dict) and isinstance(result_meta.get(GATEWAY_ERROR_KEY), dict):
                meta[GATEWAY_ERROR_KEY] = result_meta[GATEWAY_ERROR_KEY]
            if isinstance(result_meta, dict) and isinstance(result_meta.get("pool_wait_ms"), (int, float)):
                meta["pool_wait_ms"] = float(result_meta["pool_wait_ms"])
            if isinstance(result_meta, dict):
                unc = result_meta.get("llm_uncertainty")
                if isinstance(unc, dict):
                    meta["llm_uncertainty"] = unc
                elif options.get("return_logprobs"):
                    logger.info(
                        "mind_llm_logprobs_requested_but_no_uncertainty_summary "
                        "correlation_id=%s mind_run_id=%s phase=%s route=%s "
                        "hint=enable LLM_LOGPROB_SUMMARY_ENABLED on orion-llm-gateway",
                        context.correlation_id if context else None,
                        context.mind_run_id if context else None,
                        context.phase_name if context else None,
                        route,
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "mind_llm_bus_request_failed correlation_id=%s mind_run_id=%s phase=%s route=%s "
                "error_type=%s err=%s",
                context.correlation_id if context else None,
                context.mind_run_id if context else None,
                context.phase_name if context else None,
                route,
                type(exc).__name__,
                exc,
            )
            return None, str(exc), meta
        if not content:
            return None, "empty_llm_response", meta
        parsed = extract_json(content)
        if parsed is None:
            return None, "json_parse_failed", meta
        return parsed, None, meta

    def _bus_chat(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        route: str,
        options: Dict[str, Any],
        context: MindLLMRequestContext | None,
        timeout_sec: float,
    ) -> tuple[str, dict[str, Any], str | None, dict[str, Any]]:
        async def _call() -> tuple[str, dict[str, Any], str | None, dict[str, Any]]:
            bus = OrionBusAsync(url=settings.ORION_BUS_URL, enabled=settings.ORION_BUS_ENABLED)
            await bus.connect()
            try:
                corr = context.envelope_correlation_id() if context else uuid4()
                # One channel per call, never per turn: the first message on it is taken as the answer, so two calls
                # must never listen on the same one. The turn's id stays on the envelope.
                reply_channel = f"{settings.MIND_LLM_REPLY_PREFIX}:{uuid4()}"
                intake_channel = settings.MIND_LLM_INTAKE_CHANNEL
                logger.info(
                    "mind_llm_bus_request_start event=mind_llm_bus_request_start correlation_id=%s "
                    "mind_run_id=%s phase=%s route=%s reply_channel=%s timeout_sec=%s intake_channel=%s",
                    str(corr),
                    context.mind_run_id if context else None,
                    context.phase_name if context else None,
                    route,
                    reply_channel,
                    timeout_sec,
                    intake_channel,
                )
                t0 = time.perf_counter()
                payload = ChatRequestPayload(
                    messages=[
                        LLMMessage(role="system", content=system_prompt),
                        LLMMessage(role="user", content=user_prompt),
                    ],
                    route=route,
                    options=options,
                    session_id=context.session_id if context else None,
                )
                trace = context.trace_baggage() if context else {}
                env = BaseEnvelope(
                    kind="llm.chat.request",
                    source=self._service_ref,
                    correlation_id=corr,
                    reply_to=reply_channel,
                    trace=trace,
                    causality_chain=list(context.causality_chain or []) if context else [],
                    payload=payload.model_dump(mode="json"),
                )
                try:
                    msg = await bus.rpc_request(
                        intake_channel,
                        env,
                        reply_channel=reply_channel,
                        timeout_sec=timeout_sec,
                    )
                except Exception as exc:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    logger.warning(
                        "mind_llm_bus_request_failed event=mind_llm_bus_request_failed correlation_id=%s "
                        "mind_run_id=%s phase=%s route=%s reply_channel=%s timeout_sec=%s intake_channel=%s "
                        "elapsed_ms=%.1f error_type=%s err=%s",
                        str(corr),
                        context.mind_run_id if context else None,
                        context.phase_name if context else None,
                        route,
                        reply_channel,
                        timeout_sec,
                        intake_channel,
                        elapsed_ms,
                        type(exc).__name__,
                        exc,
                    )
                    raise
                decoded = bus.codec.decode(msg.get("data"))
                if not decoded.ok:
                    raise RuntimeError(f"LLM bus decode failed: {decoded.error}")
                result = ChatResultPayload.model_validate(decoded.envelope.payload)
                usage = dict(result.usage or {})
                result_meta = dict(result.meta or {})
                gateway_error = gateway_error_of(result.raw)
                if gateway_error is not None:
                    result_meta[GATEWAY_ERROR_KEY] = gateway_error
                return str(result.content or result.text or ""), usage, result.model_used, result_meta
            finally:
                # Before close, even on timeout/error: fold this call's outcome into the
                # process sink so the published window sees it.
                if self._rpc_health:
                    RPC_HEALTH_SINK.absorb_bus(bus)
                await bus.close()

        return _run_blocking(_call())


class FakeMindLLMClient:
    """Deterministic JSON responses for unit tests."""

    def __init__(self, responses: list[Dict[str, Any]] | None = None) -> None:
        self._responses = list(responses or [])
        self._idx = 0
        self.calls: list[dict[str, Any]] = []

    def request_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        route: str,
        max_tokens: int,
        temperature: float = 0.2,
        thinking: bool = False,
        context: MindLLMRequestContext | None = None,
        timeout_sec: float | None = None,
        extra_options: dict[str, Any] | None = None,
        pool_wait_sec: float | None = None,
    ) -> tuple[Optional[Dict[str, Any]], str | None, dict[str, Any]]:
        self.calls.append(
            {
                "route": route,
                "max_tokens": max_tokens,
                "thinking": thinking,
                "context": context,
                "timeout_sec": timeout_sec,
                "extra_options": extra_options,
                "pool_wait_sec": pool_wait_sec,
            }
        )
        if self._idx >= len(self._responses):
            return None, "fake_exhausted", {"route": route}
        payload = self._responses[self._idx]
        self._idx += 1
        return dict(payload), None, {"route": route, "model_used": route}


_client: MindLLMClient | None = None
_override: MindLLMClientProtocol | None = None


def get_llm_client() -> MindLLMClientProtocol:
    global _client
    if _override is not None:
        return _override
    if _client is None:
        _client = MindLLMClient()
    return _client


def set_llm_client_override(client: MindLLMClientProtocol | None) -> None:
    global _override
    _override = client


def set_llm_client_factory(factory: Callable[[], MindLLMClientProtocol] | None) -> None:
    global _client, _override
    if factory is None:
        _override = None
        _client = None
        return
    _override = factory()

