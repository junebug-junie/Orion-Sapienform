from dataclasses import dataclass
from typing import Any, Dict, Optional, List, Coroutine, Sequence, Tuple
import asyncio
import logging
import os
import re
import time

import httpx

from orion.llm.openai_message_content import join_openai_message_content
from orion.llm.routes import METACOG_LLM_ROUTES
from app.vision import (
    AttachmentFetchError,
    build_multimodal_messages,
    resolve_vision_capability,
)
from orion.core.bus.async_service import OrionBusAsync

from . import lane_door, lane_senders, pool_placement, upstream_cancel
from .ctx_overflow import CONTEXT_OVERFLOW_ERROR, is_context_overflow
from .fast_thinking import GPU3_WORK_CLASSES, with_gpu3_route_defaults
from .models import ChatBody, ChatMessage
from .settings import settings
from .profiles import LLMProfileRegistry, LLMProfile
from .lane_routes import resolve_llm_lane_route
from .structured_output import apply_structured_output_to_payload, response_format_for_backend
from . import strata_structured
from .llm_uncertainty import (
    extract_llm_uncertainty_from_native_completion,
    extract_llm_uncertainty_from_openai_response,
)

logger = logging.getLogger("orion-llm-gateway.backend")


def _thought_debug_enabled() -> bool:
    return str(os.getenv("DEBUG_THOUGHT_PROCESS", "false")).strip().lower() in {"1", "true", "yes", "on"}


def _debug_len(value: Any) -> int:
    return len(str(value or ""))


def _debug_snippet(value: Any, max_len: int = 200) -> str:
    text = str(value or "").strip()
    if len(text) <= max_len:
        return text
    return f"{text[:max_len]}…"


def _preview_text(value: str | None, limit: int = 220) -> str:
    if not value:
        return ""
    return repr(value[:limit])


@dataclass(frozen=True)
class RouteTarget:
    url: str
    backend: Optional[str] = None
    served_by: Optional[str] = None
    model: Optional[str] = None


def _run_async(coro: asyncio.Future | Coroutine[Any, Any, Any]) -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)
        return
    loop.create_task(coro)


# ─────────────────────────────────────────────
# 1. Configuration & Profile Loading
# ─────────────────────────────────────────────

_profile_registry: LLMProfileRegistry = settings.load_profile_registry()


def _resolve_route(body: ChatBody) -> Tuple[str, str]:
    """Route NAME only. Placement (which GPU) is the pool's grant, never decided here."""
    opts = body.options or {}
    route = body.route or opts.get("route") or opts.get("routing_key")
    if body.route:
        route_source = "payload.route"
    elif opts.get("route"):
        route_source = "options.route"
    elif opts.get("routing_key"):
        route_source = "options.routing_key"
    else:
        route_source = "default"
    return str(route or settings.llm_route_default or "chat"), route_source


def _context_overflow_result(
    response: Any, *, route: Optional[str], served_by: Optional[str], spark_meta: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """A prompt the granted role could not hold, as a typed error result (None otherwise).

    main.py releases the lease and re-leases ONCE with a larger min_ctx_tokens, so the pool (not
    this gateway) picks a role that fits. Narrow on purpose: only is_context_overflow's markers.
    """
    status = int(getattr(response, "status_code", 0) or 0)
    if status < 400:
        return None
    try:
        body = response.json()
    except Exception:  # noqa: BLE001 -- a non-JSON body is not an overflow signal
        return None
    if not is_context_overflow(status, body):
        return None
    err = body.get("error") if isinstance(body, dict) else None
    message = str((err.get("message") if isinstance(err, dict) else err) or body)[:500]
    logger.warning("[LLM-GW ctx] context overflow route=%s served_by=%s status=%s", route, served_by, status)
    return {
        "text": f"[Error: context overflow on {served_by or route}: {message}]",
        "spark_meta": spark_meta,
        "raw": {"error": CONTEXT_OVERFLOW_ERROR,
                "details": {"status_code": status, "message": message, "route": route, "served_by": served_by}},
    }


# How much of an upstream's own error message survives into the reply/log/lease release.
UPSTREAM_ERROR_MESSAGE_MAX_CHARS = 500


def _upstream_error_message(response: Any) -> str:
    """The upstream's own words for why it failed (llama.cpp: ``{"error": {"message": ...}}``),
    whitespace-collapsed and truncated. Falls back to the body text, then the reason phrase."""
    message: Any = None
    try:
        body = response.json()
    except Exception:  # noqa: BLE001 -- a non-JSON body still has text
        body = None
    if isinstance(body, dict):
        err = body.get("error")
        message = err.get("message") if isinstance(err, dict) else err
    if not message:
        try:
            message = response.text
        except Exception:  # noqa: BLE001
            message = None
    if not message:
        message = getattr(response, "reason_phrase", None) or "no body"
    return " ".join(str(message).split())[:UPSTREAM_ERROR_MESSAGE_MAX_CHARS]


def upstream_error_class(status: int) -> str:
    """The class names stage 6.2 inference telemetry already uses
    (orion/schemas/llm_inference_projection.py): 5xx is the node failing, 404 a missing
    endpoint, any other 4xx the caller's request, a 2xx error body a generic upstream error."""
    if status >= 500:
        return "upstream_http_5xx"
    if status == 404:
        return "upstream_not_found"
    if status >= 400:
        return "upstream_http_4xx"
    return "upstream_error"


# The answers to these calls are made of a person's own chat words, so no part of one goes to the log.
_PRIVATE_PURPOSES = frozenset({"chat_threads"})


def _is_private(body: Any) -> bool:
    return str((getattr(body, "options", None) or {}).get("purpose") or "").strip().lower() in _PRIVATE_PURPOSES


def _without_reasoning(raw_data: Any) -> Any:
    """A private answer without what the model thought first. Every hop after this one prints the start of the thinking, and nobody reads it."""
    choices = raw_data.get("choices") if isinstance(raw_data, dict) else None
    if not isinstance(choices, list):
        return raw_data
    keys = {"reasoning", "reasoning_content", "reasoning_text"}
    kept = []
    for choice in choices:
        if isinstance(choice, dict):
            choice = {k: v for k, v in choice.items() if k not in keys}
            if isinstance(choice.get("message"), dict):
                choice["message"] = {k: v for k, v in choice["message"].items() if k not in keys}
        kept.append(choice)
    return {**raw_data, "choices": kept}


def _upstream_failure_result(
    *,
    backend_name: str,
    url: str,
    status: Optional[int],
    message: str,
    route: Optional[str],
    served_by: Optional[str],
    spark_meta: Dict[str, Any],
    trace_id: Optional[str],
    error: Optional[str] = None,
    reason: Optional[str] = None,
    private: bool = False,
) -> Dict[str, Any]:
    """An upstream that failed, as the gateway's standard failure reply: empty text, ``raw.error``
    naming the class, ``raw.details`` carrying the upstream's own (truncated) message.

    Same shape as every other gateway failure (pool unavailable, recalled, caller deadline), so
    callers that already handle those handle this: cortex-exec's ``gateway_error_step_failure``
    fails the step by name (it only does so when content is empty), main.py releases the pool
    lease as ``upstream_error``, stage 6.2 telemetry counts the class. The old shape -- text
    ``[Error: llamacpp failed: ...]`` and ``raw={}`` -- passed cortex-exec as a successful step:
    2026-10-02..06 the gpu2 worker 500'd 44/44 agent calls ("No user query found in messages")
    and callers recorded success with blank/error-text answers.
    """
    if private:      # a server can quote what it could not read. The status and the class still say what went wrong
        message = f"(private, {len(message)} characters)"
    if error is None:
        error = upstream_error_class(int(status or 0))
    if reason is None:
        reason = f"http_{status}" if status and status >= 400 else "error_body"
    logger.error(
        "[LLM-GW] upstream_failed backend=%s error=%s reason=%s status=%s route=%s served_by=%s url=%s corr=%s "
        "message=%r",
        backend_name, error, reason, status, route, served_by, url, trace_id, message,
    )
    return {
        "text": "",
        "spark_meta": spark_meta,
        "raw": {
            "error": error,
            "details": {
                "reason": reason,
                "status_code": status,
                "message": message,
                "backend": backend_name,
                "route": route,
                "served_by": served_by,
                "url": url,
            },
        },
    }


def _upstream_exception_result(
    exc: BaseException,
    *,
    backend_name: str,
    url: str,
    route: Optional[str],
    served_by: Optional[str],
    spark_meta: Dict[str, Any],
    trace_id: Optional[str],
    private: bool = False,
) -> Dict[str, Any]:
    """The request never got a usable answer (timeout, refused connection, broken transport,
    unparseable body): the same failure reply, classed the way telemetry already classed the old
    text. Anything else raised inside the call is the gateway's own bug, not the worker's:
    ``gateway_exception`` (unattributed in telemetry), still a failure to the caller and still
    an ``upstream_error`` lease release (the slot's call did fail)."""
    if isinstance(exc, httpx.TimeoutException):
        error = "upstream_timeout"
    elif isinstance(exc, httpx.ConnectError):
        error = "upstream_connect"
    elif isinstance(exc, (httpx.HTTPError, ValueError)):
        # ValueError covers json.JSONDecodeError on a non-JSON 2xx body.
        error = "upstream_error"
    else:
        error = "gateway_exception"
    message = " ".join(str(exc).split())[:UPSTREAM_ERROR_MESSAGE_MAX_CHARS] or type(exc).__name__
    return _upstream_failure_result(
        backend_name=backend_name, url=url, status=None, message=message, route=route,
        served_by=served_by, spark_meta=spark_meta, trace_id=trace_id,
        error=error, reason=type(exc).__name__, private=private,
    )


def _gateway_cancelled_result(
    exc: BaseException,
    *,
    backend_name: str,
    url: str,
    route: Optional[str],
    served_by: Optional[str],
    spark_meta: Dict[str, Any],
    trace_id: Optional[str],
) -> Optional[Dict[str, Any]]:
    """None unless the gateway itself hung up on this call (upstream_cancel: caller budget
    exhausted, lease lost/recalled, caller cancelled). Then the exception the request raised --
    RemoteProtocolError, ReadError, ConnectError on a socket we shut down -- is the gateway's own
    doing: log it as ``upstream_cancelled`` at WARNING, never ``upstream_failed`` at ERROR, so the
    worker is not blamed for the gateway's hang-up (2026-10-09: 16/16 upstream_failed
    RemoteProtocolError lines landed 5-9 ms after gateway_caller_budget_exhausted).

    The returned result does not reach a caller or telemetry: main._run_on_grant replaces any error
    result of a call it cancelled with its own reply and sets the lease release reason itself.
    ``raw.error`` is still set (so that replacement keeps happening) and mirrors the class main.py
    substitutes -- ``gpu_pool_recalled`` for a lease cancel, ``timeout`` otherwise -- so even a
    future path that forwarded it would count as the cancel, never as an upstream_error.

    Known narrow race: a genuine upstream drop whose exception is caught just after a cancel fires
    is logged as the cancel. The caller's outcome is identical either way (main.py substitutes its
    own reply); ``after_cancel_ms`` near 0 marks such a line."""
    if not isinstance(exc, (httpx.TransportError, OSError)):
        # Only a transport failure can be the hang-up. A gateway bug (KeyError in post-processing,
        # ...) that happens to land after a cancel stays gateway_exception at ERROR, traceback kept.
        return None
    handle = upstream_cancel.cancelled_by_gateway()
    if handle is None:
        return None
    reason = str(handle.reason or "")
    error_code = pool_placement.POOL_RECALLED if reason.startswith("lease_") else "timeout"
    now = time.monotonic()
    elapsed_ms = int((now - handle.started_at) * 1000)
    after_cancel_ms = int((now - handle.cancelled_at) * 1000) if handle.cancelled_at is not None else None
    logger.warning(
        "[LLM-GW] upstream_cancelled backend=%s reason=%s exc=%s route=%s served_by=%s url=%s corr=%s "
        "elapsed_ms=%s after_cancel_ms=%s message=%r",
        backend_name, handle.reason, type(exc).__name__, route, served_by, url, trace_id,
        elapsed_ms, after_cancel_ms, " ".join(str(exc).split())[:UPSTREAM_ERROR_MESSAGE_MAX_CHARS],
    )
    return {
        "text": "",
        "spark_meta": spark_meta,
        "raw": {
            "error": error_code,
            "details": {
                "reason": handle.reason,
                "cancelled_by": "gateway",
                "exception": type(exc).__name__,
                "backend": backend_name,
                "route": route,
                "served_by": served_by,
                "url": url,
            },
        },
    }


def _upstream_http_failure(
    response: Any,
    *,
    backend_name: str,
    url: str,
    route: Optional[str],
    served_by: Optional[str],
    spark_meta: Dict[str, Any],
    trace_id: Optional[str],
    private: bool = False,
) -> Optional[Dict[str, Any]]:
    """None for a 2xx/3xx; otherwise the typed failure for a non-2xx upstream reply."""
    status = int(getattr(response, "status_code", 0) or 0)
    if status < 400:
        return None
    return _upstream_failure_result(
        backend_name=backend_name, url=url, status=status, message=_upstream_error_message(response),
        route=route, served_by=served_by, spark_meta=spark_meta, trace_id=trace_id, private=private,
    )


def _error_body_message(data: Any) -> Optional[str]:
    """A 2xx body that is an error report rather than a completion (``{"error": ...}`` with no
    ``choices``/``content``/``message``) -> its message; None for anything else."""
    if not isinstance(data, dict) or not data.get("error"):
        return None
    if data.get("choices") or data.get("content") or data.get("message"):
        return None
    err = data.get("error")
    message = err.get("message") if isinstance(err, dict) else err
    return " ".join(str(message or err).split())[:UPSTREAM_ERROR_MESSAGE_MAX_CHARS]


def _timeout_summary(read_sec: Optional[float] = None) -> str:
    r = read_sec if read_sec is not None else float(getattr(settings, "read_timeout_sec", 60.0) or 60.0)
    return (
        f"connect:{getattr(settings, 'connect_timeout_sec', 10.0)} "
        f"read:{r}"
    )


def _resolve_http_read_timeout_sec(body: Optional[ChatBody]) -> float:
    """
    HTTP read timeout for upstream OpenAI-compatible / Ollama calls.

    Callers (e.g. cortex-exec) may set options['gateway_read_timeout_sec'] so the
    gateway does not abort before the bus RPC timeout that wraps this request.
    """
    deep = getattr(body, "route", None) == "deep.thinker.v1"
    cap = 1800.0 if deep else 900.0
    default = 1800.0 if deep else float(getattr(settings, "read_timeout_sec", 60.0) or 60.0)
    if body is None:
        return max(30.0, min(default, cap))
    opts = getattr(body, "options", None) or {}
    raw = opts.get("gateway_read_timeout_sec")
    if raw is None:
        return max(30.0, min(default, cap))
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return max(30.0, min(default, cap))
    return max(30.0, min(v, cap))


def resolve_caller_budget_sec(body: Optional[ChatBody]) -> float:
    """How long the CALLER will wait, for admission purposes -- the raw
    options['gateway_read_timeout_sec'] when given (floor 1s, cap 900s), else the
    same default `_resolve_http_read_timeout_sec` uses. Deliberately not floored at
    30s like the HTTP read: that floor protects the upstream client from a
    misconfigured tiny timeout, but an 8s caller (memory-consolidation classify)
    is gone at 8s, and queueing its request for 30s generates into the void."""
    cap = 1800.0 if getattr(body, "route", None) == "deep.thinker.v1" else 900.0
    opts = getattr(body, "options", None) or {}
    raw = opts.get("gateway_read_timeout_sec")
    if raw is not None:
        try:
            v = float(raw)
        except (TypeError, ValueError):
            v = None
        if v is not None and v > 0:
            return max(1.0, min(v, cap))
    return _resolve_http_read_timeout_sec(body)


def _common_http_client(body: Optional[ChatBody] = None) -> httpx.Client:
    """
    Returns an HTTP client using configured timeouts; optional ChatBody can
    override read timeout via options['gateway_read_timeout_sec'].
    """
    read_sec = _resolve_http_read_timeout_sec(body)
    # Inside a pool-leased call (main._run_on_grant) the transport lets the event loop stop this
    # request when the lease is recalled/lost or the caller's budget runs out (upstream_cancel.py).
    transport = upstream_cancel.cancellable_transport()
    return httpx.Client(
        timeout=httpx.Timeout(
            connect=getattr(settings, "connect_timeout_sec", 10.0),
            read=read_sec,
            write=10.0,
            pool=10.0,
        ),
        # The lane door in front of the granted server (app/lane_door.py): this call's lease id.
        headers=lane_door.headers(upstream_cancel.current_lease_id()),
        **({"transport": transport} if transport is not None else {}),
    )


# ─────────────────────────────────────────────
# 2. Helpers (Text Extraction, Profiles)
# ─────────────────────────────────────────────

def _extract_text_from_openai_response(data: Dict[str, Any], *, private: bool = False) -> str:
    """
    Generic extractor for OpenAI-compatible responses (vLLM & llama.cpp).
    """
    try:
        choices = data.get("choices") or []
        if not choices:
            return ""

        first = choices[0] or {}

        # 1. Chat Completion
        msg = first.get("message")
        if isinstance(msg, dict) and msg.get("content") is not None:
            return join_openai_message_content(msg.get("content"))

        # 2. Text Completion
        if "text" in first:
            return str(first["text"]).strip()

    except Exception:
        pass

    logger.warning(f"[LLM-GW] Response format not understood: {'(private)' if private else str(data)[:200]}...")
    return ""


def _extract_reasoning_from_openai_response(data: Dict[str, Any]) -> Optional[str]:
    """Extract structured reasoning emitted by provider/OpenAI-compatible payloads only."""
    try:
        choices = data.get("choices") or []
        if not choices:
            return None
        first = choices[0] or {}
        msg = first.get("message")
        candidates: List[Any] = []
        if isinstance(msg, dict):
            candidates.extend(
                [
                    msg.get("reasoning_content"),
                    msg.get("reasoning"),
                    msg.get("reasoning_text"),
                ]
            )
            content_parts = msg.get("content")
            if isinstance(content_parts, list):
                for part in content_parts:
                    if not isinstance(part, dict):
                        continue
                    part_type = str(part.get("type") or "").strip().lower()
                    if part_type in {"reasoning", "reasoning_text", "thinking", "analysis"}:
                        candidates.extend(
                            [
                                part.get("text"),
                                part.get("content"),
                                part.get("reasoning"),
                            ]
                        )
        candidates.extend(
            [
                first.get("reasoning_content"),
                first.get("reasoning"),
                first.get("reasoning_text"),
            ]
        )
        for candidate in candidates:
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
    except Exception:
        return None
    return None


_THINK_CLOSE_ONLY_RE = re.compile(r"</think\s*>", flags=re.IGNORECASE)


def _split_think_blocks(text: str) -> Tuple[str, Optional[str]]:
    raw = str(text or "")
    if "<think>" not in raw:
        close_match = _THINK_CLOSE_ONLY_RE.search(raw)
        if close_match:
            hidden = raw[: close_match.start()].strip()
            visible = raw[close_match.end() :].strip()
            return visible, (hidden or None)
        return raw.strip(), None
    visible = raw
    traces: List[str] = []
    while "<think>" in visible:
        start = visible.find("<think>")
        if start < 0:
            break
        end = visible.find("</think>", start)
        close_len = len("</think>") if end >= 0 else 0
        block = visible[start + len("<think>") : (end if end >= 0 else len(visible))].strip()
        if block:
            traces.append(block)
        if end >= 0:
            visible = (visible[:start] + visible[end + close_len :]).strip()
        else:
            # Unclosed think block: strip from open tag to end to avoid leaking reasoning.
            visible = visible[:start].strip()
            break
    reasoning = "\n\n".join(traces).strip() if traces else None
    return visible.strip(), (reasoning or None)


def _debug_think_capture(raw_text: str, label: str) -> None:
    if not raw_text:
        logger.warning("think_debug label=%s raw_text empty", label)
        return
    start = raw_text.find("<think>")
    end = raw_text.find("</think>")
    excerpt_start = max(0, (start if start >= 0 else 0) - 200)
    excerpt_end = min(len(raw_text), ((end + len("</think>")) if end >= 0 else min(len(raw_text), 400)) + 200)
    excerpt = raw_text[excerpt_start:excerpt_end]
    logger.warning(
        "think_debug label=%s has_open=%s has_close=%s start=%s end=%s excerpt=%r raw_len=%s",
        label,
        start >= 0,
        end >= 0,
        start,
        end,
        excerpt,
        len(raw_text),
    )


def _extract_vector_from_openai_response(data: Dict[str, Any]) -> Optional[List[float]]:
    """
    Best-effort extraction of an embedding/state vector from OpenAI-compatible
    response payloads.

    We support multiple possible key names because Orion may run mixed gateways:
    - A "neural" llama.cpp host that returns an internal state vector
    - A standard host that returns only text

    Preferred key order:
      1) spark_vector
      2) state_embedding / state_vector
      3) embedding / embeds / vector

    Also checks inside choices[0] for the same keys.
    """

    def _maybe_vec(obj: Any) -> Optional[List[float]]:
        if isinstance(obj, list) and obj:
            if all(isinstance(x, (int, float)) for x in obj):
                return [float(x) for x in obj]
            if isinstance(obj[0], list) and obj[0] and all(isinstance(x, (int, float)) for x in obj[0]):
                return [float(x) for x in obj[0]]
        return None

    # Top-level keys
    for k in ("spark_vector", "state_embedding", "state_vector", "embedding", "embeds", "vector", "action_indices"):
        v = _maybe_vec(data.get(k))
        if v is not None:
            return v

    # Common OpenAI-compatible location: choices[0]
    try:
        choices = data.get("choices") or []
        first = (choices[0] or {}) if choices else {}
        for k in ("spark_vector", "state_embedding", "state_vector", "embedding", "embeds", "vector", "action_indices"):
            v = _maybe_vec(first.get(k))
            if v is not None:
                return v
    except Exception:
        pass

    return None


def _select_profile(profile_name: str | None) -> LLMProfile | None:
    if not _profile_registry.profiles:
        return None

    # 1. Explicit
    if profile_name:
        try:
            return _profile_registry.get(profile_name)
        except KeyError:
            logger.warning(f"[LLM-GW] Profile '{profile_name}' not found.")

    # 2. Default
    if settings.llm_default_profile_name:
        try:
            return _profile_registry.get(settings.llm_default_profile_name)
        except KeyError:
            pass

    return None


# Servers that take the OpenAI request extras (response_format, chat_template_kwargs, logprobs).
# Only "llamacpp" also has the native /apply-template + /completion path.
OPENAI_COMPAT_BACKENDS = ("vllm", "llamacpp", "llama-cola", "strata", "lapilli")


def _normalize_backend_name(backend: str) -> str:
    normalized = backend.replace("_", "-").lower()
    if normalized == "llama-cpp":
        return "llamacpp"
    return normalized


def _pick_backend(options: Dict[str, Any] | None, profile: LLMProfile | None) -> str:
    opts = options or {}
    backend = opts.get("backend")
    if not backend and profile:
        backend = profile.backend

    backend = _normalize_backend_name(backend or settings.default_backend or "vllm")

    if backend not in (*OPENAI_COMPAT_BACKENDS, "ollama"):
        logger.warning(f"[LLM-GW] Unknown backend '{backend}'; defaulting to vllm")
        return "vllm"
    return backend


def _resolve_model(body_model: str | None, profile: LLMProfile | None) -> str:
    if body_model:
        return body_model
    if profile:
        return profile.model_id

    # Fallback logic
    fallback = getattr(settings, "default_model", None)
    if not fallback:
        # Try env var scan
        for attr in ("ORION_DEFAULT_LLM_MODEL", "orion_default_llm_model"):
            val = getattr(settings, attr, None)
            if val:
                fallback = val
                break

    return fallback or "Active-GGUF-Model"


def _normalize_model_for_vllm(model: str) -> str:
    """Resolve aliases like 'mistral' -> 'mistralai/Mistral-7B...' via registry."""
    if not model or "/" in model:
        return model
    try:
        return _profile_registry.get(model).model_id
    except Exception:
        return model


def _serialize_messages(messages: Sequence[ChatMessage] | Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    serialized: List[Dict[str, str]] = []
    for msg in messages:
        if hasattr(msg, "model_dump"):
            dumped = msg.model_dump()
            if dumped.get("content") is not None:
                serialized.append({"role": dumped.get("role", "user"), "content": str(dumped["content"])})
        elif isinstance(msg, dict):
            content = msg.get("content")
            if content is not None:
                serialized.append({"role": str(msg.get("role", "user")), "content": str(content)})
    return serialized


# ─────────────────────────────────────────────
# 3. Spark Integration
# ─────────────────────────────────────────────

def _get_raw_user_text(body: ChatBody) -> Optional[str]:
    """
    Best-effort extraction of a canonical 'raw user text' that should drive Spark.

    Why: some verbs/packs (e.g., plan_goal / exec_step) build a mega-prompt that
    includes templates + context. If Spark encodes that scaffold, metrics will
    swing dramatically across verbs and habituate incorrectly.

    Preferred location (non-breaking): body.options["raw_user_text"].
    Also supports a couple aliases to keep it flexible.
    """
    try:
        if getattr(body, "raw_user_text", None):
            raw = str(body.raw_user_text or "").strip()
            if raw:
                return raw
        opts = body.options or {}
        raw = (
            opts.get("raw_user_text")
            or opts.get("spark_raw_user_text")
            or opts.get("user_text")
        )
        if raw is None:
            return None
        raw = str(raw).strip()
        return raw or None
    except Exception:
        return None


def _spark_ingest_for_body(body: ChatBody) -> Dict[str, Any]:
    try:
        messages = _serialize_messages(body.messages or [])
        if not messages:
            return {}

        source = getattr(body, "source", "llm-gateway")
        verb = getattr(body, "verb", None) or "unknown"

        raw_user_text = _get_raw_user_text(body)
        latest_user = raw_user_text

        if not latest_user:
            for m in reversed(messages):
                if (m.get("role") or "").lower() == "user":
                    latest_user = m.get("content")
                    break

        if not latest_user:
            latest_user = messages[-1].get("content")

        if not latest_user:
            return {}

        return {
            "latest_user_message": str(latest_user),
            "trace_verb": verb,
            "spark_phase": "pre",
            "spark_used_raw_user_text": bool(raw_user_text),
        }
    except Exception as e:
        logger.warning(f"[LLM-GW Spark] Ingestion failed: {e}")
        return {}


_SKIP_SPARK_CANDIDATE_PURPOSES = frozenset({"introspect", "classify"}) | _PRIVATE_PURPOSES
_INTROSPECT_SPARK_VERB = "introspect_spark"


def _should_publish_spark_candidate(body: ChatBody, spark_meta: Dict) -> bool:
    """
    Chat-turn candidates feed spark-introspector; internal RPCs (introspect_spark,
    memory classify) must not republish or they create self-sustaining heavy loops.
    """
    if not spark_meta or not spark_meta.get("latest_user_message"):
        return False

    opts = body.options or {}
    if opts.get("skip_spark_candidate_publish"):
        return False

    purpose = str(opts.get("purpose") or "").strip().lower()
    if purpose in _SKIP_SPARK_CANDIDATE_PURPOSES:
        return False

    verb = str(
        getattr(body, "verb", None)
        or opts.get("verb")
        or spark_meta.get("trace_verb")
        or ""
    ).strip().lower()
    if verb == _INTROSPECT_SPARK_VERB:
        return False

    if bool(opts.get("post_turn")) and bool(opts.get("skip_chat_stance_inputs")):
        return False

    mind_phase = str(opts.get("mind_phase") or "").strip()
    if mind_phase:
        return False

    return True


def _maybe_publish_spark_introspect(body: ChatBody, spark_meta: Dict, response_text: str):
    try:
        if not _should_publish_spark_candidate(body, spark_meta):
            return

        payload = {
            "trace_id": body.trace_id or "gw",
            "source": getattr(body, "source", "gw"),
            "prompt": spark_meta.get("latest_user_message") or "",
            "response": response_text,
            "spark_meta": spark_meta,
        }
        _run_async(_publish_spark_introspect(payload))
    except Exception as e:
        logger.error(f"[LLM-GW Spark] Publish failed: {e}")


async def _publish_spark_introspect(payload: Dict[str, Any]) -> None:
    """
    Option 1 fix: publish SparkCandidate as a Titanium envelope.

    Old behavior published a raw dict, which breaks strict consumers (Hunter/codec)
    and bypasses channel catalog ↔ schema registry enforcement.
    """
    import uuid
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.schemas.telemetry.spark_candidate import SparkCandidateV1

    # Validate against schema declared in channels.yaml for this channel
    candidate = SparkCandidateV1.model_validate(payload)

    # correlation_id: if trace_id is a UUID, use it for joinability; else generate one
    try:
        corr_id = uuid.UUID(str(candidate.trace_id))
    except Exception:
        corr_id = uuid.uuid4()

    env = BaseEnvelope(
        kind="spark.candidate",  # keep the existing kind string already seen on-bus
        source=ServiceRef(
            name=settings.service_name,
            node=settings.node_name,
            version=settings.service_version,
            instance=None,
        ),
        correlation_id=corr_id,
        payload=candidate.model_dump(mode="json"),
    )

    bus = OrionBusAsync(
        url=settings.orion_bus_url,
        enabled=settings.orion_bus_enabled,
        enforce_catalog=settings.orion_bus_enforce_catalog,
    )
    await bus.connect()
    try:
        await bus.publish(settings.channel_spark_introspect_candidate, env)
    finally:
        await bus.close()


def _spark_post_ingest_for_reply(body: ChatBody, spark_meta: Dict[str, Any], response_text: str) -> None:
    try:
        if not spark_meta:
            return
        if not response_text:
            return
        spark_meta["latest_assistant_message"] = str(response_text)[:2000]
    except Exception as e:
        logger.warning(f"[LLM-GW Spark] Post-ingest failed: {e}")


# ─────────────────────────────────────────────
# 4. Core HTTP Execution (Unified)
# ─────────────────────────────────────────────



def _extract_text_from_ollama_response(data: Dict[str, Any]) -> str:
    if not isinstance(data, dict):
        return ""
    message = data.get("message") or {}
    if isinstance(message, dict) and message.get("content") is not None:
        return str(message["content"]).strip()
    response = data.get("response")
    if response is not None:
        return str(response).strip()
    return ""


def _build_ollama_payload(body: ChatBody, model: str) -> Dict[str, Any]:
    opts = body.options or {}
    options_payload: Dict[str, Any] = {}

    mapped = {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "max_tokens": "num_predict",
        "num_predict": "num_predict",
        "repeat_penalty": "repeat_penalty",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "seed": "seed",
        "num_ctx": "num_ctx",
        "stop": "stop",
    }

    for source_key, target_key in mapped.items():
        val = opts.get(source_key)
        if val is not None:
            options_payload[target_key] = val

    return {
        "model": model,
        "messages": _serialize_messages(body.messages or []),
        "stream": False,
        "options": options_payload,
    }


def _refuse_attachments_on_unsupported_path(
    body: ChatBody, path_label: str
) -> Optional[Dict[str, Any]]:
    """Refuse a turn carrying images on a backend path that cannot send them.

    Only the OpenAI-compatible path builds multimodal content parts. Ollama uses
    its own `images: [b64]` field, and llama.cpp's native /completion path takes
    a flat prompt string -- neither is wired here.

    Without this guard those paths would drop the attachments and answer from the
    text alone, which is precisely the failure the whole feature exists to
    prevent: Orion would appear to have looked at something it never received.
    Returning None means "no attachments, carry on".
    """
    attachments = list(getattr(body, "attachments", None) or [])
    if not attachments:
        return None
    err = f"{path_label} cannot accept image attachments"
    logger.error("[LLM-GW] refusing attachments: %s (count=%s)", err, len(attachments))
    diag = {
        "attachment_count": len(attachments),
        "status": "refused",
        "vision": False,
        "source": "unsupported-backend-path",
        "detail": err,
    }
    return {"text": f"[Error: {err}]", "spark_meta": {}, "raw": {"vision": diag}, "vision": diag}


def _execute_ollama_chat(
    body: ChatBody,
    model: str,
    base_url: str,
    route: Optional[str] = None,
    served_by: Optional[str] = None,
) -> Dict[str, Any]:
    if not base_url:
        err = "ollama URL not configured"
        logger.error(f"[LLM-GW] {err}")
        return {"text": f"[Error: {err}]", "spark_meta": {}, "raw": {}}

    refusal = _refuse_attachments_on_unsupported_path(body, "ollama")
    if refusal is not None:
        return refusal

    spark_meta = _spark_ingest_for_body(body)
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = _build_ollama_payload(body, model)

    logger.info(f"[LLM-GW] ollama req model={model} msgs={len(body.messages or [])} url={url}")

    try:
        with _common_http_client(body) as client:
            r = client.post(url, json=payload)
            failed = _upstream_http_failure(
                r, backend_name="ollama", url=url, route=route, served_by=served_by,
                spark_meta=spark_meta, trace_id=body.trace_id,
            )
            if failed is not None:
                return failed
            raw_data = r.json()
            text = _extract_text_from_ollama_response(raw_data)

            _spark_post_ingest_for_reply(body, spark_meta, text)
            _maybe_publish_spark_introspect(body, spark_meta, text)

            return {
                "text": text,
                "spark_meta": spark_meta,
                "spark_vector": None,
                "raw": raw_data,
            }
    except httpx.TimeoutException as e:
        cancelled = _gateway_cancelled_result(e, backend_name="ollama", url=url, route=route,
                                             served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id)
        if cancelled is not None:
            return cancelled
        logger.error(
            "[LLM-GW] ollama TIMEOUT route=%s served_by=%s url=%s corr=%s timeouts=%s",
            route,
            served_by,
            url,
            body.trace_id,
            _timeout_summary(_resolve_http_read_timeout_sec(body)),
        )
        return _upstream_exception_result(e, backend_name="ollama", url=url, route=route, served_by=served_by,
                                          spark_meta=spark_meta, trace_id=body.trace_id)
    except Exception as e:
        cancelled = _gateway_cancelled_result(e, backend_name="ollama", url=url, route=route,
                                             served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id)
        if cancelled is not None:
            return cancelled
        logger.error(f"[LLM-GW] ollama error: {e}", exc_info=True)
        return _upstream_exception_result(e, backend_name="ollama", url=url, route=route, served_by=served_by,
                                          spark_meta=spark_meta, trace_id=body.trace_id)


def _should_use_native_llamacpp_completion(body: ChatBody, backend: str) -> bool:
    opts = body.options or {}
    if opts.get("response_format"):
        return False
    return (
        backend == "llamacpp"
        and bool(opts.get("return_logprobs"))
        and bool(getattr(settings, "llm_logprob_summary_enabled", False))
        and bool(getattr(settings, "llm_logprob_native_completion_enabled", False))
        and str(opts.get("logprob_probe_mode") or "").strip().lower() == "native_completion"
    )


def _execute_llamacpp_native_completion(
    body: ChatBody,
    model: str,
    base_url: str,
    backend_name: str,
    route: Optional[str] = None,
    served_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Aligned generation via llama.cpp /apply-template + /completion with n_probs."""
    if not base_url:
        err = f"{backend_name} URL not configured"
        logger.error(f"[LLM-GW] {err}")
        return {"text": f"[Error: {err}]", "spark_meta": {}, "raw": {}}

    refusal = _refuse_attachments_on_unsupported_path(body, f"{backend_name} native completion")
    if refusal is not None:
        return refusal

    spark_meta = _spark_ingest_for_body(body)
    opts = body.options or {}
    apply_url = f"{base_url.rstrip('/')}/apply-template"
    completion_url = f"{base_url.rstrip('/')}/completion"

    top_k = int(opts.get("logprobs_top_k") or getattr(settings, "llm_logprob_top_k_default", 5))
    n_probs = max(1, min(top_k, 20))
    max_tokens = opts.get("max_tokens")
    if max_tokens is None:
        max_tokens = int(getattr(settings, "llm_logprob_native_completion_max_tokens", 256))
    max_tokens = int(max_tokens)

    apply_payload: Dict[str, Any] = {
        "model": model,
        "messages": _serialize_messages(body.messages or []),
        "temperature": opts.get("temperature"),
        "top_p": opts.get("top_p"),
    }
    ctk = opts.get("chat_template_kwargs")
    if isinstance(ctk, dict) and ctk:
        apply_payload["chat_template_kwargs"] = ctk
    apply_payload = {k: v for k, v in apply_payload.items() if v is not None}

    completion_payload: Dict[str, Any] = {
        "n_predict": max_tokens,
        "n_probs": n_probs,
        "stream": False,
        "post_sampling_probs": False,
        "temperature": opts.get("temperature"),
        "top_p": opts.get("top_p"),
        "stop": opts.get("stop"),
    }
    completion_payload = {k: v for k, v in completion_payload.items() if v is not None}
    in_flight_url = apply_url  # which endpoint a transport failure is reported against

    logger.info(
        "[LLM-GW] %s native completion corr=%s route=%s served_by=%s n_probs=%s n_predict=%s",
        backend_name,
        body.trace_id,
        route,
        served_by,
        n_probs,
        max_tokens,
    )

    try:
        with _common_http_client(body) as client:
            apply_resp = client.post(apply_url, json=apply_payload)
            failed = _upstream_http_failure(
                apply_resp, backend_name=backend_name, url=apply_url, route=route, served_by=served_by,
                spark_meta=spark_meta, trace_id=body.trace_id,
            )
            if failed is not None:
                return failed
            apply_data = apply_resp.json()
            prompt = apply_data.get("prompt") if isinstance(apply_data, dict) else None
            if not isinstance(prompt, str) or not prompt.strip():
                return _upstream_failure_result(
                    backend_name=backend_name, url=apply_url, status=apply_resp.status_code,
                    message=_error_body_message(apply_data) or "/apply-template returned an empty prompt",
                    route=route, served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id,
                    error="upstream_error", reason="empty_prompt",
                )

            completion_payload["prompt"] = prompt
            in_flight_url = completion_url
            r = client.post(completion_url, json=completion_payload)
            overflow = _context_overflow_result(r, route=route, served_by=served_by, spark_meta=spark_meta)
            if overflow is not None:
                return overflow
            failed = _upstream_http_failure(
                r, backend_name=backend_name, url=completion_url, route=route, served_by=served_by,
                spark_meta=spark_meta, trace_id=body.trace_id,
            )
            if failed is not None:
                return failed
            raw_data = r.json()
            if not isinstance(raw_data, dict):
                raw_data = {}
            body_error = _error_body_message(raw_data)
            if body_error is not None:
                return _upstream_failure_result(
                    backend_name=backend_name, url=completion_url, status=r.status_code, message=body_error,
                    route=route, served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id,
                )

        text = str(raw_data.get("content") or "")
        llm_uncertainty = None
        if bool(getattr(settings, "llm_logprob_summary_enabled", False)):
            llm_uncertainty = extract_llm_uncertainty_from_native_completion(raw_data)

        text, think_reasoning = _split_think_blocks(text)
        _spark_post_ingest_for_reply(body, spark_meta, text)

        raw_out = dict(raw_data)
        if opts.get("logprob_summary_only", True):
            if isinstance(raw_out.get("probs"), list) or isinstance(
                raw_out.get("completion_probabilities"), list
            ):
                raw_out = {
                    k: v
                    for k, v in raw_out.items()
                    if k not in ("probs", "completion_probabilities")
                }

        return {
            "text": text,
            "spark_meta": spark_meta,
            "spark_vector": None,
            "raw": raw_out,
            "reasoning_content": None,
            "reasoning_trace": None,
            "inline_think_content": think_reasoning or None,
            "structured_output_diagnostics": None,
            "llm_uncertainty": llm_uncertainty,
        }
    except httpx.TimeoutException as e:
        cancelled = _gateway_cancelled_result(e, backend_name=backend_name, url=in_flight_url, route=route,
                                             served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id)
        if cancelled is not None:
            return cancelled
        logger.error("[LLM-GW] %s native completion TIMEOUT corr=%s", backend_name, body.trace_id)
        return _upstream_exception_result(e, backend_name=backend_name, url=in_flight_url, route=route,
                                          served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id)
    except Exception as e:
        cancelled = _gateway_cancelled_result(e, backend_name=backend_name, url=in_flight_url, route=route,
                                             served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id)
        if cancelled is not None:
            return cancelled
        logger.error(f"[LLM-GW] {backend_name} native completion error: {e}", exc_info=True)
        return _upstream_exception_result(e, backend_name=backend_name, url=in_flight_url, route=route,
                                          served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id)


def _execute_openai_chat(
    body: ChatBody,
    model: str,
    base_url: str,
    backend_name: str,
    route: Optional[str] = None,
    served_by: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Unified logic for both vLLM and llama.cpp since they share the OpenAI API shape.
    """
    if not base_url:
        err = f"{backend_name} URL not configured"
        logger.error(f"[LLM-GW] {err}")
        return {"text": f"[Error: {err}]", "spark_meta": {}, "raw": {}}

    # 1. Spark Ingestion (pre-LLM)
    spark_meta = _spark_ingest_for_body(body)

    # 2. Prepare Payload
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    opts = body.options or {}
    private = _is_private(body)

    structured_diag: Dict[str, Any] = {}
    if backend_name in OPENAI_COMPAT_BACKENDS:
        opts, structured_diag = apply_structured_output_to_payload(
            opts,
            backend_name=backend_name,
            env_default=str(getattr(settings, "llm_structured_output_method", None) or "none"),
        )
        structured_diag["route"] = route
        structured_diag["served_by"] = served_by

    # Text serialization is unchanged and still produced by the same function as
    # every text-only turn. Attachments are layered on top afterwards, so a turn
    # with none is byte-identical to the pre-attachment behavior.
    serialized_messages = _serialize_messages(body.messages or [])
    vision_diag: Dict[str, Any] = {}
    attachments = list(getattr(body, "attachments", None) or [])
    if attachments:
        capability = resolve_vision_capability(base_url)
        vision_diag = {
            "attachment_count": len(attachments),
            "route": route,
            "served_by": served_by,
            **capability.as_debug(),
        }
        if not capability.vision:
            # Refuse loudly. Silently answering a text-only turn after Juniper
            # attached an image is exactly the "empty-shell cognition" failure
            # this feature exists to prevent: Orion would appear to have looked.
            err = (
                f"route '{route or backend_name}' cannot accept images "
                f"({capability.detail or 'no vision modality'})"
            )
            logger.error("[LLM-GW] refusing attachments: %s", err)
            refused = {**vision_diag, "status": "refused"}
            # Also inside `raw`: handle_chat forwards result["raw"] plus an
            # explicit key list, and "vision" is not on that list -- so a
            # top-level-only diagnostic is dropped before it reaches the Hub,
            # on precisely the path where it matters most.
            return {
                "text": f"[Error: {err}]",
                "spark_meta": spark_meta,
                "raw": {"vision": refused},
                "vision": refused,
            }
        try:
            serialized_messages = build_multimodal_messages(serialized_messages, attachments)
            vision_diag["status"] = "attached"
        except AttachmentFetchError as exc:
            logger.error("[LLM-GW] attachment resolution failed: %s", exc)
            failed = {**vision_diag, "status": "fetch_failed", "detail": str(exc)}
            return {
                "text": f"[Error: attachments could not be read: {exc}]",
                "spark_meta": spark_meta,
                "raw": {"vision": failed},
                "vision": failed,
            }

    payload = {
        "model": model,
        "messages": serialized_messages,
        "stream": False,
        "temperature": opts.get("temperature"),
        "top_p": opts.get("top_p"),
        "max_tokens": opts.get("max_tokens"),
        "stop": opts.get("stop"),
        "presence_penalty": opts.get("presence_penalty"),
        "frequency_penalty": opts.get("frequency_penalty"),
    }
    response_format = opts.get("response_format")
    if response_format and backend_name in OPENAI_COMPAT_BACKENDS:
        payload["response_format"] = response_format_for_backend(
            response_format, backend_name,
            schema_name=str(opts.get("structured_output_schema_name") or "StructuredOutput"))
    elif opts.get("return_json") and backend_name in OPENAI_COMPAT_BACKENDS:
        payload["response_format"] = {"type": "json_object"}
    # llama.cpp OpenAI server: per-request template kwargs (Qwen3 enable_thinking, etc.) — no worker restart.
    if backend_name in OPENAI_COMPAT_BACKENDS:
        ctk = opts.get("chat_template_kwargs")
        if isinstance(ctk, dict) and ctk:
            payload["chat_template_kwargs"] = ctk

    if structured_diag.get("structured_output_requested"):
        logger.info(
            "[LLM-GW] structured_output corr=%s method=%s shape=%s schema_name=%s required_keys=%s thinking_policy=%s",
            body.trace_id,
            structured_diag.get("structured_output_method"),
            structured_diag.get("response_format_shape"),
            structured_diag.get("structured_output_schema_name"),
            structured_diag.get("structured_output_schema_required_keys"),
            structured_diag.get("thinking_policy"),
        )
    return_logprobs = bool(opts.get("return_logprobs"))
    logprob_summary_enabled = bool(getattr(settings, "llm_logprob_summary_enabled", False))
    if return_logprobs and logprob_summary_enabled and backend_name in OPENAI_COMPAT_BACKENDS:
        top_k = int(opts.get("logprobs_top_k") or getattr(settings, "llm_logprob_top_k_default", 5))
        payload["logprobs"] = True
        payload["top_logprobs"] = max(1, min(top_k, 20))
    # Clean None values
    payload = {k: v for k, v in payload.items() if v is not None}
    # Strata only prompts and validates (no constrained decoding): the gateway does both itself so a bad
    # reply is repaired, retried once, or logged instead of vanishing in a 502 (app/strata_structured.py).
    strata_json = False
    strata_required_keys: Tuple[str, ...] = ()
    strata_repair_required_keys: Tuple[str, ...] = ()
    if backend_name == "strata":
        rf = payload.get("response_format")
        strata_required_keys = strata_structured.required_keys_of(payload)
        # Prime sends return_json=True (response_format={"type": "json_object"}), which has no
        # required list. Until issue #5588 lands, gate missing-closing-brace repair on
        # reading/concerns/move for json_object calls on prime/prime_starved so a shallow early
        # stop cannot be brace-closed as a deliberate no-move. Complete valid JSON is never
        # rejected by route name because curiosity_replica also shares route=prime.
        if (
            isinstance(rf, dict)
            and rf.get("type") == "json_object"
            and (route or "") in {"prime", "prime_starved"}
        ):
            strata_repair_required_keys = ("reading", "concerns", "move")
        payload, strata_json = strata_structured.take_over(payload)

    # 3. Execute
    logger.info(f"[LLM-GW] {backend_name} req model={model} msgs={len(body.messages or [])} url={url}")
    logger.info(
        "[LLM-GW] llm_gateway_payload_budget corr=%s route=%s served_by=%s payload_max_tokens=%s",
        body.trace_id,
        route,
        served_by,
        payload.get("max_tokens"),
    )

    try:
        with _common_http_client(body) as client:
            send = payload
            json_failure: Optional[Dict[str, Any]] = None  # attempt 0's JSON 502 while its retry runs

            def _first_failure(retry_failure: Dict[str, Any], what: str) -> Dict[str, Any]:
                # The corrective retry is larger (the bad reply plus a note) and can fail on its own;
                # the caller still gets the original JSON failure, never a retry-only overflow or 5xx
                # (an overflow would make main.py re-lease and run the whole request again).
                if json_failure is None:
                    return retry_failure
                logger.warning("[LLM-GW] strata_json_retry_failed corr=%s route=%s served_by=%s what=%s",
                               body.trace_id, route, served_by, what)
                return json_failure

            for attempt in (0, 1):  # the second pass only for one corrective Strata JSON retry
                started = time.monotonic()
                r = client.post(url, json=send)
                overflow = _context_overflow_result(r, route=route, served_by=served_by, spark_meta=spark_meta)
                if overflow is not None:
                    return _first_failure(overflow, "context_overflow")

                failed = _upstream_http_failure(
                    r, backend_name=backend_name, url=url, route=route, served_by=served_by,
                    spark_meta=spark_meta, trace_id=body.trace_id, private=private,
                )
                if failed is not None:
                    return _first_failure(failed, f"http_{r.status_code}")
                raw_data = r.json()
                body_error = _error_body_message(raw_data)
                if body_error is not None:
                    return _first_failure(_upstream_failure_result(
                        backend_name=backend_name, url=url, status=r.status_code, message=body_error,
                        route=route, served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id, private=private,
                    ), "error_body")
                if not strata_json:
                    # Lapilli holds an answer to its JSON format but cannot finish one that runs out of tokens. Cut or
                    # empty JSON is a failure here as it is on Strata: cortex-exec would close the braces and pass it on.
                    if backend_name == "lapilli" and payload.get("response_format"):
                        content, finish = strata_structured.first_content(raw_data)
                        if finish == "length" or not content.strip():
                            return _upstream_failure_result(
                                backend_name=backend_name, url=url, status=502,
                                message=f"structured output was incomplete (finish_reason={finish}, {len(content)} characters)",
                                route=route, served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id,
                            )
                    break
                content, finish = strata_structured.first_content(raw_data)
                verdict = strata_structured.check(
                    content,
                    finish,
                    required_keys=strata_required_keys,
                    repair_required_keys=strata_repair_required_keys,
                    repair_missing_brace=bool(
                        getattr(settings, "llm_gateway_strata_missing_brace_repair_enabled", True)
                    ),
                )
                if verdict.ok:
                    structured_diag["strata_json_attempts"] = attempt + 1
                    structured_diag["strata_json_repaired"] = verdict.repaired
                    structured_diag["strata_json_key_count"] = len(verdict.keys)
                    if verdict.repaired or attempt:
                        logger.warning(
                            "[LLM-GW] strata_json_recovered corr=%s route=%s served_by=%s attempt=%s repaired=%s finish_reason=%s raw_len=%s key_count=%s keys=%s",
                            body.trace_id, route, served_by, attempt, verdict.repaired, finish, len(content),
                            len(verdict.keys), "(private)" if private else strata_structured.format_keys_for_log(verdict.keys))
                    raw_data = strata_structured.with_content(raw_data, verdict.text)
                    break
                why = "the answer was refused (private)" if private else verdict.error      # a parser quotes the key it fell over
                logger.warning(
                    "[LLM-GW] strata_json_rejected corr=%s route=%s served_by=%s attempt=%s finish_reason=%s raw_len=%s error=%r raw=%r",
                    body.trace_id, route, served_by, attempt, finish, len(content), why,
                    "(private)" if private else content[:strata_structured.RAW_LOG_CHARS])
                # Same message Strata's own 502 carried, so every caller's handling is unchanged.
                failure = json_failure or _upstream_failure_result(
                    backend_name=backend_name, url=url, status=502, message=why,
                    route=route, served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id,
                )
                # The server works and the model did answer. A caller that counts tries needs to tell that from a server that is down.
                failure["raw"]["details"]["answer_refused"] = "not_json" if verdict.retryable else "cut_off"
                # Budget: retry only when the first call used at most half the read timeout, so the
                # pair stays within 1.5x of what one call may take (the removed judge retry's ceiling).
                spent = time.monotonic() - started
                if attempt == 0 and verdict.retryable:
                    if spent <= _resolve_http_read_timeout_sec(body) / 2:
                        json_failure = failure
                        send = {**payload, "messages": strata_structured.corrective_messages(
                            payload["messages"], content, verdict.error)}
                        continue
                    logger.warning("[LLM-GW] strata_json_retry_skipped corr=%s route=%s reason=budget spent_sec=%.1f",
                                   body.trace_id, route, spent)
                return failure
            if private:
                raw_data = _without_reasoning(raw_data)
            raw_choices = raw_data.get("choices") if isinstance(raw_data, dict) else []
            raw_first = raw_choices[0] if isinstance(raw_choices, list) and raw_choices else {}
            raw_msg = raw_first.get("message") if isinstance(raw_first, dict) else {}
            raw_reasoning_fields = {
                "message.reasoning_content": bool(str((raw_msg.get("reasoning_content") if isinstance(raw_msg, dict) else None) or "").strip()),
                "message.reasoning": bool(str((raw_msg.get("reasoning") if isinstance(raw_msg, dict) else None) or "").strip()),
                "message.reasoning_text": bool(str((raw_msg.get("reasoning_text") if isinstance(raw_msg, dict) else None) or "").strip()),
                "choice.reasoning_content": bool(str((raw_first.get("reasoning_content") if isinstance(raw_first, dict) else None) or "").strip()),
                "choice.reasoning": bool(str((raw_first.get("reasoning") if isinstance(raw_first, dict) else None) or "").strip()),
                "choice.reasoning_text": bool(str((raw_first.get("reasoning_text") if isinstance(raw_first, dict) else None) or "").strip()),
            }
            raw_message_content = raw_msg.get("content") if isinstance(raw_msg, dict) else None
            raw_reasoning_parts = 0
            if isinstance(raw_message_content, list):
                for part in raw_message_content:
                    if not isinstance(part, dict):
                        continue
                    part_type = str(part.get("type") or "").strip().lower()
                    if part_type in {"reasoning", "reasoning_text", "thinking", "analysis"}:
                        part_text = str(part.get("text") or part.get("content") or part.get("reasoning") or "").strip()
                        if part_text:
                            raw_reasoning_parts += 1
            raw_reasoning_fields["message.content.reasoning_parts"] = raw_reasoning_parts > 0
            print(
                "===THINK_HOP=== hop=llm_gateway_raw "
                f"corr={getattr(body, 'trace_id', None)} "
                f"keys={sorted(list(raw_data.keys())) if isinstance(raw_data, dict) else []} "
                f"reasoning_fields={raw_reasoning_fields}",
                flush=True,
            )
            if _thought_debug_enabled() and not private:
                raw_reasoning = _extract_reasoning_from_openai_response(raw_data)
                logger.info(
                    "THOUGHT_DEBUG_LLM stage=raw_response corr=%s model=%s keys=%s raw_reasoning_exists=%s raw_reasoning_len=%s raw_reasoning_snippet=%r raw_content_len=%s raw_content_snippet=%r",
                    getattr(body, "trace_id", None),
                    model,
                    sorted(list(raw_data.keys())) if isinstance(raw_data, dict) else [],
                    bool(str(raw_reasoning or "").strip()),
                    _debug_len(raw_reasoning),
                    _debug_snippet(raw_reasoning),
                    _debug_len((raw_msg or {}).get("content") if isinstance(raw_msg, dict) else None),
                    _debug_snippet((raw_msg or {}).get("content") if isinstance(raw_msg, dict) else None),
                )
            text = _extract_text_from_openai_response(raw_data, private=private)
            llm_uncertainty = None
            if return_logprobs and logprob_summary_enabled:
                source_label = f"{backend_name}_openai_chat"
                llm_uncertainty = extract_llm_uncertainty_from_openai_response(
                    raw_data, source=source_label
                )
            reasoning_content = None if private else _extract_reasoning_from_openai_response(raw_data)
            raw_usage = raw_data.get("usage") if isinstance(raw_data.get("usage"), dict) else {}
            raw_choices = raw_data.get("choices") if isinstance(raw_data.get("choices"), list) else []
            first_choice = raw_choices[0] if raw_choices and isinstance(raw_choices[0], dict) else {}
            finish_reason = first_choice.get("finish_reason")
            completion_tokens = raw_usage.get("completion_tokens")
            logger.info(
                "[LLM-GW] llm_gateway_provider_result corr=%s route=%s served_by=%s completion_tokens=%s finish_reason=%s",
                body.trace_id,
                route,
                served_by,
                completion_tokens,
                finish_reason,
            )
            if _thought_debug_enabled() and not private:
                _debug_think_capture(str(text or ""), "raw_provider_text")
                logger.warning(
                    "think_debug label=pre_split structured_reasoning_exists=%s structured_reasoning_len=%s",
                    bool(str(reasoning_content or "").strip()),
                    _debug_len(reasoning_content),
                )
            think_blocks_found = "<think>" in str(text or "") and "</think>" in str(text or "")
            text, think_reasoning = _split_think_blocks(text)
            if private:
                think_reasoning = ""
            if _thought_debug_enabled() and not private:
                logger.warning(
                    "think_debug label=post_split visible_len=%s extracted_think_len=%s extracted_think_snippet=%r",
                    _debug_len(text),
                    _debug_len(think_reasoning),
                    _debug_snippet(think_reasoning),
                )
            structured_reasoning = reasoning_content
            if _thought_debug_enabled() and not private:
                logger.info(
                    "THOUGHT_DEBUG_LLM stage=extracted corr=%s model=%s structured_reasoning_exists=%s structured_reasoning_len=%s inline_think_len=%s visible_len=%s think_blocks_found=%s structured_reasoning_snippet=%r inline_think_snippet=%r visible_snippet=%r",
                    getattr(body, "trace_id", None),
                    model,
                    bool(str(structured_reasoning or "").strip()),
                    _debug_len(structured_reasoning),
                    _debug_len(think_reasoning),
                    _debug_len(text),
                    think_blocks_found,
                    _debug_snippet(structured_reasoning),
                    _debug_snippet(think_reasoning),
                    _debug_snippet(text),
                )
            if structured_reasoning:
                logger.info(
                    "[LLM-GW] reasoning_trace_extracted corr=%s model=%s chars=%s",
                    getattr(body, "trace_id", None),
                    model,
                    len(structured_reasoning.strip()),
                )
            else:
                logger.info(
                    "[LLM-GW] reasoning_trace_extracted corr=%s model=%s chars=0",
                    getattr(body, "trace_id", None),
                    model,
                )

            # 3b. Spark Post-Ingest (assistant reply)
            _spark_post_ingest_for_reply(body, spark_meta, text)

            # Post-processing: embed/state vector (if present)
            spark_vector = _extract_vector_from_openai_response(raw_data)

            # Post-processing: Spark Introspect
            _maybe_publish_spark_introspect(body, spark_meta, text)

            reasoning_trace = (
                {
                    "role": "reasoning",
                    "stage": "post_answer",
                    "content": reasoning_content,
                }
                if reasoning_content
                else None
            )
            trace_content = reasoning_trace.get("content") if isinstance(reasoning_trace, dict) else None
            print(
                "===THINK_HOP=== hop=llm_gateway_out "
                f"corr={getattr(body, 'trace_id', None)} "
                f"has_reasoning_content={bool(structured_reasoning)} "
                f"reasoning_len={len(structured_reasoning) if structured_reasoning else 0} "
                f"trace_len={len(trace_content) if trace_content else 0} "
                f"inline_think_len={len(think_reasoning) if think_reasoning else 0} "
                f"reasoning_origin={'structured_provider' if structured_reasoning else 'none'} "
                f"preview={_preview_text(structured_reasoning or think_reasoning)}",
                flush=True,
            )
            raw_out = raw_data if isinstance(raw_data, dict) else {}
            if (
                return_logprobs
                and logprob_summary_enabled
                and opts.get("logprob_summary_only", True)
                and isinstance(raw_out.get("choices"), list)
            ):
                stripped_choices = []
                for choice in raw_out["choices"]:
                    if isinstance(choice, dict):
                        stripped_choices.append({k: v for k, v in choice.items() if k != "logprobs"})
                    else:
                        stripped_choices.append(choice)
                raw_out = {**raw_out, "choices": stripped_choices}
            if structured_diag:
                raw_out = {**raw_out, "structured_output_diagnostics": structured_diag}
            if vision_diag:
                raw_out = {**raw_out, "vision": vision_diag}
            return {
                "text": text,
                "spark_meta": spark_meta,
                "spark_vector": spark_vector,
                "raw": raw_out,
                "reasoning_content": structured_reasoning,
                "reasoning_trace": reasoning_trace,
                "inline_think_content": think_reasoning or None,
                "structured_output_diagnostics": structured_diag or None,
                "llm_uncertainty": llm_uncertainty,
                # Present only when the turn carried attachments, so a text turn's
                # result shape is unchanged.
                "vision": vision_diag or None,
            }

    except httpx.TimeoutException as e:
        cancelled = _gateway_cancelled_result(e, backend_name=backend_name, url=url, route=route,
                                             served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id)
        if cancelled is not None:
            return cancelled
        logger.error(
            "[LLM-GW] %s TIMEOUT route=%s served_by=%s url=%s corr=%s timeouts=%s",
            backend_name,
            route,
            served_by,
            url,
            body.trace_id,
            _timeout_summary(_resolve_http_read_timeout_sec(body)),
        )
        return _upstream_exception_result(e, backend_name=backend_name, url=url, route=route,
                                          served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id, private=private)
    except Exception as e:
        cancelled = _gateway_cancelled_result(e, backend_name=backend_name, url=url, route=route,
                                             served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id)
        if cancelled is not None:
            return cancelled
        logger.error(f"[LLM-GW] {backend_name} error: {type(e).__name__ if private else e}", exc_info=not private)
        return _upstream_exception_result(e, backend_name=backend_name, url=url, route=route,
                                          served_by=served_by, spark_meta=spark_meta, trace_id=body.trace_id, private=private)


# ─────────────────────────────────────────────
# 5. Public Entrypoints
# ─────────────────────────────────────────────

def _served_model(result: Dict[str, Any], requested_model: str) -> str:
    """Prefer the backend's own echoed model id over the requested label.

    `requested_model` is whatever the route table / profile / caller asked
    for -- often a stable alias like "Active-GGUF-Model" that names a route,
    not a specific weights file. The OpenAI-compat chat/completions response
    and Ollama's /api/chat response both echo the real served model in their
    JSON body's top-level "model" key (confirmed live 2026-08-14 against the
    chat/agent route: requested "Active-GGUF-Model", backend actually served
    "Qwen3.6-35B-A3B-UD-Q5_K_M.gguf"). That value survives into `result["raw"]`
    already (see _execute_openai_chat/_execute_ollama_chat above) -- this
    just promotes it to the top-level "model" field callers actually read,
    instead of the placeholder they requested. Falls back to the requested
    label when raw has no model key (llama.cpp's native /completion endpoint
    doesn't echo one, nor do the error-path returns above), so callers never
    see model=None.
    """
    raw = result.get("raw")
    served = raw.get("model") if isinstance(raw, dict) else None
    return served if isinstance(served, str) and served.strip() else requested_model


@dataclass(frozen=True)
class ChatDispatchPlan:
    """Which route a chat request is for, decided before any thread is taken.

    main.py computes this on the event loop, takes a GPU pool lease for the route's work class,
    then hands run_llm_chat a copy with `route_target` filled from the grant (url, served_by).
    `error` is the early-return result when routing rejects the request outright (lane has no
    route, or the route is not in config/gpu_pool.yaml).
    """

    body: ChatBody
    route: str
    route_target: Optional[RouteTarget] = None
    route_source: str = "default"
    error: Optional[Dict[str, Any]] = None
    work_class: Optional[str] = None
    priority: Optional[str] = None


def _route_error(error: str, route: Optional[str], details: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "text": "",
        "content": "",
        "spark_meta": {},
        "raw": {"error": error, "details": details},
        "route": route,
        "served_by": None,
    }


def _log_if_lane_raised(chosen: str, caller_route: Optional[str], pool_routes: Dict[str, Any],
                        *, corr: Optional[str] = None) -> None:
    """Say so when lane routing moves a call to a route that outranks the one its caller named (#4217).

    The background lane can no longer do it (its route is metacog_background). The agent and spark lanes
    still can -- e.g. `quick_background` sent on llm_lane=agent goes to `agent` (system) -- but that also
    moves the call to a bigger model, so it is logged, not changed (code review 2026-12-02). No live caller
    did it in the gateway's log on 12-02. The line is the evidence if one starts."""
    caller = str(caller_route or "").strip()
    if not caller or caller == chosen or caller not in pool_routes or chosen not in pool_routes:
        return
    try:
        priorities = list(pool_placement.pool_config().priorities)
    except Exception:  # noqa: BLE001 -- the pool file is what pool_routes() read; this is its default order
        from orion.gpu_pool.config import PRIORITIES
        priorities = list(PRIORITIES)
    want, got = pool_routes[caller].priority, pool_routes[chosen].priority
    if want in priorities and got in priorities and priorities.index(got) < priorities.index(want):
        logger.warning("llm_gateway_lane_route_raised_priority corr=%s caller_route=%s caller_priority=%s "
                       "lane_route=%s lane_priority=%s", corr, caller, want, chosen, got)


def plan_llm_chat(body: ChatBody) -> ChatDispatchPlan:
    """Lane routing (when enabled) to a route name, then the route's pool class. Cheap, no I/O."""
    pool_routes = pool_placement.pool_routes()
    lane_routing = bool(getattr(settings, "llm_lane_routing_enabled", False))
    # Stage 6.4 census: what this call would route to with lane routing deleted.
    without = _resolve_route(body)[0]
    census = {"source": body.source, "lane": lane_senders.lane_field(body.options),
              "route_in": body.route, "corr": body.trace_id,
              "route_without_lane_routing": without if without in pool_routes else f"rejected:{without}"}
    on_hold = (body.options or {}).get("gpu_lease") is not None
    # A call under a GPU pool hold ref keeps the caller's route: the run's lane was already
    # decided, lane routing must not move it.
    if lane_routing and not on_hold:
        decision = resolve_llm_lane_route(
            body.options,
            body.route,
            llm_lane_default=str(getattr(settings, "llm_lane_default", "chat") or "chat"),
            llm_route_default=str(getattr(settings, "llm_route_default", "chat") or "chat"),
            route_table_keys=set(pool_routes.keys()),
        )
        corr = getattr(body, "trace_id", None)
        logger.info(
            "llm_gateway_lane_route corr=%s trace_id=%s requested_lane=%s resolved_lane=%s route=%s status=%s reason=%s fallback_used=%s",
            corr,
            corr,
            decision.requested_llm_lane,
            decision.resolved_llm_lane,
            decision.route_table_key,
            decision.route_status,
            decision.reason,
            decision.fallback_used,
        )
        lane_senders.record(**census, route_chosen=decision.route_table_key, lane_routing="applied")
        if decision.route_table_key is None:
            logger.info(
                "llm_gateway_lane_rejected corr=%s trace_id=%s requested_lane=%s status=%s reason=%s",
                corr,
                corr,
                decision.requested_llm_lane,
                decision.route_status,
                decision.reason,
            )
            return ChatDispatchPlan(body=body, route=str(body.route or ""), error=_route_error(
                "llm_route_unavailable",
                body.route,
                {
                    "llm_lane": decision.resolved_llm_lane,
                    "route_status": decision.route_status,
                    "reason": decision.reason,
                    "client_route": body.route,
                },
            ))
        _log_if_lane_raised(decision.route_table_key, body.route, pool_routes, corr=corr)
        body = body.model_copy(update={"route": decision.route_table_key})
    else:
        lane_senders.record(**census, route_chosen=without if without in pool_routes else None,
                            lane_routing="skipped_hold" if lane_routing else "disabled")

    route, route_source = _resolve_route(body)
    spec = pool_routes.get(route)
    if spec is None:
        # Never guess a GPU for a route the pool config does not name.
        logger.warning("llm_gateway_route_not_in_gpu_pool corr=%s route=%s", body.trace_id, route)
        return ChatDispatchPlan(body=body, route=route, route_source=route_source, error=_route_error(
            pool_placement.ROUTE_NOT_IN_POOL, route, pool_placement.route_not_in_pool_details(route),
        ))
    return ChatDispatchPlan(
        body=body,
        route=route,
        route_source=route_source,
        work_class=spec.work_class,
        priority=spec.priority,
    )


def run_llm_chat(body: ChatBody, plan: Optional[ChatDispatchPlan] = None) -> Dict[str, Any]:
    """Blocking: resolves the profile/model and calls the upstream. Runs on a per-role executor
    thread with a GPU pool lease already held (main.py); `plan.route_target` is the grant."""
    if plan is None:
        plan = plan_llm_chat(body)
    if plan.error is not None:
        return dict(plan.error)
    body = plan.body
    route, route_target, route_source = plan.route, plan.route_target, plan.route_source
    effective_profile_name = body.profile_name
    if (
        route in METACOG_LLM_ROUTES | {"operator_metacog"}
        and not effective_profile_name
        and settings.atlas_metacog_profile_name
    ):
        # Keep metacog model identity deterministic when callers omit a profile.
        effective_profile_name = settings.atlas_metacog_profile_name
    profile = _select_profile(effective_profile_name)
    backend = _pick_backend(body.options, profile)
    model = _resolve_model(body.model, profile)

    if not route_target:
        # Nothing reaches an upstream without a pool grant: there is no gateway-side URL.
        logger.error("[LLM-GW] route '%s' has no GPU pool grant; refusing to guess an upstream", route)
        return {
            "text": f"[Error: route '{route}' has no GPU pool grant]",
            "spark_meta": {},
            "raw": {"error": "no_pool_grant", "route": route},
            "route": route,
        }

    route_url: Optional[str] = None
    served_by: Optional[str] = None
    if route_target:
        backend = _normalize_backend_name(route_target.backend or "llamacpp")
        base_url = route_target.url
        route_url = base_url
        served_by = route_target.served_by
        if plan.work_class in GPU3_WORK_CLASSES:
            body = body.model_copy(update={"options": with_gpu3_route_defaults(
                body.options or {}, plan.work_class)})
        if backend == "vllm":
            model = route_target.model or _normalize_model_for_vllm(model)
        if backend == "ollama":
            if settings.ollama_use_openai_compat:
                logger.info(
                    "[LLM-GW] route=%s route_source=%s backend=%s served_by=%s url=%s model=%s corr=%s timeouts=%s",
                    route,
                    route_source,
                    backend,
                    served_by,
                    base_url,
                    model,
                    body.trace_id,
                    _timeout_summary(_resolve_http_read_timeout_sec(body)),
                )
                result = _execute_openai_chat(
                    body,
                    model,
                    base_url,
                    "ollama",
                    route=route,
                    served_by=served_by,
                )
                if isinstance(result, dict):
                    result["backend"] = backend
                    result["model"] = _served_model(result, model)
                    result["route"] = route
                    result["served_by"] = served_by
                return result
            logger.info(
                "[LLM-GW] route=%s route_source=%s backend=%s served_by=%s url=%s model=%s corr=%s timeouts=%s",
                route,
                route_source,
                backend,
                served_by,
                base_url,
                model,
                body.trace_id,
                _timeout_summary(_resolve_http_read_timeout_sec(body)),
            )
            result = _execute_ollama_chat(
                body,
                model,
                base_url,
                route=route,
                served_by=served_by,
            )
            if isinstance(result, dict):
                result["backend"] = backend
                result["model"] = _served_model(result, model)
                result["route"] = route
                result["served_by"] = served_by
            return result
    logger.info(
        "[LLM-GW] route=%s route_source=%s backend=%s served_by=%s url=%s model=%s corr=%s timeouts=%s",
        route,
        route_source,
        backend,
        served_by,
        route_url,
        model,
        body.trace_id,
        _timeout_summary(_resolve_http_read_timeout_sec(body)),
    )
    if _should_use_native_llamacpp_completion(body, backend):
        result = _execute_llamacpp_native_completion(
            body,
            model,
            base_url,
            backend,
            route=route,
            served_by=served_by,
        )
    else:
        result = _execute_openai_chat(
            body,
            model,
            base_url,
            backend,
            route=route,
            served_by=served_by,
        )
    if isinstance(result, dict):
        result["backend"] = backend
        result["model"] = _served_model(result, model)
        result["route"] = route
        result["served_by"] = served_by
    return result
