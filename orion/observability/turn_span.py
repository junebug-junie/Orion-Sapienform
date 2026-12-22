"""One Hub span around a unified chat, and one governor span around the motor.

The SDK is imported inside the functions. A process whose tests do not install
it still imports this module. No endpoint means the span ids stay real and the
export is dropped. A set endpoint uses a batch processor, so the turn does not
wait on the collector.
"""
from __future__ import annotations

import atexit
import logging
import os
from contextlib import contextmanager
from typing import Iterator

logger = logging.getLogger("orion.observability.turn_span")

CHAT_TURN_SPAN = "chat.turn"
MOTOR_SPAN = "fcc.motor"
HUB_SERVICE = "orion-hub"
GOVERNOR_SERVICE = "orion-harness-governor"

_configured = False


class _DropSpanExporter:
    """Finished spans go nowhere. The span context ids are still real."""

    def export(self, spans):  # type: ignore[no-untyped-def]
        from opentelemetry.sdk.trace.export import SpanExportResult

        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def _service_name(default: str) -> str:
    raw = os.environ.get("OTEL_SERVICE_NAME", "").strip()
    return raw or default


def _span_attributes(**fields: str | None) -> dict[str, str]:
    """Short string attributes only. The user message stays off the span."""
    out: dict[str, str] = {}
    for key, value in fields.items():
        text = str(value or "").strip()
        if text:
            out[key] = text[:200]
    return out


def attach_span_exporter(provider, *, endpoint: str | None) -> str:
    """Add the process exporter. Returns ``otlp-batch`` or ``drop``."""
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    target = (endpoint or "").strip()
    if target:
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=target, insecure=True))
            )
            logger.info("OTEL tracing: OTLP gRPC exporter -> %s", target)
            return "otlp-batch"
        except Exception as exc:
            logger.warning("OTEL OTLP exporter failed (%s); dropping spans", exc)
    logger.info("OTEL tracing: dropping spans (no export)")
    provider.add_span_processor(SimpleSpanProcessor(_DropSpanExporter()))
    return "drop"


def configure_process_tracing(service_name: str) -> bool:
    """Install one TracerProvider for this process. False when the SDK is absent."""
    global _configured
    if _configured:
        return True
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
    except ImportError:
        return False
    current = trace.get_tracer_provider()
    if type(current).__name__ != "ProxyTracerProvider":
        # Someone else already installed a provider. Replacing it would drop
        # their exporter. Spans then keep that provider's service name.
        logger.warning(
            "OTEL tracer provider already installed (%s); leaving its service name and exporter in place",
            type(current).__name__,
        )
        _configured = True
        return True
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    attach_span_exporter(provider, endpoint=os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"))
    trace.set_tracer_provider(provider)
    _configured = True

    def _flush() -> None:
        try:
            provider.force_flush(timeout_millis=2000)
        except Exception:
            logger.warning("OTEL force_flush on shutdown failed", exc_info=True)

    atexit.register(_flush)
    return True


@contextmanager
def span_scope(
    tracer,
    name: str,
    *,
    trace_id: str | None = None,
    parent_span_id: str | None = None,
    require_parent: bool = False,
    attributes: dict[str, str] | None = None,
) -> Iterator[tuple[str | None, str | None]]:
    """Yield ``(trace_id, span_id)`` for ``name``.

    Both parent ids start a child on that trace. Neither starts a root. One
    without the other starts nothing: a half link would be a new trace.
    ``require_parent`` is the governor motor: no ids, no span.
    """
    from orion.observability.otel_ids import valid_span_id, valid_trace_id

    parent_trace = valid_trace_id(trace_id)
    parent_span = valid_span_id(parent_span_id)
    if require_parent and (parent_trace is None or parent_span is None):
        yield (None, None)
        return
    if (parent_trace is None) ^ (parent_span is None):
        yield (None, None)
        return
    try:
        from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags, set_span_in_context
    except ImportError:
        yield (None, None)
        return
    kwargs: dict = {}
    if parent_trace and parent_span:
        parent = NonRecordingSpan(
            SpanContext(
                trace_id=int(parent_trace, 16),
                span_id=int(parent_span, 16),
                is_remote=True,
                trace_flags=TraceFlags(TraceFlags.SAMPLED),
            )
        )
        kwargs["context"] = set_span_in_context(parent)
    with tracer.start_as_current_span(name, **kwargs) as span:
        for key, value in (attributes or {}).items():
            span.set_attribute(key, value)
        ctx = span.get_span_context()
        if not ctx.is_valid:
            yield (None, None)
            return
        yield (format(ctx.trace_id, "032x"), format(ctx.span_id, "016x"))


@contextmanager
def chat_turn_span(
    *,
    correlation_id: str | None = None,
    utterance_origin: str | None = None,
    turn_source: str | None = None,
) -> Iterator[tuple[str | None, str | None]]:
    """Root span for one unified turn. Yields ``(None, None)`` when there is no SDK."""
    if not configure_process_tracing(_service_name(HUB_SERVICE)):
        yield (None, None)
        return
    from opentelemetry import trace

    with span_scope(
        trace.get_tracer("orion.hub.chat_turn"),
        CHAT_TURN_SPAN,
        attributes=_span_attributes(
            correlation_id=correlation_id,
            utterance_origin=utterance_origin,
            turn_source=turn_source,
        ),
    ) as ids:
        yield ids


@contextmanager
def motor_span(
    *,
    trace_id: str | None,
    parent_span_id: str | None,
    correlation_id: str | None = None,
) -> Iterator[tuple[str | None, str | None]]:
    """Child span around the Claude process. No parent ids, no span."""
    if not configure_process_tracing(_service_name(GOVERNOR_SERVICE)):
        yield (None, None)
        return
    from opentelemetry import trace

    with span_scope(
        trace.get_tracer("orion.harness.motor"),
        MOTOR_SPAN,
        trace_id=trace_id,
        parent_span_id=parent_span_id,
        require_parent=True,
        attributes=_span_attributes(correlation_id=correlation_id),
    ) as ids:
        yield ids
