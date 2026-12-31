"""Two spans, one trace id, two service names. No collector stamp."""
from __future__ import annotations

import logging

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from orion.observability.otel_ids import valid_span_id, valid_trace_id
from orion.observability.turn_span import MOTOR_SPAN, CHAT_TURN_SPAN, attach_span_exporter, span_scope


def _provider(service_name: str):
    exporter = InMemorySpanExporter()
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def test_valid_ids_reject_zero_short_and_non_hex() -> None:
    assert valid_trace_id("ab" * 16) == "ab" * 16
    assert valid_trace_id("AB" * 16) == "ab" * 16
    assert valid_trace_id("0x" + "cd" * 16) == "cd" * 16
    assert valid_trace_id({"otel_trace_id": "ef" * 16, "degraded": True}) == "ef" * 16
    assert valid_trace_id("zz" * 16) is None
    assert valid_trace_id("ab" * 15) is None
    assert valid_trace_id("0" * 32) is None
    assert valid_span_id("12" * 8) == "12" * 8
    assert valid_span_id("0" * 16) is None
    assert valid_span_id("ab" * 16) is None
    assert valid_span_id({"otel_span_id": "12" * 8}) is None


def test_hub_and_governor_share_one_trace() -> None:
    hub, hub_out = _provider("orion-hub")
    governor, governor_out = _provider("orion-harness-governor")
    # The governor is another process. The Hub span is already closed; the
    # child has only the two ids, not the Hub span sitting in this context.
    with span_scope(
        hub.get_tracer("hub"),
        CHAT_TURN_SPAN,
        attributes={"correlation_id": "corr-1", "turn_source": "endogenous"},
    ) as (trace_id, span_id):
        assert trace_id is not None and span_id is not None
    with span_scope(
        governor.get_tracer("governor"),
        MOTOR_SPAN,
        trace_id=trace_id,
        parent_span_id=span_id,
        require_parent=True,
        attributes={"correlation_id": "corr-1"},
    ) as (child_trace, child_span):
        assert child_trace == trace_id
        assert child_span is not None
        assert child_span != span_id

    hub_spans = hub_out.get_finished_spans()
    governor_spans = governor_out.get_finished_spans()
    assert [span.name for span in hub_spans] == [CHAT_TURN_SPAN]
    assert [span.name for span in governor_spans] == [MOTOR_SPAN]
    assert format(governor_spans[0].context.trace_id, "032x") == trace_id
    assert governor_spans[0].parent is not None
    assert format(governor_spans[0].parent.span_id, "016x") == span_id
    assert hub_spans[0].attributes["correlation_id"] == "corr-1"
    assert hub_spans[0].attributes["turn_source"] == "endogenous"
    assert governor_spans[0].attributes["correlation_id"] == "corr-1"
    assert hub_spans[0].resource.attributes["service.name"] == "orion-hub"
    assert governor_spans[0].resource.attributes["service.name"] == "orion-harness-governor"
    assert "orion-signal-gateway" not in {
        hub_spans[0].resource.attributes["service.name"],
        governor_spans[0].resource.attributes["service.name"],
    }


def test_motor_without_a_parent_exports_nothing() -> None:
    governor, governor_out = _provider("orion-harness-governor")
    with span_scope(
        governor.get_tracer("governor"),
        MOTOR_SPAN,
        require_parent=True,
    ) as ids:
        assert ids == (None, None)
    assert governor_out.get_finished_spans() == ()


def test_one_parent_id_does_not_start_a_root() -> None:
    hub, hub_out = _provider("orion-hub")
    with span_scope(hub.get_tracer("hub"), CHAT_TURN_SPAN, trace_id="ab" * 16) as ids:
        assert ids == (None, None)
    assert hub_out.get_finished_spans() == ()


def test_empty_endpoint_drops_and_keeps_ids(caplog) -> None:
    provider = TracerProvider(resource=Resource.create({"service.name": "orion-hub"}))
    with caplog.at_level(logging.INFO, logger="orion.observability.turn_span"):
        assert attach_span_exporter(provider, endpoint=None) == "drop"
    assert any("dropping spans" in record.message for record in caplog.records)
    assert attach_span_exporter(provider, endpoint="  ") == "drop"
    with span_scope(provider.get_tracer("hub"), CHAT_TURN_SPAN) as (trace_id, span_id):
        assert valid_trace_id(trace_id) == trace_id
        assert valid_span_id(span_id) == span_id
