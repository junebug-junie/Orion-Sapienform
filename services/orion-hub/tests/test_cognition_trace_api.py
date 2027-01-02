"""Tests for Hub CognitionTraceCache and cognition trace API (Runtime Trace Nexus A4)."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]

for candidate in (str(REPO_ROOT), str(HUB_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

_cache_path = HUB_ROOT / "scripts" / "cognition_trace_cache.py"
_cache_spec = importlib.util.spec_from_file_location("hub_cognition_trace_cache", _cache_path)
assert _cache_spec and _cache_spec.loader
_cache_mod = importlib.util.module_from_spec(_cache_spec)
_cache_spec.loader.exec_module(_cache_mod)
CognitionTraceCache = _cache_mod.CognitionTraceCache

for key, value in {
    "CHANNEL_VOICE_TRANSCRIPT": "orion:voice:transcript",
    "CHANNEL_VOICE_LLM": "orion:voice:llm",
    "CHANNEL_VOICE_TTS": "orion:voice:tts",
    "CHANNEL_COLLAPSE_INTAKE": "orion:collapse:intake",
    "CHANNEL_COLLAPSE_TRIAGE": "orion:collapse:triage",
}.items():
    os.environ.setdefault(key, value)


def test_cognition_trace_cache_api_redacted_default() -> None:
    import asyncio

    from orion.schemas.cortex.types import StepExecutionResult
    from orion.schemas.telemetry.cognition_trace import CognitionTracePayload

    cache = CognitionTraceCache(
        enabled=True,
        subscribe_channel="orion:cognition:trace",
        max_entries=10,
        ttl_sec=300.0,
        api_debug=False,
    )
    trace = CognitionTracePayload(
        correlation_id="corr-1",
        mode="brain",
        verb="chat_general",
        final_text="SECRET",
        steps=[
            StepExecutionResult(
                status="success",
                verb_name="chat_general",
                step_name="llm_chat_general",
                order=0,
                result={"LLMGatewayService": {}},
                latency_ms=1,
            )
        ],
        recall_used=True,
        metadata={
            "repair_pressure_contract": {"mode": "concrete_bias", "rules": ["be more specific"]},
            "substrate_effect_attached": True,
            "repair_pressure_mode": "concrete_bias",
            "repair_pressure_level_label": "MEDIUM",
        },
    )

    async def _run():
        await cache.put("corr-1", trace, otel_trace_id=None)
        return await cache.get_redacted("corr-1")

    body = asyncio.run(_run())
    assert body is not None
    assert body["final_text_present"] is True
    assert "SECRET" not in str(body)
    assert body["metadata"]["repair_pressure_contract"]["mode"] == "concrete_bias"
    assert body["metadata"]["substrate_effect_attached"] is True
    assert body["steps"][0]["error_present"] is False
    assert isinstance(body["timestamp"], float)


def test_cache_stores_otel_trace_id_from_metadata() -> None:
    import asyncio
    from types import SimpleNamespace

    from orion.schemas.telemetry.cognition_trace import CognitionTracePayload

    cache = CognitionTraceCache(
        enabled=True,
        subscribe_channel="orion:cognition:trace",
        max_entries=10,
        ttl_sec=300.0,
        api_debug=False,
    )
    tid = "ab" * 16
    trace = CognitionTracePayload(
        correlation_id="corr-9",
        mode="brain",
        verb="chat_general",
        metadata={"otel_trace_id": tid.upper(), "kept": True},
    )

    class _Bus:
        class codec:
            @staticmethod
            def decode(_raw):
                return SimpleNamespace(
                    ok=True,
                    envelope=SimpleNamespace(
                        kind="cognition.trace",
                        correlation_id="corr-9",
                        payload=trace.model_dump(mode="json"),
                    ),
                )

    cache._bus = _Bus()

    async def _run():
        await cache._handle_message({"type": "message", "data": b"1"})
        return await cache.get_redacted("corr-9")

    body = asyncio.run(_run())
    assert body["otel_trace_id"] == tid
    assert body["metadata"]["kept"] is True


def test_cache_drops_an_invalid_otel_trace_id() -> None:
    import asyncio
    from types import SimpleNamespace

    from orion.schemas.telemetry.cognition_trace import CognitionTracePayload

    cache = CognitionTraceCache(
        enabled=True,
        subscribe_channel="orion:cognition:trace",
        max_entries=10,
        ttl_sec=300.0,
        api_debug=False,
    )
    trace = CognitionTracePayload(
        correlation_id="corr-bad",
        mode="brain",
        verb="chat_general",
        metadata={"otel_trace_id": "nope"},
    )

    class _Bus:
        class codec:
            @staticmethod
            def decode(_raw):
                return SimpleNamespace(
                    ok=True,
                    envelope=SimpleNamespace(
                        kind="cognition.trace",
                        correlation_id="corr-bad",
                        payload=trace.model_dump(mode="json"),
                    ),
                )

    cache._bus = _Bus()

    async def _run():
        await cache._handle_message({"type": "message", "data": b"1"})
        return await cache.get_redacted("corr-bad")

    body = asyncio.run(_run())
    assert body["otel_trace_id"] is None
