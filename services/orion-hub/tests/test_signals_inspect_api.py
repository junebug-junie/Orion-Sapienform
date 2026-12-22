"""Tests for Hub signal inspect cache (Phase 2b); avoids repo ``scripts/`` vs Hub ``scripts`` import clash."""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]

for candidate in (str(REPO_ROOT), str(HUB_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

for key, value in {
    "CHANNEL_VOICE_TRANSCRIPT": "orion:voice:transcript",
    "CHANNEL_VOICE_LLM": "orion:voice:llm",
    "CHANNEL_VOICE_TTS": "orion:voice:tts",
    "CHANNEL_COLLAPSE_INTAKE": "orion:collapse:intake",
    "CHANNEL_COLLAPSE_TRIAGE": "orion:collapse:triage",
}.items():
    os.environ.setdefault(key, value)


def _get_signals_inspect_cache_class():
    from scripts.signals_inspect_cache import SignalsInspectCache

    return SignalsInspectCache


def test_signals_inspect_cache_trace_roundtrip() -> None:
    import asyncio
    from datetime import datetime, timezone

    from orion.signals.models import OrganClass, OrionSignalV1

    SignalsInspectCache = _get_signals_inspect_cache_class()
    now = datetime.now(timezone.utc)
    tid = "a" * 32
    sig = OrionSignalV1(
        signal_id="s1",
        organ_id="biometrics",
        organ_class=OrganClass.exogenous,
        signal_kind="gpu_load",
        dimensions={"level": 0.5},
        observed_at=now,
        emitted_at=now,
        otel_trace_id=tid,
        otel_span_id="b" * 16,
    )
    cache = SignalsInspectCache(
        enabled=True,
        subscribe_pattern="orion:signals:*",
        window_sec=60.0,
        trace_enabled=True,
        trace_max_traces=10,
        trace_ttl_sec=600.0,
        trace_max_signals_per_trace=8,
    )

    async def _roundtrip() -> object:
        async with cache._lock:
            cache._latest_by_organ[sig.organ_id] = sig
            cache._chains[tid] = [sig]
            cache._trace_touch_mono[tid] = __import__("time").monotonic()
        return await cache.get_trace(tid)

    out = asyncio.run(_roundtrip())
    assert out is not None
    assert out["trace_id"] == tid
    assert len(out["chain"]) == 1
    assert out["chain"][0]["organ_id"] == "biometrics"


def test_signals_inspect_correlation_index() -> None:
    import asyncio
    from datetime import datetime, timezone

    from orion.signals.models import OrganClass, OrionSignalV1

    SignalsInspectCache = _get_signals_inspect_cache_class()
    now = datetime.now(timezone.utc)
    corr = "corr-index-test"
    sigs = [
        OrionSignalV1(
            signal_id=f"s{i}",
            organ_id="cortex_exec",
            organ_class=OrganClass.endogenous,
            signal_kind="cognition_step",
            dimensions={"success": 1.0},
            source_event_id=corr,
            observed_at=now,
            emitted_at=now,
        )
        for i in range(2)
    ]

    cache = SignalsInspectCache(
        enabled=True,
        subscribe_pattern="orion:signals:*",
        window_sec=60.0,
        trace_enabled=False,
        trace_max_traces=10,
        trace_ttl_sec=600.0,
        trace_max_signals_per_trace=8,
    )

    async def _run():
        for s in sigs:
            await cache._ingest_signal(s)
        return await cache.get_correlation(corr)

    out = asyncio.run(_run())
    assert out is not None
    assert out["correlation_id"] == corr
    assert len(out["chain"]) == 2


def test_signals_inspect_correlation_index_ignores_infra_ticks() -> None:
    import asyncio
    from datetime import datetime, timezone

    from orion.signals.models import OrganClass, OrionSignalV1

    SignalsInspectCache = _get_signals_inspect_cache_class()
    now = datetime.now(timezone.utc)
    corr = "corr-chat-turn"
    cache = SignalsInspectCache(
        enabled=True,
        subscribe_pattern="orion:signals:*",
        window_sec=60.0,
        trace_enabled=False,
        trace_max_traces=10,
        trace_ttl_sec=600.0,
        trace_max_signals_per_trace=8,
    )
    infra = OrionSignalV1(
        signal_id="bio-1",
        organ_id="biometrics",
        organ_class=OrganClass.exogenous,
        signal_kind="biometrics_state",
        dimensions={"level": 0.5},
        source_event_id="athena:2026-05-21T04:00:00Z",
        observed_at=now,
        emitted_at=now,
    )
    turn = OrionSignalV1(
        signal_id="run-1",
        organ_id="cortex_exec",
        organ_class=OrganClass.endogenous,
        signal_kind="cognition_run",
        dimensions={"success": 1.0},
        source_event_id=corr,
        observed_at=now,
        emitted_at=now,
    )

    async def _run():
        await cache._ingest_signal(infra)
        await cache._ingest_signal(turn)
        return await cache.get_correlation(corr)

    out = asyncio.run(_run())
    assert out is not None
    assert out["correlation_id"] == corr
    assert len(out["chain"]) == 1


def test_signals_inspect_handle_message_decodes_envelope_and_dedupes_signal_id() -> None:
    import asyncio
    from datetime import datetime, timezone

    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.core.bus.codec import OrionCodec
    from orion.signals.models import OrganClass, OrionSignalV1

    SignalsInspectCache = _get_signals_inspect_cache_class()
    now = datetime.now(timezone.utc)
    tid = "c" * 32
    sig = OrionSignalV1(
        signal_id="dup-sig-1",
        organ_id="biometrics",
        organ_class=OrganClass.exogenous,
        signal_kind="gpu_load",
        dimensions={"level": 0.42},
        observed_at=now,
        emitted_at=now,
        otel_trace_id=tid,
        otel_span_id="d" * 16,
    )
    codec = OrionCodec()

    class _FakeBus:
        def __init__(self) -> None:
            self.codec = codec

    cache = SignalsInspectCache(
        enabled=True,
        subscribe_pattern="orion:signals:*",
        window_sec=45.0,
        trace_enabled=True,
        trace_max_traces=10,
        trace_ttl_sec=300.0,
        trace_max_signals_per_trace=8,
    )
    cache._bus = _FakeBus()  # type: ignore[assignment]

    raw_orig = codec.encode(
        BaseEnvelope(
            kind="signal.biometrics.gpu_load",
            source=ServiceRef(name="orion-biometrics", version="0.1.0", node="athena"),
            payload=sig.model_dump(mode="json"),
        )
    )
    raw_reemit = codec.encode(
        BaseEnvelope(
            kind="signal.biometrics.gpu_load",
            source=ServiceRef(name="orion-signal-gateway", version="0.1.0", node="athena"),
            payload=sig.model_dump(mode="json"),
        )
    )

    async def _run():
        await cache._handle_message({"type": "pmessage", "data": raw_orig})
        await cache._handle_message({"type": "pmessage", "data": raw_reemit})
        return await cache.get_active(), await cache.get_trace(tid)

    active, trace_body = asyncio.run(_run())
    assert active["window_sec"] == 45.0
    assert "biometrics" in active["signals"]
    assert trace_body is not None
    assert len(trace_body["chain"]) == 1
    assert trace_body["chain"][0]["signal_id"] == "dup-sig-1"


def test_gateway_output_channel_matches_hub_and_gateway_patterns() -> None:
    import fnmatch

    output_prefix = "orion:signals"
    hub_pattern = "orion:signals:*"
    gateway_passthrough = "orion:signals:*"
    for organ_id in ("biometrics", "memory_consolidation", "equilibrium", "spark"):
        channel = f"{output_prefix}:{organ_id}"
        assert fnmatch.fnmatchcase(channel, hub_pattern)
        assert fnmatch.fnmatchcase(channel, gateway_passthrough)


