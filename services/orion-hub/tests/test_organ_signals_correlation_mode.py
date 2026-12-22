from __future__ import annotations

from pathlib import Path

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
ORG_SIGNALS_JS = REPO_ROOT / "services" / "orion-hub" / "static" / "js" / "organ-signals-graph-ui.js"


def test_organ_signals_graph_supports_correlation_query_param() -> None:
    src = ORG_SIGNALS_JS.read_text(encoding="utf-8")
    assert "correlation_id" in src
    assert "buildCorrelationGraphElements" in src
    assert "signal_id" in src
    assert "/api/signals/correlation/" in src
    assert "rankDir" in src
    assert "Hidden stubs" in src


def test_api_signals_correlation_falls_back_when_signals_cache_disabled(monkeypatch) -> None:
    import asyncio
    import sys

    for candidate in (str(REPO_ROOT), str(HUB_ROOT)):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)

    import scripts.api_routes as api_routes
    import scripts.main as hub_main

    class _FakeCognitionCache:
        enabled = True

        async def get_redacted(self, corr: str):
            return {
                "correlation_id": corr,
                "verb": "chat_general",
                "mode": "brain",
                "timestamp": 1700000000.0,
                "steps": [
                    {
                        "step_name": "stance",
                        "status": "success",
                        "latency_ms": 12.0,
                        "order": 0,
                    }
                ],
            }

    monkeypatch.setattr(hub_main, "signals_inspect_cache", None)
    monkeypatch.setattr(hub_main, "cognition_trace_cache", _FakeCognitionCache())

    body = asyncio.run(api_routes.api_signals_correlation("corr-fallback-1"))
    assert body["correlation_id"] == "corr-fallback-1"
    assert body["source"] == "cognition_trace_fallback"
    assert len(body["chain"]) >= 1

    # Config flip: SIGNALS_INSPECT_ENABLED=false (cache exists, enabled=False)
    class _DisabledSignalsCache:
        enabled = False

    monkeypatch.setattr(hub_main, "signals_inspect_cache", _DisabledSignalsCache())
    body_disabled = asyncio.run(api_routes.api_signals_correlation("corr-fallback-2"))
    assert body_disabled["correlation_id"] == "corr-fallback-2"
    assert body_disabled["source"] == "cognition_trace_fallback"

    # Everyday live path: signals cache enabled, correlation index returns None -> falls through
    class _EmptyEnabledSignalsCache:
        enabled = True

        async def get_correlation(self, _corr: str):
            return None

    monkeypatch.setattr(hub_main, "signals_inspect_cache", _EmptyEnabledSignalsCache())
    body_empty = asyncio.run(api_routes.api_signals_correlation("corr-fallback-3"))
    assert body_empty["correlation_id"] == "corr-fallback-3"
    assert body_empty["source"] == "cognition_trace_fallback"


def test_memory_consolidation_layer_is_memory() -> None:
    from orion.signals.layers import organ_layer

    assert organ_layer("memory_consolidation") == "memory"

