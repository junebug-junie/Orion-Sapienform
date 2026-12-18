"""HTTP tests for OTEL / Grafana observability routes (Phase 1)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, unquote, urlparse

from fastapi.testclient import TestClient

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


def test_api_observability_grafana_tempo_trace_success() -> None:
    import scripts.main as hub_main

    tid = "a" * 32
    fake = SimpleNamespace(
        HUB_OTEL_GRAFANA_BASE_URL="http://127.0.0.1:3001",
        HUB_OTEL_GRAFANA_DATASOURCE_UID="tempo",
        HUB_OTEL_GRAFANA_ORG_ID=7,
    )
    with patch("scripts.api_routes.settings", fake):
        with TestClient(hub_main.app) as client:
            r = client.get(f"/api/observability/grafana-tempo-trace/{tid}")
    assert r.status_code == 200
    data = r.json()
    assert data["trace_id"] == tid
    url = data["grafana_explore_trace_url"]
    q = parse_qs(urlparse(url).query)
    assert q["orgId"] == ["7"]
    left = json.loads(unquote(q["left"][0]))
    assert left["queries"][0]["query"] == tid


def test_cognition_trace_adds_grafana_url_when_configured() -> None:
    import asyncio

    import scripts.main as hub_main
    from scripts.api_routes import api_cognition_trace

    tid = "a" * 32

    class _Cache:
        enabled = True

        async def get_redacted(self, correlation_id: str):
            return {
                "correlation_id": correlation_id,
                "otel_trace_id": tid,
                "metadata": {"otel_trace_id": tid},
                "steps": [],
            }

        async def get_debug(self, correlation_id: str):
            return await self.get_redacted(correlation_id)

    fake = SimpleNamespace(
        HUB_OTEL_GRAFANA_BASE_URL="http://127.0.0.1:3001",
        HUB_OTEL_GRAFANA_DATASOURCE_UID="tempo",
        HUB_OTEL_GRAFANA_ORG_ID=1,
        COGNITION_TRACE_API_DEBUG=False,
    )
    with patch.object(hub_main, "cognition_trace_cache", _Cache()), patch(
        "scripts.api_routes.settings", fake
    ):
        body = asyncio.run(api_cognition_trace("corr-1"))
    assert body["grafana_explore_trace_url"].startswith("http://127.0.0.1:3001/explore?")
    assert tid in body["grafana_explore_trace_url"]


def test_cognition_trace_rejects_an_all_zero_trace_id() -> None:
    import asyncio

    import scripts.main as hub_main
    from scripts.api_routes import api_cognition_trace

    class _Cache:
        enabled = True

        async def get_redacted(self, correlation_id: str):
            return {
                "correlation_id": correlation_id,
                "otel_trace_id": "0" * 32,
                "metadata": {"otel_trace_id": "0" * 32},
                "steps": [],
            }

        async def get_debug(self, correlation_id: str):
            return await self.get_redacted(correlation_id)

    fake = SimpleNamespace(
        HUB_OTEL_GRAFANA_BASE_URL="http://127.0.0.1:3001",
        HUB_OTEL_GRAFANA_DATASOURCE_UID="tempo",
        HUB_OTEL_GRAFANA_ORG_ID=1,
        COGNITION_TRACE_API_DEBUG=False,
    )
    with patch.object(hub_main, "cognition_trace_cache", _Cache()), patch(
        "scripts.api_routes.settings", fake
    ):
        body = asyncio.run(api_cognition_trace("corr-1"))
    assert "grafana_explore_trace_url" not in body


def test_cognition_trace_omits_grafana_url_when_unconfigured() -> None:
    import asyncio

    import scripts.main as hub_main
    from scripts.api_routes import api_cognition_trace

    class _Cache:
        enabled = True

        async def get_redacted(self, correlation_id: str):
            return {"correlation_id": correlation_id, "otel_trace_id": "a" * 32, "steps": []}

        async def get_debug(self, correlation_id: str):
            return await self.get_redacted(correlation_id)

    fake = SimpleNamespace(
        HUB_OTEL_GRAFANA_BASE_URL="",
        HUB_OTEL_GRAFANA_DATASOURCE_UID="tempo",
        HUB_OTEL_GRAFANA_ORG_ID=1,
        COGNITION_TRACE_API_DEBUG=False,
    )
    with patch.object(hub_main, "cognition_trace_cache", _Cache()), patch(
        "scripts.api_routes.settings", fake
    ):
        body = asyncio.run(api_cognition_trace("corr-1"))
    assert "grafana_explore_trace_url" not in body


def test_api_observability_grafana_tempo_trace_503_when_unconfigured() -> None:
    import scripts.main as hub_main

    tid = "a" * 32
    fake = SimpleNamespace(
        HUB_OTEL_GRAFANA_BASE_URL="",
        HUB_OTEL_GRAFANA_DATASOURCE_UID="tempo",
        HUB_OTEL_GRAFANA_ORG_ID=1,
    )
    with patch("scripts.api_routes.settings", fake):
        with TestClient(hub_main.app) as client:
            r = client.get(f"/api/observability/grafana-tempo-trace/{tid}")
    assert r.status_code == 503
    assert r.json().get("detail") == "grafana_base_url_not_configured"


def test_api_observability_grafana_tempo_trace_400_invalid_id() -> None:
    import scripts.main as hub_main

    fake = SimpleNamespace(
        HUB_OTEL_GRAFANA_BASE_URL="http://127.0.0.1:3001",
        HUB_OTEL_GRAFANA_DATASOURCE_UID="tempo",
        HUB_OTEL_GRAFANA_ORG_ID=1,
    )
    with patch("scripts.api_routes.settings", fake):
        with TestClient(hub_main.app) as client:
            r = client.get("/api/observability/grafana-tempo-trace/not-a-32-char-hex-trace-id")
    assert r.status_code == 400


class _FakeCognitionCache:
    enabled = True

    async def get_redacted(self, correlation_id: str) -> object:
        if correlation_id != "corr-1":
            return None
        return {
            "correlation_id": "corr-1",
            "status": "success",
            "timestamp": 1_700_000_000,
            "steps": [
                {
                    "step_name": "llm_chat_general",
                    "order": 1,
                    "status": "success",
                    "services": ["LLMGatewayService"],
                }
            ],
        }


def test_signals_trace_route_is_gone_and_correlation_uses_cognition_trace() -> None:
    import scripts.main as hub_main

    missing = TestClient(hub_main.app).get("/api/signals/trace/" + ("a" * 32))
    assert missing.status_code == 404
    with patch.object(hub_main, "cognition_trace_cache", _FakeCognitionCache()):
        found = TestClient(hub_main.app).get("/api/signals/correlation/corr-1")
        missed = TestClient(hub_main.app).get("/api/signals/correlation/missing")
    assert found.status_code == 200
    body = found.json()
    assert body["correlation_id"] == "corr-1"
    assert body["source"] == "cognition_trace_fallback"
    assert body["chain"]
    assert missed.status_code == 404
    assert missed.json().get("detail") == "correlation_not_cached"


class _DisabledCognitionCache:
    enabled = False

    async def get_redacted(self, correlation_id: str) -> object:
        raise AssertionError("a disabled cognition cache must not be read")


def test_signals_correlation_503_when_cognition_cache_is_off() -> None:
    import scripts.main as hub_main

    with patch.object(hub_main, "cognition_trace_cache", None):
        missing = TestClient(hub_main.app).get("/api/signals/correlation/corr-1")
    assert missing.status_code == 503
    assert missing.json().get("detail") == "cognition_trace_cache_disabled"
    with patch.object(hub_main, "cognition_trace_cache", _DisabledCognitionCache()):
        disabled = TestClient(hub_main.app).get("/api/signals/correlation/corr-1")
    assert disabled.status_code == 503
    assert disabled.json().get("detail") == "cognition_trace_cache_disabled"
