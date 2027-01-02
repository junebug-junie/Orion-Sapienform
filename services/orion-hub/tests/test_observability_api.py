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


def test_cognition_trace_cache_miss_uses_stored_otel_id() -> None:
    """A finished chat still opens Grafana after Hub's five-minute cache drops it."""
    import asyncio

    import scripts.main as hub_main
    from fastapi import HTTPException
    from scripts.api_routes import api_cognition_trace

    tid = "b" * 32

    class _Cache:
        enabled = True

        async def get_redacted(self, correlation_id: str):
            return None

        async def get_debug(self, correlation_id: str):
            return None

    fake = SimpleNamespace(
        HUB_OTEL_GRAFANA_BASE_URL="http://100.92.216.81:3001",
        HUB_OTEL_GRAFANA_DATASOURCE_UID="tempo",
        HUB_OTEL_GRAFANA_ORG_ID=1,
        COGNITION_TRACE_API_DEBUG=False,
    )

    turn_time = "2026-12-18T16:56:31+00:00"

    async def _stored(correlation_id: str):
        assert correlation_id == "corr-stored"
        return {"otel_trace_id": tid, "timestamp": turn_time}

    with patch.object(hub_main, "cognition_trace_cache", _Cache()), patch(
        "scripts.api_routes.settings", fake
    ), patch("scripts.api_routes.stored_otel_trace_id", _stored):
        body = asyncio.run(api_cognition_trace("corr-stored"))
    assert body["otel_trace_id"] == tid
    assert body["from_stored_lookup"] is True
    assert body["steps"] == []
    assert body["grafana_explore_trace_url"].startswith("http://100.92.216.81:3001/explore?")
    assert tid in body["grafana_explore_trace_url"]
    left = json.loads(unquote(parse_qs(urlparse(body["grafana_explore_trace_url"]).query)["left"][0]))
    from datetime import datetime, timedelta, timezone

    around = datetime(2026, 12, 18, 16, 56, 31, tzinfo=timezone.utc)
    assert left["range"]["from"] == str(int((around - timedelta(hours=2)).timestamp() * 1000))
    assert left["range"]["to"] == str(int((around + timedelta(hours=6)).timestamp() * 1000))

    async def _missing(correlation_id: str):
        return None

    with patch.object(hub_main, "cognition_trace_cache", _Cache()), patch(
        "scripts.api_routes.settings", fake
    ), patch("scripts.api_routes.stored_otel_trace_id", _missing):
        try:
            asyncio.run(api_cognition_trace("corr-missing"))
        except HTTPException as exc:
            assert exc.status_code == 404
            assert exc.detail == "cognition_trace_not_cached"
        else:
            raise AssertionError("cache miss with no stored id must stay 404")

    from scripts.cognition_trace_otel import StoredLookupFailed

    async def _failed(correlation_id: str):
        raise StoredLookupFailed("view missing")

    with patch.object(hub_main, "cognition_trace_cache", _Cache()), patch(
        "scripts.api_routes.settings", fake
    ), patch("scripts.api_routes.stored_otel_trace_id", _failed):
        try:
            asyncio.run(api_cognition_trace("corr-failed"))
        except HTTPException as exc:
            assert exc.status_code == 503
            assert exc.detail == "cognition_trace_otel_lookup_failed"
        else:
            raise AssertionError("a failed stored lookup must not look like a missing id")


def test_hub_env_example_grafana_url_is_the_tailscale_address() -> None:
    text = (HUB_ROOT / ".env_example").read_text(encoding="utf-8")
    assert "HUB_OTEL_GRAFANA_BASE_URL=http://100.92.216.81:3001" in text
    assert "HUB_OTEL_GRAFANA_BASE_URL=\n" not in text
    from app.settings import Settings

    assert (
        Settings.model_fields["HUB_OTEL_GRAFANA_BASE_URL"].default
        == "http://100.92.216.81:3001"
    )


def test_stored_otel_trace_id_reads_the_narrow_view() -> None:
    """Hub looks up a finished turn's Tempo id without reading the rest of the cognition row."""
    import asyncio

    from scripts.cognition_trace_otel import stored_otel_trace_id

    tid = "c" * 32
    seen: dict[str, str] = {}

    class _Conn:
        async def fetchrow(self, sql: str, correlation_id: str):
            seen["sql"] = sql
            seen["correlation_id"] = correlation_id
            from datetime import datetime, timezone

            return {
                "otel_trace_id": tid,
                "timestamp": datetime(2026, 12, 18, 16, 56, 31, tzinfo=timezone.utc),
            }

    class _Acquire:
        async def __aenter__(self):
            return _Conn()

        async def __aexit__(self, *_args):
            return None

    class _Pool:
        def acquire(self):
            return _Acquire()

    with patch("scripts.cognition_trace_otel._memory_pg_pool", lambda: _Pool()):
        got = asyncio.run(stored_otel_trace_id("corr-1"))
    assert got == {"otel_trace_id": tid, "timestamp": "2026-12-18T16:56:31+00:00"}
    assert "orion_scope.cognition_trace_otel" in seen["sql"]
    assert "timestamp" in seen["sql"]
    assert "public.cognition_traces" not in seen["sql"]
    assert seen["correlation_id"] == "corr-1"


def test_stored_otel_trace_id_returns_none_without_a_pool_or_a_real_id() -> None:
    import asyncio

    from scripts.cognition_trace_otel import stored_otel_trace_id

    from scripts.cognition_trace_otel import StoredLookupFailed

    with patch("scripts.cognition_trace_otel._memory_pg_pool", lambda: None):
        try:
            asyncio.run(stored_otel_trace_id("corr-1"))
        except StoredLookupFailed:
            pass
        else:
            raise AssertionError("a missing pool is a lookup failure, not a missing id")

    class _Conn:
        async def fetchrow(self, sql: str, correlation_id: str):
            return {"otel_trace_id": "0" * 32}

    class _Acquire:
        async def __aenter__(self):
            return _Conn()

        async def __aexit__(self, *_args):
            return None

    class _Pool:
        def acquire(self):
            return _Acquire()

    with patch("scripts.cognition_trace_otel._memory_pg_pool", lambda: _Pool()):
        assert asyncio.run(stored_otel_trace_id("corr-1")) is None

    class _BrokenConn:
        async def fetchrow(self, sql: str, correlation_id: str):
            raise RuntimeError("permission denied for view orion_scope.cognition_trace_otel")

    class _BrokenAcquire:
        async def __aenter__(self):
            return _BrokenConn()

        async def __aexit__(self, *_args):
            return None

    class _BrokenPool:
        def acquire(self):
            return _BrokenAcquire()

    with patch("scripts.cognition_trace_otel._memory_pg_pool", lambda: _BrokenPool()):
        try:
            asyncio.run(stored_otel_trace_id("corr-1"))
        except StoredLookupFailed:
            pass
        else:
            raise AssertionError("a refused lookup must not look like a missing id")


def test_cognition_trace_otel_view_sql_exposes_id_and_turn_time() -> None:
    text = (
        REPO_ROOT / "scripts/sql/2026-12-31_orion_scope_cognition_trace_otel.sql"
    ).read_text(encoding="utf-8")
    assert "CREATE OR REPLACE VIEW orion_scope.cognition_trace_otel" in text
    assert "WITH (security_barrier = true)" in text
    assert "metadata->>'otel_trace_id'" in text
    body = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("--"))
    select = body.split("SELECT", 1)[1].split("FROM", 1)[0]
    assert "correlation_id" in select
    assert "otel_trace_id" in select
    assert "timestamp" in select
    assert "final_text" not in select
    assert "steps" not in select
    assert "GRANT SELECT ON orion_scope.cognition_trace_otel TO orion_hub" in text
    assert "GRANT SELECT ON public.cognition_traces" not in text
    registry = (REPO_ROOT / "config/integration/postgres_table_writers.yaml").read_text(
        encoding="utf-8"
    )
    assert "- orion_scope.cognition_trace_otel" in registry
    from orion.sky_trail.relations import SCOPED_VIEWS

    assert "cognition_trace_otel" in SCOPED_VIEWS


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


class _FakeSignalsCache:
    enabled = True
    trace_enabled = True

    async def get_trace(self, trace_id: str) -> object:
        raise AssertionError("get_trace should not run when trace_id is invalid")


def test_api_signals_trace_invalid_id_returns_400() -> None:
    import scripts.main as hub_main

    # No `with TestClient(...)`: that runs the app's startup, which replaces
    # signals_inspect_cache -- with None when the bus is unreachable (a CI
    # runner), so this got 503 there and 400 only on a host with a live bus.
    with patch.object(hub_main, "signals_inspect_cache", _FakeSignalsCache()):
        r = TestClient(hub_main.app).get("/api/signals/trace/not-a-32-char-hex-trace-id")
    assert r.status_code == 400
    assert r.json().get("detail") == "invalid_otel_trace_id"
