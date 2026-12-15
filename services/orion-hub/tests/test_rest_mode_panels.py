"""Hub's other panels while a host rests: grey and named, never red."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.rest_mode.state import set_status
from orion.schemas.rest_mode import RestModeStateV1
from scripts import biometrics_preview_routes, gpu_pool_routes, rest_mode_routes
from scripts.biometrics_cache import BiometricsCache

NOW = datetime.now(timezone.utc)


def _redis(*hosts):
    state = RestModeStateV1()
    for h in hosts:
        state = set_status(state, h, "resting", now=NOW, by="juniper")
    return SimpleNamespace(get=lambda key: asyncio.sleep(0, state.model_dump_json()))


def _cache(*resting):
    cache = BiometricsCache(enabled=True, stale_after_sec=90, no_signal_after_sec=600, role_weights_json="{}")
    cache._bus = SimpleNamespace(redis=_redis(*resting))
    old = {"data": {}, "ts": NOW - timedelta(hours=2)}
    cache._summary_by_node = {"athena": {"data": {}, "ts": datetime.now(timezone.utc)}, "circe": old, "hecate": old}
    return cache


def test_only_the_resting_node_reads_resting():
    nodes = asyncio.run(_cache("circe").get_snapshot())["nodes"]
    assert {n: v["status"] for n, v in nodes.items()} == {"athena": "OK", "circe": "RESTING", "hecate": "NO_SIGNAL"}


@pytest.mark.parametrize("resting,error", [(["circe"], "node_resting"), ([], "node_unreachable")])
def test_a_silent_node_says_why(monkeypatch, resting, error):
    async def silent(node):
        raise biometrics_preview_routes.BiometricsNodeClientError("unreachable")

    monkeypatch.setattr(biometrics_preview_routes.biometrics_node_client, "fetch_snapshot", silent)
    monkeypatch.setattr(rest_mode_routes, "_redis", lambda: _redis(*resting))
    monkeypatch.setattr(rest_mode_routes, "_rest", rest_mode_routes.RestReader())
    out = asyncio.run(biometrics_preview_routes.api_biometrics_preview_snapshot(node="circe"))
    assert out["ok"] is False and out["error"] == error


def test_the_pool_history_does_not_count_a_rest_as_failures():
    assert "reason IS DISTINCT FROM 'shed:host_resting'" in gpu_pool_routes._AGG
