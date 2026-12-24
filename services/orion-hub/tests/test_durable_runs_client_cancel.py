"""DurableRunsClient.cancel: the call the round-up loop uses to stop an abandoned round's run (PR #4134)."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx
import pytest

HUB = Path(__file__).resolve().parents[1]
REPO = HUB.parents[1]
for p in (str(HUB), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import orion_day_order as odo  # noqa: E402

_REAL_CLIENT = httpx.AsyncClient


def _client(monkeypatch, handler):
    def fake(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_CLIENT(*args, **kwargs)

    monkeypatch.setattr(odo.httpx, "AsyncClient", fake)
    return odo.DurableRunsClient("http://durable")


def test_cancel_posts_to_the_run_control_route(monkeypatch):
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        return httpx.Response(200, json={"status": "cancelled"})

    assert asyncio.run(_client(monkeypatch, handler).cancel("session-roundup-20261201T1645")) is True
    assert seen == [("POST", "/runs/session-roundup-20261201T1645/cancel")]


def test_cancel_unknown_run_is_false_and_errors_raise(monkeypatch):
    assert asyncio.run(_client(monkeypatch, lambda r: httpx.Response(404)).cancel("x")) is False
    with pytest.raises(odo.DurableUnavailable):
        asyncio.run(_client(monkeypatch, lambda r: httpx.Response(500)).cancel("x"))


def test_body_map_preview_gets_the_pr_route(monkeypatch):
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        return httpx.Response(200, json={
            "files": ["a.py"], "mapped_head_sha": "abc", "body_map": [],
            "organ_ids": ["organ:aabbccddee"], "error": None,
        })

    data = asyncio.run(_client(monkeypatch, handler).body_map_preview(12))
    assert seen == [("GET", "/body-map-preview/12")]
    assert data["organ_ids"] == ["organ:aabbccddee"]


def test_body_map_preview_waits_longer_than_the_shared_client(monkeypatch):
    """Issue #4832: a cold preview takes about 115s, and 90s gave up on it. The shared client still waits 15s."""
    seen = {}

    def fake(*args, **kwargs):
        seen["timeout"] = kwargs.get("timeout")
        kwargs["transport"] = httpx.MockTransport(lambda r: httpx.Response(200, json={"organ_ids": []}))
        return _REAL_CLIENT(*args, **kwargs)

    monkeypatch.setattr(odo.httpx, "AsyncClient", fake)
    client = odo.DurableRunsClient("http://durable")
    asyncio.run(client.body_map_preview(12))
    assert client.timeout_sec == 15.0
    assert seen["timeout"] == odo.BODY_MAP_PREVIEW_TIMEOUT_SEC == 240.0


def test_body_map_preview_http_error_is_unavailable(monkeypatch):
    with pytest.raises(odo.DurableUnavailable):
        asyncio.run(_client(monkeypatch, lambda r: httpx.Response(503)).body_map_preview(12))
