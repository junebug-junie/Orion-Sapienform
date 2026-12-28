"""Issue #4932 review: /api/chat marks a turn as from her browser only for a caller outside Docker networks."""
from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("CHANNEL_VOICE_TRANSCRIPT", "orion:voice:transcript")
os.environ.setdefault("CHANNEL_VOICE_LLM", "orion:voice:llm")
os.environ.setdefault("CHANNEL_VOICE_TTS", "orion:voice:tts")
os.environ.setdefault("CHANNEL_COLLAPSE_INTAKE", "orion:collapse:intake")
os.environ.setdefault("CHANNEL_COLLAPSE_TRIAGE", "orion:collapse:triage")


class _Req:
    def __init__(self, host):
        self.client = SimpleNamespace(host=host)

    async def is_disconnected(self):
        return False


@pytest.mark.parametrize("host,expected", [
    ("172.18.0.7", False),   # the harness governor on app-net (Orion's sandbox)
    ("127.0.0.1", True),     # her browser through the local proxy
    ("100.64.1.2", True),    # Tailscale
    (None, False),           # unknown caller
])
def test_http_chat_passes_the_caller_check_to_the_turn(monkeypatch, host, expected):
    import scripts.api_routes as api_routes
    import scripts.main as hub_main
    from orion.hub import turn_orchestrator

    monkeypatch.setattr(api_routes.settings, "ORION_UNIFIED_TURN_ENABLED", True, raising=False)
    monkeypatch.setattr(api_routes.settings, "ORION_HARNESS_GOVERNOR_ENABLED", True, raising=False)

    class _Bus:
        enabled = True

    monkeypatch.setattr(hub_main, "bus", _Bus(), raising=False)
    monkeypatch.setattr(hub_main, "harness_step_relay", None, raising=False)
    monkeypatch.setattr(hub_main, "rpc_bus", None, raising=False)
    captured: dict = {}

    async def _fake(**kwargs):
        captured.update(kwargs)
        return [{"type": "final", "correlation_id": "c", "llm_response": "ok", "finalize_ran": True}]

    monkeypatch.setattr(turn_orchestrator, "execute_unified_turn", _fake)
    payload = {"mode": "orion", "surface_context": {"surface": "hub_desktop"},
               "messages": [{"role": "user", "content": "hello"}]}
    asyncio.run(api_routes.handle_chat_request(object(), payload, "sid-x", http_request=_Req(host), no_write=True))
    assert captured["caller_outside_docker"] is expected


def test_http_chat_with_no_request_object_is_not_her_browser(monkeypatch):
    import scripts.api_routes as api_routes
    import scripts.main as hub_main
    from orion.hub import turn_orchestrator

    monkeypatch.setattr(api_routes.settings, "ORION_UNIFIED_TURN_ENABLED", True, raising=False)
    monkeypatch.setattr(api_routes.settings, "ORION_HARNESS_GOVERNOR_ENABLED", True, raising=False)

    class _Bus:
        enabled = True

    monkeypatch.setattr(hub_main, "bus", _Bus(), raising=False)
    monkeypatch.setattr(hub_main, "harness_step_relay", None, raising=False)
    monkeypatch.setattr(hub_main, "rpc_bus", None, raising=False)
    captured: dict = {}

    async def _fake(**kwargs):
        captured.update(kwargs)
        return [{"type": "final", "correlation_id": "c", "llm_response": "ok", "finalize_ran": True}]

    monkeypatch.setattr(turn_orchestrator, "execute_unified_turn", _fake)
    asyncio.run(api_routes.handle_chat_request(object(), {"mode": "orion", "messages": [{"role": "user", "content": "x"}]},
                                               "sid-y", no_write=True))
    assert captured["caller_outside_docker"] is False


def test_websocket_ingress_passes_the_caller_check():
    """The websocket path builds the same flag from websocket.client.host, for a live turn and for a durable one
    (source pin: the handler is a long loop with no seam a unit test can drive)."""
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "scripts/websocket_handler.py").read_text(encoding="utf-8")
    assert 'outside_docker = not is_docker_network_caller(getattr(websocket.client, "host", None))' in src
    live = src[src.index("run_unified_turn(\n", src.index("async def _run_lane(")):]
    assert "caller_outside_docker=outside_docker," in live[: live.index("utterance_origin=") + 600]
    durable = src[src.index("durable_chat_delivery.brief_for(", src.index("async def _run_lane(")):]
    assert "outside_docker=outside_docker," in durable[:500]
