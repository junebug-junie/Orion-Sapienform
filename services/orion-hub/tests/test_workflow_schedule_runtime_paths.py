from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]
for candidate in (REPO_ROOT, HUB_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

os.environ.setdefault("CHANNEL_VOICE_TRANSCRIPT", "orion:voice:transcript")
os.environ.setdefault("CHANNEL_VOICE_LLM", "orion:voice:llm")
os.environ.setdefault("CHANNEL_VOICE_TTS", "orion:voice:tts")
os.environ.setdefault("CHANNEL_COLLAPSE_INTAKE", "orion:collapse:intake")
os.environ.setdefault("CHANNEL_COLLAPSE_TRIAGE", "orion:collapse:triage")

from scripts.api_routes import api_debug_build, handle_chat_request
from scripts.websocket_handler import websocket_endpoint
from orion.schemas.cortex.contracts import CortexChatResult, CortexClientResult
from fastapi import WebSocketDisconnect
from starlette.websockets import WebSocketState

import pytest


# See conftest.pre_turn_appraisal_off: these tests assume pre-turn appraisal is off.
pytestmark = pytest.mark.usefixtures("pre_turn_appraisal_off")


class _FakeCortexClient:
    def __init__(self) -> None:
        self.requests = []

    async def chat(self, req, correlation_id=None):
        self.requests.append((req, correlation_id))
        workflow_request = (req.metadata or {}).get("workflow_request") or {}
        policy = workflow_request.get("execution_policy") or {}
        workflow_id = workflow_request.get("workflow_id")
        invocation_mode = policy.get("invocation_mode")
        schedule = policy.get("schedule") or {}
        summary = f"Workflow request accepted: {workflow_id} ({schedule.get('label') or 'scheduled'})."
        result = CortexClientResult(
            ok=True,
            mode="brain",
            verb=workflow_id or "chat_general",
            status="success",
            final_text=summary,
            memory_used=False,
            recall_debug={},
            steps=[],
            correlation_id=correlation_id or str(uuid4()),
            metadata={
                "workflow": {
                    "workflow_id": workflow_id,
                    "status": "scheduled" if invocation_mode == "scheduled" else "completed",
                    "scheduled": [f"req-1:{schedule.get('run_at_utc') or schedule.get('label') or 'scheduled'}"]
                    if invocation_mode == "scheduled"
                    else [],
                    "persisted": [],
                    "main_result": summary,
                    "execution_policy": policy,
                }
            } if workflow_id else {
                "autonomy_summary": {
                    "stance_hint": "favor synthesis and reduction",
                    "top_drives": ["coherence"],
                    "active_tensions": ["scope_sprawl"],
                    "proposal_headlines": ["stabilize triage sequence"],
                },
                "autonomy_debug": {
                    "orion": {"availability": "available", "present": True, "unavailable_reason": None}
                },
                "autonomy_state_preview": {
                    "dominant_drive": "coherence",
                    "top_drives": ["coherence"],
                    "active_tensions": ["scope_sprawl"],
                    "proposal_headlines": ["stabilize triage sequence"],
                },
                "autonomy_execution_mode": "proposal_only",
                "autonomy_goal_lineage": {
                    "goal_artifact_id": "goal-abc",
                    "proposal_signature": "deadbeef01",
                },
                "autonomy_backend": "graph",
                "autonomy_selected_subject": "orion",
                "autonomy_repository_status": {
                    "backend": "graph",
                    "source_available": True,
                    "source_path": "http://graphdb/repositories/collapse",
                },
            },
        )
        return CortexChatResult(cortex_result=result, final_text=result.final_text)


class _FakeWebSocket:
    def __init__(self, payload: dict) -> None:
        self._inbound = [json.dumps(payload)]
        self.sent = []
        self.client_state = WebSocketState.CONNECTED
        self._turn_closed = asyncio.Event()
        self.headers = {}
        self.client = SimpleNamespace(host="127.0.0.1", port=9000)

    async def accept(self) -> None:
        return None

    async def receive_text(self) -> str:
        if self._inbound:
            return self._inbound.pop(0)
        # The socket is read while the turn runs; the page stays until the turn is over.
        await asyncio.wait_for(self._turn_closed.wait(), timeout=20)
        self.client_state = WebSocketState.DISCONNECTED
        raise WebSocketDisconnect()

    async def send_json(self, payload: dict) -> None:
        self.sent.append(payload)
        if isinstance(payload, dict) and payload.get("kind") == "turn_closed":
            self._turn_closed.set()


class _DreamWorkflowClient:
    async def chat(self, req, correlation_id=None):
        result = CortexClientResult(
            ok=True,
            mode="brain",
            verb="dream_cycle",
            status="success",
            final_text='{"narrative":"hidden dream text"}',
            memory_used=False,
            recall_debug={},
            steps=[],
            correlation_id=correlation_id or str(uuid4()),
            metadata={
                "workflow": {
                    "workflow_id": "dream_cycle",
                    "status": "completed",
                    "scheduled": [],
                    "persisted": ["dream.result.v1"],
                    "main_result": "Dream synthesis complete.",
                }
            },
        )
        return CortexChatResult(cortex_result=result, final_text=result.final_text)


def test_http_chat_path_preserves_scheduled_workflow_policy(caplog) -> None:
    caplog.set_level("INFO")
    client = _FakeCortexClient()
    payload = {
        "mode": "auto",
        "session_id": "sid-http",
        "messages": [{"role": "user", "content": "Orion, would you schedule a self review for 2:46 PM?"}],
    }
    result = asyncio.run(handle_chat_request(client, payload, "sid-http", no_write=True))
    assert not result.get("error")
    req, _ = client.requests[0]
    policy = req.metadata["workflow_request"]["execution_policy"]
    assert req.metadata["workflow_request"]["workflow_id"] == "self_review"
    assert policy["invocation_mode"] == "scheduled"
    assert policy["schedule"]["kind"] == "one_shot"
    assert result["workflow"]["status"] == "scheduled"
    assert result["workflow"]["scheduled"]
    assert any("hub_workflow_request" in rec.message for rec in caplog.records)
    assert any("hub_workflow_response" in rec.message for rec in caplog.records)


def test_hub_debug_build_identity_surface() -> None:
    payload = api_debug_build()
    assert payload["hub"]["service"]
    assert payload["hub"]["version"]
    assert payload["hub"]["process_started_at"]
    assert "cortex_gateway_request_channel" in payload["downstream"]


def test_hub_ui_asset_version_helper_returns_non_empty_token(monkeypatch) -> None:
    import scripts.main as hub_main

    monkeypatch.setenv("HUB_UI_BUILD", "build-20260330")
    monkeypatch.setattr(hub_main, "_ui_asset_mtime_token", lambda: "")
    assert hub_main.build_hub_ui_asset_version() == "build-20260330"


def test_hub_ui_asset_version_prefers_build_id_when_explicit_build_absent(monkeypatch) -> None:
    import scripts.main as hub_main

    monkeypatch.delenv("HUB_UI_BUILD", raising=False)
    monkeypatch.setenv("BUILD_ID", "ci-4821")
    monkeypatch.delenv("GIT_SHA", raising=False)
    monkeypatch.delenv("SOURCE_COMMIT", raising=False)
    monkeypatch.delenv("BUILD_TIMESTAMP", raising=False)
    monkeypatch.setattr(hub_main, "_ui_asset_mtime_token", lambda: "")
    assert hub_main.build_hub_ui_asset_version() == "ci-4821"


def test_hub_ui_asset_version_appends_mtime_after_build_id(monkeypatch) -> None:
    import scripts.main as hub_main

    monkeypatch.delenv("HUB_UI_BUILD", raising=False)
    monkeypatch.setenv("BUILD_ID", "ci-4821")
    monkeypatch.setattr(hub_main, "_ui_asset_mtime_token", lambda: "1730000000")
    assert hub_main.build_hub_ui_asset_version() == "ci-4821-1730000000"


def test_root_response_disables_html_caching() -> None:
    from scripts.api_routes import root

    response = asyncio.run(root())
    assert response.headers["cache-control"] == "no-store, no-cache, must-revalidate, max-age=0"
    assert response.headers["pragma"] == "no-cache"
    assert response.headers["expires"] == "0"


def test_static_assets_send_no_cache_header() -> None:
    import scripts.main as hub_main

    with TestClient(hub_main.app) as client:
        response = client.get("/static/js/app.js")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"


def test_websocket_chat_path_preserves_scheduled_workflow_policy(monkeypatch) -> None:
    import scripts.main as hub_main

    client = _FakeCortexClient()
    monkeypatch.setattr(hub_main, "bus", object())
    monkeypatch.setattr(hub_main, "cortex_client", client)
    monkeypatch.setattr(hub_main, "tts_client", None)
    monkeypatch.setattr(hub_main, "biometrics_cache", None)
    monkeypatch.setattr(hub_main, "notification_cache", None)
    monkeypatch.setattr(hub_main, "presence_state", None)

    ws = _FakeWebSocket(
        {
            "text_input": "Orion, would you schedule a self review for 2:46 PM?",
            "mode": "auto",
            "session_id": "sid-ws",
            "no_write": True,
        }
    )
    asyncio.run(websocket_endpoint(ws))

    req, _ = client.requests[0]
    policy = req.metadata["workflow_request"]["execution_policy"]
    assert req.metadata["workflow_request"]["workflow_id"] == "self_review"
    assert policy["invocation_mode"] == "scheduled"
    assert policy["schedule"]["kind"] == "one_shot"
    workflow_messages = [msg for msg in ws.sent if isinstance(msg, dict) and isinstance(msg.get("workflow"), dict)]
    assert workflow_messages
    assert workflow_messages[-1]["workflow"]["status"] == "scheduled"


def test_http_chat_path_exports_autonomy_payload_for_brain_lane() -> None:
    client = _FakeCortexClient()
    payload = {
        "mode": "brain",
        "session_id": "sid-http-autonomy",
        "messages": [{"role": "user", "content": "hey"}],
    }
    result = asyncio.run(handle_chat_request(client, payload, "sid-http-autonomy", no_write=True))
    assert result["autonomy_summary"]["stance_hint"] == "favor synthesis and reduction"
    assert result["autonomy_debug"]["orion"]["availability"] == "available"
    assert result["autonomy_state_preview"]["dominant_drive"] == "coherence"
    assert result["autonomy_execution_mode"] == "proposal_only"
    assert result["autonomy_goal_lineage"]["goal_artifact_id"] == "goal-abc"
    assert result["autonomy_backend"] == "graph"
    assert result["autonomy_selected_subject"] == "orion"
    assert result["autonomy_repository_status"]["source_available"] is True


def test_websocket_chat_path_exports_autonomy_payload_for_brain_lane(monkeypatch) -> None:
    import scripts.main as hub_main

    client = _FakeCortexClient()
    monkeypatch.setattr(hub_main, "bus", object())
    monkeypatch.setattr(hub_main, "cortex_client", client)
    monkeypatch.setattr(hub_main, "tts_client", None)
    monkeypatch.setattr(hub_main, "biometrics_cache", None)
    monkeypatch.setattr(hub_main, "notification_cache", None)
    monkeypatch.setattr(hub_main, "presence_state", None)

    ws = _FakeWebSocket(
        {
            "text_input": "hey",
            "mode": "brain",
            "session_id": "sid-ws-autonomy",
            "no_write": True,
        }
    )
    asyncio.run(websocket_endpoint(ws))

    responses = [msg for msg in ws.sent if isinstance(msg, dict) and isinstance(msg.get("llm_response"), str)]
    assert responses
    latest = responses[-1]
    assert latest["autonomy_summary"]["stance_hint"] == "favor synthesis and reduction"
    assert latest["autonomy_debug"]["orion"]["availability"] == "available"
    assert latest["autonomy_state_preview"]["dominant_drive"] == "coherence"
    assert latest["autonomy_execution_mode"] == "proposal_only"
    assert latest["autonomy_goal_lineage"]["goal_artifact_id"] == "goal-abc"
    assert latest["autonomy_backend"] == "graph"
    assert latest["autonomy_selected_subject"] == "orion"
    assert latest["autonomy_repository_status"]["source_available"] is True


def test_websocket_chat_path_records_hub_presence(monkeypatch) -> None:
    """The WS turn-completion path must mirror the HTTP path's best-effort
    hub_presence.record_turn() call (services/orion-hub/scripts/api_routes.py),
    so SelfStateV1.hub_presence stays populated for chat traffic that arrives
    over /ws or /hub/ws instead of the HTTP /api/chat handler."""
    import scripts.main as hub_main
    import scripts.hub_presence as hub_presence

    client = _FakeCortexClient()
    monkeypatch.setattr(hub_main, "bus", object())
    monkeypatch.setattr(hub_main, "cortex_client", client)
    monkeypatch.setattr(hub_main, "tts_client", None)
    monkeypatch.setattr(hub_main, "biometrics_cache", None)
    monkeypatch.setattr(hub_main, "notification_cache", None)
    monkeypatch.setattr(hub_main, "presence_state", None)

    calls: list[float | None] = []
    monkeypatch.setattr(hub_presence, "record_turn", lambda *a, **kw: calls.append(kw.get("now")))

    ws = _FakeWebSocket(
        {
            "text_input": "hello from ws",
            "mode": "brain",
            "session_id": "sid-ws-presence",
            "no_write": True,
        }
    )
    asyncio.run(websocket_endpoint(ws))

    assert len(calls) == 1


def test_websocket_chat_path_presence_failure_never_blocks_chat(monkeypatch) -> None:
    """record_turn() is best-effort: if it raises, the WS chat turn must still
    complete and send a response (matches the HTTP path's bare `except Exception: pass`)."""
    import scripts.main as hub_main
    import scripts.hub_presence as hub_presence

    client = _FakeCortexClient()
    monkeypatch.setattr(hub_main, "bus", object())
    monkeypatch.setattr(hub_main, "cortex_client", client)
    monkeypatch.setattr(hub_main, "tts_client", None)
    monkeypatch.setattr(hub_main, "biometrics_cache", None)
    monkeypatch.setattr(hub_main, "notification_cache", None)
    monkeypatch.setattr(hub_main, "presence_state", None)

    def _boom(*a, **kw):
        raise RuntimeError("presence write blew up")

    monkeypatch.setattr(hub_presence, "record_turn", _boom)

    ws = _FakeWebSocket(
        {
            "text_input": "hello from ws",
            "mode": "brain",
            "session_id": "sid-ws-presence-fail",
            "no_write": True,
        }
    )
    asyncio.run(websocket_endpoint(ws))

    responses = [msg for msg in ws.sent if isinstance(msg, dict) and isinstance(msg.get("llm_response"), str)]
    assert responses


def test_handle_chat_request_marks_dream_workflow_as_metadata_only() -> None:
    payload = {
        "mode": "brain",
        "session_id": "sid-http-dream",
        "messages": [{"role": "user", "content": "run dream cycle"}],
    }
    result = asyncio.run(handle_chat_request(_DreamWorkflowClient(), payload, "sid-http-dream", no_write=True))
    assert result["workflow"]["id"] == "dream_cycle"
    assert result["workflow_metadata_only"] is True
    assert result["text"] == ""


def test_websocket_chat_path_sends_workflow_card_without_dream_text(monkeypatch) -> None:
    import scripts.main as hub_main

    client = _DreamWorkflowClient()
    monkeypatch.setattr(hub_main, "bus", object())
    monkeypatch.setattr(hub_main, "cortex_client", client)
    monkeypatch.setattr(hub_main, "tts_client", None)
    monkeypatch.setattr(hub_main, "biometrics_cache", None)
    monkeypatch.setattr(hub_main, "notification_cache", None)
    monkeypatch.setattr(hub_main, "presence_state", None)

    ws = _FakeWebSocket(
        {
            "text_input": "dream please",
            "mode": "brain",
            "session_id": "sid-ws-dream",
            "no_write": True,
        }
    )
    asyncio.run(websocket_endpoint(ws))

    workflow_messages = [msg for msg in ws.sent if isinstance(msg, dict) and isinstance(msg.get("workflow"), dict)]
    assert workflow_messages
    latest = workflow_messages[-1]
    assert latest["workflow"]["id"] == "dream_cycle"
    assert latest.get("workflow_metadata_only") is True
    assert latest.get("llm_response") == ""
