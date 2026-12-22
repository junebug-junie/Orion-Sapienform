from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orion.rest_mode import act
from orion.rest_mode.store import parse
from orion.rest_mode.tests.test_rest_mode_store import FakeRedis as RecordRedis
from orion.rest_mode.state import observe_heartbeats, set_status
from orion.schemas.rest_mode import RestModeStateV1
from scripts import rest_mode_routes as mod

HUB = Path(__file__).resolve().parents[1]
PAGE = {"X-Requested-With": "orion-hub"}


class FakeRedis(RecordRedis):
    def __init__(self):
        super().__init__()
        self.keys = {}

    async def exists(self, key):
        return int(key in self.keys)

    async def get(self, key):
        return self.keys.get(key) if key.startswith(mod.NOTE_KEY) else await super().get(key)

    async def set(self, key, value, nx=False, xx=False, ex=None):
        if (nx and key in self.keys) or (xx and key not in self.keys):
            return None
        self.keys[key], self.ttl = value, ex
        return True


class FakeCortex:
    """Answers like cortex: runs the verb's real logic on the request the Hub built."""

    def __init__(self, redis):
        self.redis, self.asked, self.error, self.answers = redis, [], None, True

    async def chat(self, request, correlation_id=None, *, rpc_timeout_sec=None):
        self.asked.append((request, correlation_id))
        if self.error:
            raise self.error
        md = request.metadata
        result = await act.mark(args=md["skill_args"], redis_of=lambda: self.redis, correlation_id=correlation_id,
                                origin={"utterance_origin": md["utterance_origin"], "trigger_source": "cortex-orch"})
        step = SimpleNamespace(order=0, result={request.verb: {"metadata": {"skill_result": result}}})
        return SimpleNamespace(cortex_result=SimpleNamespace(steps=[step] if self.answers else []))


@pytest.fixture
def cortex(monkeypatch):
    redis = FakeRedis()
    fake = FakeCortex(redis)
    monkeypatch.setattr(mod, "_redis", lambda: redis)
    monkeypatch.setattr(mod, "_cortex_client", lambda: fake)
    return fake


def caller(app, ip):
    """A client with a chosen address (CI's Starlette has no ``TestClient(client=...)``)."""
    async def from_ip(scope, receive, send):
        await app({**scope, "client": (ip, 5000)} if scope["type"] == "http" else scope, receive, send)

    return TestClient(from_ip)


@pytest.fixture
def hub(cortex):
    app = FastAPI()
    app.include_router(mod.router)
    return caller(app, "192.168.1.20"), cortex.redis


def _status(view):
    return {h["host"]: h["status"] for h in view["hosts"]}


def test_rest_then_wake(hub):
    client, _ = hub
    assert _status(client.get("/api/rest-mode/state").json()) == {"circe": "awake", "hecate": "awake"}
    out = client.post("/api/rest-mode/mark", json={"host": "circe", "action": "rest"}, headers=PAGE).json()
    assert _status(out) == {"circe": "resting", "hecate": "awake"} and out["power_control"] is False
    assert out["changes"][0]["by"] == "juniper"
    out = client.post("/api/rest-mode/mark", json={"host": "circe", "action": "wake"}, headers=PAGE).json()
    assert _status(out)["circe"] == "waking"


def test_the_button_goes_through_cortex_and_the_record_keeps_the_trace(hub, cortex):
    client, redis = hub
    client.post("/api/rest-mode/mark", json={"host": "hecate", "action": "rest"}, headers=PAGE)
    (request, corr), = cortex.asked
    assert request.recall == {"enabled": False, "required": False}
    assert request.verb == "skills.mesh.rest.v1" and str(UUID(corr)) == corr
    assert parse(redis.raw).transitions[0].correlation_id == corr


def test_no_cortex_or_no_answer_is_never_shown_as_marked(hub, cortex, monkeypatch):
    client, redis = hub
    ask = lambda: client.post("/api/rest-mode/mark", json={"host": "circe", "action": "rest"}, headers=PAGE)  # noqa: E731
    cortex.error = TimeoutError()
    assert ask().status_code == 504 and "may or may not" in ask().json()["detail"]
    cortex.error, cortex.answers = None, False
    assert ask().status_code == 504
    redis.raw, cortex.answers = "{broken", True
    assert ask().status_code == 504 and "may or may not" in ask().json()["detail"]
    monkeypatch.setattr(mod, "_cortex_client", lambda: None)
    assert ask().status_code == 503


def test_one_page_claims_the_message_and_only_once(hub):
    client, redis = hub
    note = client.post("/api/rest-mode/mark", json={"host": "circe", "action": "rest"}, headers=PAGE).json()["note"]
    assert note["host"] == "circe" and "text" not in note
    claim = lambda **kw: client.post("/api/rest-mode/note", json={"id": note["id"]}, **kw)  # noqa: E731
    assert claim().status_code == 403
    assert client.post("/api/rest-mode/note", json={"id": "circe:awake:x"}, headers=PAGE).status_code == 409
    got = claim(headers=PAGE).json()
    assert "putting circe to rest" in got["text"] and got["source"] == "hub_rest_note" and redis.ttl == 120
    assert claim(headers=PAGE).status_code == 409
    redis.keys.clear()  # the page died before it sent: the claim lapses and the note is offered again
    assert claim(headers=PAGE).status_code == 200
    report = {"id": note["id"], "sent": True}
    assert client.post("/api/rest-mode/note", json=report, headers=PAGE).json()["sent"] is True
    assert redis.ttl == 30 * 86400
    bogus = {"id": "never:claimed:x", "sent": True}
    assert client.post("/api/rest-mode/note", json=bogus, headers=PAGE).json()["sent"] is False
    assert client.get("/api/rest-mode/state").json()["note"] is None


def test_a_real_rest_owes_its_wake_message_with_the_refused_counts(hub, monkeypatch):
    client, redis = hub
    now = datetime.now(timezone.utc)
    state = set_status(RestModeStateV1(), "hecate", "resting", now=now - timedelta(hours=2), by="juniper")
    state = observe_heartbeats(state, {}, now=now - timedelta(minutes=110))
    state = observe_heartbeats(state, {"hecate": now - timedelta(minutes=15)}, now=now - timedelta(minutes=15))
    redis.raw = state.model_dump_json()
    note = client.get("/api/rest-mode/state").json()["note"]
    assert note["id"] == state.transitions[-1].transition_id
    asked = []
    monkeypatch.setattr(mod, "_read_pool",
                        lambda began, ended: asked.append((began, ended)) or {"unavailable": {"agent-deep": 2}})
    claim = client.post("/api/rest-mode/note", json={"id": note["id"]}, headers=PAGE).json()
    assert "2 agent-deep" in claim["text"] and asked == [(now - timedelta(minutes=110), state.transitions[-1].at)]


def test_it_stayed_on_is_owed_only_after_the_first_message_went_out(hub):
    client, redis = hub
    now = datetime.now(timezone.utc)
    state = set_status(RestModeStateV1(), "hecate", "resting", now=now - timedelta(minutes=40), by="juniper")
    state = observe_heartbeats(state, {"hecate": now}, now=now)
    redis.raw = state.model_dump_json()
    key = mod.NOTE_KEY + state.transitions[0].transition_id
    redis.keys[key] = "claimed"
    assert client.get("/api/rest-mode/state").json()["note"] is None
    redis.keys[key] = b"sent"
    assert client.get("/api/rest-mode/state").json()["note"]["id"] == state.transitions[-1].transition_id


def test_orions_own_sandbox_cannot_press_the_button_as_juniper(cortex):
    app = FastAPI()
    app.include_router(mod.router)
    client = caller(app, "172.18.0.9")
    for path, body in (("mark", {"host": "circe", "action": "rest"}), ("note", {"id": "x"})):
        assert client.post(f"/api/rest-mode/{path}", json=body, headers=PAGE).status_code == 403
    assert cortex.asked == []


def test_refuses_other_pages_and_athena(hub):
    client, redis = hub
    assert client.post("/api/rest-mode/mark", json={"host": "circe", "action": "rest"}).status_code == 403
    assert client.post("/api/rest-mode/mark", json={"host": "athena", "action": "rest"}, headers=PAGE).status_code == 422
    assert redis.raw is None


def test_an_unreadable_record_is_an_error_not_awake(hub):
    client, redis = hub
    redis.raw = "{broken"
    assert client.get("/api/rest-mode/state").status_code == 503


def test_modal_is_wired():
    html = (HUB / "templates" / "index.html").read_text(encoding="utf-8")
    bar = html.split('id="operatorToolsBar"', 1)[1].split('id="runtimeDebugPanel"', 1)[0]
    assert 'id="restModeOpenBtn"' in bar
    for element_id in ("restModeModalRoot", "restModeModalBackdrop", "restModeModalClose", "restModeHosts", "restModeNotice", "restModePill"):
        assert html.count(f'id="{element_id}"') == 1, element_id
    assert '/static/js/rest-mode.js?v={{HUB_UI_ASSET_VERSION}}' in html
    app_js = (HUB / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "window.OrionHubChat = {" in app_js and "mode: 'orion', verbs: [], attachments: []" in app_js
    assert "app.include_router(rest_mode_router)" in (HUB / "scripts" / "main.py").read_text(encoding="utf-8")
