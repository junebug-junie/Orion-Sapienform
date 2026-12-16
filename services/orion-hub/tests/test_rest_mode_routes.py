from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orion.rest_mode.store import parse
from scripts import rest_mode_routes as mod

HUB = Path(__file__).resolve().parents[1]
PAGE = {"X-Requested-With": "orion-hub"}


class FakeRedis:
    raw = None

    async def get(self, key):
        return self.raw


@pytest.fixture
def hub(monkeypatch):
    redis = FakeRedis()

    async def update(r, change):
        state = change(parse(r.raw))
        r.raw = state.model_dump_json()
        return state

    monkeypatch.setattr(mod, "_redis", lambda: redis)
    monkeypatch.setattr(mod, "update", update)
    app = FastAPI()
    app.include_router(mod.router)
    return TestClient(app), redis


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
    assert "app.include_router(rest_mode_router)" in (HUB / "scripts" / "main.py").read_text(encoding="utf-8")
