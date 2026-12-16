from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orion.prime.presence import first, step
from orion.schemas.presence import PRIME_PRESENCE_KEY, PRIME_PRESENCE_SWITCH_KEY, PrimePresenceSwitchV1
from scripts import prime_presence_routes as mod

HUB = Path(__file__).resolve().parents[1]
PAGE = {"X-Requested-With": "orion-hub"}


class FakeRedis:
    def __init__(self):
        self.kv = {}

    async def get(self, key):
        return self.kv.get(key)

    async def set(self, key, value):
        self.kv[key] = value


def caller(app, host):
    """A client with this address (an older TestClient has no ``client=``)."""
    async def from_host(scope, receive, send):
        await app({**scope, "client": (host, 5)}, receive, send)
    return TestClient(from_host)


@pytest.fixture
def hub(monkeypatch):
    redis = FakeRedis()
    monkeypatch.setattr(mod, "_redis", lambda: redis)
    app = FastAPI()
    app.include_router(mod.router)
    client = caller(app, "100.64.0.9")
    client.hub = app
    return client, redis


def test_off_and_on_write_only_the_switch(hub):
    client, redis = hub
    redis.kv[PRIME_PRESENCE_KEY] = before = first(datetime.now(timezone.utc), 15).model_dump_json()
    assert client.get("/api/prime-presence/state").json()["presence"] == "present"
    out = client.post("/api/prime-presence/switch", json={"off": True}, headers=PAGE).json()
    assert out["switched_off"] is True and out["presence"] == "present"  # Prime has not read it yet
    assert PrimePresenceSwitchV1.model_validate_json(redis.kv[PRIME_PRESENCE_SWITCH_KEY]).off is True
    assert redis.kv[PRIME_PRESENCE_KEY] == before
    assert client.post("/api/prime-presence/switch", json={"off": False}, headers=PAGE).json()["switched_off"] is False


def test_the_switch_says_the_door_and_the_reason_and_a_lost_one_still_reads_off(hub):
    client, redis = hub
    out = client.post("/api/prime-presence/switch", json={"off": True, "why": " a quiet evening "}, headers=PAGE).json()
    assert (out["switched_by"], out["switched_why"]) == ("hub_page 100.64.0.9", "a quiet evening")
    now = datetime.now(timezone.utc)
    redis.kv = {PRIME_PRESENCE_KEY: step(first(now, 15), now, off=True, thought=None, body="idle").model_dump_json()}
    assert client.get("/api/prime-presence/state").json()["switched_off"] is True


def test_another_page_cannot_turn_prime_off(hub):
    client, redis = hub
    assert client.post("/api/prime-presence/switch", json={"off": True}).status_code == 403
    for host in ("172.18.0.7", "192.168.1.20"):  # a container that knows the header, and the LAN
        other = caller(client.hub, host)
        assert other.post("/api/prime-presence/switch", json={"off": True}, headers=PAGE).status_code == 403
        assert other.get("/api/prime-presence/state").status_code == 200
    assert not redis.kv


def test_a_stale_state_is_off_and_an_unreadable_switch_is_an_error(hub):
    client, redis = hub
    redis.kv[PRIME_PRESENCE_KEY] = first(datetime.now(timezone.utc) - timedelta(minutes=5), 15).model_dump_json()
    out = client.get("/api/prime-presence/state").json()
    assert (out["presence"], out["reason"]) == ("off", "stale")
    redis.kv[PRIME_PRESENCE_SWITCH_KEY] = "{broken"
    assert client.get("/api/prime-presence/state").status_code == 503


def test_a_saved_switch_that_cannot_be_read_back_is_not_called_unsaved(hub, monkeypatch):
    client, redis = hub

    async def down(key):
        raise TimeoutError
    monkeypatch.setattr(redis, "get", down)
    out = client.post("/api/prime-presence/switch", json={"off": True}, headers=PAGE)
    assert out.status_code == 503 and "saved_but_not_read_back" in out.json()["detail"]
    assert PRIME_PRESENCE_SWITCH_KEY in redis.kv


def test_the_button_is_wired():
    html = (HUB / "templates" / "index.html").read_text(encoding="utf-8")
    bar = html.split('id="operatorToolsBar"', 1)[1].split('id="runtimeDebugPanel"', 1)[0]
    assert 'id="primePresenceBtn"' in bar and html.count('id="primePresenceBtn"') == 1
    assert '/static/js/prime-presence.js?v={{HUB_UI_ASSET_VERSION}}' in html
    assert "app.include_router(prime_presence_router)" in (HUB / "scripts" / "main.py").read_text(encoding="utf-8")
