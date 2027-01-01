"""With-you Hub routes: live turn, for-want before ask id, switch off, no_because."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from orion.hub import live_turns
from orion.with_you.store import StoreError
from scripts import with_you_routes
from scripts.with_you_routes import router as with_you_router

CARD = {
    "ask_id": "with_aaaaaaaaaaaa", "words": "play", "why_juniper": "needs you",
    "source_kind": "want", "source_ref": "want:want_9b6f1ddff16a",
    "want_id": "want_9b6f1ddff16a", "status": "waiting", "pin_held": True,
}


class FakeStore:
    def __init__(self, pool):
        self.pool = pool
        self.opened = []

    async def waiting_cards(self):
        return [CARD]

    async def for_want(self, want_id):
        return CARD if want_id == "want_9b6f1ddff16a" else None

    async def get_card(self, ask_id):
        if ask_id == CARD["ask_id"]:
            return CARD
        raise StoreError(f"no with-you ask {ask_id}")

    async def open(self, **kwargs):
        self.opened.append(kwargs)
        return {**CARD, **kwargs, "ask_id": CARD["ask_id"]}

    async def reply(self, ask_id, text):
        return {**CARD, "reply_text": text}

    async def decide(self, ask_id, *, decision, reason, enabled=True):
        return {**CARD, "status": decision, "decision_reason": reason, "pin_held": False}

    async def withdraw(self, ask_id, *, opened_corr, enabled=True):
        return {**CARD, "status": "withdrawn", "pin_held": False}


def _client(monkeypatch, store=None):
    store = store or FakeStore(object())
    monkeypatch.setattr("scripts.with_you_store.PostgresStore", lambda pool: store)
    app = FastAPI()
    app.state.memory_pg_pool = object()
    app.include_router(with_you_router)

    async def _asgi(scope, receive, send):
        if scope.get("type") in ("http", "websocket"):
            scope = {**scope, "client": ("127.0.0.1", 50000)}
        await app(scope, receive, send)

    return TestClient(_asgi), store


def test_for_want_is_not_read_as_an_ask_id(monkeypatch):
    client, _ = _client(monkeypatch)
    got = client.get("/api/with-you/for-want/want_9b6f1ddff16a")
    assert got.status_code == 200
    assert got.json()["ask"]["ask_id"] == "with_aaaaaaaaaaaa"
    assert got.json()["enabled"] is True


def test_for_want_says_when_the_switch_is_off(monkeypatch):
    client, _ = _client(monkeypatch)
    monkeypatch.setattr(with_you_routes, "_enabled", lambda: False)
    got = client.get("/api/with-you/for-want/want_9b6f1ddff16a")
    assert got.status_code == 200
    assert got.json()["enabled"] is False
    assert got.json()["ask"]["ask_id"] == "with_aaaaaaaaaaaa"


def test_open_without_a_live_turn_is_refused(monkeypatch):
    client, store = _client(monkeypatch)
    got = client.post("/api/with-you", json={
        "turn_id": "turn-missing", "words": "play", "why_juniper": "needs you",
        "source_kind": "want", "source_ref": "want:want_9b6f1ddff16a",
    })
    assert got.status_code == 403
    assert store.opened == []


def test_open_from_a_live_turn_writes(monkeypatch):
    client, store = _client(monkeypatch)
    with live_turns.opened("turn-1", browser_turn_outside_docker=False):
        got = client.post("/api/with-you", json={
            "turn_id": "turn-1", "words": "play", "why_juniper": "needs you",
            "source_kind": "project", "source_ref": "project:guess",
            "want_id": "want_9b6f1ddff16a",
        })
    assert got.status_code == 200 and got.json()["ok"] is True
    assert store.opened[0]["want_id"] == "want_9b6f1ddff16a"


def test_no_because_without_a_reason_is_refused(monkeypatch):
    client, _ = _client(monkeypatch)
    got = client.post("/api/with-you/with_aaaaaaaaaaaa/decision",
                      json={"decision": "no_because", "reason": ""})
    assert got.status_code == 422
    assert got.json()["detail"] == "no_because_needs_a_reason"


def test_get_still_returns_asks_when_the_switch_is_off(monkeypatch):
    client, _ = _client(monkeypatch)
    # Patch the module that owns this router. Hub's suite can drop scripts.* between tests,
    # so a string target can land on a second import while GET still uses this router.
    monkeypatch.setattr(with_you_routes, "_enabled", lambda: False)
    got = client.get("/api/with-you?waiting=1")
    assert got.status_code == 200
    body = got.json()
    assert body["enabled"] is False
    assert body["asks"][0]["ask_id"] == "with_aaaaaaaaaaaa"


def test_unread_tables_are_503_not_a_missing_ask(monkeypatch):
    class Unread(FakeStore):
        async def waiting_cards(self):
            raise StoreError("the with-you tables could not be read (missing)")

        async def get_card(self, ask_id):
            raise StoreError("the with-you tables could not be read (missing)")

        async def for_want(self, want_id):
            raise StoreError("the with-you tables could not be read (missing)")

    client, _ = _client(monkeypatch, Unread(object()))
    listed = client.get("/api/with-you?waiting=1")
    one = client.get("/api/with-you/with_aaaaaaaaaaaa")
    want = client.get("/api/with-you/for-want/want_9b6f1ddff16a")
    assert listed.status_code == 503
    assert one.status_code == 503
    assert want.status_code == 503


def test_a_missing_ask_is_404(monkeypatch):
    client, _ = _client(monkeypatch)
    got = client.get("/api/with-you/with_bbbbbbbbbbbb")
    assert got.status_code == 404
    assert "no with-you ask" in got.json()["detail"]
