"""POST /api/body/place: Orion forgets a place of their car (docs/superpowers/specs/2026-12-29-body-house-map-design.md, part 8)."""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orion.hub import live_turns
from scripts import body_roam_routes as mod

ASK = {"turn_id": "turn-1", "op": "forget", "target_id": "place-aa"}
DO = {**ASK, "code": "c0de42"}


def caller(app, ip):
    async def from_ip(scope, receive, send):
        await app({**scope, "client": (ip, 5000)} if scope["type"] == "http" else scope, receive, send)

    return TestClient(from_ip)


class Cortex:
    def __init__(self):
        self.asked, self.error, self.result = [], None, {"status": "preview", "sent": True, "lines": ["x"]}

    async def chat(self, request, correlation_id=None, *, rpc_timeout_sec=None):
        self.asked.append((request, rpc_timeout_sec))
        if self.error:
            raise self.error
        step = SimpleNamespace(order=0, result={request.verb: {"metadata": {"skill_result": self.result}}})
        return SimpleNamespace(cortex_result=SimpleNamespace(steps=[step] if self.result else []))


@pytest.fixture
def hub(monkeypatch):
    live_turns._reset_for_tests()
    cortex = Cortex()
    monkeypatch.setattr(mod, "_cortex_client", lambda: cortex)
    app = FastAPI()
    app.include_router(mod.router)
    inside = caller(app, "172.18.0.9")
    yield SimpleNamespace(ask=lambda body: inside.post("/api/body/place", json=body).json(), cortex=cortex, inside=inside,
                          outside=caller(app, "192.168.1.20"))
    live_turns._reset_for_tests()


def chat_turn(**over):
    return live_turns.opened("turn-1", **{"browser_turn_outside_docker": True, "origin": "juniper", **over})


def test_a_running_turn_reaches_the_verb_with_its_own_mark(hub):
    with chat_turn():
        got = hub.ask(DO)
    with chat_turn(browser_turn_outside_docker=False, origin="orion"):
        hub.ask(ASK)
    (first, wait), (second, _) = hub.cortex.asked
    assert first.verb == "skills.body.place.v1" and wait == mod.PLACE_RPC_TIMEOUT_SEC
    assert first.metadata["skill_args"] == {"op": "forget", "target_id": "place-aa", "code": "c0de42"}
    assert second.metadata["skill_args"] == {"op": "forget", "target_id": "place-aa"}
    assert [r.metadata["utterance_origin"] for r in (first, second)] == ["juniper", "orion"]
    assert got["status"] == "preview" and got["lines"] == ["x"] and got["place_corr"]


def test_no_other_caller_or_turn_can_ask(hub):
    assert hub.ask(ASK)["why_code"] == "not_live"
    with chat_turn():
        assert hub.outside.post("/api/body/place", json=ASK).json()["why_code"] == "caller"
        assert hub.inside.post("/api/body/place", json={**ASK, "chooser": "juniper"}).status_code == 422
        assert hub.inside.post("/api/body/place", json={**ASK, "op": "delete"}).status_code == 422
    with chat_turn(browser_turn_outside_docker=False, origin="background"):
        assert hub.ask(ASK)["why_code"] == "not_orions_turn"
    assert hub.cortex.asked == []


def test_words_said_at_the_car_can_not_delete(hub):
    with chat_turn(browser_turn_outside_docker=False, at_the_car=True):
        assert hub.ask(DO)["why_code"] == "said_at_the_car"
    assert hub.cortex.asked == []


@pytest.mark.parametrize("broken", [asyncio.TimeoutError(), RuntimeError("x"), None])
def test_a_lost_answer_is_unknown_only_when_a_code_was_sent(hub, broken):
    hub.cortex.error, hub.cortex.result = broken, None
    with chat_turn():
        first, second = hub.ask(ASK), hub.ask(DO)
    assert first["status"] == "no_answer" and "changes nothing" in first["detail"]
    assert second["status"] == "outcome_unknown" and "may or may not have happened" in second["detail"]


def test_a_hub_without_the_verb_sends_nothing(hub, monkeypatch):
    assert mod._verb_in_this_build(mod.PLACE_VERB) is True, "the verb's file ships in this build"
    monkeypatch.setattr(mod, "_verb_in_this_build", lambda verb: False)
    with chat_turn():
        assert hub.ask(DO)["why_code"] == "verb_not_deployed"
    assert hub.cortex.asked == []


def test_the_log_names_no_place_and_no_code(hub, caplog):
    with caplog.at_level(logging.INFO), chat_turn():
        hub.ask(DO)
    assert "body_place_done" in caplog.text and "place-aa" not in caplog.text and "c0de42" not in caplog.text
