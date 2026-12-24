"""The laptop camera's off button: what the page may claim, and when Orion gets the note."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orion.core.bus.codec import OrionCodec
from orion.schemas.vision import RetinaCameraSwitchRequestPayload
from orion.situational import context as situation
from orion.temporal_self.sources import ADAPTERS
from orion.vision import camera_switch as cs
from scripts import camera_switch_routes as mod
from scripts import chore_events

PAGE = {"X-Requested-With": "orion-hub"}
URL = "/api/vision/camera-switch"


class Laptop:
    """Answers over a fake bus like services/orion-vision-retina switch_camera."""

    enabled = True

    def __init__(self):
        self.codec, self.asked = OrionCodec(), []
        self.paused, self.eye, self.away, self.busy_for, self.broken = False, "seeing", False, 0, False
        self.reply_lost = False

    async def rpc_request(self, channel, env, *, reply_channel, timeout_sec, require_listener):
        assert (channel, env.kind, env.reply_to) == (cs.REQUEST_CHANNEL, cs.REQUEST_KIND, reply_channel)
        assert reply_channel == f"{cs.REPLY_PREFIX}:{env.correlation_id}" and require_listener
        req = RetinaCameraSwitchRequestPayload.model_validate(env.payload)
        self.asked.append(req.action)
        if self.away:
            raise TimeoutError
        out = {"ok": True, "stream_id": req.target_stream_id, "was_paused": self.paused}
        if self.broken and req.action != "status":
            out = {**out, "ok": False, "error": "read-only", "error_code": "switch_not_writable"}
        elif req.action == "off":
            self.paused = True
            if self.busy_for:
                self.eye = "seeing"
                out = {**out, "ok": False, "error": "a recording", "error_code": "not_confirmed"}
            else:
                self.eye = "paused"
        elif req.action == "on":
            self.paused = False  # the real one keeps its last eye_state until a capture tick
        elif self.paused and self.busy_for:
            self.busy_for -= 1
            self.eye = self.eye if self.busy_for else "paused"
        if self.reply_lost:
            raise TimeoutError
        reply = env.derive_child(kind=cs.RESULT_KIND, source=env.source,
                                 payload={**out, "paused": self.paused, "eye_state": self.eye})
        return {"data": self.codec.encode(reply)}


@pytest.fixture
def world(monkeypatch):
    w = SimpleNamespace(laptop=Laptop(), rows=[], saves=True)

    def write(**kw):
        return chore_events.write_camera_switch_event(**kw, writer=lambda body: w.saves and (w.rows.append(body) or True))

    monkeypatch.setattr(mod, "_bus", lambda: w.laptop)
    monkeypatch.setattr(mod, "_last_noted", lambda: w.rows[-1]["verdict"] if w.rows else None)
    monkeypatch.setattr(mod, "write_camera_switch_event", write)
    monkeypatch.setattr(mod, "CLOSING_PAUSE_SEC", 0)
    monkeypatch.setattr(mod, "_open_press", None)
    monkeypatch.setattr(mod, "_one_at_a_time", asyncio.Lock())
    app = FastAPI()
    app.include_router(mod.router)

    def client(ip):
        async def from_ip(scope, receive, send):
            await app({**scope, "client": (ip, 5000)} if scope["type"] == "http" else scope, receive, send)
        return TestClient(from_ip)

    w.client = client
    w.press = lambda action: client("192.168.1.20").post(URL, json={"action": action}, headers=PAGE).json()
    w.look = lambda: client("192.168.1.20").get(URL).json()
    return w


def test_off_then_on_leaves_orion_two_notes_the_chronicle_can_read(world):
    assert world.look()["state"] == "on"
    situation._SITUATION_CACHE["x"] = "a brief built before the button"
    out = world.press("off")
    assert (out["state"], out["note"], out["error"]) == ("off", "stored", None)
    assert not situation._SITUATION_CACHE
    assert world.press("on")["state"] == "on"
    assert [r["label"] for r in world.rows] == ["Juniper turned the laptop camera off", "Juniper turned the laptop camera on"]
    for row in world.rows:
        read = ADAPTERS[cs.KIND]({**row, "payload_json": row["payload"]})
        assert (read.event_id, read.source_ref, read.day_id, read.label) == (
            row["event_id"], row["source_ref"], row["day_id"], row["label"])


def test_a_second_off_adds_no_second_note_but_a_real_one_after_the_laptop_icon_does(world):
    world.press("off")
    assert world.press("off")["note"] == "unchanged" and len(world.rows) == 1
    world.laptop.paused, world.laptop.eye = False, "seeing"  # she used the icon on the laptop: no note
    assert world.press("off")["note"] == "stored"
    assert len(world.rows) == 2


def test_no_answer_never_reads_as_off_and_leaves_no_note(world):
    world.laptop.away = True
    out = world.press("off")
    assert (out["state"], out["note"]) == ("unknown", None) and "may still be on" in out["error"]
    assert world.look()["state"] == "unknown" and not world.rows


def test_a_lost_answer_still_gets_its_note_once_the_laptop_confirms(world):
    world.laptop.reply_lost = True
    assert world.press("off")["state"] == "unknown"
    world.laptop.reply_lost = False
    out = world.look()
    assert (out["state"], out["note"], len(world.rows)) == ("off", "stored", 1)
    assert world.look()["note"] is None and len(world.rows) == 1


def test_a_press_the_laptop_never_took_is_forgotten(world, monkeypatch):
    world.laptop.away = True
    world.press("off")
    world.laptop.away = False
    assert world.look()["state"] == "on" and mod._open_press
    monkeypatch.setattr(mod, "SWITCH_TIMEOUT_SEC", -1)
    world.look()
    world.laptop.paused, world.laptop.eye = True, "paused"  # later, with the icon on the laptop
    assert world.look()["note"] is None and not world.rows


def test_a_short_recording_is_waited_for_and_a_long_one_is_not_called_off(world):
    world.laptop.busy_for = 3
    assert world.press("off")["note"] == "stored"
    world.press("on")
    world.laptop.busy_for = 99
    out = world.press("off")
    assert (out["state"], out["note"]) == ("closing", None) and "still holds the camera" in out["error"]
    assert len(world.rows) == 2
    world.laptop.busy_for = 0
    world.laptop.eye = "paused"
    assert world.look()["note"] == "stored" and [r["verdict"] for r in world.rows] == ["off", "on", "off"]


def test_a_laptop_that_cannot_write_its_switch_says_so(world):
    world.laptop.broken = True
    out = world.press("off")
    assert out["state"] == "on" and "read-only" in out["error"] and not world.rows


def test_a_note_that_did_not_save_is_said_and_can_be_saved_again(world):
    world.saves = False
    out = world.press("off")
    assert (out["state"], out["note"]) == ("off", "failed") and "was not saved" in out["error"]
    assert world.look()["note"] == "failed"
    world.saves = True
    assert world.look()["note"] == "stored" and len(world.rows) == 1


def test_only_her_page_can_press_it(world):
    body = {"json": {"action": "on"}}
    assert world.client("172.18.0.5").post(URL, headers=PAGE, **body).status_code == 403
    assert world.client("192.168.1.20").post(URL, **body).status_code == 403
    assert world.client("192.168.1.20").post(URL, json={"action": "status"}, headers=PAGE).status_code == 422
    assert not world.laptop.asked


def test_hub_serves_it():
    main = Path(mod.__file__).with_name("main.py").read_text(encoding="utf-8")
    assert "app.include_router(camera_switch_router)" in main
