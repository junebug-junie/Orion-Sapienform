"""The laptop camera's off button: what the page may claim, and when Orion gets the note."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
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
        self.reply_lost = self.drops_switches = False
        self.ahead, self.taken = timedelta(0), {}

    async def rpc_request(self, channel, env, *, reply_channel, timeout_sec, require_listener):
        assert (channel, env.kind, env.reply_to) == (cs.REQUEST_CHANNEL, cs.REQUEST_KIND, reply_channel)
        assert reply_channel == f"{cs.REPLY_PREFIX}:{env.correlation_id}" and require_listener
        req = RetinaCameraSwitchRequestPayload.model_validate(env.payload)
        self.asked.append(req.action)
        if self.away or (self.drops_switches and req.action != "status"):
            raise TimeoutError
        now = datetime.now(timezone.utc) + self.ahead
        out = {"ok": True, "stream_id": req.target_stream_id, "laptop_time": now}
        was = self.paused
        if req.action != "status" and now > req.expires_at:
            out = {**out, "ok": False, "error": "the request arrived too late", "error_code": "expired"}
        elif self.broken and req.action != "status":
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
        if req.action != "status" and out.get("error_code") in (None, "not_confirmed"):
            self.taken[str(env.correlation_id)] = was != self.paused
        if self.reply_lost and req.action != "status":
            raise TimeoutError
        reply = env.derive_child(kind=cs.RESULT_KIND, source=env.source,
                                 payload={**out, "paused": self.paused, "eye_state": self.eye, "taken": self.taken})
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
    monkeypatch.setattr(mod, "_open", [])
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
    assert [r["label"] for r in world.rows] == ["The laptop camera was turned off with Juniper's button in Hub", "The laptop camera was turned on with Juniper's button in Hub"]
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


def _icon(world, paused):
    """She uses the switch on the laptop itself: no note."""
    world.laptop.paused, world.laptop.eye = paused, "paused" if paused else "seeing"


def test_a_press_the_laptop_never_took_is_never_credited(world, monkeypatch):
    world.laptop.drops_switches = True
    world.press("off")
    assert mod._open
    _icon(world, True)
    assert world.look()["note"] is None and not world.rows
    monkeypatch.setattr(mod, "SWITCH_TIMEOUT_SEC", -1)
    world.look()
    assert not mod._open and not world.rows


def test_a_press_while_the_laptop_sleeps_is_not_sent_and_adds_no_note_later(world):
    world.press("off")
    world.laptop.away = True
    world.laptop.asked.clear()
    assert "did not answer" in world.press("off")["error"]
    assert world.laptop.asked == ["status"]
    world.laptop.away = False
    assert (world.look()["state"], len(world.rows)) == ("off", 1)


def test_pressing_again_after_a_lost_answer_keeps_the_note_and_its_time(world):
    world.press("off")
    _icon(world, False)
    world.laptop.reply_lost = True
    world.press("off")
    first = mod._open[0].at
    world.laptop.reply_lost = False
    world.press("off")
    assert [r["verdict"] for r in world.rows] == ["off", "off"] and not mod._open
    assert world.rows[1]["event_id"] == cs.event_id("carbon", "off", first)


def test_an_unsaved_off_note_survives_pressing_on(world):
    world.saves = False
    world.press("off")
    world.saves = True
    assert world.press("on")["note"] == "stored"
    assert [r["verdict"] for r in world.rows] == ["off", "on"] and not mod._open


@pytest.mark.parametrize("minutes", [-10, 10])
def test_a_laptop_clock_that_is_wrong_does_not_break_the_button(world, minutes):
    world.laptop.ahead = timedelta(minutes=minutes)
    assert world.press("off")["note"] == "stored"
    assert world.press("on")["state"] == "on"


def test_a_refused_press_is_not_a_recording_and_leaves_no_note(world, monkeypatch):
    world.press("off")
    monkeypatch.setattr(mod, "SWITCH_TIMEOUT_SEC", -1)
    out = world.press("off")
    assert out["state"] == "off" and "too late" in out["error"] and len(world.rows) == 1 and not mod._open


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
