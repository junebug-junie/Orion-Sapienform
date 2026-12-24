"""A blind laptop camera sends nothing, says why, and is never a dead publisher."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_REPO = ROOT.parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from app import main as retina_main  # noqa: E402
from app.eye_state import brightness, is_covered  # noqa: E402
from app.frame_store import SavedFrame  # noqa: E402
from app.settings import Settings  # noqa: E402
from app.sources import FrameReadResult, WebcamFrameSource  # noqa: E402

BRIGHT = np.full((480, 640, 3), 120, np.uint8)
BLACK = np.full((480, 640, 3), 3, np.uint8)


class _Bus:
    def __init__(self):
        self.sent = []

    async def connect(self): ...
    async def close(self): ...
    async def publish(self, channel, env):
        self.sent.append(channel)


class _Cam:
    def __init__(self, frame):
        self.frame, self.open, self.opens = frame, False, 0

    async def start(self):
        self.open, self.opens = True, self.opens + 1

    async def stop(self):
        self.open = False

    async def read(self):
        if not self.open:
            await self.start()
        if self.frame is None:
            return None
        return FrameReadResult(frame=self.frame, ts=time.time(), width=640, height=480)


def _service(tmp_path, monkeypatch, frame):
    s = Settings(
        _env_file=None, RETINA_SOURCE_TYPE="webcam", RETINA_SOURCE="/dev/video0", RETINA_STREAM_ID="carbon",
        RETINA_FRAME_MODE="percept_store", RETINA_PERCEPT_STORE_URL="http://store", RETINA_FPS=2.0,
        RETINA_PAUSE_FILE=str(tmp_path / "paused"),
    )
    svc = retina_main.RetinaService(settings=s, bus=_Bus())
    svc.source = _Cam(frame)
    monkeypatch.setattr(
        retina_main, "upload_frame",
        lambda frame, **kw: SavedFrame(image_path="", sha256="a" * 64, width=640, height=480, format="jpg"),
    )
    return svc


def test_pause_releases_the_camera_and_resume_brings_it_back(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, BRIGHT)

    async def go():
        assert await svc.capture_once() is True
        assert svc.metrics.eye_state == "seeing"
        (tmp_path / "paused").touch()
        assert await svc.capture_once() is False
        assert svc.source.open is False, "a video call could not open the camera"
        assert await svc.capture_once() is False
        assert svc.source.opens == 1, "a paused camera must not be reopened"
        assert svc.metrics.eye_state == "paused"
        (tmp_path / "paused").unlink()
        assert await svc.capture_once() is True

    asyncio.run(go())
    assert len(svc.bus.sent) == 2


def test_paused_at_boot_never_opens_the_camera(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, BRIGHT)
    (tmp_path / "paused").touch()

    async def go():
        await svc.start()
        await asyncio.sleep(0.05)
        await svc.stop()

    asyncio.run(go())
    assert svc.source.opens == 0


def test_a_clip_request_cannot_open_a_paused_camera(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, BRIGHT)
    (tmp_path / "paused").touch()

    async def go():
        with pytest.raises(retina_main.ClipCaptureError):
            async with svc.pause_device():
                pass

    asyncio.run(go())
    assert svc.source.opens == 0


def test_pausing_during_a_clip_leaves_the_camera_closed(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, BRIGHT)

    async def go():
        async with svc.pause_device():
            (tmp_path / "paused").touch()
        assert svc.source.open is False
        await svc.capture_once()
        await svc.source.start()  # whatever reopens it while paused
        await svc.capture_once()
        assert svc.source.open is False

    asyncio.run(go())


def test_a_camera_in_use_is_not_retried_every_read(monkeypatch):
    class Busy:
        made = 0

        def __init__(self, *_a):
            Busy.made += 1

        def isOpened(self):
            return False

        def set(self, *_a): ...
        def release(self): ...

    monkeypatch.setattr("app.sources.cv2.VideoCapture", Busy)
    src = WebcamFrameSource("0", reconnect_seconds=60)

    async def go():
        for _ in range(5):
            assert await src.read() is None

    asyncio.run(go())
    assert Busy.made == 1


def test_a_black_picture_is_not_published(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, BLACK)
    assert asyncio.run(svc.capture_once()) is False
    assert svc.bus.sent == []
    assert svc.metrics.eye_state == "covered"
    # The level that decided it is readable, so a wrong limit can be measured instead of guessed.
    details = svc.health_envelope(None).payload
    details = details if isinstance(details, dict) else details.model_dump()
    assert details["details"]["eye_brightness"] == 3.0


def test_the_brightness_log_line_keeps_the_dimmest_picture(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, BRIGHT)
    lines: list[str] = []
    monkeypatch.setattr(retina_main.logger, "info", lines.append)
    svc._note_brightness(90.0, covered=False)
    svc._note_brightness(20.0, covered=False)
    svc._note_brightness(3.0, covered=True)  # shutter closed for a moment
    svc._note_brightness(14.5, covered=True)
    svc._set_eye_state("covered")
    svc._set_eye_state("covered")
    svc._set_eye_state("seeing")
    lines[:] = [x for x in lines if "eye_brightness" in x]
    assert len(lines) == 1, "one line per 10 minutes, not one per picture"
    svc._brightness_logged_at -= 601
    svc._note_brightness(70.0, covered=False)
    line = lines[-1]
    assert "now=70.0 dimmest_sent=20.0 held_back=2 held_back_brightness=3.0-14.5 state_changes=2 covered_at=16" in line
    svc._brightness_logged_at -= 601
    svc._note_brightness(70.0, covered=False)
    assert "held_back=0 held_back_brightness=none state_changes=0" in lines[-1], "each line covers its own 10 minutes"


def test_a_missing_or_busy_camera_says_no_frame_and_goes_degraded(tmp_path, monkeypatch):
    svc = _service(tmp_path, monkeypatch, None)
    assert asyncio.run(svc.capture_once()) is False
    details = svc.health_envelope(None).payload
    details = details if isinstance(details, dict) else details.model_dump()
    assert details["details"]["eye_state"] == "no_frame"
    assert details["status"] == "degraded"


@pytest.mark.parametrize("paused", [True, False])
def test_hours_blind_on_purpose_is_not_a_dead_publisher(tmp_path, monkeypatch, paused):
    svc = _service(tmp_path, monkeypatch, BLACK)
    if paused:
        (tmp_path / "paused").touch()
    asyncio.run(svc.capture_once())
    later = time.time() + 4 * 3600
    assert svc.publish_stall(later) is None
    assert svc.publisher_dead(later) is None


def test_a_face_lit_by_the_screen_in_a_dark_room_is_seen():
    frame = np.full((480, 640, 3), 4, np.uint8)
    frame[150:330, 240:400] = 70  # ~9% of the picture
    assert frame.mean() < 16
    assert is_covered(brightness(frame), max_brightness=16) is False
    assert is_covered(brightness(BLACK), max_brightness=16) is True
    assert is_covered(brightness(BLACK), max_brightness=0) is False


def test_webcam_read_drops_the_queued_frame():
    class Cap:
        def __init__(self):
            self.n = 0

        def isOpened(self):
            return True

        def grab(self):
            self.n += 1
            return True

        def read(self):
            self.n += 1
            return True, np.full((4, 4, 3), self.n, np.uint8)

        def release(self): ...

    src = WebcamFrameSource("0")
    src._cap = Cap()
    got = asyncio.run(src.read())
    assert got.frame[0, 0, 0] == 2


def test_the_switch_flips_and_compose_watches_the_same_file(tmp_path):
    script = _REPO / "scripts" / "laptop_camera_switch.sh"
    env = {**os.environ, "ORION_CAMERA_SWITCH_DIR": str(tmp_path), "XDG_DATA_HOME": str(tmp_path / "x"),
           "DBUS_SESSION_BUS_ADDRESS": "unix:path=/nonexistent"}
    state = {"eye": "paused"}

    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"details": {"eye_state": state["eye"]}}).encode())

        def log_message(self, *_a): ...

    server = HTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env |= {"ORION_CAMERA_HEALTH_URL": f"http://127.0.0.1:{server.server_port}/health", "ORION_CAMERA_SWITCH_TRIES": "2"}

    def flip():
        return subprocess.run([str(script)], env=env, capture_output=True, text=True)

    got = flip()
    assert got.returncode == 0 and "is OFF" in got.stdout and (tmp_path / "paused").exists()
    got = flip()
    assert got.returncode == 0 and "is ON" in got.stdout and not (tmp_path / "paused").exists()
    # A camera program that ignores the switch, or is not answering, never reads as OFF.
    state["eye"] = "seeing"
    got = flip()
    assert got.returncode == 1 and "NOT CONFIRMED" in got.stdout and "is OFF" not in got.stdout
    server.shutdown()
    server.server_close()
    flip()
    got = flip()
    assert got.returncode == 1 and "NOT CONFIRMED" in got.stdout
    svc = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["orion-vision-retina"]
    path = next(e.split("=", 1)[1] for e in svc["environment"] if e.startswith("RETINA_PAUSE_FILE="))
    assert Path(path).name == "paused"
    assert any(v.endswith(f":{Path(path).parent}") for v in svc["volumes"]), "writable: Hub's button makes the file too"
