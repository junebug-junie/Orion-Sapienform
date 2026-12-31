"""Body car camera ring + local witness endpoints (body car Phase 3 spec §3.1,
§3.3; issue #4746 option A). Fake frames, fake clock, no camera, no network."""

from __future__ import annotations

import hashlib
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import body_ring
from app.body_ring import BodyRingService, FrameRing, RingCapture, create_app

TEST_THRESHOLD = 0.3  # test calibration only; live threshold waits on issue #4744


def _scene(seed: int = 1, h: int = 540, w: int = 700) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.normal(size=(h, w)))
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    f *= 1.0 / (1.0 + (np.hypot(kx, ky) / 0.02) ** 2)
    s = np.real(np.fft.ifft2(f))
    s = (s - s.min()) / (s.max() - s.min())
    return (20.0 + 120.0 * s).astype(np.uint8)


BIG = _scene()
STILL = np.dstack([BIG[30:510, 30:670]] * 3)         # 640x480 BGR
MOVED = np.dstack([BIG[30:510, 46:686]] * 3)         # view shifted 16 px (4 px at 160x120)


class FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


def _service(frames, now, *, threshold=None, enabled=True, clock=None):
    clock = clock or FakeClock(now)
    ring = FrameRing(seconds=3.0, fps=5.0)
    for ts, img in frames:
        ring.push(ts, img)
    return BodyRingService(enabled=enabled, ring=ring, strength_threshold=threshold,
                           clock=clock, sleep=clock.sleep), clock


def _drive_frames(after_img):
    # 5 fps: before the drive (still), after it (after_img). applied 1000.0, ended 1000.5.
    return ([(999.0 + 0.2 * i, STILL) for i in range(5)]
            + [(1000.0 + 0.2 * i, after_img) for i in range(1, 7)])


def _zero_skew_sibling(svc, now):
    """Supply the witness a clock-offset estimate without changing its window: a pin
    from another action at this instant measures offset 0.0 (one fake clock). The
    ring-path witness refuses a would-be verdict when nothing brackets the drive
    (missing=no_estimate, see test_body_ring_clock_skew.py); these Phase 3 tests are
    about pair selection and the verdict itself, so they carry an estimate the way
    every real witness does — its own or a sibling's."""
    assert svc.pin("clock-sibling", now, "rc")["pinned"] is True


# --------------------------------------------------------------------- ring
def test_ring_keeps_only_the_last_seconds():
    ring = FrameRing(seconds=3.0, fps=5.0)
    for i in range(40):
        ring.push(100.0 + 0.2 * i, STILL)
    snap = ring.snapshot()
    assert snap[-1].ts - snap[0].ts <= 3.0 and len(ring) <= 16


def test_ring_capture_step_pushes_and_survives_a_dead_camera():
    class Cam:
        def __init__(self, ok=True):
            self.ok = ok

        def isOpened(self):
            return True

        def read(self):
            return (True, STILL) if self.ok else (False, None)

        def release(self):
            pass

    ring = FrameRing()
    cap = RingCapture(ring, lambda: Cam(), clock=lambda: 5.0)
    assert cap.step() and len(ring) == 1
    dead = RingCapture(FrameRing(), lambda: Cam(ok=False))
    assert dead.step() is False and "no frame" in dead.last_error

    def no_camera():
        raise OSError("/dev/video0 missing")

    gone = RingCapture(FrameRing(), no_camera)
    assert gone.step() is False and "missing" in gone.last_error


# ------------------------------------------------------------------ witness
def test_witness_picks_before_and_after_and_is_uncalibrated_without_threshold():
    svc, _ = _service(_drive_frames(MOVED), now=1001.4)
    _zero_skew_sibling(svc, 1001.4)
    answer, frames = svc.witness("a-1", applied_at=1000.0, ended_at=1000.5)
    assert answer["witness_reason"] == "uncalibrated" and answer["motion_observed"] is None
    assert answer["before_ts"] == pytest.approx(999.8)          # newest < applied_at
    assert answer["after_ts"] == pytest.approx(1000.8)          # first >= ended_at + 0.3
    assert abs(answer["peak_dx"]) == 4 and answer["peak_dy"] == 0
    assert [f.selection for f in frames] == ["drive_window", "drive_window"]
    assert {f.action_id for f in frames} == {"a-1"}
    assert answer["before_sha256"] == hashlib.sha256(frames[0].jpeg).hexdigest()


def test_witness_with_threshold_reads_moved_and_not_moved():
    svc, _ = _service(_drive_frames(MOVED), now=1001.4, threshold=TEST_THRESHOLD)
    _zero_skew_sibling(svc, 1001.4)
    moved, _ = svc.witness("a-1", 1000.0, 1000.5)
    assert moved["witness_reason"] == "witnessed" and moved["motion_observed"] is True
    svc, _ = _service(_drive_frames(STILL), now=1001.4, threshold=TEST_THRESHOLD)
    _zero_skew_sibling(svc, 1001.4)
    still, _ = svc.witness("a-2", 1000.0, 1000.5)
    assert still["witness_reason"] == "witnessed" and still["motion_observed"] is False


def test_weak_pair_answers_no_verdict():
    rng = np.random.default_rng(5)
    noise = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    svc, _ = _service(_drive_frames(noise), now=1001.4, threshold=0.99)
    _zero_skew_sibling(svc, 1001.4)
    answer, _ = svc.witness("a-1", 1000.0, 1000.5)
    assert answer["witness_reason"] == "weak_pair" and answer["motion_observed"] is None


def test_after_frame_missing_waits_at_most_a_second_then_late_pair():
    frames = [(999.0 + 0.2 * i, STILL) for i in range(5)] + [(1000.2, STILL)]
    svc, clock = _service(frames, now=1000.6)
    answer, out = svc.witness("a-1", 1000.0, 1000.5)
    assert answer == {"witness_reason": "late_pair", "motion_observed": None, "missing": "after"}
    assert out == []
    assert clock.t <= 1000.6 + body_ring.MAX_REQUEST_WAIT_S + 0.06


def test_ring_gap_before_applied_at_is_late_pair():
    frames = [(998.0, STILL)] + [(1000.0 + 0.2 * i, STILL) for i in range(1, 7)]
    svc, _ = _service(frames, now=1001.4)
    answer, _ = svc.witness("a-1", 1000.0, 1000.5)
    assert answer["witness_reason"] == "late_pair" and answer["missing"] == "before"
    assert answer["motion_observed"] is None


def test_empty_or_stale_ring_is_device_down():
    svc, _ = _service([], now=1000.0)
    assert svc.witness("a", 999.0, 999.5)[0]["witness_reason"] == "device_down"
    svc, _ = _service([(990.0, STILL)], now=1000.0)
    answer, _ = svc.witness("a", 999.0, 999.5)
    assert answer["witness_reason"] == "device_down" and answer["motion_observed"] is None


def test_camera_off_by_policy():
    svc, _ = _service([(999.9, STILL)], now=1000.0, enabled=False)
    assert svc.witness("a", 999.0, 999.5)[0]["witness_reason"] == "policy_off"
    h = svc.health()
    assert h["enabled"] is False and h["ring_last_frame_age_s"] is None
    assert svc.look() is None


def test_health_reports_ring_age_frames_fps():
    svc, _ = _service([(999.6, STILL), (999.8, STILL)], now=1000.0)
    h = svc.health()
    assert h["enabled"] is True and h["ring_frames"] == 2 and h["fps"] == 5.0
    assert h["ring_last_frame_age_s"] == pytest.approx(0.2)


# ---------------------------------------------------------------- endpoints
class Sink:
    def __init__(self, fail_upload=False):
        self.uploaded: list[bytes] = []
        self.announced = []
        self.fail_upload = fail_upload

    def upload(self, data: bytes) -> str:
        if self.fail_upload:
            raise body_ring.PerceptUploadError("store down")
        self.uploaded.append(data)
        return hashlib.sha256(data).hexdigest()

    async def announce(self, ptr) -> None:
        self.announced.append(ptr)


def _wait(pred, s=3.0):
    end = time.monotonic() + s
    while time.monotonic() < end and not pred():
        time.sleep(0.02)
    return pred()


def test_endpoints_witness_uploads_and_announces_after_answering():
    svc, _ = _service(_drive_frames(MOVED), now=1001.4)
    _zero_skew_sibling(svc, 1001.4)   # the witness needs an estimate to reach a verdict
    sink = Sink()
    with TestClient(create_app(svc, upload=sink.upload, announce=sink.announce)) as c:
        h = c.get("/health").json()
        assert h["enabled"] is True and h["ring_frames"] > 0
        r = c.post("/witness", json={"action_id": "a-1", "applied_at": 1000.0, "ended_at": 1000.5}).json()
        assert r["witness_reason"] == "uncalibrated" and r["upload"] == "queued"
        assert _wait(lambda: len(sink.announced) == 2)
    ptrs = sink.announced
    assert {p.selection for p in ptrs} == {"drive_window"} and {p.action_id for p in ptrs} == {"a-1"}
    assert {p.stream_id for p in ptrs} == {"orion-body"}
    assert [p.sha256 for p in ptrs] == [r["before_sha256"], r["after_sha256"]]


def test_witness_bad_body_is_400_and_late_pair_uploads_nothing():
    svc, _ = _service([], now=1000.0)
    sink = Sink()
    with TestClient(create_app(svc, upload=sink.upload, announce=sink.announce)) as c:
        assert c.post("/witness", json={"action_id": "x"}).status_code == 400
        assert c.post("/witness", json={"action_id": "x", "applied_at": 1, "ended_at": 2}).json()[
            "witness_reason"] == "device_down"
    assert sink.uploaded == [] and sink.announced == []


def test_look_uploads_newest_frame_as_inspect_look():
    svc, _ = _service([(999.6, STILL), (999.8, MOVED)], now=1000.0)
    sink = Sink()
    with TestClient(create_app(svc, upload=sink.upload, announce=sink.announce)) as c:
        r = c.post("/look")
        assert r.status_code == 200
        ptr = r.json()
    assert ptr["selection"] == "inspect_look" and ptr["frame_ts"] == pytest.approx(999.8)
    assert len(sink.announced) == 1


def test_look_refused_when_off_and_when_upload_fails():
    svc, _ = _service([(999.8, STILL)], now=1000.0, enabled=False)
    with TestClient(create_app(svc, upload=Sink().upload, announce=Sink().announce)) as c:
        assert c.post("/look").status_code == 409
    svc, _ = _service([(999.8, STILL)], now=1000.0)
    sink = Sink(fail_upload=True)
    with TestClient(create_app(svc, upload=sink.upload, announce=sink.announce)) as c:
        assert c.post("/look").status_code == 502
    assert sink.announced == []  # a pointer to nothing is never announced


def test_importing_the_module_opens_no_camera():
    # app is built lazily by "uvicorn app.body_ring:app" only.
    assert "app" not in vars(body_ring)


def test_settings_threshold_blank_is_uncalibrated(monkeypatch):
    from app.settings import Settings

    monkeypatch.setenv("ORION_BODY_WITNESS_MIN_STRENGTH", "")
    assert Settings().ORION_BODY_WITNESS_MIN_STRENGTH is None
    monkeypatch.setenv("ORION_BODY_WITNESS_MIN_STRENGTH", "0.42")
    assert Settings().ORION_BODY_WITNESS_MIN_STRENGTH == 0.42


def _body_env(monkeypatch, **kw):
    env = {"RETINA_BODY_RING": "1", "ORION_BODY_RETINA_HOST": "hermes", "RETINA_FRAME_MODE": "percept_store",
           "RETINA_PERCEPT_STORE_URL": "http://percept.invalid/percepts", "ORION_BODY_CAMERA_ENABLED": "0"}
    env.update(kw)
    monkeypatch.delenv("ORION_NODE_NAME", raising=False)
    monkeypatch.delenv("NODE_NAME", raising=False)
    for k, v in env.items():
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)


def test_build_refuses_without_ring_key(monkeypatch):
    _body_env(monkeypatch, RETINA_BODY_RING=None, ORION_NODE_NAME="hermes")
    with pytest.raises(SystemExit, match="RETINA_BODY_RING"):
        body_ring.build_from_env()


@pytest.mark.parametrize("node", [{"ORION_NODE_NAME": "athena"}, {"NODE_NAME": "circe"}, {}])
def test_build_refuses_off_hermes_or_with_no_node_name(monkeypatch, node):
    _body_env(monkeypatch, **node)
    with pytest.raises(SystemExit, match="runs on"):
        body_ring.build_from_env()


@pytest.mark.parametrize("node", [{"ORION_NODE_NAME": "hermes"}, {"NODE_NAME": "Hermes.local"}])
def test_build_allowed_on_hermes_by_node_name_not_container_hostname(monkeypatch, node):
    # The container's own host name is random; the guard reads the node name compose passes.
    monkeypatch.setattr(body_ring.os, "uname", lambda: type("U", (), {"nodename": "3f2a9c1b7d4e"})())
    _body_env(monkeypatch, **node)
    app = body_ring.build_from_env()  # camera off: lifespan not run, nothing opened
    assert app.state.service.enabled is False


def test_compose_passes_the_node_name_to_the_body_retina():
    import pathlib

    import yaml

    doc = yaml.safe_load((pathlib.Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text())
    env = doc["services"]["orion-body-retina"]["environment"]
    assert "ORION_NODE_NAME=${ORION_NODE_NAME:-${NODE_NAME:-}}" in env
