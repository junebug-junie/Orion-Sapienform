"""Body car camera ring (body car Phase 3 spec §3.1, §3.3; issue #4746 option A).

Stream orion-body on Hermes. Used only by the compose service
orion-body-retina (entry point app.body_ring:app, RETINA_BODY_RING=1). The
walkway / office / doorbell / carbon streams run app.main and never import
this module.

What happens, in order:
1. A capture thread keeps the C920 open (640x480 MJPEG) and puts ~5 frames a
   second into an in-memory ring of the last 3 s. Ring frames are decoded
   numpy arrays in RAM. They are never written to disk, never uploaded and
   never announced. No idle frame leaves this process (Juniper's D2).
2. GET /health reports the ring (enabled, newest frame age, frame count,
   fps). The body runtime reads it for the state "camera" leaf.
3. POST /witness, called by the body runtime after a drive's terminal
   outcome: pick the before frame (newest ring frame older than applied_at)
   and the after frame (first ring frame at or after ended_at + 300 ms,
   waiting up to 1 s). Run the motion witness on the pair, answer at once,
   then upload both to percept-store and announce them on
   orion:vision:frames tagged selection=drive_window + action_id. The sha256
   in the answer is computed here from the same JPEG bytes the upload sends
   (the store is content-addressed), so the answer never waits on Tailscale.
4. POST /look: upload + announce the newest ring frame, selection=inspect_look.

ORION_BODY_CAMERA_ENABLED=0 keeps the camera closed: /health says
enabled=false, /witness answers policy_off, /look answers 409.

The HTTP surface publishes no port: it is reachable only on the orion-body-net
bridge network on Hermes, shared with orion-body-runtime.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from loguru import logger

from orion.schemas.vision import VisionFramePointerPayload

from .envelopes import make_frame_pointer_envelope
from .frame_store import PerceptUploadError, upload_bytes
from .motion_witness import witness_pair

# Spec §3.3 timing.
AFTER_DELAY_S = 0.3        # after frame: first ring frame >= ended_at + 300 ms
AFTER_WAIT_S = 1.0         # ... waiting up to 1 s for it
MAX_REQUEST_WAIT_S = 1.5   # hard cap from request arrival (runtime timeout is 2 s)
MAX_BEFORE_GAP_S = 1.0     # before frame older than applied_at by more = ring gap
# A ring whose newest frame is older than this is a down camera, not a pair.
DEVICE_DOWN_AGE_S = 2.0


@dataclass(frozen=True)
class RingFrame:
    ts: float          # wall clock (Pi), seconds; same clock as the runtime's applied_at
    frame: np.ndarray  # decoded BGR, in RAM only


class FrameRing:
    """Thread-safe ring holding the last few seconds of frames."""

    def __init__(self, seconds: float = 3.0, fps: float = 5.0) -> None:
        self.seconds = float(seconds)
        self.fps = float(fps)
        self._frames: deque[RingFrame] = deque(maxlen=max(2, int(round(seconds * fps)) + 1))
        self._lock = threading.Lock()

    def push(self, ts: float, frame: np.ndarray) -> None:
        with self._lock:
            self._frames.append(RingFrame(ts=float(ts), frame=frame))
            while self._frames and ts - self._frames[0].ts > self.seconds:
                self._frames.popleft()

    def snapshot(self) -> list[RingFrame]:
        with self._lock:
            return list(self._frames)

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)

    def newest(self) -> Optional[RingFrame]:
        with self._lock:
            return self._frames[-1] if self._frames else None

    def newest_before(self, t: float) -> Optional[RingFrame]:
        for f in reversed(self.snapshot()):
            if f.ts < t:
                return f
        return None

    def first_at_or_after(self, t: float) -> Optional[RingFrame]:
        for f in self.snapshot():
            if f.ts >= t:
                return f
        return None


def open_c920(device: str, width: int, height: int, fps: float) -> cv2.VideoCapture:
    """Open the webcam as 640x480 MJPEG at the ring rate, one-frame buffer."""
    src: str | int = int(device) if device.isdigit() else device
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if isinstance(src, str) else cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    cap.set(cv2.CAP_PROP_FPS, float(fps))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
    return cap


class RingCapture:
    """Capture thread: camera -> ring. Never crashes; a lost camera reopens."""

    def __init__(
        self,
        ring: FrameRing,
        opener: Callable[[], Any],
        *,
        fps: float = 5.0,
        reconnect_s: float = 5.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.ring = ring
        self.opener = opener
        self.period = 1.0 / max(float(fps), 0.1)
        self.reconnect_s = float(reconnect_s)
        self.clock = clock
        self.last_error: Optional[str] = None
        self.frames_total = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Any = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="body-ring", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._release()

    def _release(self) -> None:
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass

    def step(self) -> bool:
        """One grab. True when a frame went into the ring."""
        if self._cap is None:
            try:
                self._cap = self.opener()
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"open failed: {exc}"
                self._cap = None
                return False
            if self._cap is None or not self._cap.isOpened():
                self.last_error = "camera did not open"
                self._release()
                return False
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self.last_error = "camera read returned no frame"
            self._release()
            return False
        self.ring.push(self.clock(), frame)
        self.frames_total += 1
        self.last_error = None
        return True

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                ok = self.step()
            except Exception as exc:  # noqa: BLE001 - the ring thread must not die
                self.last_error = f"capture error: {exc!r}"
                self._release()
                ok = False
            if not ok:
                self._stop.wait(self.reconnect_s)
                continue
            self._stop.wait(max(0.0, self.period - (time.monotonic() - started)))


def encode_jpeg(frame: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise PerceptUploadError("cv2.imencode failed")
    return buf.tobytes()


@dataclass
class SelectedFrame:
    """A ring frame chosen by a drive or a look, ready to leave the Pi."""

    frame: RingFrame
    jpeg: bytes
    sha256: str
    selection: str
    action_id: Optional[str]

    def pointer(self, camera_id: str, stream_id: str) -> VisionFramePointerPayload:
        h, w = self.frame.frame.shape[:2]
        return VisionFramePointerPayload(
            sha256=self.sha256, camera_id=camera_id, stream_id=stream_id,
            frame_ts=self.frame.ts, width=w, height=h, format="jpg",
            selection=self.selection, action_id=self.action_id,
        )


class BodyRingService:
    """Ring + witness logic. No FastAPI, no camera, no bus: those are injected."""

    def __init__(
        self,
        *,
        enabled: bool,
        ring: FrameRing,
        camera_id: str = "hermes-c920",
        stream_id: str = "orion-body",
        jpeg_quality: int = 90,
        strength_threshold: Optional[float] = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        capture: Optional[RingCapture] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.ring = ring
        self.camera_id = camera_id
        self.stream_id = stream_id
        self.jpeg_quality = jpeg_quality
        self.strength_threshold = strength_threshold
        self.clock = clock
        self.sleep = sleep
        self.capture = capture
        self.witness_calls = 0

    def health(self) -> dict[str, Any]:
        newest = self.ring.newest() if self.enabled else None
        age = None if newest is None else round(max(0.0, self.clock() - newest.ts), 3)
        return {
            "enabled": self.enabled,
            "stream_id": self.stream_id,
            "camera_id": self.camera_id,
            "ring_last_frame_age_s": age,
            "ring_frames": len(self.ring) if self.enabled else 0,
            "fps": self.ring.fps,
            "ring_seconds": self.ring.seconds,
            "last_error": self.capture.last_error if self.capture else None,
            "witness_threshold": self.strength_threshold,
        }

    def _select(self, rf: RingFrame, selection: str, action_id: Optional[str]) -> SelectedFrame:
        jpeg = encode_jpeg(rf.frame, self.jpeg_quality)
        return SelectedFrame(rf, jpeg, hashlib.sha256(jpeg).hexdigest(), selection, action_id)

    def witness(self, action_id: str, applied_at: float, ended_at: float) -> tuple[dict[str, Any], list[SelectedFrame]]:
        """(answer, frames to upload). A missing or doubtful pair is a reason
        with motion_observed null, never false."""
        self.witness_calls += 1
        if not self.enabled:
            return {"witness_reason": "policy_off", "motion_observed": None}, []
        arrived = self.clock()
        newest = self.ring.newest()
        if newest is None or arrived - newest.ts > DEVICE_DOWN_AGE_S:
            age = None if newest is None else round(arrived - newest.ts, 3)
            return {"witness_reason": "device_down", "motion_observed": None, "ring_last_frame_age_s": age}, []
        # Pick before first: the ring is only 3 s deep, and waiting for the
        # after frame could push it out.
        before = self.ring.newest_before(applied_at)
        if before is None or applied_at - before.ts > MAX_BEFORE_GAP_S:
            return {"witness_reason": "late_pair", "motion_observed": None, "missing": "before",
                    "before_gap_s": None if before is None else round(applied_at - before.ts, 3)}, []
        due = ended_at + AFTER_DELAY_S
        deadline = min(due + AFTER_WAIT_S, arrived + MAX_REQUEST_WAIT_S)
        after = self.ring.first_at_or_after(due)
        while after is None and self.clock() < deadline:
            self.sleep(0.05)
            after = self.ring.first_at_or_after(due)
        if after is None:
            return {"witness_reason": "late_pair", "motion_observed": None, "missing": "after"}, []
        w = witness_pair(before.frame, after.frame, strength_threshold=self.strength_threshold)
        sel_b = self._select(before, "drive_window", action_id)
        sel_a = self._select(after, "drive_window", action_id)
        answer = {
            "witness_reason": w.reason,  # "witnessed" or "uncalibrated"
            "motion_observed": w.moved if w.reason == "witnessed" else None,
            "before_sha256": sel_b.sha256,
            "after_sha256": sel_a.sha256,
            "before_ts": before.ts,
            "after_ts": after.ts,
            "peak_dx": w.peak_dx,
            "peak_dy": w.peak_dy,
            "peak_shift_px": w.peak_shift_px,
            "peak_strength": w.peak_strength,
            "threshold": w.threshold,
            "method": w.method,
        }
        return answer, [sel_b, sel_a]

    def look(self) -> Optional[SelectedFrame]:
        if not self.enabled:
            return None
        newest = self.ring.newest()
        if newest is None or self.clock() - newest.ts > DEVICE_DOWN_AGE_S:
            return None
        return self._select(newest, "inspect_look", None)


Announcer = Callable[[VisionFramePointerPayload], Awaitable[None]]
Uploader = Callable[[bytes], str]


async def send_selected(frames: list[SelectedFrame], *, upload: Uploader, announce: Announcer,
                        camera_id: str, stream_id: str) -> list[VisionFramePointerPayload]:
    """Upload each selected frame, then announce it. A failed upload is logged
    and not announced (a pointer to nothing is not a pointer)."""
    sent: list[VisionFramePointerPayload] = []
    for sel in frames:
        try:
            sha = await asyncio.to_thread(upload, sel.jpeg)
        except PerceptUploadError as exc:
            logger.warning(f"[BODY-RING] upload failed selection={sel.selection} action_id={sel.action_id}: {exc}")
            continue
        if sha != sel.sha256:
            logger.warning(f"[BODY-RING] percept-store hash mismatch for {sel.sha256[:12]}")
            continue
        ptr = sel.pointer(camera_id, stream_id)
        try:
            await announce(ptr)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[BODY-RING] announce failed sha={sha[:12]}: {exc}")
            continue
        sent.append(ptr)
    return sent


def create_app(service: BodyRingService, *, upload: Uploader, announce: Announcer,
               on_start: Optional[Callable[[], Awaitable[None]]] = None,
               on_stop: Optional[Callable[[], Awaitable[None]]] = None) -> FastAPI:
    pending: set[asyncio.Task] = set()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if on_start:
            await on_start()
        yield
        for t in list(pending):
            t.cancel()
        if on_stop:
            await on_stop()

    app = FastAPI(title="Orion body retina (ring)", version="0.1.0", lifespan=lifespan)
    app.state.service = service
    app.state.pending = pending

    def _send(frames: list[SelectedFrame]) -> asyncio.Task:
        task = asyncio.create_task(send_selected(
            frames, upload=upload, announce=announce,
            camera_id=service.camera_id, stream_id=service.stream_id))
        pending.add(task)
        task.add_done_callback(pending.discard)
        return task

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return service.health()

    @app.post("/witness")
    async def witness(request: Request):
        try:
            body = await request.json()
            action_id = str(body["action_id"])
            applied_at = float(body["applied_at"])
            ended_at = float(body["ended_at"])
        except (KeyError, TypeError, ValueError):
            return JSONResponse({"error": "need action_id, applied_at, ended_at (epoch seconds)"}, status_code=400)
        answer, frames = await asyncio.to_thread(service.witness, action_id, applied_at, ended_at)
        if frames:
            _send(frames)  # after the answer: the runtime never waits on Tailscale
            answer["upload"] = "queued"
        return answer

    @app.post("/look")
    async def look():
        if not service.enabled:
            return JSONResponse({"error": "camera off by policy (ORION_BODY_CAMERA_ENABLED=0)"}, status_code=409)
        sel = await asyncio.to_thread(service.look)
        if sel is None:
            return JSONResponse({"error": "no fresh ring frame"}, status_code=503)
        sent = await _send([sel])
        if not sent:
            return JSONResponse({"error": "upload or announce failed", "sha256": sel.sha256}, status_code=502)
        return sent[0].model_dump(mode="json")

    return app


# --------------------------------------------------------------------- wiring
def node_name() -> str:
    """This host's node name as compose passes it (ORION_NODE_NAME, else NODE_NAME). '' when unset."""
    raw = os.environ.get("ORION_NODE_NAME") or os.environ.get("NODE_NAME") or ""
    return raw.strip().split(".")[0].lower()


def build_from_env() -> FastAPI:
    from orion.core.bus.async_service import OrionBusAsync

    from .settings import get_settings

    s = get_settings()
    if not s.RETINA_BODY_RING:
        raise SystemExit("app.body_ring needs RETINA_BODY_RING=1 (compose service orion-body-retina only)")
    # The container has its own random host name, so the node comes from compose
    # (ORION_NODE_NAME, else the host's NODE_NAME from the root .env), like
    # orion-body-runtime's ORION_NODE_NAME. Unset refuses too.
    host = node_name()
    want = (s.ORION_BODY_RETINA_HOST or "").strip().lower()
    if not want or host != want:
        raise SystemExit(f"orion-body-retina runs on {want} only (issue #4485); this host is {host}")
    if str(s.RETINA_FRAME_MODE).strip().lower() != "percept_store" or not s.RETINA_PERCEPT_STORE_URL:
        raise SystemExit("orion-body-retina needs RETINA_FRAME_MODE=percept_store and RETINA_PERCEPT_STORE_URL")
    enabled = bool(s.ORION_BODY_CAMERA_ENABLED)
    fps = float(s.RETINA_FPS)
    ring = FrameRing(seconds=s.RETINA_BODY_RING_SECONDS, fps=fps)
    capture = None
    if enabled:
        w, h = s.RETINA_WIDTH or 640, s.RETINA_HEIGHT or 480
        capture = RingCapture(ring, lambda: open_c920(s.RETINA_SOURCE, w, h, fps), fps=fps,
                              reconnect_s=s.SOURCE_RECONNECT_SECONDS)
    service = BodyRingService(
        enabled=enabled, ring=ring, camera_id=s.RETINA_CAMERA_ID, stream_id=s.RETINA_STREAM_ID,
        jpeg_quality=s.JPEG_QUALITY, strength_threshold=s.ORION_BODY_WITNESS_MIN_STRENGTH, capture=capture,
    )
    bus = OrionBusAsync(url=s.ORION_BUS_URL, enforce_catalog=s.ORION_BUS_ENFORCE_CATALOG)

    def upload(data: bytes) -> str:
        return upload_bytes(data, base_url=s.RETINA_PERCEPT_STORE_URL,
                            token=s.RETINA_PERCEPT_STORE_TOKEN or None, timeout_sec=s.RETINA_PERCEPT_TIMEOUT_SEC)

    async def announce(ptr: VisionFramePointerPayload) -> None:
        env = make_frame_pointer_envelope(ptr, service_name=s.SERVICE_NAME, service_version=s.SERVICE_VERSION)
        await bus.publish(s.CHANNEL_RETINA_PUB, env)

    async def on_start() -> None:
        try:
            await bus.connect()
        except Exception as exc:  # noqa: BLE001 - the ring and the witness work without the bus
            logger.warning(f"[BODY-RING] bus connect failed (announces will fail): {exc}")
        if capture is not None:
            capture.start()
        logger.info(f"[BODY-RING] start enabled={enabled} fps={fps} ring_s={ring.seconds} "
                    f"threshold={s.ORION_BODY_WITNESS_MIN_STRENGTH}")

    async def on_stop() -> None:
        if capture is not None:
            await asyncio.to_thread(capture.stop)
        try:
            await bus.close()
        except Exception:  # noqa: BLE001
            pass

    return create_app(service, upload=upload, announce=announce, on_start=on_start, on_stop=on_stop)


def __getattr__(name: str) -> Any:
    # "uvicorn app.body_ring:app" builds the app on first access, so importing
    # this module (tests) opens no camera and reads no env.
    if name == "app":
        built = build_from_env()
        globals()["app"] = built
        return built
    raise AttributeError(name)
