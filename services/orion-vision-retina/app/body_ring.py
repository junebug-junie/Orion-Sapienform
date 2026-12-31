"""Body car camera ring (body car Phase 3 spec §3.1, §3.3; issue #4746 option A).

Stream orion-body on Hermes. Used only by the compose service
orion-body-retina (entry point app.body_ring:app, RETINA_BODY_RING=1). The
walkway / office / doorbell / carbon streams run app.main and never import
this module.

What happens, in order:
1. A capture thread keeps the C920 open (640x480 MJPEG) and puts about ten
   frames a second (ORION_BODY_RETINA_FPS) into an in-memory ring of the last 3 s. Ring frames are decoded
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
5. POST /witness/pin (Phase 6 spec 6.4, issue #4791), called by the body
   runtime when a command is applied or an RC drive starts: keep the newest
   ring frame at or before "at" as that action's before frame, outside the
   ring, so a drive longer than the ring still gets a pair. At most 4 pins.
   A pin is freed by its own /witness call or by age (RC 60 s; Orion
   duration_ms + 5 s, at most 6 s). /witness uses the pin when there is one,
   else the ring as in step 3.

6. Free roam (spec 2026-12-25). The capture thread also runs the camera
   reflex (app/floor_nav.py) on every frame and keeps the answer.
   GET /nav returns it: {ts, frame_age_ms, free (nine sectors, 0..1),
   shift_px, floor_seen, close_up}. The body runtime polls it while a roam window is
   open and drives from it.
   GET /frame.jpg returns the newest ring frame as a JPEG, with its time in
   the X-Frame-Ts header. The roam planner and the Hub panel fetch it. This
   is the one way a frame leaves the Pi without a drive or a look: on
   request, over Tailscale only, never stored here.

ORION_BODY_CAMERA_ENABLED=0 keeps the camera closed: /health says
enabled=false, /witness answers policy_off, /look, /nav and /frame.jpg
answer 409.

The HTTP surface is reachable on the orion-body-net bridge network on Hermes
(orion-body-runtime uses that), and on the Pi's Tailscale address, port 8733
(compose ORION_BODY_RETINA_BIND). Never on the LAN.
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
from fastapi.responses import JSONResponse, Response
from loguru import logger

from orion.schemas.vision import VisionFramePointerPayload

from .envelopes import make_frame_pointer_envelope
from .floor_nav import FloorNav
from .frame_store import PerceptUploadError, upload_bytes
from .motion_witness import witness_pair

# Spec §3.3 timing.
AFTER_DELAY_S = 0.3        # after frame: first ring frame >= ended_at + 300 ms
AFTER_WAIT_S = 1.0         # ... waiting up to 1 s for it
MAX_REQUEST_WAIT_S = 1.5   # hard cap from request arrival (runtime timeout is 2 s)
MAX_BEFORE_GAP_S = 1.0     # before frame older than applied_at by more = ring gap
# A ring whose newest frame is older than this is a down camera, not a pair.
DEVICE_DOWN_AGE_S = 2.0

# Phase 6 spec 6.4 "Ring length (issue #4791)": pinned before frames.
PIN_SLOTS = 4              # at most this many pins at once
RC_PIN_AGE_S = 60.0        # an RC pin is freed this long after it was set
ORION_PIN_GRACE_S = 5.0    # an Orion pin lives duration_ms + this ...
ORION_PIN_MAX_AGE_S = 6.0  # ... and never longer than this (moves are at most 1 s)
PIN_KINDS = ("orion", "rc")
# How many freed-without-a-witness pins are remembered, so their late /witness
# call can say why there is no pair. Oldest forgotten first.
PIN_TOMBSTONES = 32

# Clock-skew guard (filed 2026-12-29 as the page-one body-ring bug): each frame's
# `ts` carries THIS process's clock, while applied_at / ended_at / at arrive over
# HTTP carrying the runtime's. Nothing in the wire protocol guarantees one clock.
# When our clock sits ahead of theirs by more than AFTER_DELAY_S, the after-window
# lands on frames captured while the move was still running: both pair frames show
# the pre-move scene and "witnessed false" becomes a claim about wheels that did
# turn. The pin call is the one place both clocks appear at one instant (the
# runtime's `at`, our arrival stamp), so witness() estimates the offset there and
# refuses the pair when the estimate is bigger than the after-delay it trusts.
# Refusal is late_pair with a null, never a verdict.
CLOCK_SKEW_LIMIT_S = AFTER_DELAY_S   # refuse when |estimated offset| exceeds this
CLOCK_SKEW_TRUST_S = 60.0            # a ring-path (no-pin) witness trusts an estimate this fresh
# The estimate is one-way: it is (true offset + request latency), so a merely SLOW pin
# on a healthy clock reads over the limit too. One sample cannot tell them apart; a
# window of recent samples can, because request latency varies and a clock offset does
# not. This is how many recent held-pin estimates health() reports, oldest first.
SKEW_SAMPLE_WINDOW = 16


@dataclass(frozen=True)
class RingFrame:
    ts: float          # wall clock, seconds; THIS process's clock — not assumed equal to the runtime's applied_at (see CLOCK_SKEW_LIMIT_S)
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

    def newest_at_or_before(self, t: float) -> Optional[RingFrame]:
        for f in reversed(self.snapshot()):
            if f.ts <= t:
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
        on_frame: Optional[Callable[[float, np.ndarray], Any]] = None,
    ) -> None:
        self.ring = ring
        self.opener = opener
        # Called with (ts, frame) after each frame is in the ring, on this thread (the camera reflex).
        self.on_frame = on_frame
        self.on_frame_error: Optional[str] = None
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
        ts = self.clock()
        self.ring.push(ts, frame)
        self.frames_total += 1
        self.last_error = None
        if self.on_frame is not None:
            try:
                self.on_frame(ts, frame)
                self.on_frame_error = None
            except Exception as exc:  # noqa: BLE001 - a reflex error must not stop the ring
                self.on_frame_error = f"{type(exc).__name__}: {exc}"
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


def pin_age_s(kind: str, duration_ms: Optional[int]) -> float:
    """How long a pin may wait for its own /witness call. RC: 60 s. Orion:
    duration_ms + 5 s, at most 6 s (also when duration_ms is not given). The
    short Orion age frees the pin of an outcome that never came."""
    if kind == "rc":
        return RC_PIN_AGE_S
    if duration_ms is None:
        return ORION_PIN_MAX_AGE_S
    return min(max(0, int(duration_ms)) / 1000.0 + ORION_PIN_GRACE_S, ORION_PIN_MAX_AGE_S)


@dataclass(frozen=True)
class Pin:
    """One action's before frame, held outside the ring until its witness call."""

    action_id: str
    kind: str            # "orion" or "rc"
    at: float            # the runtime's applied / RC-start time (the RUNTIME's clock; witness() uses pinned_at - at as the clock-offset estimate)
    pinned_at: float     # this process's clock when the pin call arrived; age counts from here, not from "at"
    max_age_s: float
    frame: RingFrame

    def expired(self, now: float) -> bool:
        return now - self.pinned_at >= self.max_age_s


class PinMap:
    """At most PIN_SLOTS pinned before frames, one per action_id. Thread-safe.

    A pin leaves in one of three ways:
    - take(): its own /witness call uses it.
    - age: after max_age_s it is "expired".
    - a new pin needs its slot: "evicted".
    The last two leave a tombstone, so that action's later /witness call
    answers late_pair with the reason instead of a guess from the ring.

    Who gives up a slot when all are full, in order: an expired pin (oldest
    first), then the oldest RC pin. An Orion pin inside its age is never
    evicted; an Orion pin past its age is an expired pin, so step one already
    took it. When neither exists the new pin is refused (slots_full) and its
    witness uses the ring.
    """

    def __init__(self, slots: int = PIN_SLOTS, tombstones: int = PIN_TOMBSTONES) -> None:
        self.slots = int(slots)
        self._tomb_max = int(tombstones)
        self._pins: dict[str, Pin] = {}
        self._tombs: dict[str, str] = {}   # action_id -> "evicted" | "expired"
        self._lock = threading.Lock()

    def _bury(self, pin: Pin, why: str) -> None:
        self._tombs.pop(pin.action_id, None)
        self._tombs[pin.action_id] = why
        while len(self._tombs) > self._tomb_max:
            self._tombs.pop(next(iter(self._tombs)))

    def _sweep(self, now: float) -> None:
        for pin in [p for p in self._pins.values() if p.expired(now)]:
            del self._pins[pin.action_id]
            self._bury(pin, "expired")

    def live(self, now: float) -> list[Pin]:
        with self._lock:
            self._sweep(now)
            return sorted(self._pins.values(), key=lambda p: p.pinned_at)

    def put(self, pin: Pin, now: float) -> Optional[str]:
        """None when the pin is held, else why not ("slots_full"). A second pin
        for an action_id that already holds one keeps the first frame."""
        with self._lock:
            self._sweep(now)  # step one: expired pins go first
            if pin.action_id in self._pins:
                return None
            if len(self._pins) >= self.slots:
                rc = sorted((p for p in self._pins.values() if p.kind == "rc"), key=lambda p: p.pinned_at)
                if not rc:
                    return "slots_full"  # only Orion pins inside their age: never evicted
                del self._pins[rc[0].action_id]
                self._bury(rc[0], "evicted")
            self._tombs.pop(pin.action_id, None)
            self._pins[pin.action_id] = pin
            return None

    def take(self, action_id: str, now: float) -> tuple[Optional[Pin], Optional[str]]:
        """(pin, None) when this action holds a live pin; (None, "evicted" |
        "expired") when it held one that is gone; (None, None) when it never
        pinned. Either way the action holds nothing afterwards."""
        with self._lock:
            self._sweep(now)
            pin = self._pins.pop(action_id, None)
            if pin is not None:
                return pin, None
            return None, self._tombs.pop(action_id, None)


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
        nav: Optional[FloorNav] = None,
    ) -> None:
        self.nav = nav
        self._jpeg_lock = threading.Lock()
        self._jpeg: Optional[tuple[float, bytes]] = None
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
        self.pins = PinMap()
        # Newest clock-offset estimate: (this clock - the runtime's clock, this-clock
        # timestamp of the measurement). Set by every pin call that reaches us.
        self.last_skew: Optional[tuple[float, float]] = None
        # Recent held-pin estimates (estimate, this-clock stamp), oldest first: the
        # spread separates "our clocks disagree" from "that pin call was slow".
        self.skew_samples: deque[tuple[float, float]] = deque(maxlen=SKEW_SAMPLE_WINDOW)
        # Clock-guard refusals by `missing` reason, lifetime. A guard that refuses
        # forever looks exactly like a car that never moves from inside the motion
        # record; this counter is what says otherwise without reading the log.
        self.clock_refusals: dict[str, int] = {}

    def health(self) -> dict[str, Any]:
        newest = self.ring.newest() if self.enabled else None
        age = None if newest is None else round(max(0.0, self.clock() - newest.ts), 3)
        skew = self.last_skew  # one snapshot: the two keys below must come from the same sample
        # Snapshot the sample window once, then filter: pins arrive on a worker thread.
        fresh_estimates = [e for (e, seen) in list(self.skew_samples)
                           if self.clock() - seen <= CLOCK_SKEW_TRUST_S]
        abs_est = [abs(e) for e in fresh_estimates]
        return {
            "enabled": self.enabled,
            "stream_id": self.stream_id,
            "camera_id": self.camera_id,
            "ring_last_frame_age_s": age,
            "ring_frames": len(self.ring) if self.enabled else 0,
            "fps": self.ring.fps,
            "ring_seconds": self.ring.seconds,
            "last_error": self.capture.last_error if self.capture else None,
            # None = uncalibrated (issue #4744). The body runtime copies this to
            # the state camera leaf as witness_calibrated (Phase 6 seam 6).
            "witness_threshold": self.strength_threshold,
            "pins": len(self.pins.live(self.clock())) if self.enabled else 0,
            "pin_slots": self.pins.slots,
            # Clock-skew guard: the newest pin-time estimate of (our clock - the
            # runtime's clock) and how old that measurement is. None = never measured.
            "clock_skew_s": None if skew is None else round(skew[0], 3),
            "clock_skew_age_s": None if skew is None else round(max(0.0, self.clock() - skew[1]), 3),
            # Slow pin or skewed clock? Each estimate is (offset + request latency), so a
            # single over-limit sample proves nothing on its own. Over recent samples the
            # smallest |estimate| is the tightest bound available: latency varies, a clock
            # offset does not, so if even the smallest exceeds CLOCK_SKEW_LIMIT_S no request
            # delay explains it and the clocks genuinely disagree (for a LAGGING clock the
            # one-way estimate can under-read — that direction is proved directly at witness
            # time by `clock_lag`, which needs no estimate). None = no fresh sample.
            "clock_skew_samples_s": [round(e, 3) for e in fresh_estimates],
            "clock_skew_min_abs_s": None if not abs_est else round(min(abs_est), 3),
            "clock_skew_max_abs_s": None if not abs_est else round(max(abs_est), 3),
            # How many witnesses each clock guard has refused, lifetime, by `missing`
            # reason: an empty dict means the guards have never cost a verdict.
            "clock_refusals": dict(self.clock_refusals),
            # Free roam: the camera reflex. nav_compute_ms is what one frame cost on the capture thread.
            "nav": self.nav is not None and self.enabled,
            "nav_compute_ms": (self.nav.latest() or {}).get("compute_ms") if self.nav is not None else None,
            "nav_error": self.capture.on_frame_error if self.capture else None,
        }

    def nav_answer(self) -> Optional[dict[str, Any]]:
        """The newest camera reflex answer plus the age of its frame, or None when there is none yet.
        The caller judges the age: an old answer is "blind", never "clear"."""
        if not self.enabled or self.nav is None:
            return None
        n = self.nav.latest()
        if n is None:
            return None
        n["frame_age_ms"] = int(max(0.0, self.clock() - float(n["ts"])) * 1000)
        return n

    def newest_jpeg(self) -> Optional[tuple[float, bytes]]:
        """(frame time, JPEG bytes) of the newest ring frame, or None when the ring is empty or stale.
        Encoded once per frame, however many callers ask."""
        if not self.enabled:
            return None
        newest = self.ring.newest()
        if newest is None or self.clock() - newest.ts > DEVICE_DOWN_AGE_S:
            return None
        with self._jpeg_lock:
            if self._jpeg is None or self._jpeg[0] != newest.ts:
                self._jpeg = (newest.ts, encode_jpeg(newest.frame, self.jpeg_quality))
            return self._jpeg

    def pin(self, action_id: str, at: float, kind: str, duration_ms: Optional[int] = None) -> dict[str, Any]:
        """Hold the newest ring frame at or before `at` as this action's before
        frame. {"pinned": True}, or {"pinned": False, "reason": ...}; a refused
        pin leaves nothing behind, so that action's witness uses the ring."""
        if kind not in PIN_KINDS:
            raise ValueError(f"kind must be one of {PIN_KINDS}")
        if not self.enabled:
            return {"pinned": False, "reason": "policy_off"}
        now = self.clock()
        newest = self.ring.newest()
        if newest is None or now - newest.ts > DEVICE_DOWN_AGE_S:
            return {"pinned": False, "reason": "device_down"}
        before = self.ring.newest_at_or_before(at)
        if before is None or at - before.ts > MAX_BEFORE_GAP_S:
            # The pin call came after the ring moved past `at`, or the ring has a gap there.
            return {"pinned": False, "reason": "no_before_frame"}
        refused = self.pins.put(Pin(action_id=action_id, kind=kind, at=float(at), pinned_at=now,
                                    max_age_s=pin_age_s(kind, duration_ms), frame=before), now)
        if refused:
            return {"pinned": False, "reason": refused}
        # The pin call is where both clocks meet: `at` is the runtime's clock,
        # `now` is ours. Recorded only on a held pin: a pin refused for device_down
        # or no_before_frame carries an `at` no frame of ours brackets, and its
        # estimate must not poison the shared lane. (The estimate includes request
        # latency, so it bounds the true offset from above; witness() uses it only
        # where an over-read errs safe — refusing a pair or moving the AFTER window
        # later — never to shift the before selection.)
        self.last_skew = (now - float(at), now)
        self.skew_samples.append((now - float(at), now))
        return {"pinned": True}

    def _refuse_clock(self, action_id: str, missing: str, **extra: Any) -> dict[str, Any]:
        """A clock-guard refusal: count it, and answer `late_pair` with a null verdict.
        Counting is not decoration — from inside the motion record a guard that refuses
        every drive is indistinguishable from a car that never moves, so the refusal has
        to have a number somewhere a reader can see."""
        self.clock_refusals[missing] = self.clock_refusals.get(missing, 0) + 1
        return {"witness_reason": "late_pair", "motion_observed": None, "missing": missing, **extra}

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
        # This call frees the action's pin whatever the answer is (spec 6.4).
        pin, pin_gone = self.pins.take(action_id, arrived)
        newest = self.ring.newest()
        if newest is None or arrived - newest.ts > DEVICE_DOWN_AGE_S:
            age = None if newest is None else round(arrived - newest.ts, 3)
            return {"witness_reason": "device_down", "motion_observed": None, "ring_last_frame_age_s": age}, []
        if pin_gone is not None:
            # The action pinned a before frame and lost it. The ring is not asked:
            # the answer names what happened to the pin.
            return {"witness_reason": "late_pair", "motion_observed": None,
                    "missing": f"before_pin_{pin_gone}"}, []
        if ended_at < applied_at:
            # Malformed window: no after frame can postdate a start that sits
            # after the end. Refuse on order before any clock logic or selection.
            return {"witness_reason": "late_pair", "motion_observed": None,
                    "missing": "pair_order", "window": "ended_before_applied"}, []
        # Clock-skew guard (see CLOCK_SKEW_LIMIT_S): the pair's window arrives in
        # the runtime's clock, the frames are stamped in ours. Estimate the offset
        # where we can; a too-big estimate refuses the pair as late_pair with a
        # null — a wrong-window pair can read "witnessed false" for a move that
        # happened, and false is a claim about my own wheels, not a shrug.
        if pin is not None:
            est: Optional[float] = pin.pinned_at - pin.at   # this action's own pin call measured it
        elif (self.last_skew is not None
              and arrived - self.last_skew[1] <= CLOCK_SKEW_TRUST_S
              and self.last_skew[1] - self.last_skew[0] >= applied_at):
            # A sibling pin taken during or after this drive's start (the estimate
            # converted back to the runtime's domain), recent enough to trust. An
            # estimate from an EARLIER drive is not used: a clock step between that
            # drive and this one would shift this window unmeasured.
            est = self.last_skew[0]
        else:
            est = None
        if est is not None and abs(est) > CLOCK_SKEW_LIMIT_S:
            logger.warning(f"[BODY-RING] witness {action_id} refused for clock skew {est:+.3f}s")
            return self._refuse_clock(action_id, "clock_skew", clock_skew_s=round(est, 3)), []
        if ended_at - arrived > CLOCK_SKEW_LIMIT_S:
            # The witness call is sent after the drive ends, so an arrival stamp
            # below ended_at proves our clock runs behind theirs by at least that.
            # This is direct proof at witness time and runs whatever the estimate
            # says: a trusted small estimate that contradicts it means the estimate
            # is stale or the clock stepped, and the direct reading wins. With a
            # consistent clock (|est| <= limit) the arrival cannot sit below
            # ended_at by more than the limit, so this never fires on its own.
            logger.warning(f"[BODY-RING] witness {action_id} refused: our clock lags the "
                           f"runtime's by >= {ended_at - arrived:.3f}s (arrival below ended_at)")
            return self._refuse_clock(action_id, "clock_lag",
                                      clock_lag_s=round(arrived - ended_at, 3)), []
        skew = est if est is not None else 0.0
        if pin is not None:
            before = pin.frame
            # The pinned frame was chosen "at or before at" in the RUNTIME's domain;
            # under a lagging clock that can already be a post-motion frame. Refuse
            # when it sits after this drive's start on our best reading (a frame
            # captured exactly at the start instant is the pre-action frame: allowed).
            if before.ts > applied_at + skew:
                logger.warning(f"[BODY-RING] witness {action_id} refused: pinned before frame "
                               f"{before.ts:.3f} does not predate the drive start")
                return self._refuse_clock(action_id, "before_order", before_ts=before.ts), []
        else:
            # No pin: the ring, exactly as before Phase 6. Pick before first: the
            # ring is only 3 s deep, and waiting for the after frame could push it out.
            # The BEFORE side is deliberately NOT skew-shifted: the estimate over-reads
            # a positive offset by request latency, and shifting this side later can
            # skip past the pre-move frames — that would manufacture the false negative
            # this guard exists to prevent. Unshifted, a trusted ahead clock only pushes
            # the before frame EARLIER (safe); the after side is where the shift helps.
            before = self.ring.newest_before(applied_at)
            if before is None or applied_at - before.ts > MAX_BEFORE_GAP_S:
                return {"witness_reason": "late_pair", "motion_observed": None, "missing": "before",
                        "before_gap_s": None if before is None else round(applied_at - before.ts, 3)}, []
            if est is not None and before.ts > applied_at + est:
                # The lagging mirror of the pin path's before_order guard. Under a trusted
                # negative estimate our newest_before(applied_at) frame can have been captured
                # after the drive started in the runtime's domain (their time for it is
                # before.ts - est). For est >= 0 this can never fire — unshifted selection is
                # safe ahead, and only the lag direction needs the refusal.
                logger.warning(f"[BODY-RING] witness {action_id} refused: ring before frame "
                               f"{before.ts:.3f} does not predate the drive start under skew {est:+.3f}s")
                return self._refuse_clock(action_id, "before_order", before_ts=before.ts), []
        due = ended_at + skew + AFTER_DELAY_S
        deadline = min(due + AFTER_WAIT_S, arrived + MAX_REQUEST_WAIT_S)
        after = self.ring.first_at_or_after(due)
        while after is None and self.clock() < deadline:
            self.sleep(0.05)
            after = self.ring.first_at_or_after(due)
        if after is None:
            return {"witness_reason": "late_pair", "motion_observed": None, "missing": "after"}, []
        if est is None:
            # A real pair was selected, but nothing measured the offset between the two
            # clocks for this drive. The gap refusals above (before/after) still fire on
            # their own merits; this one closes the only path that could otherwise write a
            # verdict — and with no estimate an ahead retina clock is undetectable from
            # timestamps alone, so a selected pair can be two pre-move frames read as
            # "witnessed false" for a drive that moved. Refuse instead: motion_observed
            # stays null. In normal operation every Orion move and RC demonstration pins
            # first (all 368 live pairs used a pinned before frame), so an estimate exists;
            # this fires only when none brackets the drive, which is exactly when guessing
            # would put a wrong "stood still" into my body record.
            logger.warning(f"[BODY-RING] witness {action_id} refused: no clock-offset estimate "
                           f"brackets this drive, refusing rather than guessing")
            return self._refuse_clock(action_id, "no_estimate"), []
        w = witness_pair(before.frame, after.frame, strength_threshold=self.strength_threshold)
        sel_b = self._select(before, "drive_window", action_id)
        sel_a = self._select(after, "drive_window", action_id)
        answer = {
            "witness_reason": w.reason,  # "witnessed", "weak_pair" or "uncalibrated"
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
            "before_source": "pin" if pin is not None else "ring",
            # The offset the window was corrected by. Never null here: a selected pair
            # with no estimate is refused above (missing=no_estimate).
            "clock_skew_s": round(est, 3),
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

    @app.post("/witness/pin")
    async def witness_pin(request: Request):
        bad = JSONResponse({"error": "need action_id, at (epoch seconds), kind (orion|rc), "
                                     "duration_ms (int or null)"}, status_code=400)
        try:
            body = await request.json()
            action_id = str(body["action_id"]).strip()
            at = float(body["at"])
            kind = body["kind"]
            duration_ms = body.get("duration_ms")
        except (KeyError, TypeError, ValueError, AttributeError):
            return bad
        if not action_id or kind not in PIN_KINDS:
            return bad
        if duration_ms is not None and (isinstance(duration_ms, bool) or not isinstance(duration_ms, int)
                                        or duration_ms < 0):
            return bad
        return service.pin(action_id, at, kind, duration_ms)

    off = {"error": "camera off by policy (ORION_BODY_CAMERA_ENABLED=0)"}

    @app.get("/nav")
    async def nav():
        if not service.enabled:
            return JSONResponse(off, status_code=409)
        answer = service.nav_answer()   # a cache read: the capture thread did the work
        if answer is None:
            return JSONResponse({"error": "no camera reflex answer yet"}, status_code=503)
        return answer

    @app.get("/frame.jpg")
    async def frame_jpg():
        if not service.enabled:
            return JSONResponse(off, status_code=409)
        got = await asyncio.to_thread(service.newest_jpeg)
        if got is None:
            return JSONResponse({"error": "no fresh ring frame"}, status_code=503)
        ts, jpeg = got
        return Response(content=jpeg, media_type="image/jpeg",
                        headers={"X-Frame-Ts": f"{ts:.3f}", "Cache-Control": "no-store"})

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
    nav = FloorNav() if enabled else None
    if enabled:
        w, h = s.RETINA_WIDTH or 640, s.RETINA_HEIGHT or 480
        capture = RingCapture(ring, lambda: open_c920(s.RETINA_SOURCE, w, h, fps), fps=fps,
                              reconnect_s=s.SOURCE_RECONNECT_SECONDS, on_frame=nav.update)
    service = BodyRingService(
        enabled=enabled, ring=ring, camera_id=s.RETINA_CAMERA_ID, stream_id=s.RETINA_STREAM_ID,
        jpeg_quality=s.JPEG_QUALITY, strength_threshold=s.ORION_BODY_WITNESS_MIN_STRENGTH, capture=capture,
        nav=nav,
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
