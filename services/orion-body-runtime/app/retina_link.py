"""The body runtime's local link to orion-body-retina on Hermes (body car
Phase 3 spec §3.1, §3.3).

Two calls, both plain HTTP on Hermes (the orion-body-net bridge network, no
published port), never the bus and never an outbox row:
- GET /health, polled at most every 2 s on its own thread. The control loop
  only reads the cached answer, so a hung Retina cannot stall it.
- POST /witness, called on a worker thread after a drive's terminal outcome
  (timeout 2 s). Any failure reads as device_down: a missing pair is null,
  never false.
- POST /witness/pin (Phase 6 spec 6.4, issue #4791), called on a worker thread
  when an Orion command is applied and when an RC demonstration starts. Retina
  keeps that action's before frame past the 3 s ring, so a long RC drive still
  gets a pair. Best effort: a failed pin only means the witness falls back to
  the ring.
- GET /nav (free roam spec 2026-12-25), polled about ten times a second on its
  own thread, only while a roam window is open. It is the camera reflex: how
  much free floor each of nine sectors shows, and how far the view shifted
  since the frame before. The roam driver reads the cached answer and judges
  its age itself, so a hung Retina reads as "blind", never as a stale "clear".
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Optional

HEALTH_POLL_S = 2.0
HEALTH_TIMEOUT_S = 1.0
WITNESS_TIMEOUT_S = 2.0
PIN_TIMEOUT_S = 1.0
NAV_POLL_S = 0.1
NAV_TIMEOUT_S = 0.4
NAV_SECTORS = 9

# Reasons Retina may answer with; anything else reads as device_down.
RETINA_WITNESS_REASONS = {"witnessed", "uncalibrated", "weak_pair", "late_pair", "device_down", "policy_off"}

Http = Callable[[str, str, Optional[dict], float], dict]


def http_json(method: str, url: str, body: Optional[dict], timeout: float) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    if not isinstance(out, dict):
        raise ValueError("retina answered with a non-object")
    return out


class RetinaLink:
    def __init__(
        self,
        base_url: str,
        *,
        camera_enabled: bool = True,
        http: Http = http_json,
        mono: Callable[[], float] = time.monotonic,
        poll_s: float = HEALTH_POLL_S,
        witness_timeout_s: float = WITNESS_TIMEOUT_S,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.camera_enabled = bool(camera_enabled)
        self.http = http
        self.mono = mono
        self.poll_s = float(poll_s)
        self.witness_timeout_s = float(witness_timeout_s)
        self._lock = threading.Lock()
        self._health: Optional[dict] = None
        self._health_mono: Optional[float] = None
        self.last_error: Optional[str] = None
        self.witness_calls = 0
        self.pin_calls = 0
        self.last_pin_error: Optional[str] = None
        # Free roam: the newest /nav answer. nav_wanted is set by the roam driver while a window is open.
        self.nav_wanted = False
        self.nav_polls = 0
        self.last_nav_error: Optional[str] = None
        self._nav: Optional[dict] = None
        self._nav_frame_ts: Optional[float] = None
        self._shift_peak: Optional[float] = None
        self._shift_sum = 0.0

    # ------------------------------------------------------------------- nav
    def poll_nav_once(self) -> None:
        """One GET /nav. Never raises. A failure keeps the last answer: its frame time keeps aging, and
        the roam driver calls a frame older than 0.5 s blind. A malformed answer counts as a failure."""
        if not self.camera_enabled:
            return
        self.nav_polls += 1
        try:
            n = self.http("GET", f"{self.base_url}/nav", None, NAV_TIMEOUT_S)
            ts = float(n["ts"])
            free = [float(x) for x in n["free"]]
            if len(free) != NAV_SECTORS or any(not 0.0 <= x <= 1.0 for x in free):
                raise ValueError("free is not nine numbers from 0 to 1")
            shift = n.get("shift_px")
            shift = None if shift is None else max(0.0, float(shift))
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self.last_nav_error = f"{type(exc).__name__}: {exc}"[:200]
            return
        with self._lock:
            self.last_nav_error = None
            if ts != self._nav_frame_ts:
                # A new frame. Its shift is counted once, however often it is polled.
                self._nav_frame_ts = ts
                if shift is not None:
                    self._shift_peak = shift if self._shift_peak is None else max(self._shift_peak, shift)
                    self._shift_sum += shift
            self._nav = dict(n, ts=ts, free=free, shift_px=shift, floor_seen=n.get("floor_seen") is True,
                             close_up=n.get("close_up") is True)

    def nav(self) -> Optional[dict]:
        """The newest /nav answer, or None before the first good one. The caller checks ts for age."""
        with self._lock:
            return None if self._nav is None else dict(self._nav)

    def take_shift(self) -> tuple[Optional[float], float]:
        """(largest, sum) of the frame-to-frame shift over the frames seen since the last call, then reset.
        The largest is None when no new frame carried a measured shift."""
        with self._lock:
            peak, total = self._shift_peak, self._shift_sum
            self._shift_peak, self._shift_sum = None, 0.0
        return peak, total

    # ---------------------------------------------------------------- health
    def poll_once(self) -> None:
        """One GET /health. Never raises. A failure keeps the last good answer (its
        poll age keeps growing) and records last_error: senses.camera_leaf turns the
        camera unreachable only when that answer is older than CAMERA_POLL_MAX_AGE_S,
        so one or two missed polls do not dark a camera Retina is still serving
        (Orion's review of PR #4797, question 4)."""
        if not self.camera_enabled:
            return
        try:
            h = self.http("GET", f"{self.base_url}/health", None, HEALTH_TIMEOUT_S)
            err = None
        except Exception as exc:  # noqa: BLE001
            h, err = None, f"{type(exc).__name__}: {exc}"
        with self._lock:
            if h is not None:
                self._health = h
                self._health_mono = self.mono()
            self.last_error = err

    def start(self, stop: threading.Event) -> Optional[threading.Thread]:
        if not self.camera_enabled:
            return None

        def loop() -> None:
            while not stop.is_set():
                self.poll_once()
                stop.wait(self.poll_s)

        def nav_loop() -> None:
            while not stop.is_set():
                if self.nav_wanted:
                    self.poll_nav_once()
                    stop.wait(NAV_POLL_S)
                else:
                    stop.wait(0.5)

        th = threading.Thread(target=loop, name="retina-health", daemon=True)
        th.start()
        threading.Thread(target=nav_loop, name="retina-nav", daemon=True).start()
        return th

    def health(self) -> Optional[dict]:
        """The cached health as Retina reported it, plus poll_age_s (seconds since
        that poll). The ring frame age is NOT moved forward by the poll age: at a
        2 s poll that put a live ring on the 2 s observed/stale line (issue #4790).
        senses.camera_leaf judges the poll age on its own. None before the first
        good poll (Retina never answered)."""
        with self._lock:
            h, at, err = self._health, self._health_mono, self.last_error
        if h is None or at is None:
            return None
        out = dict(h)
        out["poll_age_s"] = max(0.0, self.mono() - at)
        if err:
            out["poll_error"] = err  # the newest poll failed; the answer above is the last good one
        return out

    def policy_enabled(self) -> bool:
        """Off when this runtime's key is 0, or when Retina reports its own
        camera off by policy (enabled=false)."""
        if not self.camera_enabled:
            return False
        h = self.health()
        return not (h is not None and h.get("enabled") is False)

    # --------------------------------------------------------------- witness
    def witness(self, action_id: str, applied_at: float, ended_at: float) -> dict:
        """POST /witness. Returns Retina's answer, or {"witness_reason":
        "device_down", "error": ...} when Retina did not answer."""
        self.witness_calls += 1
        try:
            return self.http("POST", f"{self.base_url}/witness",
                             {"action_id": action_id, "applied_at": applied_at, "ended_at": ended_at},
                             self.witness_timeout_s)
        except Exception as exc:  # noqa: BLE001
            return {"witness_reason": "device_down", "motion_observed": None,
                    "error": f"{type(exc).__name__}: {exc}"}


    # ------------------------------------------------------------------- pin
    def pin(self, action_id: str, at: float, kind: str, duration_ms: Optional[int] = None) -> bool:
        """POST /witness/pin {action_id, at, kind, duration_ms}. True when Retina answered {"pinned": true}.
        Never raises: the caller is a worker thread and the pin is best effort."""
        self.pin_calls += 1
        try:
            out = self.http("POST", f"{self.base_url}/witness/pin",
                            {"action_id": action_id, "at": at, "kind": kind, "duration_ms": duration_ms},
                            PIN_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001
            self.last_pin_error = f"{type(exc).__name__}: {exc}"
            return False
        ok = out.get("pinned") is True
        self.last_pin_error = None if ok else f"retina did not pin: {out!r}"[:200]
        return ok


def interpret_witness(answer: Any) -> tuple[str, Optional[bool], dict]:
    """(witness_reason, motion_observed, witness dict) from Retina's answer.

    motion_observed is kept only with witnessed and a real bool; every other
    reason keeps it null (the schema refuses anything else)."""
    if not isinstance(answer, dict):
        return "device_down", None, {"error": "retina answer was not an object"}
    reason = answer.get("witness_reason")
    if reason not in RETINA_WITNESS_REASONS:
        return "device_down", None, {"error": f"unknown witness_reason {reason!r}"}
    mo = answer.get("motion_observed")
    detail = {k: v for k, v in answer.items() if k not in ("witness_reason", "motion_observed")}
    if reason == "witnessed" and not isinstance(mo, bool):
        # "witnessed" without a real verdict is a broken answer, not a verdict.
        return "device_down", None, dict(detail, error=f"witnessed without a bool verdict ({mo!r})")
    motion = mo if reason == "witnessed" else None
    return reason, motion, detail
