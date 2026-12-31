"""Shared rig for the Phase 6 tests: the runtime + the REAL firmware core (obp_sim) + a fake clock + a fake
Retina. No hardware, no network, no bus. Every test drives the lifecycle through Runtime.step, the same loop
the daemon runs: arm -> RC proof -> live -> move or demonstration -> end.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone

from app.bus import OUTCOME_CHANNEL, STATE_CHANNEL
from app.roam import OPERATOR_REPLY_CHANNEL, ROAM_SEGMENT_CHANNEL, ROAM_STATUS_CHANNEL
from app.retina_link import RetinaLink
from app.runtime import Runtime
from app.session import MIN_GAP_S
from app.store import BodyStore
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.physical_body import PhysicalBodyActionRequestV1
from orion.schemas.physical_body_roam import PhysicalBodyOperatorRequestV1, PhysicalBodyRoamRequestV1
from sim import Clock, FakePublisher, SimTransport


class FakeRetina:
    """Stands in for orion-body-retina's local HTTP (health, witness, pin). Records every call."""

    def __init__(self) -> None:
        self.health = {"enabled": True, "ring_last_frame_age_s": 0.2, "ring_frames": 15, "fps": 5.0,
                       "witness_threshold": None}
        self.answer: dict = {"witness_reason": "uncalibrated", "motion_observed": None, "peak_strength": 0.9}
        self.pin_down = False
        self.calls: list[tuple[str, str, dict | None]] = []
        # GET /nav (free roam): the camera reflex. The Rig sets clock; a test sets the rest.
        self.clock = None
        self.nav_free = [1.0] * 9      # nine sectors, left to right: open floor
        self.nav_shift = 3.0           # the view moves: the car is not stuck
        self.nav_floor_seen = True
        self.nav_close_up = False      # one blurred surface at the nose
        self.nav_lag_s = 0.1           # age of the newest frame
        self.nav_down = False
        self.nav_calls = 0

    def __call__(self, method, url, body, timeout):
        if url.endswith("/nav"):
            self.nav_calls += 1
            if self.nav_down:
                raise ConnectionRefusedError("retina not listening")
            ts = self.clock.wall() - self.nav_lag_s
            return {"ts": ts, "frame_age_ms": int(self.nav_lag_s * 1000), "free": list(self.nav_free),
                    "shift_px": self.nav_shift, "floor_seen": self.nav_floor_seen,
                    "close_up": self.nav_close_up}
        self.calls.append((method, url, body))
        if url.endswith("/health"):
            return dict(self.health)
        if url.endswith("/witness/pin"):
            if self.pin_down:
                raise ConnectionRefusedError("retina not listening")
            return {"pinned": True}
        return dict(self.answer)

    def pins(self) -> list[dict]:
        return [c[2] for c in self.calls if c[1].endswith("/witness/pin")]

    def witnesses(self) -> list[dict]:
        return [c[2] for c in self.calls if c[1].endswith("/witness")]


class NoAckSim(SimTransport):
    """The motor line never reaches the Uno, so no ack comes back: the command ends failed (no_ack_from_uno)."""

    def write(self, data: bytes) -> None:
        if data.startswith(b"m "):
            self.raw_written.append(data.decode().strip())
            return
        super().write(data)


class NeverAppliedSim(SimTransport):
    """The Uno acks, but its telemetry never shows the command applied: the command ends timeout."""

    def read_lines(self, timeout_s: float) -> list[str]:
        return [re.sub(r"^t mode=pi (steer=\S+ throttle=\S+) left=\S+ right=\S+",
                       r"t mode=stop \1 left=0 right=0", line) for line in super().read_lines(timeout_s)]


class Rig:
    def __init__(self, sim_exe, *, store: BodyStore | None = None, retina: bool = True, cfg=None,
                 fitted: bool = False, transport_cls=SimTransport, require_durable_ack: bool = False,
                 roam_cfg=None) -> None:
        self.clock = Clock()
        self.tr = transport_cls(sim_exe, self.clock, fitted=fitted)
        self.pub = FakePublisher()
        self.fake = FakeRetina()
        self.fake.clock = self.clock
        self.eyes = True     # start_roam gives a v2.2 car eyes that see nothing near, unless a test set its own #sense
        self.link = (RetinaLink("http://orion-body-retina:8000", http=self.fake, mono=self.clock.mono)
                     if retina else None)
        if self.link is not None:
            self.link.poll_once()
        self.store = store or BodyStore(":memory:")
        self.rt = Runtime(transport=self.tr, store=self.store, publisher=self.pub, port="/dev/ttyUSB0",
                          wall=self.clock.wall, mono=self.clock.mono, node="test-hermes",
                          require_durable_ack=require_durable_ack, retina=self.link, session_config=cfg,
                          roam_config=roam_cfg)

    # --- time ----------------------------------------------------------
    def run(self, seconds: float, dt: float = 0.05) -> None:
        for _ in range(int(round(seconds / dt))):
            self.clock.advance(dt)
            if self.link is not None and self.link.nav_wanted:
                self.link.poll_nav_once()   # the daemon's retina-nav thread does this ten times a second
            self.rt.step(read_timeout=0)

    def boot(self) -> None:
        self.run(0.3)
        assert self.rt.tracker.link_ready, "hello should open the Uno session after boot"

    # --- session -------------------------------------------------------
    def arm(self, minutes: int = 15, moves: int = 10, who: str = "juniper") -> dict:
        return self.rt.arm_session(who=who, minutes=minutes, moves=moves, i_am_present=True)

    def rc_drive(self, seconds: float = 0.2, steer: int = 0, throttle: int = 60, dt: float = 0.05) -> None:
        """Juniper moves the sticks, then lets go (sticks centred, transmitter still on)."""
        self.tr.set_rc(steer, throttle)
        self.run(seconds, dt)
        self.tr.set_rc(0, 0)
        self.run(0.1)

    def go_live(self, settle: bool = True, **kw):
        """boot -> arm -> RC proof -> live. settle waits out the too_soon gap after the proof wiggle."""
        self.boot()
        res = self.arm(**kw)
        assert res["status"] == "ok", res
        self.rc_drive()
        ls = self.rt.lease
        assert ls is not None and ls.status == "live", (ls.status, ls.ended_reason)
        if settle:
            self.run(MIN_GAP_S + 0.1)
        return ls

    # --- Orion requests ------------------------------------------------
    def wire(self, lease_id: str, *, action_id: str | None = None, motion: str = "forward", effort: str = "low",
             duration_ms: int = 300, why: str = "I want to see what is past the chair leg", age_s: float = 0.0,
             extra: dict | None = None, drop: tuple[str, ...] = ()) -> bytes:
        """The bytes orion-cortex-exec would publish on orion:physical_body:action_request."""
        req = PhysicalBodyActionRequestV1(
            action_id=action_id or f"orion-{uuid.uuid4().hex}", correlation_id=str(uuid.uuid4()),
            motion=motion, effort=effort, duration_ms=duration_ms, why=why, orion_session_id=lease_id,
            requested_at=datetime.fromtimestamp(self.clock.wall() - age_s, tz=timezone.utc))
        payload = req.model_dump(mode="json")
        payload.update(extra or {})
        for key in drop:
            payload.pop(key, None)
        env = BaseEnvelope(kind=req.kind, source=ServiceRef(name="orion-cortex-exec"),
                           correlation_id=uuid.UUID(req.correlation_id), payload=payload)
        return env.model_dump_json(by_alias=True).encode()

    def ask(self, lease_id: str, **kw) -> tuple[str | None, str]:
        """(verdict, action_id) for one request, decided on the control loop."""
        action_id = kw.pop("action_id", None) or f"orion-{uuid.uuid4().hex}"
        return self.rt._handle_action_request(self.wire(lease_id, action_id=action_id, **kw)), action_id

    def finish_move(self, seconds: float = 1.6) -> None:
        self.run(seconds)
        assert self.rt.pending is None
        assert self.rt.wait_witnesses(5.0)

    # --- what was published -------------------------------------------
    def outcomes(self, action_id: str | None = None) -> list[dict]:
        assert self.rt.wait_witnesses(5.0)
        while self.rt.pump_once():
            pass
        outs = [json.loads(b)["payload"] for ch, b in self.pub.sent if ch == OUTCOME_CHANNEL]
        return outs if action_id is None else [o for o in outs if o["action_id"] == action_id]

    def states(self) -> list[dict]:
        while self.rt.pump_once():
            pass
        return [json.loads(b)["payload"] for ch, b in self.pub.sent if ch == STATE_CHANNEL]

    def session_ended_rows(self) -> list[dict]:
        return [s for s in self.states() if s["change_kind"] == "session_ended"]

    def motor_lines(self) -> list[str]:
        return [line for line in self.tr.raw_written if line.startswith("m ")]

    # --- free roam (spec 2026-12-25) -----------------------------------
    def _wire(self, model, source: str) -> bytes:
        env = BaseEnvelope(kind=model.kind, source=ServiceRef(name=source), payload=model.model_dump(mode="json"))
        return env.model_dump_json(by_alias=True).encode()

    def operator_wire(self, op: str, *, age_s: float = 0.0, **kw) -> bytes:
        """The bytes orion-hub would publish on orion:physical_body:operator_request."""
        req = PhysicalBodyOperatorRequestV1(
            request_id=kw.pop("request_id", None) or f"op-{uuid.uuid4().hex[:8]}", op=op,
            requested_at=datetime.fromtimestamp(self.clock.wall() - age_s, tz=timezone.utc), **kw)
        return self._wire(req, "orion-hub")

    def operator(self, op: str, **kw) -> dict | None:
        """The reply to one operator request, decided on the control loop."""
        rep = self.rt.roam.handle_operator(self.operator_wire(op, **kw))
        return None if rep is None else rep.model_dump(mode="json")

    def roam_wire(self, op: str, *, chooser: str = "juniper", age_s: float = 0.0, **kw) -> bytes:
        """The bytes a roam request arrives as on orion:physical_body:roam:request."""
        source = {"orion": "orion-cortex-exec", "juniper": "orion-hub", "planner": "orion-body-roam"}[chooser]
        req = PhysicalBodyRoamRequestV1(
            request_id=kw.pop("request_id", None) or f"rr-{uuid.uuid4().hex[:8]}",
            correlation_id=kw.pop("correlation_id", None) or str(uuid.uuid4()), op=op, chooser=chooser,
            source_controller=source,
            requested_at=datetime.fromtimestamp(self.clock.wall() - age_s, tz=timezone.utc), **kw)
        return self._wire(req, source)

    def roam_req(self, op: str, **kw) -> dict | None:
        """The status that answers one roam request."""
        st = self.rt.roam.handle_roam_request(self.roam_wire(op, **kw))
        return None if st is None else st.model_dump(mode="json")

    def open_window(self, minutes: int = 30, **kw) -> str:
        """boot -> open a roam window from the panel. Returns the window lease id."""
        if not self.rt.tracker.link_ready:
            self.boot()
        rep = self.operator("open_window", minutes=minutes, **kw)
        assert rep["ok"], rep
        return rep["lease_id"]

    def see(self, cm: int) -> None:
        """What the car's front distance sensor reads from now on (-1: nothing within 2 m, -2: no answer)."""
        self.tr._send_raw(f"#sense {cm} 610 598 604 0 0 0 0 0 0 0 698")
        self.run(0.1)

    def start_roam(self, lease_id: str | None = None, *, chooser: str = "juniper", **kw) -> str:
        """Open a window when none is given, let the camera reflex answer once, start a roam."""
        if self.rt.tracker.hello is None:
            self.boot()
        if self.eyes and not self.tr.sensing and self.rt.tracker.hello.fw == "v2.2":
            self.see(-1)
        lease_id = lease_id or self.open_window()
        self.run(0.2)   # the nav poll starts with the window; the first answer is needed for a start
        st = self.roam_req("start", chooser=chooser, lease_id=lease_id, intent=kw.pop("intent", "see the room"),
                           why=kw.pop("why", "I have not been here"), **kw)
        assert st["accepted"], st
        return st["roam_id"]

    def _sent(self, channel: str) -> list[dict]:
        return [json.loads(b)["payload"] for ch, b in self.pub.sent if ch == channel]

    def statuses(self) -> list[dict]:
        return self._sent(ROAM_STATUS_CHANNEL)

    def replies(self) -> list[dict]:
        return self._sent(OPERATOR_REPLY_CHANNEL)

    def segments(self) -> list[dict]:
        while self.rt.pump_once():
            pass
        return self._sent(ROAM_SEGMENT_CHANNEL)

    def written_since_first_motor_line(self) -> list[str]:
        """Every line written to the Uno from the first motor line on (motor lines, stop, hello)."""
        raw = self.tr.raw_written
        first = next((i for i, line in enumerate(raw) if line.startswith("m ")), len(raw))
        return raw[first:]

    def kill(self) -> None:
        self.tr.kill()
