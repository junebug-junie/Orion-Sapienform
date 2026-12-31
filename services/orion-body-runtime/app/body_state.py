"""Live body tracker: serial facts in, PhysicalBodyStateV1 out.

Honesty rules:
- A leaf is "observed" only from a fresh reading. Old readings become
  "stale" (with their last observed_at), a closed port is "unreachable",
  and a never-seen part is "unknown". Nothing is zeroed or invented.
- battery and e_stop come from the declared Atlas: not_fitted until the
  hardware exists (issues #4448 / #4449).
- control mode/owner always comes from resolve_control_owner, fed from
  what the Uno reports plus which source sent the live command.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from app.serial_protocol import BootBanner, HelloReply, Telemetry
from orion.body_atlas.physical_body_declared import declared_parts_by_role
from orion.embodiment.physical_body_control import ControlInputs, resolve_control_owner
from orion.schemas.physical_body import (
    CHANGE_KIND_PRIORITY, PhysicalBodyLeafV1, PhysicalBodyOrionSessionV1, PhysicalBodyStateV1,
)

SOURCE = "orion-body-runtime"
# Uno telemetry runs ~14-21 Hz. Older than this and we no longer know what it does.
UNO_FRESH_S = 1.0


def _ts(wall: float) -> datetime:
    return datetime.fromtimestamp(wall, tz=timezone.utc)


# ActiveCommand.source of a running roam. Shown as ORION_AUTONOMOUS / orion_cortex.
ROAM_SOURCE = "roam"


@dataclass
class ActiveCommand:
    source: str
    action_id: str
    who: str
    correlation_id: str


@dataclass
class BodyTracker:
    port: str
    node: str = field(default_factory=lambda: os.environ.get("ORION_NODE_NAME") or os.uname().nodename)
    link_open: bool = False
    link_ready: bool = False
    link_last_open_wall: Optional[float] = None
    link_error: Optional[str] = None
    boot: Optional[BootBanner] = None
    boot_wall: Optional[float] = None
    hello: Optional[HelloReply] = None
    telemetry: Optional[Telemetry] = None
    telemetry_wall: Optional[float] = None
    telemetry_mono: Optional[float] = None
    last_ack_rtt_ms: Optional[float] = None
    outbox_unsent: int = 0
    outbox_dropped: int = 0
    network_up: bool = False
    # Phase 4: age (s) of the oldest outbox row still waiting for sql-writer's durable ack.
    # None when durable acks are off (ORION_BODY_REQUIRE_DURABLE_ACK=0): not measured.
    durable_lag_s: Optional[float] = None
    # Phase 4 durability health, same None rule: outbox rows still waiting for an ack, and the
    # acks / rejected ids sql-writer sent since this daemon started.
    outbox_unacked: Optional[int] = None
    acks_received: Optional[int] = None
    rejects_received: Optional[int] = None
    active: Optional[ActiveCommand] = None
    # Phase 3: set by the runtime from senses.camera_leaf / senses.audio_leaf
    # before each snapshot. None = not wired (leaf left out of the state).
    camera: Optional[PhysicalBodyLeafV1] = None
    audio: Optional[PhysicalBodyLeafV1] = None
    # Phase 6: the current (or last) Orion session lease, set by the runtime. None = never armed since start.
    orion_session: Optional[PhysicalBodyOrionSessionV1] = None
    # Phase 6: an RC demonstration is being recorded (an armed session saw mode=rc). Shown as RC_TEACH.
    rc_teach: bool = False

    # --- facts in -------------------------------------------------------
    def on_link(self, open_: bool, wall: float, error: Optional[str] = None) -> None:
        self.link_open = open_
        self.link_error = error
        if open_:
            self.link_last_open_wall = wall
        else:
            self.link_ready = False

    def on_boot(self, b: BootBanner, wall: float) -> None:
        self.boot = b
        self.boot_wall = wall
        self.hello = None
        self.link_ready = False

    def on_hello(self, h: HelloReply) -> None:
        self.hello = h
        self.link_ready = h.proto == 2

    def on_telemetry(self, t: Telemetry, wall: float, mono: float) -> None:
        self.telemetry = t
        self.telemetry_wall = wall
        self.telemetry_mono = mono
        if t.proto == 2 and self.hello is not None and t.session != self.hello.session:
            # Uno rebooted or rotated its session (E_STOP): the session we
            # opened is gone. Nothing sent before this point can drive.
            self.link_ready = False
            self.hello = None

    def telemetry_age(self, mono: float) -> Optional[float]:
        return None if self.telemetry_mono is None else max(0.0, mono - self.telemetry_mono)

    @property
    def proto(self) -> Optional[int]:
        if self.telemetry is not None:
            return self.telemetry.proto
        if self.boot is not None:
            return self.boot.proto
        return None

    # --- state out ------------------------------------------------------
    def control_inputs(self, mono: float) -> tuple[ControlInputs, Optional[str]]:
        """Map Uno-reported mode + command source to the Phase 1 resolver."""
        t = self.telemetry
        age = self.telemetry_age(mono)
        if t is None or age is None or age > UNO_FRESH_S:
            return ControlInputs(), "uno telemetry not fresh; owner unknown, shown as SAFE_IDLE"
        latch_fitted = _latch_fitted()
        note = None
        fault = bool(t.fault)
        if t.mode == "estop" and not latch_fitted:
            fault, note = True, "uno reports estop but Atlas latch not_fitted; treated as fault"
        if t.mode == "pi" and self.active is None:
            fault, note = True, "uno in pi mode with no runtime command in flight"
        a = self.active if t.mode == "pi" else None
        roam = bool(a and a.source == ROAM_SOURCE)
        return (
            ControlInputs(
                e_stop_latched=(t.mode == "estop" and latch_fitted),
                firmware_fault=fault,
                rc_active=(t.mode == "rc"),
                rc_teach=(t.mode == "rc" and self.rc_teach),
                hub_lease_live=bool(a and a.source == "attended_operator"),
                orion_command_live=bool(a and a.source == "orion") or roam,
                # A roam is the autonomous mode: the Pi reflex sends the motor lines, in a window Juniper opened.
                orion_autonomous_enabled=roam,
                hub_lease_id=(f"attended:{a.who}:{a.correlation_id}" if a and a.source == "attended_operator" else None),
                orion_action_id=(a.action_id if a and (a.source == "orion" or roam) else None),
            ),
            note,
        )

    def _estop_leaf(self, t: Optional[Telemetry], t_obs, age: Optional[float]) -> PhysicalBodyLeafV1:
        sense = t.estop if t else None
        if not _latch_fitted():
            return PhysicalBodyLeafV1(
                availability="not_fitted", source="body_atlas:declared",
                reason="STBY latch not fitted (issue #4449); soft stop only",
                value={"firmware_sense": sense},
            )
        if t is None or age is None or age > UNO_FRESH_S:
            return PhysicalBodyLeafV1(availability="unknown", source=SOURCE,
                                      reason="latch fitted; no fresh uno telemetry",
                                      value={"firmware_sense": sense})
        if sense == "latched":
            return PhysicalBodyLeafV1(availability="inhibited", observed_at=t_obs, source=SOURCE,
                                      reason="E_STOP latch engaged; drive cut until local release",
                                      value={"firmware_sense": sense})
        if sense == "ok":
            return PhysicalBodyLeafV1(availability="observed", observed_at=t_obs, source=SOURCE,
                                      value={"firmware_sense": sense})
        return PhysicalBodyLeafV1(availability="unknown", source=SOURCE,
                                  reason="Atlas says latch fitted but firmware sense is compiled off (nf)",
                                  value={"firmware_sense": sense})

    def snapshot(self, wall: float, mono: float) -> PhysicalBodyStateV1:
        now = _ts(wall)
        inputs, note = self.control_inputs(mono)
        owner = resolve_control_owner(inputs)
        t = self.telemetry
        age = self.telemetry_age(mono)
        t_obs = _ts(self.telemetry_wall) if self.telemetry_wall else None

        try:
            load1 = round(os.getloadavg()[0], 2)
        except OSError:
            load1 = None
        pi = PhysicalBodyLeafV1(
            availability="observed", observed_at=now, source=SOURCE,
            value={"node": self.node, "uptime_s": _uptime(), "load1": load1,
                   "outbox_unsent": self.outbox_unsent, "outbox_dropped": self.outbox_dropped,
                   "bus_up": self.network_up, "durable_lag_s": self.durable_lag_s,
                   "outbox_unacked": self.outbox_unacked, "acks_received": self.acks_received,
                   "rejects_received": self.rejects_received},
        )

        if self.link_open:
            serial = PhysicalBodyLeafV1(
                availability="observed", observed_at=now, source=SOURCE,
                value={"port": self.port, "proto": self.proto, "ready": self.link_ready,
                       "session": self.hello.session if self.hello else None,
                       "telemetry_age_ms": None if age is None else round(age * 1000),
                       "last_ack_rtt_ms": self.last_ack_rtt_ms},
            )
        elif self.link_last_open_wall is not None:
            serial = PhysicalBodyLeafV1(
                availability="unreachable", observed_at=_ts(self.link_last_open_wall), source=SOURCE,
                reason=self.link_error or "serial port closed", value={"port": self.port},
            )
        else:
            serial = PhysicalBodyLeafV1(
                availability="unknown", source=SOURCE,
                reason=self.link_error or "serial port never opened", value={"port": self.port},
            )

        if t is None:
            uno = PhysicalBodyLeafV1(availability="unknown", source=SOURCE, reason="no uno telemetry yet")
            motor = PhysicalBodyLeafV1(availability="unknown", source=SOURCE, reason="no uno telemetry yet")
        else:
            fresh = age is not None and age <= UNO_FRESH_S
            avail = "observed" if fresh else "stale"
            reason = None if fresh else f"last uno telemetry {age:.1f}s ago"
            fw = self.hello.fw if self.hello else (self.boot.version if self.boot else None)
            expected = expected_firmware()
            drift = firmware_drift(fw, expected)
            uno_reason = "; ".join(r for r in (reason, drift) if r) or None
            uno = PhysicalBodyLeafV1(
                availability=avail, observed_at=t_obs, source=SOURCE, reason=uno_reason,
                value={"firmware": fw, "firmware_expected": expected,
                       "proto": t.proto, "session": t.session, "boot_reset": self.boot.reset if self.boot else None,
                       "fault": t.fault,
                       # Fault bits the Uno reported when this session opened
                       # (e.g. 2 = watchdog reset). hello clears them on the
                       # Uno, so this is where the evidence survives.
                       "session_open_fault": self.hello.fault if self.hello else None,
                       "up_ms": t.up_ms, "mode": t.mode, "last_seq": t.seq},
            )
            motor = PhysicalBodyLeafV1(
                availability=avail, observed_at=t_obs, source=SOURCE, reason=reason,
                value={"applied_left": t.left, "applied_right": t.right, "steer": t.steer,
                       "throttle": t.throttle, "uno_mode": t.mode},
            )

        battery = PhysicalBodyLeafV1(
            availability="not_fitted", source="body_atlas:declared",
            reason="no battery sense path (Juniper 2026-12-11: this car will never have a meter)",
        )
        e_stop = self._estop_leaf(t, t_obs, age)
        prov = {"producer": SOURCE, "node": self.node, "owner_reason": owner.reason}
        if note:
            prov["note"] = note
        return PhysicalBodyStateV1(
            event_id=f"pbs-{uuid.uuid4().hex}",
            correlation_id=self.active.correlation_id if self.active else None,
            observed_at=now,
            control_mode=owner.mode,
            command_owner=owner.owner,
            pi=pi, uno=uno, serial=serial, motor_driver=motor, battery=battery, e_stop=e_stop,
            camera=self.camera, audio=self.audio,
            active_action_id=self.active.action_id if self.active else None,
            provenance=prov,
            orion_session=self.orion_session,
        )


def expected_firmware() -> Optional[str]:
    """The declared Atlas build the Uno should run (mcu_firmware firmware_expected); None when not declared."""
    return declared_parts_by_role()["mcu_firmware"].facts.get("firmware_expected") or None


def firmware_drift(observed: Optional[str], expected: Optional[str]) -> Optional[str]:
    """A reason when the Uno reports a firmware other than the declared one; None when equal or either is unknown."""
    if not observed or not expected or observed == expected:
        return None
    return f"firmware {observed} differs from expected {expected}"


def _latch_fitted() -> bool:
    return declared_parts_by_role()["e_stop"].facts.get("fitted") == "true"


def signature(s: PhysicalBodyStateV1) -> tuple:
    """What counts as a meaningful change (publish now, not on the heartbeat)."""
    uno_v = s.uno.value or {}
    sess = s.orion_session
    cam_v = (s.camera.value if s.camera is not None and isinstance(s.camera.value, dict) else None) or {}
    return (
        s.control_mode, s.command_owner, s.active_action_id,
        s.pi.availability, s.uno.availability, s.serial.availability, s.motor_driver.availability,
        uno_v.get("session"), uno_v.get("fault"), uno_v.get("mode"), uno_v.get("session_open_fault"),
        (s.serial.value or {}).get("ready"),
        s.camera.availability if s.camera else None,
        s.audio.availability if s.audio else None,
        # Phase 6: the Cortex verb reads these from the published state before it asks for a move, so a
        # change goes out at once, not on the next heartbeat.
        (sess.lease_id, sess.status, sess.moves_used, sess.ended_reason) if sess else None,
        cam_v.get("witness_calibrated"),
    )


def change_events(prev: PhysicalBodyStateV1, cur: PhysicalBodyStateV1) -> list[dict]:
    """Phase 4 change kinds from two successive snapshots (spec §4.1).

    link_lost / link_restored: serial observed <-> unreachable (never-opened "unknown" is neither).
      link_restored carries down_s (last open -> back) when both times are known: an upper bound on the outage,
      since the link dropped some time after it was last seen open (up to one poll later).
    session_opened: the hello session changed to a new one (fw, fw_expected, session_open_fault, boot_reset;
      fw_drift when the Uno's firmware differs from the declared Atlas build).
    control_changed: control_mode changed.
    fault: Uno fault bits went from zero to non-zero.
    """
    out: list[dict] = []
    ps, cs = prev.serial.availability, cur.serial.availability
    if ps == "observed" and cs == "unreachable":
        out.append({"kind": "link_lost", "from": ps, "to": cs, "detail": {"reason": cur.serial.reason}})
    elif ps == "unreachable" and cs == "observed":
        # down_s: from the last moment the link was open (the unreachable leaf's observed_at) to now.
        down = None
        if prev.serial.observed_at is not None and cur.serial.observed_at is not None:
            down = round(max(0.0, (cur.serial.observed_at - prev.serial.observed_at).total_seconds()), 1)
        out.append({"kind": "link_restored", "from": ps, "to": cs,
                    "detail": {} if down is None else {"down_s": down}})
    psess = (prev.serial.value or {}).get("session")
    csess = (cur.serial.value or {}).get("session")
    if csess and csess != psess:
        uv = cur.uno.value or {}
        detail = {"fw": uv.get("firmware"), "session_open_fault": uv.get("session_open_fault"),
                  "boot_reset": uv.get("boot_reset"), "fw_expected": uv.get("firmware_expected")}
        drift = firmware_drift(uv.get("firmware"), uv.get("firmware_expected"))
        if drift:
            detail["fw_drift"] = drift
        out.append({"kind": "session_opened", "from": psess, "to": csess, "detail": detail})
    if prev.control_mode != cur.control_mode:
        out.append({"kind": "control_changed", "from": prev.control_mode, "to": cur.control_mode, "detail": {
            "from_owner": prev.command_owner, "to_owner": cur.command_owner,
            "owner_reason": (cur.provenance or {}).get("owner_reason")}})
    pf = (prev.uno.value or {}).get("fault")
    cf = (cur.uno.value or {}).get("fault")
    if cf and not pf:
        out.append({"kind": "fault", "from": str(pf or 0), "to": str(cf), "detail": {"fault": cf}})
    return out


def with_change(snap: PhysicalBodyStateV1, events: list[dict]) -> PhysicalBodyStateV1:
    """Mark a snapshot as a change row: the first kind in CHANGE_KIND_PRIORITY is primary, the rest
    go in change_detail["also"]."""
    if not events:
        return snap
    ordered = sorted(events, key=lambda e: CHANGE_KIND_PRIORITY.index(e["kind"]))
    primary, rest = ordered[0], ordered[1:]
    detail = dict(primary.get("detail") or {})
    if rest:
        detail["also"] = [{"kind": e["kind"], "from": e.get("from"), "to": e.get("to"),
                           "detail": e.get("detail") or {}} for e in rest]
    data = snap.model_dump()
    data.update(change_kind=primary["kind"],
                change_from=None if primary.get("from") is None else str(primary["from"]),
                change_to=None if primary.get("to") is None else str(primary["to"]),
                change_detail=detail)
    return PhysicalBodyStateV1.model_validate(data)


def _uptime() -> Optional[float]:
    try:
        with open("/proc/uptime", encoding="ascii") as fh:
            return round(float(fh.read().split()[0]), 1)
    except (OSError, ValueError):
        return None
