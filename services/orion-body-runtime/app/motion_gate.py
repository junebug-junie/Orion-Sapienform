"""Motion admission: the one place that decides whether the Pi may send "m".

Every motion request passes here before a byte reaches the Uno. The firmware
re-checks session / seq / range / E_STOP on its side, so a gate bug alone
cannot drive the car with a stale or replayed command.

Sources:
- attended_operator: a human at Hermes with --i-am-present (the attended
  lab path; wiring doc section 5). Shown on the bus as HUB_MANUAL with an
  "attended:" lease id until the Hub lease ships.
  A jog from the Hub panel is this source too (free roam spec 2026-12-25). Nobody
  is at the car then: the open roam window stands in for --i-am-present. That
  is Juniper's written waiver in docs/hardware/orion-body-wiring.md section 5.
- orion: Cortex-issued motion (Phase 6). It needs the live session lease the
  Pi minted when Juniper armed a session at the car. A request with no lease id
  is refused no_orion_lease; a lease id the Pi does not hold live is refused
  lease_unknown. The runtime's admission steps (app/runtime.py admit_orion:
  request age, lease, RC freshness, gap, effort) run before this gate and
  answer with the "admission:" prefix; the two lease checks here are the
  backstop for any caller that skips them.

  The lease replaced the Phase 2 blank-store rule (dedupe_store_blank_network_down
  / dedupe_authority_unavailable): the lease lives in the Pi store, so a blank
  store holds none and every Orion request is refused until a new arm (Phase 6
  spec 6.1 "Why this also settles dedupe"). The action_id check is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from app.serial_protocol import MAX_SPEED, check_motor

Source = Literal["attended_operator", "orion"]

# Telemetry older than this means we cannot see what the Uno is doing.
TELEMETRY_FRESH_S = 0.5


@dataclass(frozen=True)
class MotionRequest:
    source: str
    action_id: str
    left: int
    right: int
    ttl_ms: int
    correlation_id: str
    who: str = "unknown"
    i_am_present: bool = False
    orion_lease_id: Optional[str] = None
    # Orion's reason in its own words, copied onto every outcome row of the action. Never read by the gate.
    why: Optional[str] = None
    # A jog from the Hub panel: allowed with nobody at the car while a roam window is open.
    via_window: bool = False
    # A jog longer than one motor line: the whole length. The runtime re-sends the line until it is over.
    total_ms: Optional[int] = None


@dataclass(frozen=True)
class GateView:
    link_ready: bool          # port open, proto 2, hello answered for the current session
    proto: Optional[int]
    telemetry_age_s: Optional[float]
    uno_mode: Optional[str]   # stop | rc | pi | estop
    uno_fault: int
    busy: bool                # a command is already in flight
    prior_status: Optional[str]  # store status for this action_id, if any
    # The request's orion_lease_id is the live session lease this runtime holds (Phase 6).
    orion_lease_live: bool = False
    # A roam window is open (lease id "window:...", live).
    window_live: bool = False
    # The speed cap of the firmware on the car (serial_protocol.speed_cap_for).
    speed_cap: int = MAX_SPEED


@dataclass(frozen=True)
class Admission:
    ok: bool
    reason: str


def admit(req: MotionRequest, view: GateView) -> Admission:
    if req.source not in ("attended_operator", "orion"):
        return Admission(False, "unknown_source")
    if req.source == "attended_operator" and not req.i_am_present and not (req.via_window and view.window_live):
        return Admission(False, "operator_not_present")
    if not req.action_id or not req.correlation_id:
        return Admission(False, "missing_ids")
    if view.prior_status is not None:
        return Admission(False, f"duplicate_action_id:{view.prior_status}")
    if req.source == "orion":
        if not req.orion_lease_id:
            return Admission(False, "no_orion_lease")
        if not view.orion_lease_live:
            return Admission(False, "lease_unknown")
    if not view.link_ready:
        if view.proto == 1:
            return Admission(False, "firmware_proto_1_reflash_required")
        return Admission(False, "link_not_ready")
    if view.telemetry_age_s is None or view.telemetry_age_s > TELEMETRY_FRESH_S:
        return Admission(False, "telemetry_stale")
    if view.uno_mode == "estop":
        return Admission(False, "estop_latched")
    if view.uno_mode == "rc":
        return Admission(False, "rc_owns_motors")
    if view.uno_fault:
        return Admission(False, "uno_fault")
    if view.busy:
        return Admission(False, "busy")
    try:
        check_motor(req.left, req.right, req.ttl_ms, view.speed_cap)
    except ValueError:
        return Admission(False, "range")
    return Admission(True, "admitted")
