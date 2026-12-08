"""Motion admission: the one place that decides whether the Pi may send "m".

Every motion request passes here before a byte reaches the Uno. The firmware
re-checks session / seq / range / E_STOP on its side, so a gate bug alone
cannot drive the car with a stale or replayed command.

Sources:
- attended_operator: a human at Hermes with --i-am-present (the attended
  lab path; wiring doc section 5). Shown on the bus as HUB_MANUAL with an
  "attended:" lease id until the Hub lease ships.
- orion: Cortex-issued motion. No Cortex lease exists before Phase 6, so this
  source is always refused today with reason no_orion_lease. The blank-store
  rule is checked first so it is tested now and cannot be forgotten later.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from app.serial_protocol import check_motor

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


@dataclass(frozen=True)
class GateView:
    link_ready: bool          # port open, proto 2, hello answered for the current session
    proto: Optional[int]
    telemetry_age_s: Optional[float]
    uno_mode: Optional[str]   # stop | rc | pi | estop
    uno_fault: int
    busy: bool                # a command is already in flight
    network_up: bool
    dedupe_known: bool
    prior_status: Optional[str]  # store status for this action_id, if any


@dataclass(frozen=True)
class Admission:
    ok: bool
    reason: str


def admit(req: MotionRequest, view: GateView) -> Admission:
    if req.source not in ("attended_operator", "orion"):
        return Admission(False, "unknown_source")
    if req.source == "attended_operator" and not req.i_am_present:
        return Admission(False, "operator_not_present")
    if not req.action_id or not req.correlation_id:
        return Admission(False, "missing_ids")
    if view.prior_status is not None:
        return Admission(False, f"duplicate_action_id:{view.prior_status}")
    if req.source == "orion":
        # Locked dedupe rule (architecture v2 section 10.2): blank local store
        # and no network -> refuse. With network up the authority is
        # PostgreSQL (Phase 4); not wired yet, so a blank store is refused too.
        if not view.dedupe_known:
            return Admission(
                False,
                "dedupe_store_blank_network_down" if not view.network_up else "dedupe_authority_unavailable",
            )
        if not req.orion_lease_id:
            return Admission(False, "no_orion_lease")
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
        check_motor(req.left, req.right, req.ttl_ms)
    except ValueError:
        return Admission(False, "range")
    return Admission(True, "admitted")
