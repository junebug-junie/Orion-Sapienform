"""Motion gates for the Pi. Local stop and RC are not Orion motion.

The flashed Uno already drops a Pi command when its TTL ends, and RC sticks
win on the board. This module is the Pi-side half: a repeated command id,
a dead serial link, a down bus with nothing remembered, or a missing E_STOP
latch must not produce motor bytes. Attended ``nudge`` does not call this.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from app.serial_protocol import format_motor, format_stop
from orion.body_atlas.physical_body_declared import declared_parts_by_role
from orion.schemas.physical_body import PhysicalBodyCommandV1


def e_stop_latch_fitted() -> bool:
    """True only when Atlas says the hardware latch is fitted.

    Soft stop, RC center, and TTL expiry are not a latch. Issue #4449 stays
    open until that fact changes from a real fit, not from this function.
    """

    declared = declared_parts_by_role().get("e_stop")
    return bool(declared and declared.facts.get("fitted") == "true")


def exploration_without_telemetry_allowed() -> bool:
    """Phase 7 stay-closed. The declared fact is the switch, and it is false."""

    part = declared_parts_by_role().get("battery_telemetry")
    if part is None:
        return False
    return part.facts.get("exploration_without_telemetry_default") == "true"


@dataclass(frozen=True)
class AdmitDecision:
    status: str
    reason: str
    serial_bytes: bytes


def admit_orion_motion(
    command: PhysicalBodyCommandV1,
    *,
    now: datetime,
    network_up: bool,
    dedupe_ids: set[str],
    serial_availability: str,
    firmware_mode: str,
    autonomous: bool = False,
) -> AdmitDecision:
    """Decide whether this command may become one ``m`` line.

    The latch fact comes only from Atlas. There is no argument and no
    environment switch that can mark it fitted.
    """

    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    issued = command.issued_at
    if issued.tzinfo is None:
        issued = issued.replace(tzinfo=timezone.utc)
    expires = issued + timedelta(milliseconds=command.ttl_ms)
    if now > expires:
        return AdmitDecision("timeout", "command_expired", b"")
    if command.command_id in dedupe_ids:
        return AdmitDecision("rejected", "replayed_command_id", b"")
    if serial_availability != "observed":
        return AdmitDecision("rejected", f"serial_{serial_availability}", b"")
    if firmware_mode == "rc":
        return AdmitDecision("interrupted_manual_takeover", "rc_owns_motors", b"")
    if not network_up:
        if len(dedupe_ids) == 0:
            return AdmitDecision("rejected", "no_network_empty_dedupe", b"")
        return AdmitDecision("rejected", "no_network", b"")
    if autonomous and not exploration_without_telemetry_allowed():
        return AdmitDecision("rejected", "exploration_without_telemetry", b"")
    if not e_stop_latch_fitted():
        return AdmitDecision("rejected", "e_stop_not_fitted", b"")
    try:
        payload = format_motor(command.left_speed, command.right_speed, command.ttl_ms)
    except ValueError as exc:
        return AdmitDecision("rejected", f"motor_range:{exc}", b"")
    return AdmitDecision("accepted", "admitted_once", payload)


class SerialMotionGuard:
    """Holds at most one motor line, and drops it on disconnect or expiry.

    ``bytes_after_reconnect`` never returns that line. A reconnect is not a
    retry. Local ``stop`` still works with the bus down; it does not consult
    the network.
    """

    def __init__(self) -> None:
        self._pending: bytes | None = None
        self._deadline_s: float | None = None

    def note_sent(self, payload: bytes, *, deadline_s: float) -> None:
        self._pending = payload
        self._deadline_s = deadline_s

    def disconnect(self) -> None:
        self._pending = None
        self._deadline_s = None

    def bytes_after_reconnect(self) -> bytes:
        self._pending = None
        self._deadline_s = None
        return b""

    def take_expiry_stop(self, now_s: float) -> bytes:
        if self._pending is None or self._deadline_s is None:
            return b""
        if now_s < self._deadline_s:
            return b""
        self._pending = None
        self._deadline_s = None
        return format_stop()

    def local_stop(self) -> bytes:
        """Neutral the motors. Allowed with an empty dedupe store and no bus."""

        self._pending = None
        self._deadline_s = None
        return format_stop()

    def bytes_while_rc(self, requested: bytes, firmware_mode: str) -> bytes:
        """RC on the wire means the Pi must not add a motor line."""

        if firmware_mode == "rc":
            return b""
        return requested
