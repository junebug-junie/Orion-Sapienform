"""Build one PhysicalBodyState from the last Uno line and the Atlas facts.

Battery sense and the E_STOP latch stay ``not_fitted`` while Atlas says so.
Firmware ``mode=pi`` is the attended serial path or a TTL that has not
expired. It is not an Orion lease, so the owner stays ``none``.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from app.freshness import classify_age
from app.serial_protocol import Telemetry
from orion.body_atlas.physical_body_declared import declared_parts_by_role
from orion.embodiment.physical_body_control import ControlInputs, resolve_control_owner
from orion.schemas.physical_body import PhysicalBodyLeafV1, PhysicalBodyStateV1


def _leaf(
    availability: str,
    source: str,
    *,
    observed_at: datetime | None = None,
    reason: str | None = None,
    value: object | None = None,
) -> PhysicalBodyLeafV1:
    return PhysicalBodyLeafV1(
        availability=availability,  # type: ignore[arg-type]
        observed_at=observed_at,
        source=source,
        reason=reason,
        value=value,
    )


def _not_fitted_leaf(role: str, source: str, reason: str) -> PhysicalBodyLeafV1:
    part = declared_parts_by_role().get(role)
    if part is not None and part.evidence == "not_fitted":
        return _leaf("not_fitted", source, reason=reason)
    # Declared present, but this process did not measure it. Do not invent a reading.
    return _leaf("unknown", source, reason=reason)


def build_body_state(
    *,
    now: datetime,
    telemetry: Telemetry | None,
    telemetry_at: datetime | None,
    boot_version: str | None,
    session_id: str,
    telemetry_seq: int,
    firmware_fault: bool,
) -> PhysicalBodyStateV1:
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    age_s: float | None = None
    if telemetry is not None and telemetry_at is not None:
        if telemetry_at.tzinfo is None:
            telemetry_at = telemetry_at.replace(tzinfo=timezone.utc)
        age_s = (now - telemetry_at).total_seconds()
    serial_avail = classify_age(age_s)
    last_at = telemetry_at if serial_avail in ("observed", "stale", "unreachable") else None
    age_reason = None if serial_avail == "observed" else (
        "no telemetry yet" if age_s is None else f"telemetry_age_s={age_s:.3f}"
    )

    fresh_rc = (
        telemetry is not None
        and telemetry.mode == "rc"
        and serial_avail == "observed"
    )
    owner = resolve_control_owner(
        ControlInputs(
            e_stop_latched=False,
            firmware_fault=firmware_fault,
            rc_active=fresh_rc,
        )
    )
    motor_value = None
    if telemetry is not None:
        motor_value = {
            "firmware_mode": telemetry.mode,
            "left": telemetry.left,
            "right": telemetry.right,
            "steer": telemetry.steer,
            "throttle": telemetry.throttle,
        }
    banner = boot_version or "unseen"
    return PhysicalBodyStateV1(
        event_id=str(uuid.uuid4()),
        observed_at=now,
        generated_at=now,
        control_mode=owner.mode,
        command_owner=owner.owner,
        pi=_leaf(
            "observed",
            "orion-body-runtime",
            observed_at=now,
            value={"process": "orion-body-runtime"},
        ),
        uno=_leaf(
            serial_avail,
            "firmware:orion-body-uno",
            observed_at=last_at,
            reason=age_reason,
            value={"boot_banner": banner},
        ),
        serial=_leaf(
            serial_avail,
            "serial:/dev/ttyUSB0",
            observed_at=last_at,
            reason=age_reason,
            value={"wire": "uno-line", "boot_banner": banner},
        ),
        motor_driver=_leaf(
            serial_avail,
            "serial:orion-body-uno",
            observed_at=last_at,
            reason=age_reason,
            value=motor_value,
        ),
        battery=_not_fitted_leaf(
            "battery_telemetry",
            "atlas:process:battery-sense",
            "battery sense not fitted; no voltage invented",
        ),
        e_stop=_not_fitted_leaf(
            "e_stop",
            "atlas:process:e-stop-latch",
            "E_STOP latch not fitted (issue #4449); soft stop is not a latch",
        ),
        camera=_leaf(
            "unknown",
            "orion-body-runtime",
            reason="camera is not sampled by this process",
        ),
        audio=_not_fitted_leaf(
            "microphone",
            "atlas:sensor:mic:hermes",
            "microphone not fitted",
        ),
        provenance={
            "wire": "uno-line",
            "boot_banner": banner,
            "session_id": session_id,
            "telemetry_seq": str(telemetry_seq),
            "firmware_mode": telemetry.mode if telemetry else "none",
            "orion_motion": "refused_until_estop_fitted",
            "freshness_rule": "0.5s_observed_3s_stale_else_unreachable",
            "owner_reason": owner.reason,
        },
    )


def age_datetime(now: datetime, age_s: float) -> datetime:
    return now - timedelta(seconds=age_s)
