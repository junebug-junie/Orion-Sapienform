"""Control-owner arbitration for the physical body (Phase 1 contract).

Precedence matches embodiment architecture v2 §5. This module is pure: no serial
I/O, no Hub lease minting, no Orion motion admit. Phase 2 runtime will call
``resolve_control_owner`` from live inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

from orion.schemas.physical_body import CommandOwner, ControlMode, PhysicalBodyControlOwnerV1


@dataclass(frozen=True)
class ControlInputs:
    """Observed facts that select the single motor owner."""

    e_stop_latched: bool = False
    firmware_fault: bool = False
    rc_active: bool = False
    rc_teach: bool = False
    hub_lease_live: bool = False
    orion_command_live: bool = False
    orion_autonomous_enabled: bool = False
    hub_lease_id: str | None = None
    orion_action_id: str | None = None


# Precedence (highest first): E_STOP → firmware fault stop → RC → Hub → Orion → idle.
_PRECEDENCE: tuple[tuple[str, ControlMode, CommandOwner], ...] = (
    ("e_stop", "E_STOP", "hardware_estop"),
    ("firmware_fault", "SAFE_IDLE", "none"),
    ("rc_teach", "RC_TEACH", "physical_rc"),
    ("rc_active", "RC_CONTROL", "physical_rc"),
    ("hub_lease", "HUB_MANUAL", "hub_lease"),
    ("orion_autonomous", "ORION_AUTONOMOUS", "orion_cortex"),
    ("orion_command", "ORION_COMMAND", "orion_cortex"),
    ("idle", "SAFE_IDLE", "none"),
)


def resolve_control_owner(
    inputs: ControlInputs,
    *,
    body_id: str = "orion-body",
) -> PhysicalBodyControlOwnerV1:
    """Return exactly one mode/owner. Orion cannot clear E_STOP or outrank RC."""

    if inputs.e_stop_latched:
        mode: ControlMode = "E_STOP"
        owner: CommandOwner = "hardware_estop"
        reason = "hardware E_STOP latched; drive inhibited pending local clear"
    elif inputs.firmware_fault:
        mode, owner = "SAFE_IDLE", "none"
        reason = "firmware fault/watchdog; motors held neutral"
    elif inputs.rc_teach:
        mode, owner = "RC_TEACH", "physical_rc"
        reason = "RC_TEACH active; recording demonstration"
    elif inputs.rc_active:
        mode, owner = "RC_CONTROL", "physical_rc"
        reason = "physical RC sticks active; Orion/Hub leases revoked for motors"
    elif inputs.hub_lease_live:
        mode, owner = "HUB_MANUAL", "hub_lease"
        reason = "Hub manual lease live"
    elif inputs.orion_autonomous_enabled and inputs.orion_command_live:
        mode, owner = "ORION_AUTONOMOUS", "orion_cortex"
        reason = "operator-enabled autonomous lease with live goal"
    elif inputs.orion_command_live:
        mode, owner = "ORION_COMMAND", "orion_cortex"
        reason = "bounded Orion command live"
    else:
        mode, owner = "SAFE_IDLE", "none"
        reason = "no higher owner; motors neutral"

    return PhysicalBodyControlOwnerV1(
        body_id=body_id,
        mode=mode,
        owner=owner,
        e_stop_latched=inputs.e_stop_latched,
        hub_lease_id=inputs.hub_lease_id if mode == "HUB_MANUAL" else None,
        orion_action_id=(
            inputs.orion_action_id
            if mode in ("ORION_COMMAND", "ORION_AUTONOMOUS")
            else None
        ),
        reason=reason,
    )


def orion_may_issue_command(owner: PhysicalBodyControlOwnerV1) -> bool:
    """Orion motion only when Cortex owns motors and E_STOP is clear."""

    return (
        not owner.e_stop_latched
        and owner.owner == "orion_cortex"
        and owner.mode in ("ORION_COMMAND", "ORION_AUTONOMOUS")
    )
