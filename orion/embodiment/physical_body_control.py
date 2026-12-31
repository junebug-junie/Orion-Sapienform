"""Control-owner arbitration for the physical body (Phase 1 contract).

Precedence matches embodiment architecture v2 §5. This module is pure: no serial
I/O, no Hub lease minting, no Orion motion admit. Phase 2 runtime will call
``resolve_control_owner`` from live inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from orion.schemas.physical_body import CommandOwner, ControlMode, PhysicalBodyControlOwnerV1


@dataclass(frozen=True)
class ControlInputs:
    """Observed facts that select the single motor owner.

    Silence is fail-closed for Orion motion: all-false defaults resolve to
    SAFE_IDLE / owner none, and ``orion_may_issue_command`` is False until a
    live ``orion_command_live`` (or autonomous) fact is set.

    ``e_stop_latched`` is only for a fitted hardware latch sense (or an
    electrical override that the runtime can read). Soft ``stop``, RC center,
    and TTL expiry must **not** set it — those stay SAFE_IDLE / RC_CONTROL.
    """

    e_stop_latched: bool = False
    firmware_fault: bool = False
    rc_active: bool = False
    rc_teach: bool = False
    hub_lease_live: bool = False
    orion_command_live: bool = False
    orion_autonomous_enabled: bool = False
    hub_lease_id: str | None = None
    orion_action_id: str | None = None


# Precedence (highest first). ``resolve_control_owner`` walks this table only —
# do not restate the order in a separate if/elif chain.
_PRECEDENCE: tuple[tuple[str, Callable[[ControlInputs], bool], ControlMode, CommandOwner, str], ...] = (
    (
        "e_stop",
        lambda i: i.e_stop_latched,
        "E_STOP",
        "hardware_estop",
        "hardware E_STOP latched; drive inhibited pending local clear",
    ),
    (
        "firmware_fault",
        lambda i: i.firmware_fault,
        "SAFE_IDLE",
        "none",
        "firmware fault/watchdog; motors held neutral",
    ),
    (
        "rc_teach",
        lambda i: i.rc_teach,
        "RC_TEACH",
        "physical_rc",
        "RC_TEACH active; recording demonstration",
    ),
    (
        "rc_active",
        lambda i: i.rc_active,
        "RC_CONTROL",
        "physical_rc",
        "physical RC sticks active; Orion/Hub leases revoked for motors",
    ),
    (
        "hub_lease",
        lambda i: i.hub_lease_live,
        "HUB_MANUAL",
        "hub_lease",
        "Hub manual lease live",
    ),
    (
        "orion_autonomous",
        lambda i: i.orion_autonomous_enabled and i.orion_command_live,
        "ORION_AUTONOMOUS",
        "orion_cortex",
        "operator-enabled autonomous lease with live goal",
    ),
    (
        "orion_command",
        lambda i: i.orion_command_live,
        "ORION_COMMAND",
        "orion_cortex",
        "bounded Orion command live",
    ),
    (
        "idle",
        lambda i: True,
        "SAFE_IDLE",
        "none",
        "no higher owner; motors neutral",
    ),
)


def legal_mode_owner_pairs() -> frozenset[tuple[ControlMode, CommandOwner]]:
    """Legal (mode, owner) pairs derived from ``_PRECEDENCE`` only.

    Bus-bound ``PhysicalBodyStateV1`` / ``PhysicalBodyControlOwnerV1`` must reject
    any other pairing so a sql-writer row cannot disagree with the resolver.
    """

    return frozenset((mode, owner) for _k, _p, mode, owner, _r in _PRECEDENCE)


def resolve_control_owner(
    inputs: ControlInputs,
    *,
    body_id: str = "orion-body",
) -> PhysicalBodyControlOwnerV1:
    """Return exactly one mode/owner. Orion cannot clear E_STOP or outrank RC."""

    mode: ControlMode = "SAFE_IDLE"
    owner: CommandOwner = "none"
    reason = "no higher owner; motors neutral"
    for _key, pred, cand_mode, cand_owner, cand_reason in _PRECEDENCE:
        if pred(inputs):
            mode, owner, reason = cand_mode, cand_owner, cand_reason
            break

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
