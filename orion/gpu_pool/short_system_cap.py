"""Short system-priority hold-cap windows (H6 smoke / issue #4418).

A point-in-time ``/v1/pool`` check cannot stop a sitting that starts *inside* a
short-cap window. The pool itself must refuse new system holds while the
effective ``system_max_hold_sec`` sits below the floor, unless an operator has
explicitly armed the window (and then only the smoke holder prefix may acquire).

No ``LeaseView.holder`` change: refuse happens at admit time in the runtime,
where the request already carries ``holder``.
"""
from __future__ import annotations

# Default floor when no grace is passed: mirrors Defaults.hold_clawback_grace_sec (600).
# Runtime should pass ``hold_clawback_grace_sec`` so the floor follows that config field.
SYSTEM_MAX_HOLD_FLOOR_SEC = 600.0
# Only holders with this prefix may *start* a system hold while a short cap is armed.
# Operator-trust: the caller supplies holder; renaming past this prefix is deliberate trust
# (smoke scripts / operator tooling), not a capability boundary.
SMOKE_HOLDER_PREFIX = "verify-live:"
DURABLE_HOLDER_PREFIX = "durable-runs:"

# Admit refusal reasons (stable strings for tests and smoke).
REFUSE_UNARMED = "short_system_cap_unarmed"
REFUSE_ARMED_NON_SMOKE = "short_system_cap_armed"


def below_system_hold_floor(
    system_max_hold_sec: float | None,
    floor_sec: float = SYSTEM_MAX_HOLD_FLOOR_SEC,
) -> bool:
    """True when the effective system H6 clock is set and under the floor."""
    return system_max_hold_sec is not None and float(system_max_hold_sec) < float(floor_sec)


def refuse_system_hold(
    *,
    system_max_hold_sec: float | None,
    armed: bool,
    holder: str | None,
    kind: str | None,
    floor_sec: float = SYSTEM_MAX_HOLD_FLOOR_SEC,
    recovery: bool = False,
) -> str | None:
    """Why a new system-priority lease must not be admitted, or None to allow.

    Only holds are gated (one-shot system requests stay normal). Below the floor:
    unarmed refuses every system hold; armed allows ``verify-live:`` smoke holders and
    durable-run **recovery** re-acquires (``recovery=True``: holder was H6-recalled
    this armed window). New sittings stay refused while armed.
    """
    if kind != "hold":
        return None
    if not below_system_hold_floor(system_max_hold_sec, floor_sec=floor_sec):
        return None
    if not armed:
        return REFUSE_UNARMED
    if str(holder or "").startswith(SMOKE_HOLDER_PREFIX):
        return None
    if recovery and str(holder or "").startswith(DURABLE_HOLDER_PREFIX):
        return None
    return REFUSE_ARMED_NON_SMOKE


def hold_caps_view(
    *,
    background_max_hold_sec: float | None,
    system_max_hold_sec: float | None,
    armed: bool,
    floor_sec: float = SYSTEM_MAX_HOLD_FLOOR_SEC,
) -> dict:
    """Shape for ``GET /health`` ``hold_caps`` (short-cap smoke + forgotten-edit alarm)."""
    below = below_system_hold_floor(system_max_hold_sec, floor_sec=floor_sec)
    unarmed_alarm = below and not armed
    if not below:
        refuse = None
    elif armed:
        refuse = "non_smoke_except_recovery"
    else:
        refuse = "all"
    return {
        "background_max_hold_sec": background_max_hold_sec,
        "system_max_hold_sec": system_max_hold_sec,
        "system_max_hold_floor_sec": float(floor_sec),
        "short_system_cap_armed": bool(armed),
        "short_system_cap_below_floor": below,
        "short_system_cap_unarmed_alarm": unarmed_alarm,
        "refuse_new_system_holds": refuse,
    }
