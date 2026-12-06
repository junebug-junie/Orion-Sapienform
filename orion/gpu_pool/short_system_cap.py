"""Short system-priority hold-cap windows (H6 smoke / issue #4418).

A point-in-time ``/v1/pool`` check cannot stop a sitting that starts *inside* a
short-cap window. The pool itself must refuse new system holds while the
effective ``system_max_hold_sec`` sits below the floor, unless an operator has
explicitly armed the window (and then only the smoke holder prefix may acquire).

No ``LeaseView.holder`` change: refuse happens at admit time in the runtime,
where the request already carries ``holder``.
"""
from __future__ import annotations

# Below this, system H6 is a short-cap window (smoke uses ~90 s; production is 9000).
SYSTEM_MAX_HOLD_FLOOR_SEC = 600.0
# Only holders with this prefix may acquire a system hold while a short cap is armed.
SMOKE_HOLDER_PREFIX = "verify-live:"

# Admit refusal reasons (stable strings for tests and smoke).
REFUSE_UNARMED = "short_system_cap_unarmed"
REFUSE_ARMED_NON_SMOKE = "short_system_cap_armed"


def below_system_hold_floor(system_max_hold_sec: float | None) -> bool:
    """True when the effective system H6 clock is set and under the floor."""
    return system_max_hold_sec is not None and float(system_max_hold_sec) < SYSTEM_MAX_HOLD_FLOOR_SEC


def refuse_system_hold(
    *,
    system_max_hold_sec: float | None,
    armed: bool,
    holder: str | None,
    kind: str | None,
) -> str | None:
    """Why a new system-priority lease must not be admitted, or None to allow.

    Only holds are gated (one-shot system requests stay normal). Below the floor:
    unarmed refuses every system hold; armed allows only ``verify-live:`` holders.
    """
    if kind != "hold":
        return None
    if not below_system_hold_floor(system_max_hold_sec):
        return None
    if not armed:
        return REFUSE_UNARMED
    if not str(holder or "").startswith(SMOKE_HOLDER_PREFIX):
        return REFUSE_ARMED_NON_SMOKE
    return None


def hold_caps_view(
    *,
    background_max_hold_sec: float | None,
    system_max_hold_sec: float | None,
    armed: bool,
) -> dict:
    """Shape for ``GET /health`` ``hold_caps`` (short-cap smoke + forgotten-edit alarm)."""
    below = below_system_hold_floor(system_max_hold_sec)
    unarmed_alarm = below and not armed
    if not below:
        refuse = None
    elif armed:
        refuse = "non_smoke"
    else:
        refuse = "all"
    return {
        "background_max_hold_sec": background_max_hold_sec,
        "system_max_hold_sec": system_max_hold_sec,
        "system_max_hold_floor_sec": SYSTEM_MAX_HOLD_FLOOR_SEC,
        "short_system_cap_armed": bool(armed),
        "short_system_cap_below_floor": below,
        "short_system_cap_unarmed_alarm": unarmed_alarm,
        "refuse_new_system_holds": refuse,
    }
