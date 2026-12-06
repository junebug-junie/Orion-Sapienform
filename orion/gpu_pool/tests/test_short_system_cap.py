"""Short system-cap arm / floor refuse (Orion r2/r3 on PR #4454)."""
from __future__ import annotations

from orion.gpu_pool.short_system_cap import (
    REFUSE_ARMED_NON_SMOKE,
    REFUSE_UNARMED,
    SYSTEM_MAX_HOLD_FLOOR_SEC,
    below_system_hold_floor,
    hold_caps_view,
    refuse_system_hold,
)


def test_production_default_is_above_the_floor():
    assert not below_system_hold_floor(9000)
    assert below_system_hold_floor(90)
    assert not below_system_hold_floor(None)
    assert SYSTEM_MAX_HOLD_FLOOR_SEC == 600.0
    # Floor follows a reconfigured grace when passed through.
    assert not below_system_hold_floor(500, floor_sec=400)
    assert below_system_hold_floor(500, floor_sec=600)


def test_unarmed_below_floor_refuses_every_system_hold():
    assert refuse_system_hold(
        system_max_hold_sec=90, armed=False, holder="verify-live:4418", kind="hold",
    ) == REFUSE_UNARMED
    assert refuse_system_hold(
        system_max_hold_sec=90, armed=False, holder="durable-runs:sitting", kind="hold",
    ) == REFUSE_UNARMED


def test_armed_below_floor_allows_smoke_and_refuses_new_sitting():
    assert refuse_system_hold(
        system_max_hold_sec=90, armed=True, holder="verify-live:4418", kind="hold",
    ) is None
    assert refuse_system_hold(
        system_max_hold_sec=90, armed=True,
        holder="durable-runs:session-roundup-20261206T0300", kind="hold",
    ) == REFUSE_ARMED_NON_SMOKE


def test_armed_allows_durable_recovery_reacquire():
    assert refuse_system_hold(
        system_max_hold_sec=90, armed=True,
        holder="durable-runs:session-roundup-20261206T0300", kind="hold",
        recovery=True,
    ) is None
    # Recovery flag does not open the door for non-durable holders.
    assert refuse_system_hold(
        system_max_hold_sec=90, armed=True, holder="http:anthropic", kind="hold",
        recovery=True,
    ) == REFUSE_ARMED_NON_SMOKE


def test_one_shot_system_requests_are_not_gated():
    assert refuse_system_hold(
        system_max_hold_sec=90, armed=True, holder="durable-runs:x", kind="request",
    ) is None


def test_above_floor_never_refuses():
    assert refuse_system_hold(
        system_max_hold_sec=9000, armed=False, holder="durable-runs:x", kind="hold",
    ) is None


def test_hold_caps_view_marks_unarmed_alarm():
    view = hold_caps_view(
        background_max_hold_sec=9000, system_max_hold_sec=90, armed=False,
    )
    assert view["short_system_cap_unarmed_alarm"] is True
    assert view["refuse_new_system_holds"] == "all"
    assert view["system_max_hold_floor_sec"] == 600.0
    armed = hold_caps_view(
        background_max_hold_sec=9000, system_max_hold_sec=90, armed=True, floor_sec=900,
    )
    assert armed["short_system_cap_unarmed_alarm"] is False
    assert armed["refuse_new_system_holds"] == "non_smoke_except_recovery"
    assert armed["system_max_hold_floor_sec"] == 900.0
    normal = hold_caps_view(
        background_max_hold_sec=9000, system_max_hold_sec=9000, armed=False,
    )
    assert normal["short_system_cap_unarmed_alarm"] is False
    assert normal["refuse_new_system_holds"] is None
