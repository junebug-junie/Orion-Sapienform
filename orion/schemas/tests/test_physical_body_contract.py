"""Phase 1 physical-body schema contracts.

Pins honest availability (not_fitted ≠ unknown), single control owner, and
unknown outcomes not treated as success. Live publish remains Phase 2.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from orion.embodiment.physical_body_control import (
    ControlInputs,
    orion_may_issue_command,
    resolve_control_owner,
)
from orion.schemas.physical_body import (
    PHYSICAL_BODY_ACTION_REQUEST_KIND,
    PHYSICAL_BODY_COMMAND_KIND,
    PHYSICAL_BODY_OUTCOME_KIND,
    PHYSICAL_BODY_STATE_KIND,
    PhysicalBodyActionRequestV1,
    PhysicalBodyCommandV1,
    PhysicalBodyLeafV1,
    PhysicalBodyOutcomeV1,
    PhysicalBodyStateV1,
)  # PhysicalBodyLeafV1 used by observed_at contract tests
from orion.schemas.registry import SCHEMA_REGISTRY, resolve


def _now() -> datetime:
    return datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)


def _leaf(availability: str, *, source: str = "test") -> PhysicalBodyLeafV1:
    return PhysicalBodyLeafV1(
        availability=availability,  # type: ignore[arg-type]
        observed_at=_now() if availability == "observed" else None,
        source=source,
        reason=None if availability == "observed" else availability,
    )


def test_schemas_registered_in_both_maps() -> None:
    for name, kind in (
        ("PhysicalBodyStateV1", PHYSICAL_BODY_STATE_KIND),
        ("PhysicalBodyActionRequestV1", PHYSICAL_BODY_ACTION_REQUEST_KIND),
        ("PhysicalBodyCommandV1", PHYSICAL_BODY_COMMAND_KIND),
        ("PhysicalBodyOutcomeV1", PHYSICAL_BODY_OUTCOME_KIND),
        ("PhysicalBodyControlOwnerV1", "physical_body.control_owner.v1"),
    ):
        assert resolve(name).__name__ == name
        assert SCHEMA_REGISTRY[name].kind == kind
        assert SCHEMA_REGISTRY[name].model is resolve(name)


def test_battery_not_fitted_is_distinct_from_unknown() -> None:
    state = PhysicalBodyStateV1(
        event_id="evt-1",
        observed_at=_now(),
        control_mode="SAFE_IDLE",
        command_owner="none",
        pi=_leaf("observed", source="hermes"),
        uno=_leaf("observed", source="serial"),
        serial=_leaf("observed", source="ttyUSB0"),
        motor_driver=_leaf("observed", source="telemetry"),
        battery=_leaf("not_fitted", source="wiring_doc"),
        e_stop=_leaf("not_fitted", source="wiring_doc"),
    )
    assert state.battery.availability == "not_fitted"
    assert state.battery.availability != "unknown"
    assert state.e_stop.availability == "not_fitted"


def test_outcome_unknown_is_valid_and_not_completed() -> None:
    outcome = PhysicalBodyOutcomeV1(
        action_id="a1",
        correlation_id="c1",
        status="unknown",
        reason="no applied telemetry yet",
    )
    assert outcome.status == "unknown"
    assert outcome.status != "completed"


def test_outcome_completed_requires_applied_speeds() -> None:
    with pytest.raises(ValidationError):
        PhysicalBodyOutcomeV1(
            action_id="a1",
            correlation_id="c1",
            status="completed",
            reason="claimed done with no speeds",
        )
    ok = PhysicalBodyOutcomeV1(
        action_id="a1",
        correlation_id="c1",
        status="completed",
        reason="motors reached target",
        applied_left=40,
        applied_right=40,
    )
    assert ok.applied_left == 40


def test_command_ttl_matches_firmware_bounds() -> None:
    ok = PhysicalBodyCommandV1(
        action_id="a1",
        command_id="cmd-1",
        correlation_id="c1",
        left_speed=40,
        right_speed=40,
        ttl_ms=100,
    )
    assert ok.ttl_ms == 100
    with pytest.raises(ValidationError):
        PhysicalBodyCommandV1(
            action_id="a1",
            command_id="cmd-1",
            correlation_id="c1",
            left_speed=40,
            right_speed=40,
            ttl_ms=50,
        )


def test_action_request_rejects_blank_skill() -> None:
    with pytest.raises(ValidationError):
        PhysicalBodyActionRequestV1(
            action_id="a1",
            correlation_id="c1",
            skill="",
            source_controller="cortex",
        )


def test_e_stop_outranks_orion_and_blocks_command() -> None:
    owner = resolve_control_owner(
        ControlInputs(
            e_stop_latched=True,
            orion_command_live=True,
            orion_action_id="a1",
        )
    )
    assert owner.mode == "E_STOP"
    assert owner.owner == "hardware_estop"
    assert owner.orion_action_id is None
    assert orion_may_issue_command(owner) is False


def test_rc_outranks_orion_command() -> None:
    owner = resolve_control_owner(
        ControlInputs(rc_active=True, orion_command_live=True, orion_action_id="a1")
    )
    assert owner.mode == "RC_CONTROL"
    assert owner.owner == "physical_rc"
    assert orion_may_issue_command(owner) is False


def test_orion_command_only_when_sole_owner() -> None:
    owner = resolve_control_owner(
        ControlInputs(orion_command_live=True, orion_action_id="a1")
    )
    assert owner.mode == "ORION_COMMAND"
    assert owner.owner == "orion_cortex"
    assert owner.orion_action_id == "a1"
    assert orion_may_issue_command(owner) is True


def test_empty_inputs_are_fail_closed_for_orion() -> None:
    owner = resolve_control_owner(ControlInputs())
    assert owner.mode == "SAFE_IDLE"
    assert owner.owner == "none"
    assert orion_may_issue_command(owner) is False


def test_observed_leaf_requires_observed_at() -> None:
    with pytest.raises(ValidationError):
        PhysicalBodyLeafV1(availability="observed", source="test")
    ok = PhysicalBodyLeafV1(
        availability="observed", source="test", observed_at=_now()
    )
    assert ok.observed_at == _now()


def test_stale_and_unreachable_require_observed_at() -> None:
    for avail in ("stale", "unreachable"):
        with pytest.raises(ValidationError):
            PhysicalBodyLeafV1(availability=avail, source="test")  # type: ignore[arg-type]
        ok = PhysicalBodyLeafV1(
            availability=avail, source="test", observed_at=_now()  # type: ignore[arg-type]
        )
        assert ok.observed_at == _now()


def test_estop_mode_forbidden_when_latch_not_fitted() -> None:
    with pytest.raises(ValidationError):
        PhysicalBodyStateV1(
            event_id="evt-1",
            observed_at=_now(),
            control_mode="E_STOP",
            command_owner="hardware_estop",
            pi=_leaf("observed", source="hermes"),
            uno=_leaf("observed", source="serial"),
            serial=_leaf("observed", source="ttyUSB0"),
            motor_driver=_leaf("observed", source="telemetry"),
            battery=_leaf("not_fitted", source="wiring_doc"),
            e_stop=_leaf("not_fitted", source="wiring_doc"),
        )


def test_estop_inhibited_forbidden_while_declared_unfitted() -> None:
    # Declared Atlas fitted=false must pin the leaf; inhibited cannot bypass.
    with pytest.raises(ValidationError):
        PhysicalBodyStateV1(
            event_id="evt-1",
            observed_at=_now(),
            control_mode="E_STOP",
            command_owner="hardware_estop",
            pi=_leaf("observed", source="hermes"),
            uno=_leaf("observed", source="serial"),
            serial=_leaf("observed", source="ttyUSB0"),
            motor_driver=_leaf("observed", source="telemetry"),
            battery=_leaf("not_fitted", source="wiring_doc"),
            e_stop=_leaf("inhibited", source="fake"),
        )
    with pytest.raises(ValidationError):
        PhysicalBodyStateV1(
            event_id="evt-1",
            observed_at=_now(),
            control_mode="SAFE_IDLE",
            command_owner="none",
            pi=_leaf("observed", source="hermes"),
            uno=_leaf("observed", source="serial"),
            serial=_leaf("observed", source="ttyUSB0"),
            motor_driver=_leaf("observed", source="telemetry"),
            battery=_leaf("not_fitted", source="wiring_doc"),
            e_stop=_leaf("inhibited", source="fake"),
        )


def test_state_rejects_mismatched_mode_owner() -> None:
    with pytest.raises(ValidationError):
        PhysicalBodyStateV1(
            event_id="evt-1",
            observed_at=_now(),
            control_mode="ORION_COMMAND",
            command_owner="physical_rc",
            pi=_leaf("observed", source="hermes"),
            uno=_leaf("observed", source="serial"),
            serial=_leaf("observed", source="ttyUSB0"),
            motor_driver=_leaf("observed", source="telemetry"),
            battery=_leaf("not_fitted", source="wiring_doc"),
            e_stop=_leaf("not_fitted", source="wiring_doc"),
        )


def test_precedence_table_order_is_the_resolve_order() -> None:
    from orion.embodiment.physical_body_control import (
        _PRECEDENCE,
        legal_mode_owner_pairs,
    )

    keys = [row[0] for row in _PRECEDENCE]
    assert keys == [
        "e_stop",
        "firmware_fault",
        "rc_teach",
        "rc_active",
        "hub_lease",
        "orion_autonomous",
        "orion_command",
        "idle",
    ]
    # First matching predicate wins: e_stop beats an otherwise-live Orion goal.
    owner = resolve_control_owner(
        ControlInputs(e_stop_latched=True, orion_command_live=True, orion_action_id="a1")
    )
    assert owner.mode == _PRECEDENCE[0][2]
    assert owner.owner == _PRECEDENCE[0][3]
    assert (owner.mode, owner.owner) in legal_mode_owner_pairs()
