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


def _request_fields(**over: object) -> dict:
    base: dict = dict(
        action_id="orion-a1",
        correlation_id="c1",
        motion="forward",
        effort="low",
        duration_ms=500,
        why="I want to see what is past the desk leg",
        orion_session_id="session:juniper:abc",
    )
    base.update(over)
    return base


def test_action_request_phase6_shape_is_valid() -> None:
    req = PhysicalBodyActionRequestV1(**_request_fields())
    assert req.kind == PHYSICAL_BODY_ACTION_REQUEST_KIND
    assert req.schema_version == "v1"
    assert req.skill == "traverse"
    assert req.source_controller == "orion-cortex-exec"
    # No speed and no ttl travel in a request: the Pi table owns them.
    assert not {"left_speed", "right_speed", "ttl_ms", "max_speed"} & set(req.model_dump())


@pytest.mark.parametrize(
    "removed",
    [
        {"max_speed": 40},
        {"timeout_ms": 500},
        {"stop_conditions": ["wall"]},
        {"goal_ref": "door"},
        {"state_ref": "s1"},
        {"deadline_at": "2026-12-09T00:00:00Z"},
        {"expected_outcome_ref": "o1"},
    ],
)
def test_action_request_refuses_each_removed_field(removed: dict) -> None:
    with pytest.raises(ValidationError):
        PhysicalBodyActionRequestV1(**_request_fields(**removed))


@pytest.mark.parametrize(
    "bad",
    [
        {"skill": "goto"},
        {"skill": ""},
        {"source_controller": "cortex"},
        {"motion": "left"},
        {"effort": "high"},
        {"duration_ms": 199},
        {"duration_ms": 1001},
        {"why": ""},
        {"why": "   "},
        {"why": "x" * 281},
        {"orion_session_id": ""},
    ],
)
def test_action_request_refuses_out_of_contract_values(bad: dict) -> None:
    with pytest.raises(ValidationError):
        PhysicalBodyActionRequestV1(**_request_fields(**bad))


def test_orion_session_status_rules() -> None:
    from orion.schemas.physical_body import PhysicalBodyOrionSessionV1

    base = dict(lease_id="session:juniper:abc", who="juniper", armed_at=_now(), expires_at=_now(), moves_max=10)
    assert PhysicalBodyOrionSessionV1(status="pending_rc_proof", **base).moves_used == 0
    with pytest.raises(ValidationError):
        PhysicalBodyOrionSessionV1(status="live", **base)  # live needs live_at
    with pytest.raises(ValidationError):
        PhysicalBodyOrionSessionV1(status="ended", **base)  # ended needs a reason
    with pytest.raises(ValidationError):
        PhysicalBodyOrionSessionV1(status="live", live_at=_now(), ended_reason="idle", **base)
    ended = PhysicalBodyOrionSessionV1(status="ended", ended_reason="rc_takeover", **base)
    assert ended.ended_reason == "rc_takeover"


def test_outcome_phase6_fields() -> None:
    base = dict(action_id="rc-s-1", correlation_id="c1", status="completed", reason="rc_demonstration",
                applied_left=40, applied_right=40)
    ok = PhysicalBodyOutcomeV1(human_label="confounder:lamp", label_by="juniper", demo_kind="drive",
                               applied_trace=[[0, 40, 40], [100, 0, 0]], trace_truncated=False, **base)
    assert ok.applied_trace == [[0, 40, 40], [100, 0, 0]]
    for bad in (
        {"human_label": "moved"},  # no label_by
        {"human_label": "maybe", "label_by": "juniper"},
        {"human_label": "confounder:", "label_by": "juniper"},
        {"demo_kind": "replay"},
        {"applied_trace": [[0, 40]]},
        {"applied_trace": [[0, 1, 1]] * 601},
        {"why": "x" * 281},
        {"retry_after_s": -1},
    ):
        with pytest.raises(ValidationError):
            PhysicalBodyOutcomeV1(**base, **bad)


def test_session_ended_is_a_change_kind_and_last_in_priority() -> None:
    from typing import get_args

    from orion.schemas.physical_body import CHANGE_KIND_PRIORITY, ChangeKind

    assert set(get_args(ChangeKind)) == set(CHANGE_KIND_PRIORITY)
    assert CHANGE_KIND_PRIORITY[-1] == "session_ended"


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
