"""Declared Hermes Atlas facts stay honest about not_fitted parts."""

from __future__ import annotations

from orion.body_atlas.physical_body_declared import (
    HERMES_DECLARED_PARTS,
    declared_parts_by_role,
)


def test_no_new_part_kinds_smuggled_in() -> None:
    allowed = {"host", "service", "sensor", "store", "process", "endpoint"}
    for part in HERMES_DECLARED_PARTS:
        assert part.atlas_kind in allowed


def test_battery_and_estop_are_not_fitted() -> None:
    by_role = declared_parts_by_role()
    assert by_role["battery_telemetry"].evidence == "not_fitted"
    assert by_role["e_stop"].evidence == "not_fitted"
    assert "voltage" not in by_role["battery_telemetry"].facts
    assert by_role["battery_telemetry"].facts["allowance"] == "option_b_in_force_2026-12-06"
    assert by_role["e_stop"].facts["design"].startswith("option_a_")
    assert by_role["e_stop"].facts["fitted"] == "false"


def test_pi_and_runtime_are_declared() -> None:
    by_role = declared_parts_by_role()
    assert by_role["pi"].part_id == "host:hermes"
    assert by_role["pi_runtime"].part_id == "service:orion-body-runtime"
