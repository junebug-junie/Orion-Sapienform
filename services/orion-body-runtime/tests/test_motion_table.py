"""Phase 6 translation table as the runtime uses it (spec 6.3; acceptance check 3).

The table itself lives in orion/embodiment/body_motion_table.py (one copy, shared with the Temporal Self
label). app/motion_table.py is the runtime's wrapper: this pins every cell through it.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app import motion_table
from app.serial_protocol import MAX_SPEED, MAX_TTL_MS, MIN_TTL_MS, check_motor
from orion.embodiment import body_motion_table as shared
from orion.schemas.physical_body import ORION_MOVE_MAX_MS, ORION_MOVE_MIN_MS, PhysicalBodyActionRequestV1

CELLS = {
    ("forward", "low"): (40, 40), ("forward", "medium"): (60, 60),
    ("back", "low"): (-40, -40), ("back", "medium"): (-60, -60),
    ("spin_left", "low"): (-40, 40), ("spin_left", "medium"): (-60, 60),
    ("spin_right", "low"): (40, -40), ("spin_right", "medium"): (60, -60),
}


def test_every_cell_through_the_wrapper():
    assert motion_table.SPEEDS is shared.SPEEDS, "one table: the wrapper holds no copy"
    assert dict(motion_table.SPEEDS) == CELLS
    for (motion, effort), (left, right) in CELLS.items():
        assert motion_table.command_for(motion, effort, 500) == (left, right, 500)


def test_no_speed_above_60_and_far_below_the_firmware_cap():
    speeds = {abs(v) for pair in motion_table.SPEEDS.values() for v in pair}
    assert speeds == {40, 60} and max(speeds) == motion_table.MAX_TABLE_SPEED == 60 < MAX_SPEED


@pytest.mark.parametrize("duration_ms", [200, 201, 650, 999, 1000])
def test_ttl_is_the_duration_and_passes_the_serial_range_check(duration_ms):
    for motion, effort in CELLS:
        left, right, ttl_ms = motion_table.command_for(motion, effort, duration_ms)
        assert ttl_ms == duration_ms
        check_motor(left, right, ttl_ms)  # raises on anything the Uno would refuse


def test_request_bounds_sit_inside_the_firmware_ttl_range():
    assert MIN_TTL_MS <= ORION_MOVE_MIN_MS == 200 and ORION_MOVE_MAX_MS == 1000 == MAX_TTL_MS


@pytest.mark.parametrize("duration_ms", [0, 100, 199, 1001, 5000])
def test_duration_outside_200_1000_is_refused_by_the_schema(duration_ms):
    with pytest.raises(ValidationError):
        PhysicalBodyActionRequestV1(action_id="orion-1", correlation_id="c", motion="forward", effort="low",
                                    duration_ms=duration_ms, why="x", orion_session_id="session:j:1")


def test_a_word_not_in_the_table_is_an_error_not_a_guess():
    with pytest.raises(KeyError):
        motion_table.command_for("strafe", "low", 300)
    with pytest.raises(KeyError):
        motion_table.command_for("forward", "high", 300)
