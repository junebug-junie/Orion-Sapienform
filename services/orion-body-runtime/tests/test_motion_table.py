"""Phase 6 translation table as the runtime uses it (spec 6.3; acceptance check 3).

The table itself lives in orion/embodiment/body_motion_table.py (one copy, shared with the Temporal Self
label). app/motion_table.py is the runtime's wrapper: this pins every cell through it.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app import motion_table
from app.serial_protocol import MAX_SPEED, MAX_SPEED_V21, MAX_TTL_MS, MIN_TTL_MS, check_motor, speed_cap_for
from orion.embodiment import body_motion_table as shared
from orion.schemas.physical_body import ORION_MOVE_MAX_MS, ORION_MOVE_MIN_MS, PhysicalBodyActionRequestV1

CELLS = {
    ("forward", "low"): (110, 110), ("forward", "medium"): (150, 150),
    ("back", "low"): (-110, -110), ("back", "medium"): (-150, -150),
    ("spin_left", "low"): (-110, 110), ("spin_left", "medium"): (-150, 150),
    ("spin_right", "low"): (110, -110), ("spin_right", "medium"): (150, -150),
}


def test_every_cell_through_the_wrapper():
    assert motion_table.SPEEDS is shared.SPEEDS, "one table: the wrapper holds no copy"
    assert dict(motion_table.SPEEDS) == CELLS
    for (motion, effort), (left, right) in CELLS.items():
        assert motion_table.command_for(motion, effort, 500) == (left, right, 500)


def test_table_speeds_against_the_two_firmware_caps():
    """low (110) runs on firmware v2.0 too (cap 120). medium (150) needs v2.1 (cap 255)."""
    speeds = {abs(v) for pair in motion_table.SPEEDS.values() for v in pair}
    assert speeds == {110, 150} and max(speeds) == motion_table.MAX_TABLE_SPEED == 150
    assert shared.LOW_SPEED == 110 <= MAX_SPEED == 120 < shared.MEDIUM_SPEED == 150 < MAX_SPEED_V21 == 255


def test_the_cap_comes_from_the_firmware_version_word():
    assert speed_cap_for("v2.1") == 255 and speed_cap_for("v2.10") == 255 and speed_cap_for("v3.0") == 255
    for old in ("v2.0", "v1.2", None, "", "garbage", "2.1"):
        assert speed_cap_for(old) == 120, old
    check_motor(255, -255, 600, 255)
    for bad in ((256, 0), (0, -256)):
        with pytest.raises(ValueError):
            check_motor(*bad, 600, 255)
    with pytest.raises(ValueError):
        check_motor(121, 0, 600)   # the default is the v2.0 cap


def test_roam_pace_table():
    """Pace words to starting speeds: slow 110, cruise 150, fast 160. hold has no speed.

    Those are the fitted numbers (orion/embodiment/roam/pace_policy.py), not hand-picked ones:
    `fast` came down from 200 because the fit has no receipt for a speed the body never drove.
    The car reads the same checked-in table the fit's implication was written into, so this pin
    is also the pin that says the car is running the fitted numbers."""
    assert shared.ROAM_PACE_SPEEDS == {"slow": 110, "cruise": 150, "fast": 160}
    assert shared.ROAM_PACE_ORDER == ("slow", "cruise", "fast")
    assert "hold" not in shared.ROAM_PACE_SPEEDS
    assert shared.ROAM_DEFAULT_CEILING == 200 <= MAX_SPEED_V21


@pytest.mark.parametrize("duration_ms", [200, 201, 650, 999, 1000])
def test_ttl_is_the_duration_and_passes_the_serial_range_check(duration_ms):
    for motion, effort in CELLS:
        left, right, ttl_ms = motion_table.command_for(motion, effort, duration_ms)
        assert ttl_ms == duration_ms
        check_motor(left, right, ttl_ms, MAX_SPEED_V21)  # raises on anything a v2.1 Uno would refuse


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
