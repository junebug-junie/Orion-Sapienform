"""Pins every cell of the Phase 6 motion table (acceptance check 3)."""

from __future__ import annotations

from typing import get_args

import pytest

from orion.embodiment.body_motion_table import (
    MAX_TABLE_SPEED,
    SPEEDS,
    speeds_for,
    words_for_speeds,
)
from orion.schemas.physical_body import BodyEffort, BodyMotion

EXPECTED = {
    ("forward", "low"): (110, 110),
    ("forward", "medium"): (150, 150),
    ("back", "low"): (-110, -110),
    ("back", "medium"): (-150, -150),
    ("spin_left", "low"): (-110, 110),
    ("spin_left", "medium"): (-150, 150),
    ("spin_right", "low"): (110, -110),
    ("spin_right", "medium"): (150, -150),
}


def test_every_cell_is_pinned() -> None:
    assert SPEEDS == EXPECTED


def test_table_covers_exactly_the_schema_words() -> None:
    assert {m for m, _ in SPEEDS} == set(get_args(BodyMotion))
    assert {e for _, e in SPEEDS} == set(get_args(BodyEffort))


def test_no_speed_above_medium() -> None:
    assert MAX_TABLE_SPEED == 150
    assert max(abs(v) for pair in SPEEDS.values() for v in pair) == 150


def test_roam_pace_words_have_starting_speeds() -> None:
    """Fitted, not hand-picked, since 2026-12-28. slow 110 and cruise 150 are speeds the
    motion fit watched the car move at; fast is 160 because no stored segment has ever
    recorded a speed above 160, so 200 had no receipt. The receipts are in
    orion/embodiment/roam/pace_policy.py; test_roam_pace_policy.py re-derives these numbers
    from the fit row they came from, and fails if the two ever disagree."""
    from orion.embodiment.body_motion_table import ROAM_DEFAULT_CEILING, ROAM_PACE_ORDER, ROAM_PACE_SPEEDS

    assert ROAM_PACE_SPEEDS == {"slow": 110, "cruise": 150, "fast": 160}
    assert [ROAM_PACE_SPEEDS[p] for p in ROAM_PACE_ORDER] == sorted(ROAM_PACE_SPEEDS.values())
    assert max(ROAM_PACE_SPEEDS.values()) <= ROAM_DEFAULT_CEILING <= 255


def test_a_row_stored_before_the_speed_change_still_reads_as_its_words() -> None:
    # 40 and 60 were low and medium until 2026-12-25. Old embodied_action rows carry them.
    assert words_for_speeds(40, 40) == ("forward", "low")
    assert words_for_speeds(-60, 60) == ("spin_left", "medium")
    assert words_for_speeds(40, 60) is None


def test_words_round_trip_and_never_guess() -> None:
    for words, (left, right) in SPEEDS.items():
        assert speeds_for(*words) == (left, right)
        assert words_for_speeds(left, right) == words
    assert words_for_speeds(111, 110) is None
    assert words_for_speeds(None, 110) is None
    assert words_for_speeds(120, 120) is None


def test_unknown_pair_raises() -> None:
    with pytest.raises(KeyError):
        speeds_for("forward", "high")
