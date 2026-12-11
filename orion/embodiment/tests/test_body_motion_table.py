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
    ("forward", "low"): (40, 40),
    ("forward", "medium"): (60, 60),
    ("back", "low"): (-40, -40),
    ("back", "medium"): (-60, -60),
    ("spin_left", "low"): (-40, 40),
    ("spin_left", "medium"): (-60, 60),
    ("spin_right", "low"): (40, -40),
    ("spin_right", "medium"): (60, -60),
}


def test_every_cell_is_pinned() -> None:
    assert SPEEDS == EXPECTED


def test_table_covers_exactly_the_schema_words() -> None:
    assert {m for m, _ in SPEEDS} == set(get_args(BodyMotion))
    assert {e for _, e in SPEEDS} == set(get_args(BodyEffort))


def test_no_speed_above_sixty() -> None:
    assert MAX_TABLE_SPEED == 60
    assert max(abs(v) for pair in SPEEDS.values() for v in pair) == 60


def test_words_round_trip_and_never_guess() -> None:
    for words, (left, right) in SPEEDS.items():
        assert speeds_for(*words) == (left, right)
        assert words_for_speeds(left, right) == words
    assert words_for_speeds(41, 40) is None
    assert words_for_speeds(None, 40) is None
    assert words_for_speeds(120, 120) is None


def test_unknown_pair_raises() -> None:
    with pytest.raises(KeyError):
        speeds_for("forward", "high")
