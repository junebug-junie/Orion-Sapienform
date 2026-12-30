"""Positions may leave the sittings only after wonders test 2 was read (design section 8). Opening them ends the test."""
import json
from pathlib import Path

from orion.curiosity import wonder_mine

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "config/wonder_test.json").read_text())


def test_positions_stay_closed_until_the_test_was_read():
    read = CONFIG.get("read") or {}
    if wonder_mine.POSITIONS_OPEN:
        assert CONFIG["scores_opened"] and read.get("on") and read.get("result"), \
            "config/wonder_test.json must say when test 2 was read and what it said before a position leaves the sittings"
    assert wonder_mine.positions_open() is wonder_mine.POSITIONS_OPEN
