"""The one translation table from a move word to motor speeds (Phase 6 spec 6.3).

Pure, no imports beyond typing, so the Pi runtime image (pydantic + redis
only) can load it. The runtime translates a request through SPEEDS; the
Temporal Self label reads the words back with words_for_speeds. One table, so
the label can never name a move the Pi did not make.

No model ever supplies a speed. Nothing here reaches the firmware cap (120).
"""

from __future__ import annotations

from typing import Optional

LOW_SPEED = 40      # the attended nudge CLI default (app/cli.py --left/--right)
MEDIUM_SPEED = 60   # half the firmware cap; refused until the witness is calibrated (D3)
MAX_TABLE_SPEED = MEDIUM_SPEED

_EFFORT_SPEED: dict[str, int] = {"low": LOW_SPEED, "medium": MEDIUM_SPEED}
# (left sign, right sign) per motion.
_MOTION_SIGNS: dict[str, tuple[int, int]] = {
    "forward": (1, 1),
    "back": (-1, -1),
    "spin_left": (-1, 1),
    "spin_right": (1, -1),
}

SPEEDS: dict[tuple[str, str], tuple[int, int]] = {
    (motion, effort): (ls * speed, rs * speed)
    for motion, (ls, rs) in _MOTION_SIGNS.items()
    for effort, speed in _EFFORT_SPEED.items()
}


def speeds_for(motion: str, effort: str) -> tuple[int, int]:
    """(left, right) for a move word pair. KeyError on a pair not in the table."""
    return SPEEDS[(motion, effort)]


def words_for_speeds(left: Optional[int], right: Optional[int]) -> Optional[tuple[str, str]]:
    """(motion, effort) for a table cell, else None. Never guesses a near match."""
    if left is None or right is None:
        return None
    for words, pair in SPEEDS.items():
        if pair == (left, right):
            return words
    return None
