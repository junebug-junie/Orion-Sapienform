"""The one translation table from a move word to motor speeds (Phase 6 spec 6.3,
free roam spec 2026-12-25).

Pure, no imports beyond typing, so the Pi runtime image (pydantic + redis
only) can load it. The runtime translates a request through SPEEDS; the
Temporal Self label reads the words back with words_for_speeds. One table, so
the label can never name a move the Pi did not make.

No model ever supplies a speed. A model picks a word; the Pi looks it up here.

The numbers are raw analogWrite values (0 to 255). On 2026-12-25 four Orion
moves at 40 showed nothing, and full remote stick (120) "barely moved". So
low is 110 and medium is 150 now. Both are UNVERIFIED: nobody has yet labeled
a run that shows which speed first moves the car. The roam driver learns that
number on the Pi (app/roam.py), and a labeled jog run from the Hub panel
settles it.
"""

from __future__ import annotations

from typing import Optional

LOW_SPEED = 110     # UNVERIFIED: below the old cap of 120, so it runs on firmware v2.0 too
MEDIUM_SPEED = 150  # UNVERIFIED: needs firmware v2.1 (cap 255)
MAX_TABLE_SPEED = MEDIUM_SPEED

# The speeds before 2026-12-25. Kept only so a stored row from then still
# reads back as its own words. Nothing is ever sent from this table.
_LEGACY_EFFORT_SPEED: dict[str, int] = {"low": 40, "medium": 60}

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

LEGACY_SPEEDS: dict[tuple[str, str], tuple[int, int]] = {
    (motion, effort): (ls * speed, rs * speed)
    for motion, (ls, rs) in _MOTION_SIGNS.items()
    for effort, speed in _LEGACY_EFFORT_SPEED.items()
}

# Roam pace words (free roam spec). The planner and Orion send a pace word,
# never a number. These are starting speeds: the Pi raises a pace's floor when
# the camera shows the car did not move at it, up to the window's ceiling.
# "hold" is a pace word too, and means stop: it has no speed.
ROAM_PACE_SPEEDS: dict[str, int] = {"slow": 110, "cruise": 150, "fast": 200}
# Slowest first. A pace is never slower than the one before it.
ROAM_PACE_ORDER: tuple[str, ...] = ("slow", "cruise", "fast")
# The ceiling a roam window gets when Juniper names none.
ROAM_DEFAULT_CEILING = 200


def speeds_for(motion: str, effort: str) -> tuple[int, int]:
    """(left, right) for a move word pair. KeyError on a pair not in the table."""
    return SPEEDS[(motion, effort)]


def words_for_speeds(left: Optional[int], right: Optional[int]) -> Optional[tuple[str, str]]:
    """(motion, effort) for a table cell, else None. Never guesses a near match.
    A cell of the table as it was before 2026-12-25 reads back as its words too."""
    if left is None or right is None:
        return None
    for table in (SPEEDS, LEGACY_SPEEDS):
        for words, pair in table.items():
            if pair == (left, right):
                return words
    return None
