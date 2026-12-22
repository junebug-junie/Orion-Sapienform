"""Move word -> one bounded motor command (Phase 6 spec 6.3).

A thin wrapper over the ONE shared table, orion/embodiment/body_motion_table.py.
The Temporal Self label reads the same table back, so the label can never name a
move the Pi did not make. This is the only place the runtime gets Orion's speeds
from: no model, no request field and no env key supplies one.
"""

from __future__ import annotations

from orion.embodiment.body_motion_table import MAX_TABLE_SPEED, SPEEDS, speeds_for

__all__ = ["MAX_TABLE_SPEED", "SPEEDS", "command_for", "speeds_for"]


def command_for(motion: str, effort: str, duration_ms: int) -> tuple[int, int, int]:
    """(left, right, ttl_ms) for one Orion move. ttl_ms is duration_ms, unchanged.

    KeyError on a (motion, effort) pair that is not in the table. The request
    schema bounds duration_ms to 200..1000; the gate's range check is the backstop.
    """
    left, right = speeds_for(motion, effort)
    return left, right, int(duration_ms)
