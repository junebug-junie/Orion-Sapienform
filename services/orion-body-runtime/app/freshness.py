"""How old a Uno telemetry line is allowed to look.

The flashed sketch prints a line about every loop (delay 20 ms plus RC pulse
reads). Half a second is several missed lines, so it is no longer "live."
Three seconds is a dead serial link, not a slow frame. Those two cuts are the
whole freshness rule. Silence is never reported as observed.
"""

from __future__ import annotations

FRESH_MAX_AGE_S = 0.5
STALE_MAX_AGE_S = 3.0


def classify_age(age_s: float | None) -> str:
    """Return a PhysicalBody leaf availability for the age of the last line.

    ``None`` means no line has arrived. A negative age (clock went backwards)
    is ``unknown``, not fresh.
    """

    if age_s is None or age_s < 0:
        return "unknown"
    if age_s <= FRESH_MAX_AGE_S:
        return "observed"
    if age_s <= STALE_MAX_AGE_S:
        return "stale"
    return "unreachable"
