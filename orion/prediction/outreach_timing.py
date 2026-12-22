"""The one number outreach timing may read from the "will Juniper write in the next hour?" forecast.

If Orion timed outreach on the served ``p``, her replies to that outreach would teach ``p`` it was right.
``p_no_outreach`` is the same model refit without the past hours Orion's own messages touched. It lives here,
outside orion-prediction, so the Hub or any other organ can follow the rule instead of copying it.
``GET /reachable`` carries the same answer as ``current.outreach_timing_p``.
Spec: docs/superpowers/specs/2026-12-06-reachable-outreach-confound-design.md (issue #3944).
"""
from __future__ import annotations

from typing import Mapping

OUTREACH_FIT = "excluded_train"     # fit.outreach_arm when p_no_outreach is a real fit


def outreach_timing_p(row: Mapping) -> float | None:
    """``p_no_outreach`` from a real fit on hours no outreach touched. None = do not time outreach on this hour
    (no fit, outreach times not read, or a row from before the column)."""
    if (row.get("fit") or {}).get("outreach_arm") != OUTREACH_FIT:
        return None
    return row.get("p_no_outreach")
