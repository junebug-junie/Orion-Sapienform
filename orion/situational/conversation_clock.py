"""The conversation wall clock, alone in a module that needs only the standard library.

``orion.situational.context`` pulls in database and weather readers (sqlalchemy and more), which
orion-memory-consolidation's image does not carry. It imports this; context.py re-exports it.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo


def classify_conversation_phase(
    last_user_turn_at: datetime | None,
    now_utc: datetime,
    tz_name: str,
) -> dict[str, Any]:
    """The conversation wall clock: bucket the time since Juniper's last turn.

    Pure function, shared by the live situation build and by the
    ``conversation_phase`` stamp persisted on each chat turn (memory episode
    boundary Fix 1), so both read the same clock with the same buckets.
    Returns phase_change, continuity_mode, topic_staleness_risk,
    response_adjustments, crossed_day and delta_user_seconds.
    """
    delta_user = int((now_utc - last_user_turn_at).total_seconds()) if last_user_turn_at else None
    phase = "unknown"
    continuity = "continue_directly"
    risk = "none"
    adjustments: list[str] = []
    crossed_day = False
    days_crossed = 0
    if last_user_turn_at:
        tz = ZoneInfo(tz_name)
        days_crossed = (now_utc.astimezone(tz).date() - last_user_turn_at.astimezone(tz).date()).days
        crossed_day = days_crossed != 0
        if delta_user is not None and delta_user < 120:
            phase = "same_breath"
        elif delta_user < 20 * 60:
            phase = "short_pause"
        elif delta_user < 3 * 3600:
            phase = "resumed_thread"
            continuity = "lightly_resume"
            risk = "low"
        # long_gap runs to 48 h. It used to stop at 12 h, so every 12-48 h gap
        # (the usual "talk again the next evening") fell through as "unknown"
        # with continuity=continue_directly, and the crossed_day override
        # below skips "unknown". Live 2026-10-20: a 45 h gap told the motor to
        # continue directly, and Orion said "hope [day out] was magical today"
        # (private detail redacted) about a day out two days earlier.
        elif delta_user < 48 * 3600:
            phase = "long_gap"
            continuity = "reorient"
            risk = "medium"
            adjustments.append("Reorient before acting on stale operational context.")
        else:
            phase = "stale_thread"
            continuity = "revalidate_context"
            risk = "high"
            adjustments.append("Revalidate volatile assumptions and preflight checks.")
        # Exactly one local midnight: a 33 h Sat-night -> Mon-morning gap is
        # not "next day", so it stays long_gap.
        if days_crossed == 1 and phase not in {"stale_thread", "unknown"}:
            phase = "next_day"
            continuity = "reorient"
            risk = "medium"
            adjustments.append("Crossed day boundary; lightly re-anchor timeline.")
    return {
        "phase_change": phase,
        "continuity_mode": continuity,
        "topic_staleness_risk": risk,
        "response_adjustments": adjustments,
        "crossed_day": crossed_day,
        "delta_user_seconds": delta_user,
    }
