"""Door 2: shapes read strictly from records, never from words.

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (section 3).
Every shape lives here and has a test.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

ALL_SHAPES: frozenset[str] = frozenset({
    "found_nothing",
    "could_not_look",
    "denied_to_look",
    "contradicts_a_prior",
    "reading_a_digest",
    "missed_again",
    "back_after_rest",
    "back_after_a_wait",
    "about_to_choose",
    "four_in_a_row",
})

REST_THRESHOLD = timedelta(hours=12)
FOUR_IN_A_ROW_LIMIT = 4


def check_shape(name: str) -> str:
    clean = (name or "").strip()
    if clean not in ALL_SHAPES:
        raise ValueError(f"unknown shape {name!r}; allowed: {', '.join(sorted(ALL_SHAPES))}")
    return clean


def shapes_from_dig_outcome(outcome: str, *, is_digest: bool = False) -> list[str]:
    """Derive shapes from a structured dig outcome ('found' | 'nothing' | 'could_not_look' | 'denied')."""
    out: list[str] = []
    if outcome == "nothing":
        out.append("found_nothing")
    elif outcome == "could_not_look":
        out.append("could_not_look")
    elif outcome == "denied":
        out.append("denied_to_look")
    if is_digest and outcome == "found":
        out.append("reading_a_digest")
    return out


def shapes_from_pursuit(
    pursuit: Any,
    moments: Sequence[Any],
    steps: Sequence[Any],
    *,
    now: datetime | None = None,
    about_to_choose: bool = False,
) -> list[str]:
    """Derive pursuit shapes strictly from stored records (never from free text)."""
    now = now or datetime.now(timezone.utc)
    shapes: list[str] = []

    tries = sorted(
        (s for s in steps if getattr(s, "kind", None) == "try"),
        key=lambda s: (getattr(s, "at", now), getattr(s, "step_id", "")),
    )
    if len(tries) >= 2 and getattr(tries[-1], "outcome", None) == "did_not" and getattr(tries[-2], "outcome", None) == "did_not":
        shapes.append("missed_again")

    ordered_moments = sorted(moments, key=lambda m: (getattr(m, "at", now), getattr(m, "moment_id", "")))
    if ordered_moments:
        last_at = getattr(ordered_moments[-1], "at", None)
        if isinstance(last_at, datetime) and now - last_at >= REST_THRESHOLD:
            shapes.append("back_after_rest")
        prev_waiting = next(
            (m for m in reversed(ordered_moments) if getattr(m, "verdict", None) == "waiting"),
            None,
        )
        if prev_waiting is not None and getattr(prev_waiting, "wait_ref", None):
            shapes.append("back_after_a_wait")

    if about_to_choose:
        shapes.append("about_to_choose")

    if int(getattr(pursuit, "turns_in_row", 0) or 0) >= FOUR_IN_A_ROW_LIMIT:
        shapes.append("four_in_a_row")

    return shapes
