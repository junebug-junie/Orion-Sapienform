"""One line for the stance step: what Orion set for the start of their own curiosity and self-inquiry runs.

Design: docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md, part C. So that a reply can be true
if it comes up. The line is a record and asks for nothing. Only while something is set to short or off, and only on
Juniper's own turns: the stance step also runs before Orion's own sittings, and some of those are in a trial (issue #5679)
whose prompts must stay the same.

The rows are ``orion_shown_choice``, which Hub copies from Orion's acts, and only while Hub is reading them. Any miss renders "" and the prompt is as before.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from orion.curiosity.shown import CHOICE_ROWS_IN_USE_SQL, choices_in_force, stance_line

from .open_promises_cue import is_juniper_turn
from .settings import settings

logger = logging.getLogger("orion-thought.shown_choice_cue")

FETCH_TIMEOUT_SEC = 1.0


def _rows() -> list[dict[str, Any]]:
    from sqlalchemy import text

    from .store import _get_engine

    with _get_engine().connect() as conn:
        return [dict(r) for r in conn.execute(text(CHOICE_ROWS_IN_USE_SQL)).mappings()]


async def build_shown_choice_cue(correlation_id: str, stance_inputs: Any, *, enabled: Optional[bool] = None) -> str:
    """The line, or "" (switched off, not Juniper's turn, nothing changed, or unread). Never raises."""
    if not (settings.shown_choice_cue_enabled if enabled is None else enabled) or not is_juniper_turn(stance_inputs):
        return ""
    try:
        rows = await asyncio.wait_for(asyncio.to_thread(_rows), timeout=FETCH_TIMEOUT_SEC)
        line = stance_line(choices_in_force(rows))
    except Exception as exc:  # noqa: BLE001 -- incl. the timeout: nothing to say, never a guess
        logger.info("shown_choice_cue_skipped corr=%s reason=%s", correlation_id, type(exc).__name__)
        return ""
    if line:
        logger.info("shown_choice_cue corr=%s chars=%d", correlation_id, len(line))
    return line


__all__ = ["FETCH_TIMEOUT_SEC", "build_shown_choice_cue"]
