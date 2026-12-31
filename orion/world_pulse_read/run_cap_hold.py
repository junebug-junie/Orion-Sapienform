"""Is a running experiment holding new world pulse reads right now?

Design: docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md ("Patch 5 design", issue #3291). The
experiment runner in orion-prediction sets ``orion:physiology:run_cap:hub.world_pulse_read`` during an OFF
block. Both of Hub's reading stages ask here before they start a new read. A read already running finishes:
the caller only stops claiming new seeds. The rules for obeying a key are in ``orion/physiology/run_cap_override.py``.
"""
from __future__ import annotations

import logging
from typing import Any, Mapping, Optional

from orion.physiology import run_cap_override as rco

logger = logging.getLogger("orion.world_pulse_read.run_cap_hold")

READING_FAMILY = "hub.world_pulse_read"
HOLD_REASON = "run_cap_hold"


async def hold_reason(redis: Any, bounds: Optional[Mapping[str, rco.RunCapBound]] = None) -> Optional[str]:
    """``run_cap_hold`` while an obeyed override is set, else None. No Redis, or a failed read, never holds
    reading on a guess; a key that breaks a rule is ignored and logged."""
    if redis is None:
        return None
    try:
        verdict = await rco.read(redis, READING_FAMILY, rco.load_bounds() if bounds is None else bounds)
    except Exception:  # noqa: BLE001
        logger.warning("world_pulse_read_run_cap_unreadable", exc_info=True)
        return None
    if verdict.active:
        return HOLD_REASON
    if verdict.reason != "absent":
        logger.warning("world_pulse_read_run_cap_ignored reason=%s", verdict.reason)
    return None


__all__ = ["HOLD_REASON", "READING_FAMILY", "hold_reason"]
