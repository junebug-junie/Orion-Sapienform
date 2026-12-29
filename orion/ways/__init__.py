"""Orion's map and ways: shapes, exact-match spot selection, and append-only records.

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md.
"""
from __future__ import annotations

from orion.ways.record import (
    ENV_MAP_REMINDER,
    ENV_WAYS,
    JUNIPER_PRIOR,
    WAY_TOPICS,
    WaysError,
    is_refused_outcome_ref,
    map_reminder_enabled,
    way_skill_id,
    ways_enabled,
)
from orion.ways.shapes import ALL_SHAPES, shapes_from_dig_outcome, shapes_from_pursuit
from orion.ways.spot import ALLOWED_HOOK_TURN_KINDS, format_reminder_lines, is_hook_turn_allowed, select_reminders

__all__ = [
    "ALL_SHAPES",
    "ALLOWED_HOOK_TURN_KINDS",
    "ENV_MAP_REMINDER",
    "ENV_WAYS",
    "JUNIPER_PRIOR",
    "WAY_TOPICS",
    "WaysError",
    "format_reminder_lines",
    "is_hook_turn_allowed",
    "is_refused_outcome_ref",
    "map_reminder_enabled",
    "select_reminders",
    "shapes_from_dig_outcome",
    "shapes_from_pursuit",
    "way_skill_id",
    "ways_enabled",
]
