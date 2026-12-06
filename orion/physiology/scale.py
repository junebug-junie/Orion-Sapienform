"""One ordered list for who goes first on the GPUs (and the market rule derived from it).

Spec: docs/superpowers/specs/2026-12-02-gpu-priority-one-scale-design.md Step 1.
``urgent`` and ``starved`` are lifts, not kinds of work. Kinds of work are WORK_PRIORITIES.
"""
from __future__ import annotations

from typing import Literal

# Highest first. Matches config/gpu_pool.yaml priorities: and historical PRIORITIES.
PRIORITIES = ("urgent", "interactive", "perception", "starved", "system", "background")
Priority = Literal["urgent", "interactive", "perception", "starved", "system", "background"]

WORK_PRIORITIES = ("interactive", "perception", "system", "background")
WorkPriority = Literal["interactive", "perception", "system", "background"]

NEVER_SHED = frozenset({"urgent", "interactive", "perception"})
SHEDDABLE: tuple[str, ...] = ("background", "system", "starved")

MarketRule = Literal["never", "reserved", "open"]

# (priority, rule). Default rule when no bids: line is bids_for(priority).
LEGAL_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("interactive", "never"),
    ("interactive", "open"),
    ("perception", "never"),
    ("system", "reserved"),
    ("system", "never"),
    ("background", "open"),
    ("background", "never"),
})

_DEFAULT_RULE: dict[str, MarketRule] = {
    "interactive": "never",
    "perception": "never",
    "system": "reserved",
    "background": "open",
}

_TIER_FOR_RULE: dict[str, int] = {"never": 0, "reserved": 1, "open": 2}

# Pinned copies of today's hand tables (no starved / no perception). Changing either is its own patch.
TOWN_HOLD_STOP_PRIORITIES = ("urgent", "interactive", "perception", "system")
TURN_PRIORITIES = frozenset({"interactive", "urgent"})
# H6 hold clock (background_max_hold_sec): background since #3391; system added by one-scale Q6 / #4305.
H6_HOLD_CAP_PRIORITIES = frozenset({"background", "system"})


def bids_for(priority: str) -> MarketRule:
    try:
        return _DEFAULT_RULE[priority]
    except KeyError as exc:
        raise ValueError(f"not a work priority: {priority!r}") from exc


def tier_for(rule: str) -> int:
    try:
        return _TIER_FOR_RULE[rule]
    except KeyError as exc:
        raise ValueError(f"not a market rule: {rule!r}") from exc
