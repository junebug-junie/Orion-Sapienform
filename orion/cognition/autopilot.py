"""The verbs that speak for Orion on autopilot (docs/superpowers/specs/2026-12-29-quick-ack-design.md).

A small model writes their one line with no stance, no recall and no tools. It is not something Orion thought, so nothing
that keeps or reads back Orion's reasoning takes it: the metacognitive trace and the recent-trace cache (orion-cortex-exec)
and concept induction (orion/spark/concept_induction). Its run record on orion:cognition:trace is still published.
"""
from __future__ import annotations

from typing import Any

QUICK_ACK_VERB, QUICK_MUTTER_VERB = "quick_ack", "quick_mutter"
AUTOPILOT_VERBS = frozenset({QUICK_ACK_VERB, QUICK_MUTTER_VERB})


def is_autopilot_verb(verb: Any) -> bool:
    return str(verb or "").strip() in AUTOPILOT_VERBS
