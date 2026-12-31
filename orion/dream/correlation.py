"""Ids that join a dream experience to its act ledger row (issue #4317).

``dream.cycle`` sleep acts stamp ``correlation_id = cycle_correlation_id(cycle_id)``
(services/orion-dream/app/act_emit.py). Chronicle adapters reuse the same formula so
``output_used`` path (a) can join experience_use → temporal_self_event → grammar_acts.
"""

from __future__ import annotations

from uuid import NAMESPACE_URL, uuid5


def cycle_correlation_id(cycle_id: str) -> str:
    """UUID derived only from the cycle id (bus envelopes and the act ledger need one)."""
    return str(uuid5(NAMESPACE_URL, f"orion:dream.cycle:{cycle_id}"))
