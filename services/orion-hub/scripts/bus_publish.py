"""Envelope builder for attention-loop outcomes (used by the memory-answer path in ask_routes.py)."""

from __future__ import annotations

from uuid import uuid4

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.attention_salience import AttentionLoopOutcomeV1

CHANNEL_ATTENTION_LOOP_OUTCOME = "orion:attention:loop_outcome"


def _source_ref() -> ServiceRef:
    """Build the producer identity from hub settings, with a safe fallback.

    Hub settings require the full operator env (many CHANNEL_* keys). When that
    env is absent (e.g. importing this module in a bare test process), fall back
    to the settings defaults so envelope construction stays pure/import-safe.
    """
    try:
        from scripts.settings import settings

        return ServiceRef(
            name=settings.SERVICE_NAME,
            version=settings.SERVICE_VERSION,
            node=settings.NODE_NAME,
        )
    except Exception:  # settings env not loaded
        return ServiceRef(name="hub", version="0.3.0", node="athena")


def build_loop_outcome_envelope(outcome: AttentionLoopOutcomeV1) -> BaseEnvelope:
    return BaseEnvelope(
        kind="attention.loop.outcome.v1",
        source=_source_ref(),
        correlation_id=str(uuid4()),
        payload=outcome.model_dump(mode="json"),
    )
