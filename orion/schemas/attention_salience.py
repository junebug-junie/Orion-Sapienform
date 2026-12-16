"""Telemetry + operator-surface contracts for computed salience.

- AttentionSalienceTraceV1: every scored loop's feature vector + score (learning
  telemetry; the feature-distribution + input half of the label join).
- AttentionLoopOutcomeV1: how a loop closed: implicit decay, Orion's own "acted", or
  Juniper's answer to a memory question. Attention loops no longer take a human verdict
  (2026-12-15); older rows still hold some.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ``acted`` (2026-10-01, attend-to-act loop D4): Orion's own NON-final verdict -- "I acted on this
# loop" -- written only by the world-action settle path with actor='orion'. Deliberately not in
# orion/substrate/attention/implicit_outcome.py's TERMINAL_VERDICTS: acting does not close the loop;
# it stops winning only if the world signal actually falls.
AttentionOutcomeVerdictV1 = Literal["resolved", "dismissed", "decayed_unattended", "acted"]

class AttentionSalienceTraceV1(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_version: Literal["attention.salience.trace.v1"] = "attention.salience.trace.v1"
    trace_id: str
    loop_id: str
    theme_key: str
    description: str = Field(default="", max_length=200)
    # Carried through from OpenLoopV1 at score time.
    why_it_matters: str = Field(default="", max_length=500)
    target_type: str = "other"
    correlation_id: str | None = None
    salience: float = Field(default=0.0, ge=0.0, le=1.0)
    weights_version: str = "gwt-coalition-v1"
    features: dict[str, Any] = Field(default_factory=dict)
    scope: str = "reverie"  # reverie | chat | broadcast
    created_at: datetime = Field(default_factory=_utc_now)


class AttentionLoopOutcomeV1(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_version: Literal["attention.loop.outcome.v1"] = "attention.loop.outcome.v1"
    outcome_id: str
    loop_id: str
    theme_key: str
    verdict: AttentionOutcomeVerdictV1
    actor: str = "juniper"
    note: str = Field(default="", max_length=500)
    salience_at_close: float = Field(default=0.0, ge=0.0, le=1.0)
    features_at_close: dict[str, Any] = Field(default_factory=dict)
    weights_version: str = "gwt-coalition-v1"
    created_at: datetime = Field(default_factory=_utc_now)
