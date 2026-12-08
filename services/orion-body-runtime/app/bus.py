"""Bus publish for the Pi runtime.

Plain redis PUBLISH of a BaseEnvelope (same wire shape OrionBusAsync writes),
kept sync and small so the Pi does not need the async bus chassis.
"""

from __future__ import annotations

import json
import uuid
from typing import Optional

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from pydantic import BaseModel

STATE_CHANNEL = "orion:physical_body:state"
OUTCOME_CHANNEL = "orion:physical_body:outcome"
_NS = uuid.UUID("6f1b8c1e-1d2a-4c8e-9a51-0b0d1e5a7c42")


def envelope_json(model: BaseModel, *, event_id: str, node: str, correlation_id: Optional[str]) -> str:
    """Envelope id is derived from event_id, so a replayed row keeps its id."""
    try:
        corr = uuid.UUID(correlation_id) if correlation_id else uuid.uuid5(_NS, "corr:" + event_id)
    except ValueError:
        corr = uuid.uuid5(_NS, "corr:" + str(correlation_id))
    env = BaseEnvelope(
        id=uuid.uuid5(_NS, event_id),
        correlation_id=corr,
        kind=getattr(model, "kind"),
        source=ServiceRef(name="orion-body-runtime", node=node),
        payload=model.model_dump(mode="json"),
    )
    return env.model_dump_json(by_alias=True)


class BusPublisher:
    """Publishes pre-encoded envelopes. Returns False instead of raising."""

    def __init__(self, url: str) -> None:
        self.url = (url or "").strip()
        self._r = None
        if self.url:
            import redis  # imported lazily so tests without redis still import this module

            self._r = redis.Redis.from_url(self.url, socket_timeout=1.0, socket_connect_timeout=1.0)

    @property
    def enabled(self) -> bool:
        return self._r is not None

    def ping(self) -> bool:
        if self._r is None:
            return False
        try:
            return bool(self._r.ping())
        except Exception:  # noqa: BLE001
            return False

    def publish(self, channel: str, body: str) -> bool:
        if self._r is None:
            return False
        try:
            self._r.publish(channel, body)
            return True
        except Exception:  # noqa: BLE001 - any transport failure means "not sent"
            return False


def decode_payload(body: str) -> dict:
    return json.loads(body)["payload"]
