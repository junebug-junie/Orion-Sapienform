"""Publish mind-atlas batches on one channel. Failures are returned, not raised."""

from __future__ import annotations

import asyncio
import logging
import uuid

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.mind_atlas import MIND_ATLAS_BATCH_KIND, MIND_ATLAS_CHANNEL, MindAtlasBatchV1

logger = logging.getLogger(__name__)


def wrap_batch(body: dict, *, node: str, batch_id: str | None = None) -> dict:
    """Put a window, a contact batch, or an enrichment list into one bus payload."""
    payload: dict = {
        "schema_version": MIND_ATLAS_BATCH_KIND,
        "batch_id": batch_id or str(uuid.uuid4()),
        "node": node,
    }
    if body.get("schema_version") == "mind.atlas.window.v1":
        payload["window"] = body
    elif body.get("schema_version") == "mind.atlas.contact_batch.v1":
        payload["contact_batch"] = body
    else:
        payload["enrichment"] = body
    return MindAtlasBatchV1.model_validate(payload).model_dump(mode="json")


def publish_batches(
    batches: list[dict],
    *,
    bus_url: str,
    bus_enabled: bool,
    service_name: str,
    service_version: str,
    node_name: str,
) -> dict:
    if not bus_enabled:
        return {"ok": False, "error": "bus_disabled", "published": 0}
    try:
        asyncio.run(_publish(batches, bus_url, service_name, service_version, node_name))
        return {"ok": True, "error": None, "published": len(batches)}
    except Exception as exc:
        logger.warning("mind_atlas_publish_failed: %s", exc, exc_info=True)
        return {"ok": False, "error": str(exc), "published": 0}


async def _publish(batches, bus_url, service_name, service_version, node_name) -> None:
    bus = OrionBusAsync(url=bus_url, enabled=True)
    await bus.connect()
    try:
        source = ServiceRef(name=service_name, version=service_version, node=node_name)
        for batch in batches:
            envelope = BaseEnvelope(kind=MIND_ATLAS_BATCH_KIND, source=source, payload=batch)
            await bus.publish(MIND_ATLAS_CHANNEL, envelope)
    finally:
        await bus.close()
