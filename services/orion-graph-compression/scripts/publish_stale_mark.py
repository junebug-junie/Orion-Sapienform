"""Publish one CompressionStalenessMarkV1 on orion:graph:compression:stale.

Smoke for the stale listener (PR #4690). This is a live bus write: run it only
with Juniper's OK. Then check the service log for stale_mark_received and
stale_queue / compression_tick_complete.

    PYTHONPATH=. python3 services/orion-graph-compression/scripts/publish_stale_mark.py \
        --url redis://<tailscale-node-ip>:6379/0 --scope episodic --reason manual_smoke
"""
from __future__ import annotations

import argparse
import asyncio
import time

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.graph_compression import CompressionStalenessMarkV1


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="Redis bus URL")
    parser.add_argument("--channel", default="orion:graph:compression:stale")
    parser.add_argument("--scope", choices=["episodic", "substrate"], required=True)
    parser.add_argument("--region-id", default=None)
    parser.add_argument("--reason", default="manual_smoke")
    parser.add_argument("--source-service", default="graph-compression-smoke-cli")
    args = parser.parse_args()

    mark = CompressionStalenessMarkV1(
        scope=args.scope,
        region_id=args.region_id,
        reason=args.reason,
        source_service=args.source_service,
        ts=time.time(),
    )
    env = BaseEnvelope(
        kind="graph.compression.stale.v1",
        source=ServiceRef(name=args.source_service, version="0"),
        payload=mark.model_dump(mode="json"),
    )
    bus = OrionBusAsync(url=args.url)
    await bus.connect()
    try:
        await bus.publish(args.channel, env)
        print(f"published {mark.model_dump(mode='json')} to {args.channel}")
    finally:
        await bus.close()


if __name__ == "__main__":
    asyncio.run(main())
