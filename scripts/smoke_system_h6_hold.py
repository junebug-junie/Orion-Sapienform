#!/usr/bin/env python3
"""Live smoke for issue #4418: trip H6 on a system-priority hold.

Requires the live pool's ``system_max_hold_sec`` to be short enough to observe
(e.g. temporarily 90 s). Acquires a non-operator system hold, heartbeats until
the pool answers ``recall`` (or timeout), then releases and prints the lease id
so the census can join ``gpu_pool_events`` on ``priority='system' AND
reason='background_max_hold'``.

    ORION_BUS_URL=redis://... PYTHONPATH=. .venv/bin/python \
      scripts/smoke_system_h6_hold.py [--cap-hint-sec 90] [--timeout-sec 300]

Does not change pool config. Does not mark operator. Work class ``agent``.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.core.bus.async_service import OrionBusAsync  # noqa: E402
from orion.gpu_pool.client import (  # noqa: E402
    acquire_hold,
    heartbeat_lease,
    release_lease,
)


HOLDER = "verify-live:4418"
SOURCE = "smoke_system_h6_hold"


async def run(*, cap_hint_sec: float, timeout_sec: float) -> int:
    bus_url = os.environ.get("ORION_BUS_URL")
    if not bus_url:
        print("ORION_BUS_URL required", file=sys.stderr)
        return 2
    request_id = f"4418-smoke:{uuid.uuid4().hex[:12]}"
    bus = OrionBusAsync(url=bus_url)
    await bus.connect()
    lease_id = None
    try:
        reply = await acquire_hold(
            bus,
            holder=HOLDER,
            work_class="agent",
            request_id=request_id,
            priority="system",
            source=SOURCE,
        )
        print(f"acquire status={reply.status} reason={reply.reason!r} lease_id={reply.lease_id}")
        if reply.status not in ("granted", "queued"):
            return 1
        lease_id = reply.lease_id
        # Wait for grant if queued.
        deadline = time.monotonic() + timeout_sec
        while reply.status == "queued" and time.monotonic() < deadline:
            await asyncio.sleep(2.0)
            reply = await heartbeat_lease(bus, lease_id, source=SOURCE)
            print(f"queue-wait status={reply.status} reason={reply.reason!r}")
            if reply.status == "unavailable":
                return 1
        if reply.status != "granted" and reply.status != "recall":
            # first heartbeat after grant path
            pass
        # Heartbeat until recall or timeout. Cap hint tells us when to expect it.
        print(f"holding; expect recall near {cap_hint_sec}s granted (timeout {timeout_sec}s)")
        t0 = time.monotonic()
        while time.monotonic() < deadline:
            beat = await heartbeat_lease(bus, lease_id, source=SOURCE)
            age = time.monotonic() - t0
            print(f"t+{age:.1f}s heartbeat status={beat.status} reason={beat.reason!r} recall_by={beat.recall_by}")
            if beat.status == "recall":
                print(f"RECALL lease_id={lease_id} after {age:.1f}s")
                # Finish: release so we do not burn clawback grace on a real seat.
                rel = await release_lease(bus, lease_id, source=SOURCE, outcome="ok",
                                         detail="4418_smoke_after_recall")
                print(f"release status={rel.status} reason={rel.reason!r}")
                print(f"SMOKE_OK lease_id={lease_id}")
                return 0
            if beat.status not in ("granted", "recall"):
                print(f"unexpected status {beat.status!r}; stopping")
                return 1
            await asyncio.sleep(2.0)
        print(f"TIMEOUT lease_id={lease_id} no recall within {timeout_sec}s", file=sys.stderr)
        return 1
    finally:
        if lease_id:
            try:
                await release_lease(bus, lease_id, source=SOURCE, outcome="ok", detail="4418_smoke_cleanup")
            except Exception as exc:  # noqa: BLE001
                print(f"cleanup release: {exc}", file=sys.stderr)
        await bus.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cap-hint-sec", type=float, default=90.0)
    p.add_argument("--timeout-sec", type=float, default=300.0)
    args = p.parse_args()
    return asyncio.run(run(cap_hint_sec=args.cap_hint_sec, timeout_sec=args.timeout_sec))


if __name__ == "__main__":
    raise SystemExit(main())
