"""Load test: a store that stalls for 60 s must not change what the mirror counts (issue #5940).

Real Redis pub/sub, real SQLite file, real clock. One publisher sends a fixed-rate timer. The
chosen store stalls: "graph" (every graph write hangs for its 10 s timeout, then fails) or
"sqlite" (one prune statement holds the shared connection, the live cause on 2026-12-30).
The counts per 5 s bucket are compared with what was published in that bucket.

    docker run -d --rm --init --name mirror-eval-redis -p 127.0.0.1:16399:6379 redis:7-alpine
    cd services/orion-bus-mirror && PYTHONPATH=../.. python evals/run_stalled_store_eval.py graph --port 16399

Only a loopback Redis on a port other than 6379 is accepted, so it cannot reach the live bus.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from contextlib import suppress
from pathlib import Path

BUCKET = 5
GRAPH_WRITE_SEC = 0.0087  # mean FalkorDB write, live 2026-12-30


async def run(store: str, port: int, rate: float, stall_sec: float, tail_sec: float) -> dict:
    tmp = tempfile.TemporaryDirectory()
    os.environ.update(
        ORION_BUS_URL=f"redis://127.0.0.1:{port}/0",
        MIRROR_PATTERN="orion:*",
        MIRROR_SQLITE_PATH=f"{tmp.name}/mirror.sqlite",
        MIRROR_PARQUET_DIR=f"{tmp.name}/parquet",
        MIRROR_GRAPH_ENABLED="true",
    )
    sys.path.insert(0, str(Path.cwd()))
    import redis.asyncio as aioredis

    import app.main as mirror
    from app.graph_writer import BusSynapticGraphWriter
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.core.bus.codec import OrionCodec

    stall = {"from": float("inf"), "to": float("inf")}

    class GraphClient:
        def graph_query(self, *args, **kwargs):
            left = stall["to"] - time.time() if time.time() >= stall["from"] else 0
            if store == "graph" and left > 0:
                time.sleep(min(10.0, left))
                raise TimeoutError("Timeout reading from socket")
            time.sleep(GRAPH_WRITE_SEC)
            return []

    async def prune(conn, **_):
        if store == "sqlite":
            await asyncio.sleep(max(0.0, stall["from"] - time.time()))
            await conn.create_function("hold", 0, lambda: time.sleep(stall_sec))
            await conn.execute("SELECT hold()")
        return 0

    rollups = []
    make_rollup = mirror.TrafficRollupAccumulator

    def rollup(**kw):
        rollups.append(make_rollup(**{**kw, "bucket_sec": BUCKET}))
        return rollups[-1]

    mirror._build_graph_writer = lambda: BusSynapticGraphWriter(GraphClient(), alpha=0.2)
    mirror._prune_old_bus_events = prune
    mirror.TrafficRollupAccumulator = rollup
    mirror.TRAFFIC_ROLLUP_FLUSH_CHECK_SEC = 1e6  # buckets are read here, at the end

    start = time.time() + 5
    stall["from"], stall["to"] = start + 10, start + 10 + stall_sec
    task = asyncio.create_task(mirror.mirror_bus())
    await asyncio.sleep(max(0.0, start - time.time()))

    client = aioredis.from_url(os.environ["ORION_BUS_URL"])
    data = OrionCodec().encode(BaseEnvelope(kind="test.event.v1", source=ServiceRef(name="timer"), payload={}))
    sent: Counter = Counter()
    n = int(rate * (10 + stall_sec + tail_sec))
    for i in range(n):
        await asyncio.sleep(max(0.0, start + i / rate - time.time()))
        sent[int(time.time() // BUCKET) * BUCKET] += 1
        await client.publish("orion:load:timer", data)
    await asyncio.sleep(3)

    heard = {s: b.channel_counts.get("orion:load:timer", 0) for s, b in rollups[0]._buckets.items()}
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
    await client.aclose()
    with sqlite3.connect(os.environ["MIRROR_SQLITE_PATH"]) as conn:
        [[rows]] = conn.execute("SELECT count(*) FROM bus_events WHERE channel = 'orion:load:timer'")
    tmp.cleanup()
    errors = [heard.get(s, 0) - sent[s] for s in sorted(sent)]
    return {
        "store": store, "stall_sec": stall_sec, "sent": n, "counted": sum(heard.values()), "rows_saved": rows,
        "buckets": len(sent), "worst_bucket_error": max(errors, key=abs), "bucket_errors": errors,
        # One message can cross a bucket edge on its way.
        "ok": sum(heard.values()) == n and rows == n and max(map(abs, errors)) <= 2,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store", choices=["graph", "sqlite"])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--rate", type=float, default=40.0)
    parser.add_argument("--stall-sec", type=float, default=60.0)
    parser.add_argument("--tail-sec", type=float, default=20.0)
    args = parser.parse_args()
    if args.port == 6379:
        parser.error("6379 is the live bus port; start a private Redis on another one")
    result = asyncio.run(run(args.store, args.port, args.rate, args.stall_sec, args.tail_sec))
    print(json.dumps(result))
    sys.exit(0 if result["ok"] else 1)
