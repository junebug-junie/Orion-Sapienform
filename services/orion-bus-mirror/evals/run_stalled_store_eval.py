"""Load test: a store that stalls for 60 s must not change what the mirror counts (issue #5940).

Real Redis pub/sub, real SQLite file, real clock. One publisher sends a fixed-rate timer. The
chosen store stalls: "graph" (every graph write hangs for its 10 s timeout, then fails) or
"sqlite" (one statement holds the shared connection for exactly that long) or "prune" (the
mirror's own prune, with real DELETEs, on a file seeded with old 5 KB rows and pushed out of the
page cache; the live cause on 2026-12-30). ``--dir`` puts the file on a slower disk.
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


def seed(path: str, rows: int) -> None:
    """Old rows the size of the live ones, on disk and not in memory."""
    pad = "x" * 5000
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE bus_events (timestamp TEXT, channel TEXT, envelope_json TEXT)")
        for start in range(0, rows, 1000):
            conn.executemany(
                "INSERT INTO bus_events VALUES ('2026-01-01T00:00:00+00:00', 'orion:old', ?)", [(pad,)] * 1000
            )
            conn.commit()
    with open(path, "rb+") as handle:
        os.fsync(handle.fileno())
        os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


async def run(args: argparse.Namespace) -> dict:
    store, port, rate, stall_sec, tail_sec = args.store, args.port, args.rate, args.stall_sec, args.tail_sec
    tmp = tempfile.TemporaryDirectory(dir=args.dir)
    if store == "prune":
        seed(f"{tmp.name}/mirror.sqlite", args.old_rows)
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

    real_prune, deletes = mirror._prune_old_bus_events, []

    class TimedConn:
        def __init__(self, conn):
            self._conn = conn

        def __getattr__(self, name):
            return getattr(self._conn, name)

        async def execute(self, sql, *params):
            began = time.monotonic()
            cursor = await self._conn.execute(sql, *params)
            if sql.startswith("DELETE"):
                deletes.append(time.monotonic() - began)
            return cursor

    async def prune(conn, **kw):
        if store == "prune":
            await asyncio.sleep(max(0.0, stall["from"] - time.time()))
            return await real_prune(TimedConn(conn), batch_size=args.prune_batch, **kw)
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
        "deletes": len(deletes), "longest_delete_sec": round(max(deletes, default=0.0), 2),
        # A prune that never held the connection long proves nothing.
        "ok": (store != "prune" or max(deletes, default=0.0) >= args.min_delete_sec) and sum(heard.values()) == n and rows == n and max(map(abs, errors)) <= 2,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store", choices=["graph", "sqlite", "prune"])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--rate", type=float, default=40.0)
    parser.add_argument("--stall-sec", type=float, default=60.0)
    parser.add_argument("--tail-sec", type=float, default=20.0)
    parser.add_argument("--old-rows", type=int, default=100_000, help="prune: rows to delete")
    parser.add_argument("--prune-batch", type=int, default=500, help="prune: rows per DELETE (live before: 5000)")
    parser.add_argument("--min-delete-sec", type=float, default=0.5, help="prune: fail if no DELETE took this long")
    parser.add_argument("--dir", help="where the SQLite file goes (default: the temp directory)")
    args = parser.parse_args()
    if args.port == 6379:
        parser.error("6379 is the live bus port; start a private Redis on another one")
    result = asyncio.run(run(args))
    print(json.dumps(result))
    sys.exit(0 if result["ok"] else 1)
