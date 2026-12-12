"""Replay the stored bus rollup and write the formation report.

Usage, from the repo root, with a read-only Postgres URI:

    python3 evals/mind_atlas_replay/run_replay.py /tmp/mind-atlas-replay.json

The URI is POSTGRES_URI or MIND_ATLAS_REPLAY_DSN. The report is the gate in
the mind atlas design, acceptance check 2 and check 4. It does not draw the picture.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from orion.mind_atlas.replay import blank_share_by_kind, rail_day, rail_window, replay_rollups  # noqa: E402


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/mind-atlas-replay.json")
    uri = os.environ.get("MIND_ATLAS_REPLAY_DSN") or os.environ.get("POSTGRES_URI")
    if not uri:
        print("Set POSTGRES_URI or MIND_ATLAS_REPLAY_DSN. No report written.")
        return 2
    rows, blanks, day = _load(uri)
    report = replay_rollups(rows)
    report["blank_correlation_by_kind"] = blanks
    report["rail_day"] = day
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    grain = report["grains"]["6h"]
    print(f"wrote {out}")
    print(f"buckets {report['rollup_buckets']} skipped_partial {report['skipped_partial_buckets']}")
    print(f"6h formation_above_noise {grain['formation_above_noise']}")
    for name, variant in grain["variants"].items():
        sm = variant["split_merge"]
        bd = variant["born_died"]
        same = variant.get("same_size") or {}
        print(
            f"  {name}: split+merge {sm['between']} vs floor {sm['floor']}; "
            f"born+died {bd['between']} vs floor {bd['floor']}; "
            f"same-size pairs {same.get('pairs')} "
            f"split+merge {same.get('split_merge')} born+died {same.get('born_died')}"
        )
    rail = report.get("rail_day") or {}
    if rail:
        print(
            f"rail day tokens {rail.get('llm_tokens')} "
            f"contact {rail.get('contact_tokens')} "
            f"unattributed_share {rail.get('unattributed_share')} "
            f"accounted {rail.get('accounted')} door_nodes {rail.get('door_nodes')}"
        )
    return 0


def _load(uri: str):
    import psycopg2
    import psycopg2.extras

    conn = psycopg2.connect(uri)
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute("SET statement_timeout = 120000")
        cur.execute(
            """
            SELECT bucket_start, hops, publishes, partial
            FROM bus_traffic_rollup_5m
            WHERE bucket_start >= %s
            ORDER BY bucket_start
            """,
            (datetime.now(timezone.utc) - timedelta(days=40),),
        )
        rows = [dict(row) for row in cur.fetchall()]
        try:
            cur.execute(
                """
                SELECT source_kind, correlation_id
                FROM temporal_self_event
                WHERE occurred_at >= %s
                """,
                (datetime.now(timezone.utc) - timedelta(days=30),),
            )
            blanks = blank_share_by_kind([dict(row) for row in cur.fetchall()])
        except Exception as exc:
            conn.rollback()
            blanks = {"error": str(exc)}
        cur.execute("SELECT min(segment_started_at) AS started, max(segment_started_at) AS ended FROM bus_tract")
        span = dict(cur.fetchone() or {})
        start, end = rail_window(datetime.now(timezone.utc), span.get("started"), span.get("ended"))
        cur.execute(
            """
            SELECT call_id, recorded_at, holder, model, correlation_id,
                   prompt_tokens, completion_tokens, duration_ms
            FROM llm_call_usage
            WHERE recorded_at >= %s AND recorded_at < %s
            """,
            (start, end),
        )
        calls = [dict(row) for row in cur.fetchall()]
        cur.execute(
            """
            SELECT correlation_id, segment_started_at, steps
            FROM bus_tract
            WHERE segment_started_at >= %s AND segment_started_at < %s
            """,
            (start - timedelta(hours=6), end),
        )
        tracts = [dict(row) for row in cur.fetchall()]
        day = rail_day(calls, tracts)
        day["window_start"] = start.isoformat()
        day["window_end"] = end.isoformat()
        day["full_day"] = (end - start) >= timedelta(hours=20)
        day["coverage"] = "24h" if day["full_day"] else "tract_overlap"
        return rows, blanks, day
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
