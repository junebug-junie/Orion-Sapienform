"""issue #3806: do dawn/dusk/lights-on dominate camera scene-change readings?

Read-only. Replays the hour-of-day concentration check that justified deleting the
cameras' legacy clipped-z rollback (PR #4554 / issue #3851).

    PYTHONDONTWRITEBYTECODE=1 POSTGRES_URI=... \\
      python services/orion-substrate-runtime/evals/run_camera_light_dominance_check.py --days 7

Exit 0 = not light-dominated (safe for legacy delete), 1 = light-dominated,
3 = insufficient rows, 2 = no POSTGRES_URI.

Lightish local hours (America/Los_Angeles): dawn {6,7}, dusk {16,17,18},
lights-on evening {17..21}. Dominates when lightish hours hold >= 50% of
high (>2 nats) readings OR >= 50% of attention wins, AND mean_light >
1.5 * mean_other.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

CAMERAS = ("node:substrate.perception", "node:substrate.perception_walkway")
LABEL = {
    "node:substrate.perception": "room",
    "node:substrate.perception_walkway": "walkway",
}
LOCAL = ZoneInfo("America/Los_Angeles")
DAWN = {6, 7}
DUSK = {16, 17, 18}
LIGHTS = {17, 18, 19, 20, 21}
LIGHTISH = DAWN | DUSK | LIGHTS
CROSS_NATS = 2.0
MIN_ROWS = 500


def analyze(
    rows: list[tuple[str, datetime, float]],
    wins: list[tuple[datetime, object]],
) -> tuple[list[str], bool]:
    """Return (report lines, dominates_any). Pure so tests can replay fixtures."""
    stats: dict[str, dict[int, dict[str, float]]] = {
        c: {h: {"n": 0, "sum": 0.0, "cross": 0, "wins": 0, "ticks": 0} for h in range(24)}
        for c in CAMERAS
    }
    for node_id, observed_at, value in rows:
        h = observed_at.astimezone(LOCAL).hour
        s = stats[node_id][h]
        s["n"] += 1
        s["sum"] += float(value)
        if float(value) > CROSS_NATS:
            s["cross"] += 1
    for generated_at, ids in wins:
        h = generated_at.astimezone(LOCAL).hour
        if not isinstance(ids, list):
            continue
        for c in CAMERAS:
            stats[c][h]["ticks"] += 1
            if c in ids:
                stats[c][h]["wins"] += 1

    lines: list[str] = []
    dominates_any = False
    for c in CAMERAS:
        label = LABEL[c]
        total_n = sum(stats[c][h]["n"] for h in range(24))
        total_cross = sum(stats[c][h]["cross"] for h in range(24))
        total_sum = sum(stats[c][h]["sum"] for h in range(24))
        total_wins = sum(stats[c][h]["wins"] for h in range(24))
        light_n = sum(stats[c][h]["n"] for h in LIGHTISH)
        light_cross = sum(stats[c][h]["cross"] for h in LIGHTISH)
        light_wins = sum(stats[c][h]["wins"] for h in LIGHTISH)
        light_sum = sum(stats[c][h]["sum"] for h in LIGHTISH)
        sample_share = light_n / total_n if total_n else 0.0
        cross_share = light_cross / total_cross if total_cross else 0.0
        win_share = light_wins / total_wins if total_wins else 0.0
        mean_light = light_sum / light_n if light_n else 0.0
        mean_other = (
            (total_sum - light_sum) / (total_n - light_n) if total_n > light_n else 0.0
        )
        hour_means = []
        for h in range(24):
            s = stats[c][h]
            if s["n"] == 0:
                continue
            hour_means.append((s["sum"] / s["n"], h))
        top = sorted(hour_means, reverse=True)[:3]
        dominates = (cross_share >= 0.50 or win_share >= 0.50) and mean_light > 1.5 * max(
            mean_other, 1e-9
        )
        dominates_any = dominates_any or dominates
        lines.append(
            f"{label}: n={total_n} lightish sample={sample_share:.1%} "
            f"cross={cross_share:.1%} wins={win_share:.1%} "
            f"mean_light={mean_light:.3f} mean_other={mean_other:.3f} "
            f"top="
            + ",".join(f"{h}h={m:.3f}" for m, h in top)
            + f" dominates={dominates}"
        )
    return lines, dominates_any


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS)
    args = ap.parse_args(argv)
    uri = os.environ.get("POSTGRES_URI")
    if not uri:
        print("POSTGRES_URI not set (live-only eval)", file=sys.stderr)
        return 2
    import psycopg2

    now = datetime.now(timezone.utc)
    start = now - timedelta(days=args.days)
    with psycopg2.connect(uri) as conn, conn.cursor() as cur:
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute(
            "SELECT node_id, observed_at, value FROM substrate_node_signal_history "
            "WHERE node_id = ANY(%s) AND scale = 'v2' "
            "AND observed_at >= %s AND observed_at < %s",
            (list(CAMERAS), start, now),
        )
        rows = cur.fetchall()
        cur.execute(
            "SELECT generated_at, projection_json->'attended_node_ids' "
            "FROM substrate_attention_broadcast_log "
            "WHERE generated_at >= %s AND generated_at < %s",
            (start, now),
        )
        wins = cur.fetchall()

    per_cam = defaultdict(int)
    for node_id, _, _ in rows:
        per_cam[node_id] += 1
    if any(per_cam[c] < args.min_rows for c in CAMERAS):
        print(
            f"INSUFFICIENT: need >={args.min_rows} v2 rows/camera; got {dict(per_cam)}",
            file=sys.stderr,
        )
        return 3

    print(
        f"window UTC {start:%Y-%m-%dT%H:%MZ} .. {now:%Y-%m-%dT%H:%MZ} "
        f"(local America/Los_Angeles); lightish={sorted(LIGHTISH)}"
    )
    lines, dominates = analyze(rows, wins)
    for line in lines:
        print(line)
    if dominates:
        print("OVERALL: light-dominated")
        return 1
    print("OVERALL: not light-dominated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
