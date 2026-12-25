#!/usr/bin/env python3
"""How long Juniper waits, before and after Intent's head start (Understanding Step 2). Read-only.

    python3 scripts/analysis/intent_head_start_timing.py [--days 7]

Two times per message of hers, median and p95, from the turn record (cockpit_turn_sighting):
  before the writer   from her message (ingress) to the hand-over to the writer (harness_dispatch)
  to the reply        from her message to the finished reply (the last finalize)

Groups: ``no head start row`` is every message from before INTENT_HEAD_START_ENABLED, which is the "before". ``used`` started from the
picture. ``fallback: <reason>`` ran Mind as before. Compare "used" with the messages before the switch, not with the fallbacks: a
fallback is not a random message. It runs today too, and then it is the baseline alone.

Her messages are the ones whose ingress record has a mode and a surface_context. A turn with no finished reply is counted
apart, never as a fast one. Reads as orion_readonly: from Orion's own turns over the login they carry, on the host through
scripts/orion_sql_read.py. So Orion can run the same.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_self_now_gate  # noqa: E402 -- its read: Orion's own turns may not `docker exec`, so there it uses their login

NO_ROW = "no head start row"
TURNS_SQL = """
SELECT coalesce(json_agg(t), '[]') FROM (
  SELECT correlation_id AS id,
    extract(epoch FROM min(ts) FILTER (WHERE stage = 'harness_dispatch') - min(ts) FILTER (WHERE stage = 'ingress')) AS before_writer,
    extract(epoch FROM max(ts) FILTER (WHERE stage = 'finalize') - min(ts) FILTER (WHERE stage = 'ingress')) AS to_reply
  FROM cockpit_turn_sighting
  WHERE ts > (now() AT TIME ZONE 'UTC') - interval '{days} days' - interval '6 hours' AND stage IN ('ingress', 'harness_dispatch', 'finalize')
  GROUP BY 1
  HAVING bool_or(stage = 'ingress' AND raw ? 'mode' AND raw ? 'surface_context')
     AND min(ts) FILTER (WHERE stage = 'ingress') > (now() AT TIME ZONE 'UTC') - interval '{days} days') t
"""
ROWS_SQL = """
SELECT coalesce(json_agg(t), '[]') FROM (
  SELECT correlation_id AS id, outcome, reason, gather_ms, mind_ms FROM intent_head_start
  WHERE at > now() - interval '{days} days' - interval '6 hours') t
"""


def middle(values: Sequence[float], q: float) -> Optional[float]:
    """The nearest-rank quantile: always a time that really happened."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)] if ordered else None


def group_of(row: Optional[dict[str, Any]]) -> str:
    if row is None:
        return NO_ROW
    return "used" if row["outcome"] == "used" else f"fallback: {row['reason']}"


def summary(turns: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_id = {r["id"]: r for r in rows}
    groups: dict[str, list[dict[str, Any]]] = {}
    for t in turns:
        groups.setdefault(group_of(by_id.get(t["id"])), []).append(t)
    out = {}
    for name in sorted(groups, key=lambda g: (g != NO_ROW, g != "used", g)):
        got = groups[name]
        out[name] = {"messages": len(got), "no_reply": sum(t["to_reply"] is None for t in got)}
        for key in ("before_writer", "to_reply"):
            secs = [float(t[key]) for t in got if t[key] is not None]
            out[name][key] = {"n": len(secs), "median": middle(secs, 0.5), "p95": middle(secs, 0.95)}
    return out


def text(found: dict[str, dict[str, Any]], days: int) -> str:
    def secs(v: Optional[float]) -> str:
        return "-" if v is None else f"{v:.1f} s"

    lines = [f"Juniper's messages of the last {days} days"]
    for name, g in found.items():
        lines.append(f"{name}: {g['messages']} messages, {g['no_reply']} without a finished reply")
        for key, words in (("before_writer", "before the writer starts"), ("to_reply", "to the finished reply")):
            lines.append(f"  {words}: median {secs(g[key]['median'])}, p95 {secs(g[key]['p95'])} (n={g[key]['n']})")
    return "\n".join(lines) if found else lines[0] + ": none"


def read(sql: str) -> list[dict[str, Any]]:
    try:
        # As text: over the login of Orion's turn a json value comes back as a Python list, and str() of that is no JSON.
        return json.loads(check_self_now_gate._read(f"SELECT ({' '.join(sql.split())})::text"))
    except Exception as exc:  # noqa: BLE001 -- the caller says that it could not read
        raise RuntimeError((str(exc).strip() or type(exc).__name__).splitlines()[0]) from exc


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        turns = read(TURNS_SQL.format(days=args.days))
    except RuntimeError as exc:
        print(f"UNKNOWN: the turn record could not be read: {exc}")
        return 2
    note = ""
    try:
        rows = read(ROWS_SQL.format(days=args.days))
    except RuntimeError as exc:  # before the migration there is no such table, and every message is a "before"
        rows, note = [], f"\n(intent_head_start could not be read, so every message counts as before: {exc})"
    found = summary(turns, rows)
    print(json.dumps(found, indent=1) if args.json else text(found, args.days) + note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
