#!/usr/bin/env python3
"""Put named chat turns that were never remembered into episodes and distill them (issue #5194).

Four turns were missed by orion-memory-consolidation on 2026-12-04 and 2026-12-14. The service now
looks for such turns itself (app/missed_turns.py), but only three days back, and a live distill stamps
its memories with today's date. This one-time restore covers the named turns and keeps their own dates.

It is a thin front on ``scripts/backfill_episode_memory_jul_sep.py``: same grouping, distill, persist,
GPU hold, "no confirmation questions" rule and file privacy. Only the plan differs: exact turn ids
instead of everything older than the tracker. The turns get their own closed episode, as the service
gives any missed turn whose neighbours' episode has already closed; no existing episode is changed.

    plan <turn ids>   snapshot the turns and group them     (no DB writes, no GPU)
    dry-run           distill and validate                  (no DB writes)
    counts            before/after counts (--label before|after)
    run               write the episodes and memories (safe to repeat)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import scripts.backfill_episode_memory_jul_sep as B  # noqa: E402

ISSUE = "5194"
CLOSE_REASON = "late:missed_turn"  # app/episode_shadow.CLOSE_MISSED_TURN

TURNS_SQL = """
SELECT id, correlation_id, source, session_id, prompt, response, created_at, client_meta, spark_meta
FROM chat_history_log WHERE correlation_id = ANY(%(ids)s) ORDER BY created_at, correlation_id
"""
CLOCK_SQL = """
SELECT session_id, prompt, created_at FROM chat_history_log
WHERE session_id = ANY(%(sessions)s) AND created_at <= %(last)s
"""
HELD_SQL = """
SELECT e.episode_id, t->>'correlation_id' AS cid
FROM memory_episode_shadow e, jsonb_array_elements(e.turns) t
WHERE t->>'correlation_id' = ANY(%(ids)s)
"""


def point_backfill_at_this_job() -> None:
    """The backfill keeps its job identity in module globals; give this job its own."""
    B.ISSUE = ISSUE
    B.OUT = Path("/tmp/memory-restore-missed-turns-5194")
    B.RUN_PREFIX = f"restore{ISSUE}-"
    B.HOLDER = f"operator:memory-restore-{ISSUE}"
    B.EPISODE_NS = uuid.uuid5(uuid.NAMESPACE_URL, f"orion/issue/{ISSUE}")


def build_episodes(rows: list[dict[str, Any]], clock_rows: list[dict[str, Any]], *, now: datetime) -> list[dict[str, Any]]:
    """The turns grouped by the live boundary rule, each group closed now and by no turn."""
    targets, skipped = B.select_targets(rows, set())
    if skipped:
        raise SystemExit(f"not memory turns under the live rule: {skipped}")
    episodes = B.group_episodes(targets, clock_rows=clock_rows)
    for e in episodes:
        e.update(closed_at=now.isoformat(), close_reason=CLOSE_REASON, closing_turn_id=None, phase_at_close=None,
                 boundary_score_at_close=None, close_lag_sec=(now - B._utc(e["last_turn_at"])).total_seconds())
    return episodes


async def refuse_if_held_elsewhere(args: argparse.Namespace) -> None:
    """The running service places missed turns too. If it got to one first, writing the plan would
    remember that turn twice."""
    episodes = B._load_plan()["episodes"]
    mine = {e["episode_id"] for e in episodes}
    held = await B._fetch(B.OneShotPool(args.dsn), HELD_SQL, {"ids": [t for e in episodes for t in e["turn_ids"]]})
    held = [h for h in held if h["episode_id"] not in mine]
    if held:
        raise SystemExit(f"already in another episode, re-plan without them: {held}")


async def cmd_plan(args: argparse.Namespace) -> int:
    pool = B.OneShotPool(args.dsn)
    ids = list(dict.fromkeys(args.turn_ids))
    held = await B._fetch(pool, HELD_SQL, {"ids": ids})
    if held:
        raise SystemExit(f"already in an episode: {held}")
    rows = await B._fetch(pool, TURNS_SQL, {"ids": ids})
    if len(rows) != len(ids):
        raise SystemExit(f"found {len(rows)} of {len(ids)} turns")
    clock = await B._fetch(pool, CLOCK_SQL, {"sessions": sorted({r["session_id"] for r in rows}),
                                             "last": max(r["created_at"] for r in rows)})
    episodes = build_episodes(rows, clock, now=datetime.now(timezone.utc))
    B.write_private(B.OUT / "targets.jsonl", "".join(json.dumps(r, default=str) + "\n" for r in rows))
    B.write_private(B.OUT / "episodes.json", json.dumps({"summary": {"targets": len(rows)}, "episodes": episodes},
                                                        default=str, indent=1))
    for e in episodes:
        print(e["episode_id"], e["episode_status"], e["started_at"], e["last_turn_at"], e["turn_ids"])
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dsn", default=None)
    p.add_argument("--bus-url", default=os.environ.get("ORION_BUS_URL"))
    p.add_argument("--gateway", default=os.environ.get("ORION_LLM_GATEWAY_URL"))
    p.add_argument("--queue-wait-sec", type=float, default=3600.0)
    p.add_argument("--max-hold-sec", type=float, default=900.0)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").add_argument("turn_ids", nargs="+")
    sub.add_parser("dry-run")
    sub.add_parser("run")
    sub.add_parser("counts").add_argument("--label", choices=("before", "after"), required=True)
    args = p.parse_args(argv)
    args.dsn = args.dsn or B.default_dsn()
    point_backfill_at_this_job()
    if args.cmd == "plan":
        return asyncio.run(cmd_plan(args))
    if args.cmd == "counts":
        return B.cmd_counts(args)
    if not args.bus_url:
        raise SystemExit("ORION_BUS_URL is not set: the GPU pool hold needs the bus")
    if args.cmd == "dry-run":
        args.episodes, args.exchanges = 10**6, 0  # every planned episode
        return B.cmd_dry_run(args)
    asyncio.run(refuse_if_held_elsewhere(args))
    args.limit, args.confirmation_asks = 0, False
    return B.cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
