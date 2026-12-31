#!/usr/bin/env python3
"""Put named chat turns that were never remembered into episodes and distill them (issue #5194).

Four turns were missed by orion-memory-consolidation on 2026-12-04 and 2026-12-14. The service now
looks for such turns itself (app/missed_turns.py), but only three days back. This one-time restore covers
the named turns.

It is a thin front on ``scripts/backfill_episode_memory_jul_sep.py``: same grouping, distill, persist,
GPU hold, "no confirmation questions" rule and file privacy. Only the plan differs: exact turn ids
instead of everything older than the tracker. The turns get their own closed episode, as the service
gives any missed turn whose neighbours' episode has already closed; no existing episode is changed.

Unlike the backfill, and like the service, ``created_at`` is the write time: the temporal-self chronicle
reads memories by it and only moves forward, so a back-dated row is never folded. ``occurred_at`` is the time of the chat when the distiller gives no date. No supersede check
runs, so the late ``created_at`` cannot retire a newer memory here.

    plan <turn ids>   snapshot the turns and group them     (no DB writes, no GPU)
    dry-run           distill and validate                  (no DB writes)
    counts            before/after counts (--label before|after)
    run               write exactly what the dry run distilled; no GPU (safe to repeat)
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
SELECT id, correlation_id, source, session_id, prompt, response, created_at, client_meta, spark_meta, turn_origin, speaker
FROM chat_history_log WHERE correlation_id = ANY(%(ids)s) ORDER BY created_at, correlation_id
"""
CLOCK_SQL = """
SELECT session_id, prompt, created_at, speaker FROM chat_history_log
WHERE session_id = ANY(%(sessions)s) AND created_at <= %(last)s
"""
# app/episode_shadow._TRACKER_LOCK_SQL
LOCK_SQL = "SET LOCAL lock_timeout = '5s'; SELECT pg_advisory_xact_lock(hashtext('memory_episode_shadow'))"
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
    B.memory_written_at = lambda _episode: datetime.now(timezone.utc)
    B.validated_for = validated_and_dated


_validated_for = B.validated_for


def validated_and_dated(episode: dict[str, Any], turns: list[Any], answer: dict[str, Any]):
    from orion.memory.episode.validate import date_undated

    result = _validated_for(episode, turns, answer)
    date_undated(result.memories, B._utc(episode["last_turn_at"]))
    return result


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


async def claim(pool: Any, episode: dict[str, Any], mine: list[str]) -> None:
    """Write the episode row, unless another episode holds one of its turns. Check and write are one
    transaction under the service's own tracker lock, so the service cannot place a turn in between."""
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute(LOCK_SQL)
            rows = await (await conn.execute(HELD_SQL, {"ids": episode["turn_ids"]})).fetchall()
            held = [dict(r) for r in rows if r["episode_id"] not in mine]
            if held:
                raise SystemExit(f"already in another episode, re-plan without them: {held}")
            await conn.execute(B.INSERT_SHADOW_SQL, B.shadow_params(episode))


async def cmd_run(args: argparse.Namespace) -> int:
    pool = B.OneShotPool(args.dsn)
    episodes = B._load_plan()["episodes"]
    mine = [e["episode_id"] for e in episodes]
    done = {r["episode_id"] for r in await B._fetch(pool, B.DONE_SQL, (mine,))}
    todo = [e for e in episodes if e["episode_id"] not in done]
    missing = [e["episode_id"] for e in todo if e["episode_status"] == "closed" and not B.cache_path_for(e).exists()]
    if missing:
        raise SystemExit(f"no distilled answer, do the dry run first: {missing}")
    prog = B.Progress(B.OUT / "progress.log", len(todo), sum(len(e["turn_ids"]) for e in todo))
    prog.line(f"run_started todo={len(todo)} already_done={len(done)}")
    for e in todo:
        now = datetime.now(timezone.utc)
        e.update(closed_at=now.isoformat(), close_lag_sec=(now - B._utc(e["last_turn_at"])).total_seconds())
        await claim(pool, e, mine)
        written = "skipped"
        if e["episode_status"] == "closed":
            answer = json.loads(B.cache_path_for(e).read_text(encoding="utf-8"))
            written = (await B.persist(pool, e, await B.load_turns(pool, e), answer))["counts"]
        prog.done += 1
        prog.turns += len(e["turn_ids"])
        prog.line(f"episode_done episode={e['episode_id']} written={written}")
    return 0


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
    if args.cmd == "run":
        return asyncio.run(cmd_run(args))
    if not args.bus_url:
        raise SystemExit("ORION_BUS_URL is not set: the GPU pool hold needs the bus")
    args.episodes, args.exchanges = 10**6, 0  # every planned episode
    return B.cmd_dry_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
