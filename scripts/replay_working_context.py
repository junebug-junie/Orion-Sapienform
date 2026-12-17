#!/usr/bin/env python3
"""Can the working context predict what Orion's organs cite? (issue #5155, A9). Read-only on the database.

Default: COUNT. How many reads since the link writers went live could be graded, at what rate, and the date there would be enough. It prints no
score of any newer read: the newer reads are graded once, together, and looking early would spend them.
--older: scores the reads BEFORE 2026-12-01, where settings may be chosen.
--grade: the one planned grading. Refused until there are 300 usable reads over 21 days, and refused again once a result
is stored (docs/superpowers/evals/working-context-grading.json, committed with the PR that reports it).

Run: POSTGRES_URI=... python3 scripts/replay_working_context.py [--older | --grade]"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "services/orion-durable-runs")]

from app.experience_graph import (  # noqa: E402
    _rows,
    concerns_then,
    load_held,
    load_links,
    load_periods,
    load_stored,
)
from orion.rhythm.registry import load_clock_registry  # noqa: E402
from orion.working_context.replay import (  # noqa: E402
    APART,
    GRADE_FROM,
    MIN_DAYS,
    MIN_READS,
    NOT_GRADED,
    Read,
    grade,
    scores,
    usable_shape,
)
from orion.working_context.strength import Graph, context_strengths, own_strength, uses_of  # noqa: E402

RESULT = ROOT / "docs/superpowers/evals/working-context-grading.json"
DENVER = ZoneInfo("America/Denver")
READS_SQL = """
SELECT s.shown_id, s.reader_organ AS organ, s.reader_run_ref AS run_ref, coalesce(x.shown_order, s.event_ids) AS event_ids,
  s.shown_at, coalesce(x.shuffled, false) AS shuffled,
  ARRAY(SELECT u.event_id FROM experience_use u WHERE u.shown_id = s.shown_id AND position('|' in u.citing_ref) = 0) AS cited
FROM experience_shown s LEFT JOIN experience_shown_shuffle x USING (shown_id)
WHERE s.closed_at IS NOT NULL AND s.shown_at >= %(lo)s AND s.shown_at < %(hi)s ORDER BY s.shown_at
"""


async def rebuild(conn, row: dict, clock_kinds: dict[str, str], *, score: bool) -> tuple[bool, Read | None]:
    """(a shown experience has a stored link path from something held, the read's values when ``score``)."""
    at = row["shown_at"]
    links = await load_links(conn, at, skip_writers=NOT_GRADED)
    graph = Graph(links)
    held = await load_held(conn, at, await concerns_then(conn, at) or [])
    warm = context_strengths(graph, held)
    shown = list(dict.fromkeys(row["event_ids"]))
    if not any(warm.get(e, (0.0,))[0] > 0 for e in shown):
        return False, None
    if not score:
        return True, None
    periods, stored = await load_periods(conn, at, clock_kinds), await load_stored(conn, shown, at)
    lived = {r["event_id"]: r["occurred_at"].timestamp() for r in await _rows(
        conn, "SELECT event_id, occurred_at FROM temporal_self_event WHERE event_id = ANY(%(e)s::text[])", e=shown)}
    own = {e: (own_strength(uses_of(e, graph, stored), at, periods)[0]) for e in shown}
    own = {e: -math.inf if v is None else v for e, v in own.items()}
    earned = context_strengths(Graph(await load_links(conn, at, earned_only=True, skip_writers=NOT_GRADED)), held)
    reached = [e for e in shown if warm.get(e, (0.0,))[0] > 0]
    return True, Read(
        shown_id=row["shown_id"], organ=row["organ"], day=at.astimezone(DENVER).date(), cited=frozenset(row["cited"]),
        shuffled=row["shuffled"], reached=len(reached),
        reached_earned=sum(1 for e in reached if earned.get(e, (0.0,))[0] > 0),
        values={"shown_order": {e: -float(i) for i, e in enumerate(shown)},
                "recency": {e: lived.get(e, -math.inf) for e in shown}, "own_strength": own,
                "full": {e: own[e] + warm.get(e, (0.0,))[0] for e in shown}})


async def collect(conn, lo: datetime, hi: datetime, *, score: bool):
    clock_kinds = {c.id: c.source.temporal_source_kind for c in load_clock_registry().clocks.values()
                   if c.source.temporal_source_kind}
    shaped = [r for r in await _rows(conn, READS_SQL, lo=lo, hi=hi)
              if usable_shape(r["organ"], r["run_ref"], r["event_ids"], frozenset(r["cited"]))]
    linked, reads = [], []
    for row in shaped:
        ok, read = await rebuild(conn, row, clock_kinds, score=score)
        if ok:
            linked.append(row)
        if read is not None:
            reads.append(read)
    return shaped, linked, reads


def count_report(shaped: list[dict], linked: list[dict], now: datetime, since: datetime) -> dict:
    def pool(rows):
        return [r for r in rows if r["organ"] not in APART and not r["shuffled"]]

    n, days = len(pool(linked)), len({r["shown_at"].astimezone(DENVER).date() for r in pool(linked)})
    # The rate is the last 7 days': the whole span would hide a change in how often the organs read.
    lo = max(since, now - timedelta(days=7))
    rate = sum(1 for r in pool(linked) if r["shown_at"] >= lo) / max(1e-9, (now - lo).total_seconds() / 86400)
    wait = max((MIN_READS - n) / rate if rate else math.inf, MIN_DAYS - days, 0)
    return {"usable_reads": n, "usable_days": days, "needed": {"reads": MIN_READS, "days": MIN_DAYS},
            "cited_one_and_left_one": len(pool(shaped)),
            "left_out_no_link_path": len(pool(shaped)) - n, "usable_per_day_last_7d": round(rate, 2),
            "enough_on": None if math.isinf(wait) else (now + timedelta(days=wait)).date().isoformat(),
            "apart": dict(Counter(r["organ"] for r in linked if r["organ"] in APART)),
            "per_organ": dict(Counter(r["organ"] for r in pool(linked))),
            "shuffled_usable": sum(1 for r in linked if r["shuffled"] and r["organ"] not in APART)}


async def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--older", action="store_true")
    mode.add_argument("--grade", action="store_true")
    args = ap.parse_args(argv)
    if args.grade and RESULT.exists():
        print(f"refused: the newer reads were already graded ({RESULT}). A changed formula needs reads made after it.")
        return 2

    from psycopg import AsyncConnection
    from psycopg.rows import dict_row

    now = datetime.now(timezone.utc)
    async with await AsyncConnection.connect(os.environ["POSTGRES_URI"], autocommit=True, row_factory=dict_row) as conn:
        await conn.execute("SET default_transaction_read_only = on")
        if args.older:
            _, _, reads = await collect(conn, GRADE_FROM - timedelta(days=180), GRADE_FROM, score=True)
            pool = [r for r in reads if r.organ not in APART]
            print(json.dumps({"older_reads": len(pool), "scores": scores(pool)}, indent=1))
            return 0
        # The design starts the count when the link writers are live. Links made later from old records can carry what was
        # decided later (which thing a memory is about), so no read from before the first stored link counts.
        live = (await _rows(conn, "SELECT min(written_at) AS at FROM experience_edge"))[0]["at"]
        if live is None:
            print("refused: no link is stored yet, so the count has not started. Nothing was scored.")
            return 2
        start = max(GRADE_FROM, live)
        shaped, linked, _ = await collect(conn, start, now, score=False)
        counts = {"from": start.isoformat(), "writers_left_out": list(NOT_GRADED), **count_report(shaped, linked, now, start)}
        if not args.grade:
            print(json.dumps(counts, indent=1))
            return 0
        if counts["usable_reads"] < MIN_READS or counts["usable_days"] < MIN_DAYS:
            print(f"refused: {counts['usable_reads']} usable reads over {counts['usable_days']} days; the test needs "
                  f"{MIN_READS} over {MIN_DAYS}. Nothing was scored.")
            return 2
        _, _, reads = await collect(conn, start, now, score=True)
    result = {"graded_at": now.isoformat(), "from": start.isoformat(), **grade(reads), "counts": counts}
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
