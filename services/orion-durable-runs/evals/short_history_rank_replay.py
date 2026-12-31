#!/usr/bin/env python3
"""Eval: what does ranking a short history by the want's own urgency change? READ-ONLY.

A family with 1 to 9 past acts used to rank a want by its place among them, so anything under the lowest scored
exactly 0 (``orion/physiology/appetite.py``, ``ACT_HISTORY_MIN``). This replays every stored ``want_ledger`` decision that
was ranked against acts. For each it rebuilds the family's history as it stood at that moment and counts it.

It first checks itself: the old rule on the rebuilt history must give the rank that was stored. Then it lists the
decisions the new rule changes, by family, with the net before and after. Nets are the stored ones with only the rank
replaced: the GPU queue is not replayed here. A held want bids again and again, so one want is many decisions. Under the
new rule most of the later bids would never happen. The last column counts wants, which is the fairer number.

The smallest history of every family, graded ones too, is counted and printed. The GPU queue has its own replay:
scripts/analysis/replay_aim_floor_queue.py.

After the deploy, ``--deployed <time>`` reads what really happened: the 14 days before it against the days since. It
calls it harm when both lines are crossed: the short-history families hold over HARM_SHARE of the seat time, and the
other work's p90 wait for a seat grew by over HARM_P90_MIN minutes.

    PYTHONPATH=. .venv/bin/python services/orion-durable-runs/evals/short_history_rank_replay.py [--days 28] [--deployed 2027-01-02T18:00Z]
"""
from __future__ import annotations

import argparse
import os
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

from orion.physiology.appetite import ACT_HISTORY_MIN, ActRecord, build_family_appetite, mid_rank, rank_value
from orion.physiology.families import load_families

URI = os.environ.get("ORION_ANALYSIS_PG_URI", "postgresql://postgres:postgres@localhost:55432/conjourney")
# Ranked against acts. Event wants, promises and salience families never read that history.
BASES = ("ungraded", "graded", "event_cold:ungraded", "event_cold:graded")
SQL_BIDS = """
SELECT family, want_id, decided_at, net, outcome, decision->>'value_basis' AS basis,
       (decision->>'intensity')::float AS intensity, (decision->>'value_rank')::float AS rank,
       (decision->>'family_weight')::float AS weight, decision->'warnings' AS warnings,
       (decision->'want'->>'outcome_value')::float AS outcome_value
  FROM want_ledger
 WHERE decided_at > now() - make_interval(days => %(days)s) AND decision->>'value_basis' = ANY(%(bases)s)
 ORDER BY decided_at"""
SQL_ACTS = """
SELECT act_id, actor, opened_at, closed_at, outcome_value, outcome_source, signal_id, cost_json
  FROM grammar_acts WHERE actor = ANY(%(families)s)"""


def care_of(warnings) -> float:
    """The personality lift this decision used, from its own warnings."""
    care, held = 0.0, False
    for w in warnings or []:
        held = held or w == "personality:arm=holdback"
        if w.startswith("personality:care="):
            care = float(w.split("=", 1)[1].split(":", 1)[0])
    return 0.0 if held else care


HARM_SHARE, HARM_P90_MIN = 0.10, 30.0
SQL_SHORT = """
SELECT DISTINCT family FROM want_ledger
 WHERE decided_at > now() - interval '14 days' AND decision->>'value_basis' LIKE '%%short_history'"""
SQL_SEATS = """
SELECT split_part(coalesce(l.want_family, ''), '(', 1) = ANY(%(short)s) AS short, count(*) AS n,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM g.at - l.created_at) / 60) AS p50,
       percentile_cont(0.9) WITHIN GROUP (ORDER BY extract(epoch FROM g.at - l.created_at) / 60) AS p90,
       sum(extract(epoch FROM l.updated_at - g.at)) / 3600 AS hours
  FROM gpu_pool_leases l
  JOIN LATERAL (SELECT min(e.generated_at) AS at FROM gpu_pool_events e WHERE e.lease_id = l.lease_id AND e.event = 'granted') g ON g.at IS NOT NULL
 WHERE l.kind = 'hold' AND l.priority = 'background' AND l.work_class = 'agent' AND l.status NOT IN ('queued', 'granted', 'recalling')
   AND l.created_at >= %(a)s AND l.created_at < %(b)s
 GROUP BY 1"""


def smallest_histories(bids, acts) -> dict[str, int]:
    """family -> the fewest past acts it had to rank among at any decision. An act counts when a close came before it."""
    fewest: dict[str, int] = {}
    for fam in sorted({b["family"] for b in bids}):
        mine = [a for a in acts[fam] if a.opened_at or a.closed_at]
        first = min((a.done_at for a in mine if a.done_at), default=None)
        opened = {False: sorted(a.opened_at or a.closed_at for a in mine),
                  True: sorted(a.opened_at or a.closed_at for a in mine if a.production_grade is not None)}
        for b in bids:
            if b["family"] == fam and first is not None:
                since = max(b["decided_at"] - timedelta(days=30), first)
                at = opened[not b["basis"].endswith("ungraded")]
                n = bisect_right(at, b["decided_at"]) - bisect_left(at, since)
                fewest[fam] = min(n, fewest.get(fam, n))
    return fewest


def after_deploy(c, deployed: datetime) -> int:
    now = datetime.now(timezone.utc)
    short = [r["family"] for r in c.execute(SQL_SHORT).fetchall()]
    print(f"families on the rule: {short}")
    got = {}
    for name, a, b in (("before", deployed - timedelta(days=14), deployed), ("after", deployed, now)):
        rows = {r["short"]: r for r in c.execute(SQL_SEATS, {"short": short, "a": a, "b": b}).fetchall()}
        rest, few = rows.get(False), rows.get(True)
        if rest is None:
            print(f"UNVERIFIED: no other work in the {name} window")
            return 1
        share = (few["hours"] if few else 0) / (rest["hours"] + (few["hours"] if few else 0))
        got[name] = (float(share), float(rest["p90"]))
        print(f"{name}: other work n={rest['n']} wait p50 {rest['p50']:.0f} p90 {rest['p90']:.0f} min; short-history families "
              f"n={few['n'] if few else 0}, {share:.1%} of seat time")
    harm = got["after"][0] > HARM_SHARE and got["after"][1] - got["before"][1] > HARM_P90_MIN
    print(f"harm: {'YES' if harm else 'no'} (lines: over {HARM_SHARE:.0%} of seat time, and p90 up by over {HARM_P90_MIN:.0f} min)")
    return 0


def stuck(rs) -> str:
    """Per want: how long it kept bidding at net 0 or less under the old rule."""
    spans = defaultdict(list)
    for b, *_ in rs:
        if b["net"] <= 0:
            spans[b["want_id"]].append(b["decided_at"])
    hours = sorted((max(v) - min(v)).total_seconds() / 3600 for v in spans.values())
    return f"{len(hours)}: {', '.join(f'{h:.1f}' for h in hours)}" if hours else "0"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--deployed", type=lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")))
    args = ap.parse_args()
    if args.deployed and args.deployed.tzinfo is None:
        ap.error("--deployed needs a time zone, such as Z")
    import psycopg
    from psycopg.rows import dict_row

    fams, err = load_families(Path(__file__).resolve().parents[3] / "config/physiology/families.yaml")
    if err:
        print(f"UNVERIFIED: {err}")
        return 1
    with psycopg.connect(URI, row_factory=dict_row, options="-c default_transaction_read_only=on") as c:
        if args.deployed:
            return after_deploy(c, args.deployed)
        bids = c.execute(SQL_BIDS, {"days": args.days, "bases": list(BASES)}).fetchall()
        # Every family's history is counted (smallest_histories). The full rebuild below is for the ungraded ones.
        ungraded = [b for b in bids if b["basis"].endswith("ungraded")]
        rows = c.execute(SQL_ACTS, {"families": sorted({b["family"] for b in bids})}).fetchall()
    acts = defaultdict(list)
    for r in rows:
        acts[r["actor"]].append(ActRecord(act_id=r["act_id"], family=r["actor"], opened_at=r["opened_at"], closed_at=r["closed_at"],
                                          outcome_value=r["outcome_value"], outcome_source=r["outcome_source"],
                                          signal_id=r["signal_id"], cost=r["cost_json"] or {}))
    print(f"{args.days} days: {len(bids)} decisions ranked against past acts; {len(bids) - len(ungraded)} graded, "
          f"{len(ungraded)} ungraded")
    few = smallest_histories(bids, acts)
    print(f"fewest past acts at any decision, families that never went under {ACT_HISTORY_MIN}: "
          f"{ {f: n for f, n in sorted(few.items(), key=lambda kv: kv[1]) if n >= ACT_HISTORY_MIN} }")
    same: dict[str, list[int]] = defaultdict(lambda: [0, 0])      # family -> [stored rank rebuilt, checked]
    changed, untouched = defaultdict(list), defaultdict(int)
    for b in ungraded:
        cfg = fams.get(b["family"])
        if cfg is None or b["rank"] is None:
            continue
        at = b["decided_at"]
        known = [a for a in acts[b["family"]] if (a.opened_at or a.closed_at) and (a.opened_at or a.closed_at) <= at + timedelta(seconds=1)]
        app = build_family_appetite(cfg, known, at)
        care = care_of(b["warnings"])
        if app.values:
            same[b["family"]][1] += 1
            same[b["family"]][0] += abs(mid_rank(b["intensity"] * (1 + 0.5 * care), app.values) - b["rank"]) < 0.02
        if app.graded or len(app.values) >= ACT_HISTORY_MIN:
            untouched[b["family"]] += 1
            continue
        new = rank_value(app, b["intensity"], b["outcome_value"], care=care)[0]
        changed[b["family"]].append((b, new, b["net"] + (b["weight"] or 0.0) * (new - b["rank"]), len(app.values)))
    short = [v for f, v in same.items() if f in changed]
    print(f"self-check, changed families: the old rule on the rebuilt history gives the stored rank on "
          f"{sum(v[0] for v in short)} of {sum(v[1] for v in short)}")
    # A miss is snapshot lag: the market reads a history up to minutes old, and this reads the exact moment. Both misses of
    # the changed families (co-play, 2026-12-13) go away when the newest act is left out.
    print(f"self-check, the others: { {f: f'{v[0]} of {v[1]}' for f, v in same.items() if f not in changed} }")
    print(f"unchanged ungraded families (history {ACT_HISTORY_MIN} or more): {dict(untouched)}")
    print("\nfamily | decisions | wants | history | median rank old -> new | rank 0 old -> new | median net old -> new | net <= 0 old -> new | wants that bid at net <= 0, and hours from the first such bid to the last")
    for fam, rs in sorted(changed.items(), key=lambda kv: -len(kv[1])):
        olds, news = [b["rank"] for b, *_ in rs], [n for _, n, *_ in rs]
        no, nn = [b["net"] for b, *_ in rs], [x for _, _, x, _ in rs]
        hist = [h for *_, h in rs]
        print(f"{fam} | {len(rs)} | {len({b['want_id'] for b, *_ in rs})} | {min(hist)}-{max(hist)} | {median(olds):.2f} -> {median(news):.2f} | "
              f"{sum(o == 0 for o in olds)} -> {sum(n == 0 for n in news)} | {median(no):.2f} -> {median(nn):.2f} | "
              f"{sum(x <= 0 for x in no)} -> {sum(x <= 0 for x in nn)} | {stuck(rs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
