#!/usr/bin/env python3
"""Eval: what does ranking a short history by the want's own urgency change? READ-ONLY.

A family with 1 to 9 past acts used to rank a want by its place among them, so anything under the lowest scored
exactly 0 (``orion/physiology/appetite.py``, ``ACT_HISTORY_MIN``). This replays every stored ``want_ledger`` decision that
was ranked against acts. For each it rebuilds the family's history as it stood at that moment and counts it.

It first checks itself: the old rule on the rebuilt history must give the rank that was stored. Then it lists the
decisions the new rule changes, by family, with the net before and after. Nets are the stored ones with only the rank
replaced: the GPU queue is not replayed here. A held want bids again and again, so one want is many decisions. Under the
new rule most of the later bids would never happen. The last column counts wants, which is the fairer number.

    PYTHONPATH=. .venv/bin/python services/orion-durable-runs/evals/short_history_rank_replay.py [--days 28]
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from datetime import timedelta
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
    args = ap.parse_args()
    import psycopg
    from psycopg.rows import dict_row

    fams, err = load_families(Path(__file__).resolve().parents[3] / "config/physiology/families.yaml")
    if err:
        print(f"UNVERIFIED: {err}")
        return 1
    with psycopg.connect(URI, row_factory=dict_row, options="-c default_transaction_read_only=on") as c:
        bids = c.execute(SQL_BIDS, {"days": args.days, "bases": list(BASES)}).fetchall()
        # Graded families are counted, not rebuilt: each has 30 graded acts, and a short history only if those acts overlapped.
        ungraded = [b for b in bids if b["basis"].endswith("ungraded")]
        rows = c.execute(SQL_ACTS, {"families": sorted({b["family"] for b in ungraded})}).fetchall()
    acts = defaultdict(list)
    for r in rows:
        acts[r["actor"]].append(ActRecord(act_id=r["act_id"], family=r["actor"], opened_at=r["opened_at"], closed_at=r["closed_at"],
                                          outcome_value=r["outcome_value"], outcome_source=r["outcome_source"],
                                          signal_id=r["signal_id"], cost=r["cost_json"] or {}))
    print(f"{args.days} days: {len(bids)} decisions ranked against past acts; {len(bids) - len(ungraded)} graded, "
          f"{len(ungraded)} ungraded")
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
    # A busy family can miss: the market reads a snapshot up to minutes old, and this reads the exact moment.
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
