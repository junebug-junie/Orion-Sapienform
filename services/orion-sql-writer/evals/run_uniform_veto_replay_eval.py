#!/usr/bin/env python3
"""Replay: would the uniform veto have dropped the "Is this X?" questions Juniper said no to? (2026-12-24)

Design: docs/superpowers/specs/2026-11-24-walkway-clue-evidence-design.md ("Uniform or street clothes").

For every answered ``vision_person_confirm`` ask (yes / no), the group's newest ``ATTRIBUTION_CROPS``
pictures from before the ask are read, and ``vision_person_model.uniform_against`` decides exactly as
the live cycle does. Two ways of choosing what it may learn from:

- ``all days``: every album day, except days of the asked group (her yes must not vouch for itself);
- ``before the ask``: only album days before the ask's own day. Closer to live. The labels themselves may
  still have been given later.

Gate, for BOTH ways: at least ``MIN_VETOED`` dropped, at most ``MAX_YES_COST`` of her "yes" answers lost, and
dropping that many at random would lose so few "yes" answers with a chance under ``MAX_CHANCE``.
The rule was tuned on these answers. Later answers cannot check it: once it is on, a question it drops is never
asked. Its cost on new days is in the nightly ``run_person_recognition_eval.py`` (``uniform_veto.own_days_since``).

READ ONLY. Names are printed to the terminal only.

    PYTHONPATH=. python services/orion-sql-writer/evals/run_uniform_veto_replay_eval.py [--live postgresql://...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[3]))

from app import vision_person_model as pm  # noqa: E402
from run_clue_veto_replay_eval import DEFAULT_PG  # noqa: E402

WAYS = ("all days", "before the ask")
MIN_VETOED, MAX_YES_COST, MAX_CHANCE = 10, 0.02, 0.01


def gate(table: Dict[str, Counter]) -> dict:
    """{"vetoed"|"kept": Counter(yes=.., no=..)} -> verdict. ``chance``: hypergeometric P(this few "yes" or fewer
    among the dropped, if the dropped cards were picked at random)."""
    from math import comb

    yes = table["vetoed"]["yes"] + table["kept"]["yes"]
    total = yes + table["vetoed"]["no"] + table["kept"]["no"]
    lost, vetoed = table["vetoed"]["yes"], table["vetoed"]["yes"] + table["vetoed"]["no"]
    chance = sum(comb(yes, k) * comb(total - yes, vetoed - k) for k in range(lost + 1)) / comb(total, vetoed)
    cost = lost / yes if yes else 0.0
    return {"answered": total, "yes": yes, "vetoed": vetoed, "vetoed_yes": lost, "vetoed_no": vetoed - lost,
            "yes_cost": round(cost, 4), "chance": float(f"{chance:.2g}"),
            "passed": vetoed >= MIN_VETOED and cost <= MAX_YES_COST and chance <= MAX_CHANCE}


def main(argv: Optional[Sequence[str]] = None) -> int:
    from sqlalchemy import create_engine, text

    from orion.person_model.camera_priors import load_camera_priors

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--live", default=os.getenv("ORION_EVAL_PG_URI", DEFAULT_PG))
    ap.add_argument("--tz", default="America/Denver")
    ap.add_argument("--since", default="2026-01-01", help="only cards asked from this day on")
    args = ap.parse_args(argv)
    cfg, tz, priors = pm.PersonModelConfig(local_tz=args.tz), ZoneInfo(args.tz), load_camera_priors()
    with create_engine(args.live).connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        album, _fingerprint = pm.load_album(conn, tz)          # the one the live cycle uses
        not_people = pm.not_a_person_names(conn)
        asks = conn.execute(text(
            "SELECT split_part(source_ref, '|', 1), split_part(source_ref, '|', 2), lower(btrim(answer)), created_at "
            "FROM orion_ask WHERE source_kind = 'vision_person_confirm' AND status = 'answered' "
            "AND lower(btrim(answer)) IN ('yes', 'no') AND created_at >= CAST(:since AS timestamptz)"),
            {"since": args.since}).fetchall()
        # The pictures the group had when the question was asked, newest first.
        seen: Dict[tuple, List[str]] = {}
        for i, (cid, _name, _answer, at) in enumerate(asks):
            seen[(i, cid)] = [r[0] for r in conn.execute(text(
                "SELECT crop_id FROM vision_crop_observation WHERE individual_id = :i AND observed_at <= :t "
                "ORDER BY observed_at DESC LIMIT :n"), {"i": cid, "t": at, "n": pm.ATTRIBUTION_CROPS})]
        crops = pm.load_crops_by_id(conn, (c for ids in seen.values() for c in ids), tz)
        current, _face = pm.street_pools(conn, datetime.now(tz), cfg, tz)
        guesses = conn.execute(text("SELECT individual_id, person_label, band FROM vision_person_attribution "
                                    "WHERE revoked_at IS NULL")).fetchall()
    days = pm.uniform_days(album, not_people)
    own_days = {cid: pm.uniform_days({p: {1: [c for c in pols.get(1, []) if c.cluster == cid]}
                                      for p, pols in album.items()}, not_people) for cid in {a[0] for a in asks}}
    medians: Dict[str, List[float]] = {}
    for name, _s, _d, v in days:
        medians.setdefault(name, []).append(v)
    print("median uniform reading per person (album days):")
    for name, vs in sorted(medians.items(), key=lambda kv: -float(np.median(kv[1]))):
        if len(vs) >= pm.UNIFORM_MIN_DAYS:
            print(f"  {float(np.median(vs)):+.4f}  {name} ({len(vs)})")
    print("own album days the rule would hold against the right person:")
    for name in sorted(medians):
        for stream in sorted({s for n, s, _d, _v in days if n == name}):
            mine = [v for n, s, _d, v in days if n == name and s == stream]
            lost = sum(1 for v in mine if pm.uniform_against(name, stream, v, days))
            if lost:
                print(f"  {name} {stream}: {lost} of {len(mine)}")
    passed = True
    for way in WAYS:
        table = {"vetoed": Counter(), "kept": Counter()}
        why_table: Dict[str, Counter] = {}
        per_name: Dict[str, Counter] = {}
        for i, (cid, name, answer, at) in enumerate(asks):
            mine = [crops[c] for c in seen[(i, cid)] if c in crops]
            stream = pm.cluster_stream(mine)
            asked_day = at.astimezone(tz).date().isoformat()
            refs = Counter(days) - Counter(own_days[cid])
            use = [d for d in refs.elements() if way == "all days" or d[2] < asked_day]
            why = None if priors.get(stream) else pm.uniform_against(name, stream, pm.uniform_mean(mine), use)
            table["vetoed" if why else "kept"][answer] += 1
            if why:
                why_table.setdefault(why, Counter())[answer] += 1
                per_name.setdefault(name, Counter())[answer] += 1
        out = gate(table)
        passed = passed and out["passed"]
        out.update({"why": {k: dict(v) for k, v in sorted(why_table.items())},
                    "vetoed_by_name": {k: dict(v) for k, v in sorted(per_name.items())}})
        print(f"--- {way}\n" + json.dumps(out, indent=2))
    hit = Counter()
    for cid, name, band in guesses:
        if cid in current:
            stream = pm.cluster_stream(current[cid])
            why = None if priors.get(stream) else pm.uniform_against(name, stream, pm.uniform_mean(current[cid]), days)
            hit[(band, why or "kept")] += 1
    print("--- guesses standing now:", {f"{b}/{w}": n for (b, w), n in sorted(hit.items())})
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
