#!/usr/bin/env python3
"""Eval: does each act family's GPU work reach its act? (issue #4740)

The act ledger charges an act (GPU slot-seconds, then watt-hours: orion/grammar/act_ledger.py
fill_close_cost) only for the GPU pool leases whose ``turn_correlation_id`` is the act's own
``correlation_id``. A family whose calls lease under some other id (a fresh envelope id per call, an
attempt id) is never charged, and the body economy's energy charge cannot reach it.

Read-only, as orion_readonly (scripts/orion_sql_read.py). For each family closed since --since:

* acts: closed acts;
* joined: acts with at least one terminal lease carrying the act's correlation id inside
  [opened_at - 10 min, closed_at + 10 min] (the fill's own lookback is wider; this is a floor);
* wh: JOINED acts whose cost_json.wh_by_host is a NON-EMPTY JSON object (energy measured; ``{}`` does not
  count). Counted among joined acts only, so wh <= joined and wh / joined is a true rate.

GATE (--require A,B), per required family, rates not bare counts (Orion's review of PR #4757, Q4):
* at least --min-acts closed acts (default 3), else "cannot judge" (a failure: widen --since);
* joined / acts >= --min-join-rate (default 0.5: a leisure session refused at start or a run that
  failed before its first model call has no lease, so 1.0 is not expected; the measured control
  hub.retro_watch read 24/48 = 0.5 over 2026-12-01..08). This is a floor, not proof of a fix: read the
  printed rows too (a topic-foundry run that made model calls should almost always join);
* wh / joined >= --min-wh-rate (default 0.95). Expected ~0.99: the fill runs at the producer's close,
  and an act its producer never closed keeps no cost. Live 30 d to 2026-12-08: 1 of 336 paintings and 4
  of 43 leisure acts had no producer close (cost_json.seconds is null); dream hops and topic-foundry
  runs 0. What a miss below 0.95 catches: a fill that ran but measured nothing (no idle floor, no
  chassis reading, a card missing from the pool config: basis.wh says "unmeasured: ..."), or leases
  that land outside the fill window (opened_at - 1 h .. close + 120 s).

Paintings are printed split by signal (``thought.painting[artifact_produced]`` and
``[output_used]``) as well as in total. Live 30 d to 2026-12-08: 336 painting acts, 290
artifact_produced (producer close, mean 1.6 min), 46 output_used (the lane began the week of
2026-11-30; every one had its producer close, and the fill runs at that deferred close; 38 were then
closed as expired at the 24 h horizon, which keeps the stored cost). Expected wh/joined: ~0.99 for both.

STAMPS (report, not gated): for the holders that now name an act on their leases (orion-topic-foundry,
orion-hub-retro, orion-thought), the terminal leases since --since and how many carry a turn id that is
no act's correlation id. A wrong stamp would move watt-hours silently; gateway logs (journald) keep
about one day on athena, so this count comes from gpu_pool_events (30 days), not from logs.
orion-hub-retro also serves co-play and commentary; its unmatched count includes their stand-alone calls.
Exit 1 when any required family fails. Window: hub.retro_leisure closes ~1.5 acts a day, so start
--since at the deploy and run it 3 or more days later. gpu_pool_events keeps 30 days, so --since
must be within the last 30 days. Run after the deploy of the fix:

    python3 services/orion-sql-writer/evals/act_lease_join_by_family.py --since '2026-12-09 00:00+00' \
        --require topic_foundry.run,hub.retro_leisure,thought.dream_hop,thought.painting
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
READER = REPO / "scripts" / "orion_sql_read.py"
# hub.retro_watch is the control: its planner calls already carry its act id (live 2026-12-08: measured).
FAMILIES = ("topic_foundry.run", "hub.retro_leisure", "thought.dream_hop", "thought.painting", "prime",
            "hub.retro_watch")
SPLIT_BY_SIGNAL = ("thought.painting",)
STAMP_HOLDERS = ("orion-topic-foundry", "orion-hub-retro", "orion-thought")


def family_sql(since: str, families: tuple[str, ...]) -> str:
    """One row per family: actor|acts|joined|wh. Literals only (the reader takes one SQL string)."""
    fam = ",".join("'" + f.replace("'", "''") + "'" for f in families)
    ts = since.replace("'", "''")
    split = ",".join("'" + f + "'" for f in SPLIT_BY_SIGNAL)
    return (
        f"select case when a.actor in ({split}) then a.actor || '[' || coalesce(a.signal_id, '-') || ']' "
        "else a.actor end, count(*) acts, "
        "count(*) filter (where exists (select 1 from gpu_pool_events g "
        "  where g.turn_correlation_id = a.correlation_id "
        "    and g.event in ('released','expired','aborted') "
        "    and g.generated_at between coalesce(a.opened_at, a.closed_at) - interval '10 min' "
        "                          and a.closed_at + interval '10 min')) joined, "
        "count(*) filter (where jsonb_typeof(a.cost_json->'wh_by_host') = 'object' "
        "  and a.cost_json->'wh_by_host' <> '{}'::jsonb and exists (select 1 from gpu_pool_events g "
        "  where g.turn_correlation_id = a.correlation_id "
        "    and g.event in ('released','expired','aborted') "
        "    and g.generated_at between coalesce(a.opened_at, a.closed_at) - interval '10 min' "
        "                          and a.closed_at + interval '10 min')) wh "
        f"from grammar_acts a where a.actor in ({fam}) and a.closed_at >= '{ts}'::timestamptz "
        "and a.correlation_id is not null group by 1 order by 1"
    )


def parse(out: str) -> dict[str, tuple[int, int, int]]:
    """Rows by key; a split family (``thought.painting[signal]``) also gets its total under the bare name."""
    rows: dict[str, tuple[int, int, int]] = {}
    for line in out.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 4 and parts[1].isdigit():
            rows[parts[0]] = (int(parts[1]), int(parts[2]), int(parts[3]))
    return _with_totals(rows)


def _with_totals(rows: dict[str, tuple[int, int, int]]) -> dict[str, tuple[int, int, int]]:
    totals: dict[str, list[int]] = {}
    for key, (a, j, w) in rows.items():
        if "[" in key:
            t = totals.setdefault(key.split("[", 1)[0], [0, 0, 0])
            t[0] += a; t[1] += j; t[2] += w
    return {**rows, **{k: (v[0], v[1], v[2]) for k, v in totals.items()}}


def stamp_sql(since: str, holders: tuple[str, ...] = STAMP_HOLDERS) -> str:
    """holder|leases|unmatched: terminal leases since --since, and those whose turn id is no act's."""
    hs = ",".join("'" + h.replace("'", "''") + "'" for h in holders)
    ts = since.replace("'", "''")
    return (
        "select g.holder, count(distinct g.lease_id), count(distinct g.lease_id) filter (where not exists "
        "(select 1 from grammar_acts a where a.correlation_id = g.turn_correlation_id)) "
        f"from gpu_pool_events g where g.holder in ({hs}) and g.event in ('released','expired','aborted') "
        f"and g.generated_at >= '{ts}'::timestamptz group by 1 order by 1"
    )


def gate(rows: dict[str, tuple[int, int, int]], required: list[str], *, min_acts: int = 3,
         min_join_rate: float = 0.5, min_wh_rate: float = 0.95) -> list[str]:
    """The failures, in words. Empty = pass."""
    bad = []
    for fam in required:
        acts, joined, wh = rows.get(fam, (0, 0, 0))
        if acts == 0 or acts < min_acts:
            bad.append(f"{fam}: {acts} closed acts in the window, fewer than {min_acts} (cannot judge)")
        elif joined / acts < min_join_rate:
            bad.append(f"{fam}: {joined}/{acts} acts joined to a lease, under {min_join_rate:.2f}")
        elif joined == 0 or wh / joined < min_wh_rate:
            bad.append(f"{fam}: {wh}/{joined} joined acts with wh_by_host, under {min_wh_rate:.2f}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", required=True, help="closed_at lower bound, e.g. '2026-12-09 00:00+00'")
    ap.add_argument("--require", default="", help="comma-separated families that must pass the gate")
    ap.add_argument("--min-acts", type=int, default=3)
    ap.add_argument("--min-join-rate", type=float, default=0.5)
    ap.add_argument("--min-wh-rate", type=float, default=0.95)
    args = ap.parse_args()
    out = subprocess.run([sys.executable, str(READER), family_sql(args.since, FAMILIES)],
                         capture_output=True, text=True, check=True).stdout
    rows = parse(out)
    print("family|acts|joined_to_lease|wh_measured")
    for fam in FAMILIES:
        for key in [fam] + sorted(k for k in rows if k.startswith(fam + "[")):
            acts, joined, wh = rows.get(key, (0, 0, 0))
            print(f"{key}|{acts}|{joined}|{wh}")
    stamps = subprocess.run([sys.executable, str(READER), stamp_sql(args.since)],
                            capture_output=True, text=True, check=True).stdout
    print("holder|leases|turn_id_matches_no_act")
    for line in stamps.splitlines():
        if line.count("|") == 2:
            print(line.strip())
    bad = gate(rows, [f.strip() for f in args.require.split(",") if f.strip()], min_acts=args.min_acts,
               min_join_rate=args.min_join_rate, min_wh_rate=args.min_wh_rate)
    for line in bad:
        print("FAIL " + line)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
