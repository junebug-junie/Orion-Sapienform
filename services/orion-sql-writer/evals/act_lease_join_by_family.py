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
* wh: acts whose cost_json.wh_by_host is a JSON object (energy measured).

GATE (--require A,B): every required family has acts and joined > 0 and wh > 0. Exit 1 otherwise.
Run after the deploy of the fix, with --since at the deploy time:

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


def family_sql(since: str, families: tuple[str, ...]) -> str:
    """One row per family: actor|acts|joined|wh. Literals only (the reader takes one SQL string)."""
    fam = ",".join("'" + f.replace("'", "''") + "'" for f in families)
    ts = since.replace("'", "''")
    return (
        "select a.actor, count(*) acts, "
        "count(*) filter (where exists (select 1 from gpu_pool_events g "
        "  where g.turn_correlation_id = a.correlation_id "
        "    and g.event in ('released','expired','aborted') "
        "    and g.generated_at between coalesce(a.opened_at, a.closed_at) - interval '10 min' "
        "                          and a.closed_at + interval '10 min')) joined, "
        "count(*) filter (where jsonb_typeof(a.cost_json->'wh_by_host') = 'object') wh "
        f"from grammar_acts a where a.actor in ({fam}) and a.closed_at >= '{ts}'::timestamptz "
        "and a.correlation_id is not null group by 1 order by 1"
    )


def parse(out: str) -> dict[str, tuple[int, int, int]]:
    rows: dict[str, tuple[int, int, int]] = {}
    for line in out.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 4 and parts[1].isdigit():
            rows[parts[0]] = (int(parts[1]), int(parts[2]), int(parts[3]))
    return rows


def gate(rows: dict[str, tuple[int, int, int]], required: list[str]) -> list[str]:
    """The failures, in words. Empty = pass."""
    bad = []
    for fam in required:
        acts, joined, wh = rows.get(fam, (0, 0, 0))
        if acts == 0:
            bad.append(f"{fam}: no closed acts in the window (cannot judge)")
        elif joined == 0:
            bad.append(f"{fam}: {acts} acts, none joined to a lease")
        elif wh == 0:
            bad.append(f"{fam}: {joined} acts joined to a lease, none with wh_by_host")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", required=True, help="closed_at lower bound, e.g. '2026-12-09 00:00+00'")
    ap.add_argument("--require", default="", help="comma-separated families that must pass the gate")
    args = ap.parse_args()
    out = subprocess.run([sys.executable, str(READER), family_sql(args.since, FAMILIES)],
                         capture_output=True, text=True, check=True).stdout
    rows = parse(out)
    print("family|acts|joined_to_lease|wh_measured")
    for fam in FAMILIES:
        acts, joined, wh = rows.get(fam, (0, 0, 0))
        print(f"{fam}|{acts}|{joined}|{wh}")
    bad = gate(rows, [f.strip() for f in args.require.split(",") if f.strip()])
    for line in bad:
        print("FAIL " + line)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
