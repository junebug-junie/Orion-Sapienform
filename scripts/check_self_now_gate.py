#!/usr/bin/env python3
"""Where the 14-day ``self.now`` trial stands (issues #5678 and #5679). Read-only.

    python3 scripts/check_self_now_gate.py [--json]

Counts sittings in ``self_now_sitting`` through scripts/orion_sql_read.py, so it sees what Orion sees.
The clock starts at the first marked sitting. Passing takes 14 days and at least 7 whole answers, with both
changed and unchanged ones among them. A whole answer is one where every source was read. Partly blind
answers are listed by missing source and do not count (Juniper, 2026-12-22). Unmarked, unfinished and
refused sittings do not count either. This says nothing about how good an answer is.

Exit 0: the counts are met. 1: keep going. 2: could not be read.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
TRIAL = timedelta(days=14)
MIN_WHOLE = 7

# landed: Hub publishes a new version over the bus, so "stored" alone does not prove the row exists.
SITTINGS_SQL = """
SELECT coalesce(json_agg(json_build_object(
         'run_id', s.run_id, 'started_at', s.started_at, 'unreadable', s.unreadable, 'outcome', s.outcome,
         'outcome_reason', s.outcome_reason, 'landed', h.entry_id IS NOT NULL) ORDER BY s.started_at), '[]')
FROM self_now_sitting s LEFT JOIN self_concept_history h ON h.entry_id = s.entry_id
"""

# Versions written since the clock started by a sitting that has no row (its start write failed).
UNMARKED_SQL = """
SELECT count(*) FROM self_concept_history h
WHERE h.concept_id = 'self:definition' AND h.change_note IS NOT NULL
  AND h.created_at >= (SELECT min(started_at) FROM self_now_sitting)
  AND NOT EXISTS (SELECT 1 FROM self_now_sitting s
                  WHERE h.entry_id IN (s.entry_id, 'self-definition:' || s.run_id))
"""


def evaluate(rows: Sequence[Mapping[str, Any]], *, now: datetime, unmarked: int = 0) -> dict[str, Any]:
    """The trial's counts from ``SITTINGS_SQL`` rows."""
    changed = unchanged = partly_blind = unfinished = not_landed = 0
    blind_sources: Counter[str] = Counter()
    refused: Counter[str] = Counter()
    started: Optional[datetime] = None
    for row in rows:
        at = datetime.fromisoformat(str(row["started_at"]))
        started = at if started is None else min(started, at)
        outcome = row["outcome"]
        if outcome is None:
            unfinished += 1
        elif outcome == "refused":
            refused[str(row.get("outcome_reason") or "no reason")] += 1
        elif not row["landed"]:
            not_landed += 1
        elif row["unreadable"]:
            partly_blind += 1
            blind_sources.update(row["unreadable"].keys())
        elif outcome == "stored":
            changed += 1
        elif outcome == "reaffirmed":
            unchanged += 1
        else:
            raise ValueError(f"unknown outcome {outcome!r} on run {row['run_id']}")
    waiting = []
    if started is None:
        waiting.append("no marked sitting yet, so the clock has not started")
    elif now - started < TRIAL:
        waiting.append(f"14 days end {(started + TRIAL).isoformat(timespec='minutes')}")
    if changed + unchanged < MIN_WHOLE:
        waiting.append(f"{MIN_WHOLE - changed - unchanged} more whole answers")
    if not changed:
        waiting.append("a changed answer")
    if not unchanged:
        waiting.append("an unchanged answer")
    return {
        "started_at": started.isoformat() if started else None,
        "days": round((now - started).total_seconds() / 86400, 1) if started else 0.0,
        "whole": changed + unchanged, "changed": changed, "unchanged": unchanged,
        "partly_blind": partly_blind, "blind_sources": dict(blind_sources.most_common()),
        "refused": dict(refused.most_common()), "unfinished": unfinished,
        "not_landed": not_landed, "unmarked": unmarked,
        "waiting_for": waiting, "met": not waiting,
    }


def render(r: Mapping[str, Any]) -> str:
    def named(counts: Mapping[str, int]) -> str:
        return " (" + ", ".join(f"{k}: {n}" for k, n in counts.items()) + ")" if counts else ""

    return "\n".join([
        "PASS: the counts are met" if r["met"] else "KEEP GOING: waiting for " + "; ".join(r["waiting_for"]),
        f"  clock started     {r['started_at'] or 'not yet'} ({r['days']} days)",
        f"  whole answers     {r['whole']} of {MIN_WHOLE} (changed: {r['changed']}, unchanged: {r['unchanged']})",
        f"  partly blind      {r['partly_blind']}{named(r['blind_sources'])}, not counted",
        f"  refused           {sum(r['refused'].values())}{named(r['refused'])}, not counted",
        f"  unfinished        {r['unfinished']} (or still running), not counted",
        f"  sent, not landed  {r['not_landed']}, not counted",
        f"  unmarked          {r['unmarked']} new versions, not counted",
    ])


def _read(query: str) -> str:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "orion_sql_read.py"), query],
        capture_output=True, text=True, timeout=120, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"exit {proc.returncode}")
    return proc.stdout.strip()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        rows = json.loads(_read(SITTINGS_SQL))
        result = evaluate(rows, now=datetime.now(timezone.utc), unmarked=int(_read(UNMARKED_SQL)))
    except Exception as exc:  # noqa: BLE001
        print(f"CANNOT CHECK: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2) if args.json else render(result))
    return 0 if result["met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
