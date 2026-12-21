#!/usr/bin/env python3
"""30-day arousal-reader audit via orion_readonly (Feeling pre-design requirement).

Answers the open check in docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md:
"Not checked yet: how much today's readers of the arousal reading change what they do. That check
comes before any design."

Runs strictly as ``orion_readonly`` so Orion can reproduce every figure. Tables without
``orion_readonly`` SELECT grants are reported honestly as ``cannot_check`` with the exact missing
grant named (never switching to a wider role).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from typing import Any, Optional

CONTAINER = "orion-athena-sql-db"
ROLE = "orion_readonly"
DATABASE = "conjourney"


def _query(sql: str) -> list[str]:
    cmd = [
        "docker", "exec", "-i", CONTAINER,
        "psql", "-X", "-q", "-v", "ON_ERROR_STOP=1",
        "-U", ROLE, "-d", DATABASE, "-At",
        "-c", "SET statement_timeout = '60s'",
        "-c", "BEGIN READ ONLY",
        "-c", sql,
        "-c", "ROLLBACK",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip())
    return [line for line in proc.stdout.splitlines() if line.strip()]


def run_audit(days: int = 30) -> dict[str, Any]:
    # 1. Exact state-duration shares from arousal_transition over the window.
    dur_sql = f"""
    WITH bounds AS (
      SELECT now() - interval '{days} days' AS win_start, now() AS win_end
    ),
    raw AS (
      SELECT occurred_at, label AS lvl
      FROM temporal_self_event, bounds
      WHERE source_kind = 'arousal_transition'
        AND event_id NOT LIKE '%:at:%'
        AND occurred_at >= win_start - interval '5 days'
    ),
    spans AS (
      SELECT
        greatest(occurred_at, (SELECT win_start FROM bounds)) AS s,
        least(coalesce(lead(occurred_at) OVER (ORDER BY occurred_at), (SELECT win_end FROM bounds)),
              (SELECT win_end FROM bounds)) AS e,
        lvl
      FROM raw
    )
    SELECT json_build_object(
      'level', lvl,
      'hours', round((sum(extract(epoch FROM (e - s))) / 3600.0)::numeric, 2)
    )::text
    FROM spans
    WHERE e > s
    GROUP BY lvl
    ORDER BY sum(extract(epoch FROM (e - s))) DESC
    """
    durations = [json.loads(line) for line in _query(dur_sql)]
    total_hours = sum(float(d["hours"]) for d in durations) or 1.0
    for d in durations:
        d["share_pct"] = round(100.0 * float(d["hours"]) / total_hours, 2)

    # 2. Decision distribution across readable arousal readers.
    readers_sql = f"""
    WITH spans AS (
      SELECT occurred_at AS start_at,
             lead(occurred_at) OVER (ORDER BY occurred_at) AS end_at,
             label AS lvl
      FROM temporal_self_event
      WHERE source_kind = 'arousal_transition'
        AND event_id NOT LIKE '%:at:%'
        AND occurred_at >= now() - interval '{days + 5} days'
    ),
    decisions AS (
      SELECT 'outreach' AS reader, decided_at AS at FROM endogenous_outreach_decisions
       WHERE outreach AND coalesce(result_json->>'source', '') <> 'curiosity_outreach'
         AND decided_at >= now() - interval '{days} days'
      UNION ALL
      SELECT 'visual_baseline', started_at FROM reverie_visual_attempt
       WHERE need_id IS NOT NULL AND started_at >= now() - interval '{days} days'
      UNION ALL
      SELECT 'reverie_chain', created_at FROM substrate_reverie_chain
       WHERE created_at >= now() - interval '{days} days'
    )
    SELECT json_build_object(
      'reader', d.reader,
      'total', count(*),
      'strained', count(*) FILTER (WHERE s.lvl = 'strained'),
      'engaged', count(*) FILTER (WHERE s.lvl = 'engaged'),
      'idle', count(*) FILTER (WHERE s.lvl = 'idle'),
      'unknown_or_none', count(*) FILTER (WHERE s.lvl IS NULL OR s.lvl = 'unknown')
    )::text
    FROM decisions d
    LEFT JOIN spans s ON d.at >= s.start_at AND (s.end_at IS NULL OR d.at < s.end_at)
    GROUP BY d.reader
    ORDER BY count(*) DESC
    """
    readable = [json.loads(line) for line in _query(readers_sql)]
    for row in readable:
        tot = int(row["total"]) or 1
        row["strained_pct"] = round(100.0 * int(row["strained"]) / tot, 2)

    cannot_check = [
        {
            "reader": "dream",
            "table": "dream_cycle",
            "status": "cannot_check",
            "missing_grant": "GRANT SELECT (started_at, trigger) ON public.dream_cycle TO orion_readonly",
        },
        {
            "reader": "curiosity_and_self_inquiry",
            "table": "durable_admission_runs",
            "status": "cannot_check",
            "missing_grant": "GRANT SELECT (request) ON public.durable_admission_runs TO orion_readonly (or an orion_scope view exposing workflow/line/urgent)",
        },
        {
            "reader": "mutation",
            "table": "substrate_mutation_proposal",
            "status": "cannot_check",
            "missing_grant": "GRANT SELECT (created_at, status) ON public.substrate_mutation_proposal TO orion_readonly",
        },
    ]

    return {
        "days": days,
        "role": ROLE,
        "state_durations": durations,
        "total_hours": round(total_hours, 2),
        "readable_readers": readable,
        "cannot_check": cannot_check,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="30-day arousal reader audit via orion_readonly.")
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args(argv)
    report = run_audit(args.days)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
