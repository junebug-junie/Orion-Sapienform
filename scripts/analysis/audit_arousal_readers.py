#!/usr/bin/env python3
"""30-day arousal-reader audit via orion_readonly (Feeling pre-design requirement).

Answers the open check in docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md:
"Not checked yet: how much today's readers of the arousal reading change what they do. That check
comes before any design."

Runs strictly through ``scripts.orion_sql_read`` (``orion_readonly`` role, ``BEGIN READ ONLY``)
so Orion can reproduce every figure. Tables without ``orion_readonly`` SELECT grants are reported
honestly as ``cannot_check`` with the exact missing grant named (never switching to a wider role).

``live_reading_age``: nothing stores the age of the Redis reading, so this uses the writer's own trace.
In ``services/orion-durable-runs/app/temporal_self_graph.py`` ``regulate`` rewrites
``orion:regulation:latest`` on every step and ``physiology`` runs after it in the same step, so the gap
between two ``physiology_state`` ticks bounds the reading's age to within one regulate step (a chat-turn
step can rewrite it sooner). The time since the newest tick counts as a gap, so an outage in progress
shows. A failed Redis write leaves only a log line, so it would not show here.

Live-lane caveat (matching ``scripts/analysis/measure_arousal_reader_replay.py``): each
``arousal_transition`` level holds until the next level row. Across a durable-runs outage, live
readers would see ``unknown`` after 360 s while this audit holds the last level.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import orion_sql_read  # noqa: E402


def validate_days(days: int) -> int:
    if isinstance(days, bool) or not isinstance(days, int) or days < 1 or days > 365:
        raise ValueError("days must be an integer between 1 and 365")
    return days


def _query(sql: str) -> list[str]:
    checked = orion_sql_read.check(sql)
    proc = subprocess.run(
        orion_sql_read.argv(checked),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip())
    return [line for line in proc.stdout.splitlines() if line.strip()]


def live_reading_age(days: int) -> dict[str, Any]:
    """About the greatest age ``orion:regulation:latest`` reached, from the gaps between physiology ticks."""
    lines = _query(f"""
    WITH g AS (
      SELECT extract(epoch FROM coalesce(lead(generated_at) OVER (ORDER BY generated_at), now()) - generated_at) AS s
      FROM physiology_state WHERE generated_at >= now() - interval '{validate_days(days)} days'
    )
    SELECT json_build_object(
      'gaps', count(s),
      'gap_sec_p50', percentile_cont(0.5) WITHIN GROUP (ORDER BY s),
      'gap_sec_p99', percentile_cont(0.99) WITHIN GROUP (ORDER BY s),
      'gap_sec_max', max(s),
      'gaps_over_360_sec', count(*) FILTER (WHERE s > 360),
      'stale_share_pct', round((100 * sum(greatest(s - 360, 0)) / sum(s))::numeric, 4)
    )::text FROM g
    """)
    return json.loads(lines[0])


def run_audit(days: int = 30) -> dict[str, Any]:
    days = validate_days(days)
    # Single statement sharing one exact [win_start, win_end] and including the latest prior
    # arousal_transition strictly before win_start so long-held opening states are never truncated.
    combined_sql = f"""
    WITH bounds AS (
      SELECT now() - interval '{days} days' AS win_start, now() AS win_end
    ),
    prior AS (
      SELECT occurred_at, label AS lvl
      FROM temporal_self_event, bounds
      WHERE source_kind = 'arousal_transition'
        AND event_id NOT LIKE '%:at:%'
        AND occurred_at < bounds.win_start
      ORDER BY occurred_at DESC
      LIMIT 1
    ),
    in_win AS (
      SELECT occurred_at, label AS lvl
      FROM temporal_self_event, bounds
      WHERE source_kind = 'arousal_transition'
        AND event_id NOT LIKE '%:at:%'
        AND occurred_at >= bounds.win_start
        AND occurred_at < bounds.win_end
    ),
    ordered AS (
      SELECT occurred_at, lvl FROM prior
      UNION ALL
      SELECT occurred_at, lvl FROM in_win
    ),
    spans AS (
      SELECT
        occurred_at AS raw_start,
        lead(occurred_at) OVER (ORDER BY occurred_at) AS raw_end,
        greatest(occurred_at, (SELECT win_start FROM bounds)) AS s,
        least(coalesce(lead(occurred_at) OVER (ORDER BY occurred_at), (SELECT win_end FROM bounds)),
              (SELECT win_end FROM bounds)) AS e,
        lvl
      FROM ordered
    ),
    dur_rows AS (
      SELECT
        lvl AS level,
        round((sum(extract(epoch FROM (e - s))) / 3600.0)::numeric, 2) AS hours
      FROM spans
      WHERE e > s
      GROUP BY lvl
    ),
    decisions AS (
      SELECT 'outreach' AS reader, decided_at AS at FROM endogenous_outreach_decisions, bounds
       WHERE outreach AND coalesce(result_json->>'source', '') <> 'curiosity_outreach'
         AND decided_at >= bounds.win_start AND decided_at < bounds.win_end
      UNION ALL
      SELECT 'visual_baseline', started_at FROM reverie_visual_attempt, bounds
       WHERE need_id IS NOT NULL
         AND started_at >= bounds.win_start AND started_at < bounds.win_end
      UNION ALL
      SELECT 'reverie_chain', created_at FROM substrate_reverie_chain, bounds
       WHERE created_at >= bounds.win_start AND created_at < bounds.win_end
    ),
    reader_rows AS (
      SELECT
        d.reader,
        count(*) AS total,
        count(*) FILTER (WHERE s.lvl = 'strained') AS strained,
        count(*) FILTER (WHERE s.lvl = 'engaged') AS engaged,
        count(*) FILTER (WHERE s.lvl = 'idle') AS idle,
        count(*) FILTER (WHERE s.lvl IS NULL OR s.lvl = 'unknown') AS unknown_or_none
      FROM decisions d
      LEFT JOIN spans s ON d.at >= s.raw_start AND (s.raw_end IS NULL OR d.at < s.raw_end)
      GROUP BY d.reader
    )
    SELECT json_build_object(
      'window_start', (SELECT win_start FROM bounds),
      'window_end', (SELECT win_end FROM bounds),
      'state_durations', coalesce((SELECT json_agg(row_to_json(d) ORDER BY d.hours DESC) FROM dur_rows d), '[]'::json),
      'readable_readers', coalesce((SELECT json_agg(row_to_json(r) ORDER BY r.total DESC) FROM reader_rows r), '[]'::json)
    )::text
    """
    lines = _query(combined_sql)
    if not lines:
        raise RuntimeError("empty audit result")
    parsed = json.loads(lines[0])
    durations = parsed["state_durations"]
    total_hours = sum(float(d["hours"]) for d in durations) or 1.0
    for d in durations:
        d["share_pct"] = round(100.0 * float(d["hours"]) / total_hours, 2)

    readable = parsed["readable_readers"]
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
        "role": orion_sql_read.ROLE,
        "window_start": parsed["window_start"],
        "window_end": parsed["window_end"],
        "state_durations": durations,
        "live_reading_age": live_reading_age(days),
        "total_hours": round(total_hours, 2),
        "readable_readers": readable,
        "cannot_check": cannot_check,
        "caveat": (
            "Live-lane caveat: each arousal_transition level holds until the next level row; "
            "across a durable-runs outage live readers see unknown after 360 s while this audit holds the last level."
        ),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="30-day arousal reader audit via orion_readonly.")
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args(argv)
    report = run_audit(validate_days(args.days))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
