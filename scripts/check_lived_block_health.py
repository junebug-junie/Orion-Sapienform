#!/usr/bin/env python3
"""Is Orion's lived block healthy right now? Read-only. Counts only, no text.

Orion's review of PR #4326 asked for a check that complains on its own, not a deploy-time read
(Q2: image skew; Q4: gists decay as answers are re-written). Two numbers:

1. Current gists: how many pinned lived questions have a gist paired to their newest answer
   (the reader's pairing rule, `current_gist`). Fails below MIN_CURRENT (5 of the 7 pinned).
2. Skew, over the last ``--hours``: turns where cortex-exec sent gists (Hub's motor_boot row,
   producer orion-hub, `summary.lived.gists`) but the governor's own run record says the prompt
   the model received had no block (`harness_turn_trace.run_artifact.lived_block.skew`), or the
   governor did not report at all (an image that predates the report). Fails on any.

Exit 0 healthy, 1 unhealthy, 2 the database could not be read.
Usage: python3 scripts/check_lived_block_health.py [--hours 24] [--database-url URL]
Nothing schedules it yet (ticket in PR #4326's report); the post-deploy SQL is
scripts/check_lived_lines_in_motor_prompt.sql.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MIN_CURRENT = 5
DEFAULT_DB = os.environ.get("LIVED_EVAL_DATABASE_URL", "postgresql://postgres:postgres@localhost:55432/conjourney")
NEWEST_SQL = """
SELECT DISTINCT ON (concept_id) concept_id, entry_id, evidence_refs
FROM self_concept_history
WHERE concept_id = ANY(:ids) AND produced_by = 'curiosity_self_inquiry'
ORDER BY concept_id, created_at DESC NULLS LAST, version DESC
"""
TURNS_SQL = """
SELECT COALESCE(jsonb_array_length(s.summary->'lived'->'gists'), 0) AS sent_gists, g.lb,
       EXISTS (SELECT 1 FROM harness_turn_trace h2 WHERE h2.correlation_id = s.correlation_id) AS traced
FROM cockpit_turn_sighting s
LEFT JOIN LATERAL (
  SELECT h.run_artifact->'lived_block' AS lb FROM harness_turn_trace h
  WHERE h.correlation_id = s.correlation_id AND h.run_artifact ? 'lived_block' LIMIT 1
) g ON true
WHERE s.stage = 'motor_boot' AND s.producer = 'orion-hub'
  AND s.created_at > now() - make_interval(hours => :hours)
"""


def count_current(qids: Iterable[str], newest: dict[str, dict]) -> dict[str, Any]:
    """``newest`` maps concept_id -> its newest row (dict with entry_id, evidence_refs)."""
    from orion.curiosity.self_inquiry import GIST_STATE_CURRENT, current_gist, lived_gist_concept_id

    qids = list(qids)
    states: dict[str, str] = {}
    for qid in qids:
        answer = newest.get(f"self:lived:{qid}")
        gist = newest.get(lived_gist_concept_id(qid))
        states[qid] = current_gist(str((answer or {}).get("entry_id") or ""), [gist] if gist else [])[0]
    current = sum(1 for s in states.values() if s == GIST_STATE_CURRENT)
    return {"pinned": len(qids), "current": current, "min_current": MIN_CURRENT,
            "not_current": {q: s for q, s in states.items() if s != GIST_STATE_CURRENT},
            "pass": current >= MIN_CURRENT}


# A turn that sent gists and has a governor run record WITHOUT ``lived_block`` is an old governor
# image: that fails. A turn with no run record at all under its correlation id is a join gap, not
# proof of a drop (PR #4326 Orion round 2, Q2: about 6% of Hub motor turns in 24 h had no
# harness_turn_trace row; cause not yet known, issue #4373). It is counted and only fails above
# this share, so a scheduled run does not cry wolf on the known gap.
MAX_UNTRACED_SHARE = 0.15


def tally_turns(rows: Iterable[tuple]) -> dict[str, Any]:
    """Rows are ``(sent_gists, lived_block_or_None[, traced])``. ``traced`` (a run record exists for
    the id) defaults to ``lb is not None`` for two-field rows."""
    out = {"turns": 0, "turns_with_gists_sent": 0, "governor_reported": 0, "block_in_prompt": 0,
           "skew": 0, "unreported": 0, "untraced": 0}
    for row in rows:
        sent, lb = row[0], row[1]
        traced = bool(row[2]) if len(row) > 2 else lb is not None
        out["turns"] += 1
        if lb is not None:
            out["governor_reported"] += 1
            out["block_in_prompt"] += int(bool(lb.get("block_in_prompt")))
            out["skew"] += int(bool(lb.get("skew")))
        if sent > 0:
            out["turns_with_gists_sent"] += 1
            if lb is None and traced:
                out["unreported"] += 1  # run record exists, field missing: old governor image
            elif lb is None:
                out["untraced"] += 1  # no run record at all: join gap, not a proven drop
    sent_n = out["turns_with_gists_sent"]
    out["untraced_share"] = round(out["untraced"] / sent_n, 3) if sent_n else 0.0
    out["pass"] = (out["skew"] == 0 and out["unreported"] == 0
                   and out["untraced_share"] <= MAX_UNTRACED_SHARE)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--database-url", default=DEFAULT_DB)
    args = ap.parse_args(argv)
    from sqlalchemy import create_engine, text

    from orion.curiosity.self_inquiry import lived_gist_concept_id
    from orion.curiosity.self_question_pool import rendered_lived_question_ids

    qids = list(rendered_lived_question_ids())
    ids = [f"self:lived:{q}" for q in qids] + [lived_gist_concept_id(q) for q in qids]
    try:
        engine = create_engine(args.database_url)
        with engine.connect() as conn:
            newest = {r["concept_id"]: dict(r) for r in conn.execute(text(NEWEST_SQL), {"ids": ids}).mappings()}
            turns = [(int(r[0] or 0), r[1], bool(r[2])) for r in conn.execute(text(TURNS_SQL), {"hours": args.hours}).all()]
        engine.dispose()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": f"database read failed: {type(exc).__name__}"}))
        return 2
    report = {"gists": count_current(qids, newest), "hours": args.hours, "turns": tally_turns(turns)}
    report["pass"] = report["gists"]["pass"] and report["turns"]["pass"]
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
