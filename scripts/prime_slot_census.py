#!/usr/bin/env python3
"""Did 7 slots help Prime? Compares up to 14 days before and after the change from 3 slots (PR #5608's design, part 1).

    ORION_LIVE_DSN=postgresql://... python3 scripts/prime_slot_census.py [--days 14] [--split 2026-12-24T03:00Z] [--json]

It only reads. The split is the first Prime thought whose act note says ``held=<n> waiting=<m>`` (an orion-mind with 7 slots
writes it), unless --split gives another moment.

* displaced a day: concerns that lost their slot to another (grammar_acts, note "displaced: by ..."). Both sides.
* thoughts with every slot full, both as the thought began and only for thoughts that finished. Before: the
  working_context_snapshot stored as the thought began held 3 concerns; that table began 2026-12-16, and the number of days it
  really covers is printed. After: held=7 in the thought's note, because the snapshot stays at 3 (issue #5155).
* waiting at a thought: only after. Nothing recorded it before.

If the wide Prime displaces as much as before, or is full as often, the extra slots only moved the queue.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.prime.state import CONCERN_OUTCOME_DISPLACED_PREFIX, MAX_CONCERNS  # noqa: E402

SLOTS_BEFORE = 3
NOTE_RE = re.compile(r"\bheld=(\d+) waiting=(\d+)\b")

SPLIT_SQL = """
SELECT min(opened_at) AS at FROM grammar_acts
WHERE actor = 'prime' AND object_ref LIKE 'prime_thought:%%' AND outcome_note ~ '\\mheld=[0-9]+ waiting=[0-9]+'
"""
CLOSED_SQL = """
SELECT count(*) AS closed, count(*) FILTER (WHERE outcome_note LIKE %(displaced)s) AS displaced FROM grammar_acts
WHERE actor = 'prime' AND object_ref LIKE 'prime_concern:%%' AND closed_at >= %(lo)s AND closed_at < %(hi)s
"""
SNAPSHOT_SQL = """
SELECT s.at, (SELECT count(*) FROM jsonb_array_elements(s.held) h WHERE h->>'why' = 'concern') AS held
FROM working_context_snapshot s JOIN grammar_acts a ON a.actor = 'prime' AND a.object_ref = s.reason
WHERE s.reason LIKE 'prime_thought:%%' AND s.concerns_read AND s.at >= %(lo)s AND s.at < %(hi)s
  AND a.outcome_note ~ 'concerns \\+[0-9]+ -[0-9]+ kept'
"""
NOTES_SQL = """
SELECT opened_at AS at, outcome_note AS note FROM grammar_acts
WHERE actor = 'prime' AND object_ref LIKE 'prime_thought:%%' AND opened_at >= %(lo)s AND opened_at < %(hi)s
  AND outcome_note IS NOT NULL
"""


def read_note(note: str) -> Optional[tuple[int, int]]:
    """(held, waiting) as the thought began, from its act note, or None: an older orion-mind, or a thought that failed."""
    m = NOTE_RE.search(note or "")
    return (int(m[1]), int(m[2])) if m else None


def full_share(held: Sequence[int], slots: int) -> dict[str, Any]:
    n = len(held)
    return {"thoughts": n, "full": sum(h >= slots for h in held),
            "share": round(sum(h >= slots for h in held) / n, 3) if n else None}


def side(*, lo: datetime, hi: datetime, closed: int, displaced: int, held: Sequence[int], slots: int,
         held_from: Optional[datetime], waiting: Optional[Sequence[int]] = None) -> dict[str, Any]:
    days = max(0.0, (hi - lo).total_seconds() / 86400)
    out = {"from": lo.isoformat(), "to": hi.isoformat(), "days": round(days, 2), "slots": slots, "closed": closed,
           "displaced": displaced, "displaced_a_day": round(displaced / days, 2) if days else None,
           "all_slots_full": full_share(held, slots),
           "all_slots_full_days": round((hi - held_from).total_seconds() / 86400, 2) if held_from else 0}
    if waiting is not None:
        out["waiting_mean"] = round(sum(waiting) / len(waiting), 2) if waiting else None
        out["waiting_max"] = max(waiting, default=None)
    return out


def gather(conn: Any, *, days: float, split: Optional[datetime], now: datetime) -> dict[str, Any]:
    def rows(sql: str, **kw: Any) -> list[dict[str, Any]]:
        return conn.execute(sql, {**kw, "displaced": f"{CONCERN_OUTCOME_DISPLACED_PREFIX}%"}).fetchall()

    split = split or rows(SPLIT_SQL)[0]["at"]
    end = split or now  # no 7-slot thought yet: only the before side, up to now
    lo = end - timedelta(days=days)
    snaps = rows(SNAPSHOT_SQL, lo=lo, hi=end)
    out: dict[str, Any] = {"split": split.isoformat() if split else None, "after": None, "before": side(
        lo=lo, hi=end, **rows(CLOSED_SQL, lo=lo, hi=end)[0], held=[r["held"] for r in snaps], slots=SLOTS_BEFORE,
        held_from=min((r["at"] for r in snaps), default=None))}
    if split:
        hi = min(now, split + timedelta(days=days))
        noted = [(r["at"], got) for r in rows(NOTES_SQL, lo=split, hi=hi) if (got := read_note(r["note"]))]
        out["after"] = side(lo=split, hi=hi, **rows(CLOSED_SQL, lo=split, hi=hi)[0], held=[g[0] for _, g in noted],
                            slots=MAX_CONCERNS, held_from=min((at for at, _ in noted), default=None),
                            waiting=[g[1] for _, g in noted])
    return out


def words(out: dict[str, Any]) -> str:
    lines = []
    for name in ("before", "after"):
        s = out[name]
        if s is None:
            lines.append(f"{name}: no thought from a {MAX_CONCERNS}-slot Prime is stored yet")
            continue
        full = s["all_slots_full"]
        lines += [f"{name} ({s['slots']} slots, {s['days']} days, {s['from'][:16]} to {s['to'][:16]})",
                  f"  displaced: {s['displaced']} of {s['closed']} closed concerns, {s['displaced_a_day']} a day",
                  f"  every slot full: {full['full']} of {full['thoughts']} thoughts (share {full['share']}), "
                  f"from {s['all_slots_full_days']} days of records",
                  f"  waiting at a thought: mean {s['waiting_mean']}, most {s['waiting_max']}" if "waiting_mean" in s
                  else "  waiting at a thought: not recorded then"]
    return "\n".join(lines)


def _when(text: str) -> datetime:
    at = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dsn", default=os.getenv("ORION_LIVE_DSN") or os.getenv("POSTGRES_URI"))
    ap.add_argument("--days", type=float, default=14)
    ap.add_argument("--split", type=_when, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if not args.dsn:
        print("set ORION_LIVE_DSN (or POSTGRES_URI, or --dsn); the census only reads", file=sys.stderr)
        return 2
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(args.dsn, row_factory=dict_row) as conn:
        conn.read_only = True
        out = gather(conn, days=args.days, split=args.split, now=datetime.now(timezone.utc))
    print(json.dumps(out, indent=2) if args.json else words(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
