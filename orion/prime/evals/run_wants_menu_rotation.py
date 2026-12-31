"""Eval: how many of today's open wants does Prime's list come round to? The numbers of docs/superpowers/specs/2026-12-24-life-of-a-want-design.md,
amendment of 2026-12-31, by the real places on the ring (orion/prime/wants_menu.py).

* With no flag: the simulation. 261 open wants that are not held, 16 new ones a day, none settled. Four lists: the one before the change
  (4 places left beside 4 held wants, one draw a day), 8 places once a day, 4 every six hours, and the one that is live. Exit 1 when the live one
  shows under 80% in 14 days, whatever hour it starts at.
* ``--since 2027-01-02T00:00Z``: the live reading, from ``orion_want_draw`` and not from what Prime chose. Of the wants open when it began and not
  held, how many were drawn since, and how many wants Prime took up. Needs scripts/orion_sql_read.py and the grant
  scripts/sql/2026-12-31_grant_orion_readonly_orion_want_draw.sql. Prints counts only. Fewer than 5 taken up reads "unclear".

Run: ``PYTHONPATH=. python orion/prime/evals/run_wants_menu_rotation.py [--since <time>] [--days 14]``
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from orion.prime import wants_menu as wm  # noqa: E402

OPEN, NEW_A_DAY = 261, 16
DAY_ONE = datetime(2026, 12, 31, tzinfo=timezone.utc)
FLOOR = 0.80


def share_shown(places: int, draws_a_day: int, days: int, begin: int = 0) -> float:
    """Of the wants open at the start, the share drawn at least once. ``begin``: how many blocks after DAY_ONE it starts."""
    seen: set[int] = set()
    for n in range(days * draws_a_day):
        # Each draw takes the next place on the ring, whatever its length, as a day's draw did before the change.
        block = wm.block_of(DAY_ONE) + (begin + n) * wm.BLOCK
        wants = range(OPEN + int(n / draws_a_day * NEW_A_DAY))
        seen |= set(sorted(wants, key=lambda nth: wm._place(nth, block))[:places])
    return sum(nth < OPEN for nth in seen) / OPEN


def simulate() -> int:
    for name, places, draws in (("before: 4 places, one draw a day", 4, 1), ("8 places, one draw a day", 8, 1),
                                ("4 places, a draw every 6 hours", 4, 4), ("live: 8 places, a draw every 6 hours", wm.SHOWN, 4)):
        print(f"{name}: " + ", ".join(f"{share_shown(places, draws, days):.0%} in {days} days" for days in (14, 28)))
    worst = min(share_shown(wm.SHOWN, 4, 14, begin) for begin in range(12))
    print(f"live, the worst of 12 starting hours: {worst:.0%} in 14 days (at least {FLOOR:.0%})")
    return 0 if worst >= FLOOR else 1


def reading_sql(since: datetime, days: int) -> str:
    start, end = f"'{since.isoformat()}'::timestamptz", f"'{(since + timedelta(days=days)).isoformat()}'::timestamptz"
    return f"""
WITH past AS (SELECT * FROM orion_want_event WHERE stored_at <= {start}),
head AS (SELECT DISTINCT ON (want_id) want_id, status FROM past ORDER BY want_id, stored_at DESC, event_id DESC),
hold AS (SELECT DISTINCT ON (want_id) want_id, action FROM past WHERE action IN ('held', 'rested', 'dropped', 'met') ORDER BY want_id, stored_at DESC, event_id DESC),
at_start AS (SELECT h.want_id FROM head h LEFT JOIN hold o USING (want_id) WHERE h.status = 'active' AND o.action IS DISTINCT FROM 'held'),
draws AS (SELECT * FROM orion_want_draw WHERE block_start >= {start} AND block_start < {end}),
drawn AS (SELECT DISTINCT unnest(want_ids) AS want_id FROM draws)
SELECT json_build_object(
  'open_at_start', (SELECT count(*) FROM at_start),
  'of_those_drawn', (SELECT count(*) FROM at_start JOIN drawn USING (want_id)),
  'drawn', (SELECT count(*) FROM drawn),
  'blocks', (SELECT count(*) FROM draws),
  'left_out_for_a_name', (SELECT count(DISTINCT x) FROM draws, unnest(named_ids) x),
  'people_unnamed', (SELECT max(people_unnamed) FROM draws),
  'taken_up', (SELECT count(*) FROM grammar_acts WHERE opened_at >= {start} AND opened_at < {end} AND outcome_note LIKE '%took up want\\_%'))"""


def reading_lines(got: dict[str, Any], days: int, passed: float) -> list[str]:
    """``passed``: how many of the ``days`` are over."""
    blocks = int(min(days, passed) * 4)
    share = got["of_those_drawn"] / got["open_at_start"] if got["open_at_start"] else None
    return [f"{min(days, passed):.1f} of {days} days. Draws kept: {got['blocks']} of about {blocks} blocks",
            f"open and not held at the start: {got['open_at_start']}. Drawn since: {got['of_those_drawn']}" + ("" if share is None else f" ({share:.0%})"),
            f"different wants drawn, new ones too: {got['drawn']}. Left out for a name: {got['left_out_for_a_name']}. "
            f"People whose label gives no name: {got['people_unnamed']}",
            f"taken up by Prime: {got['taken_up']}" + (" (unclear: fewer than 5)" if got["taken_up"] < 5 else "")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--since", type=lambda t: datetime.fromisoformat(t.replace("Z", "+00:00")))
    ap.add_argument("--days", type=int, default=14)
    args = ap.parse_args(argv)
    if args.since is None:
        return simulate()
    if args.since.tzinfo is None:
        ap.error("--since needs a zone, such as Z")
    done = subprocess.run([sys.executable, str(ROOT / "scripts/orion_sql_read.py"), reading_sql(args.since, args.days)], capture_output=True, text=True)
    if done.returncode:
        print("could not be read: " + (done.stderr or done.stdout).strip()[:300], file=sys.stderr)
        return 2
    passed = (datetime.now(timezone.utc) - args.since).total_seconds() / 86400
    print("\n".join(reading_lines(json.loads(done.stdout), args.days, passed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
