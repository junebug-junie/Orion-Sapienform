"""Eval: how many of today's open wants does Prime's list come round to? The numbers of docs/superpowers/specs/2026-12-24-life-of-a-want-design.md,
amendment of 2026-12-31, by the real places on the ring (orion/prime/wants_menu.py).

* With no flag: the simulation. 261 open wants that are not held, 16 new ones a day, none settled. Four lists: the one before the change
  (4 places left beside 4 held wants, one draw a day), 8 places once a day, 4 every six hours, and the one that is live. Exit 1 when the live one
  shows under 80% in 14 days, whatever hour it starts at.
* ``--since 2027-01-02T00:00Z``: the live reading, from ``orion_want_draw`` and not from what Prime chose. Of the wants open when it began and not
  held, how many were drawn since, and how many wants Prime took up. Needs the grant
  scripts/sql/2026-12-31_grant_orion_readonly_orion_want_draw.sql. Prints counts only. Fewer than 5 taken up reads "unclear".
  A take-up from the list is the thought that says so in its close note (``wants_menu.summary``). The take-on it becomes is an act of Prime with
  ``goal_ref`` want:<id>, as is the take-on of an offer. All of those are counted apart: fewer of them than take-ups would mean a lost act.
  The share is over the wants that could be drawn when it began: not those left out for a name in the first draw, nor those said only into graded
  prompts, which are never drawn (``only_graded``). They are counted apart.
  Orion can run it too: where ORION_MESH_EDGE_PG_DSN is set, as in Orion's container, it reads over TCP by the login of that DSN, orion_readonly.
  The tables have no schema in front on purpose: that login finds the redacted views of orion_scope first, and may not read
  public.harness_turn_trace or public.grammar_acts. The output says which login read.

Run: ``PYTHONPATH=. python orion/prime/evals/run_wants_menu_rotation.py [--since <time>] [--days 14]``
"""
from __future__ import annotations

import argparse
import json
import os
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
open_ AS (SELECT h.want_id FROM head h LEFT JOIN hold o USING (want_id) WHERE h.status = 'active' AND o.action IS DISTINCT FROM 'held'),
graded AS (SELECT p.want_id FROM past p LEFT JOIN harness_turn_trace t ON t.correlation_id = p.turn_corr AND p.turn_corr <> ''
  WHERE p.action IN ('spoke', 'changed') GROUP BY 1 HAVING bool_and(coalesce(split_part(t.workflow, ':', 1) LIKE '%\\_eval', false))),
every AS (SELECT * FROM orion_want_draw WHERE block_start >= {start} AND block_start < {end}),
draws AS (SELECT * FROM every WHERE names_read),
named AS (SELECT unnest(named_ids) AS want_id FROM (SELECT named_ids FROM draws ORDER BY block_start LIMIT 1) f),
at_start AS (SELECT want_id FROM open_ EXCEPT SELECT want_id FROM graded EXCEPT SELECT want_id FROM named),
drawn AS (SELECT DISTINCT unnest(want_ids) AS want_id FROM draws)
SELECT json_build_object(
  'open_at_start', (SELECT count(*) FROM open_),
  'could_be_drawn', (SELECT count(*) FROM at_start),
  'named_at_start', (SELECT count(*) FROM open_ JOIN named USING (want_id)),
  'graded_at_start', (SELECT count(*) FROM open_ JOIN graded USING (want_id)),
  'of_those_drawn', (SELECT count(*) FROM at_start JOIN drawn USING (want_id)),
  'drawn', (SELECT count(*) FROM drawn),
  'blocks', (SELECT count(*) FROM draws),
  'blocks_names_unread', (SELECT count(*) FROM every WHERE NOT names_read),
  'left_out_for_a_name', (SELECT count(DISTINCT x) FROM draws, unnest(named_ids) x),
  'people_unnamed', (SELECT max(people_unnamed) FROM draws),
  'read_as', current_user,
  'taken_up', (SELECT count(*) FROM grammar_acts WHERE opened_at >= {start} AND opened_at < {end} AND actor = 'prime'
    AND outcome_note LIKE '%| {wm.TOOK_UP}want\\_%'),
  'take_ons', (SELECT count(*) FROM grammar_acts WHERE opened_at >= {start} AND opened_at < {end} AND actor = 'prime' AND verb = 'make'
    AND goal_ref LIKE 'want:%'))"""


def reading_lines(got: dict[str, Any], days: int, passed: float) -> list[str]:
    """``passed``: how many of the ``days`` are over."""
    blocks = int(min(days, passed) * 4)
    share = got["of_those_drawn"] / got["could_be_drawn"] if got["could_be_drawn"] else None
    return [f"{min(days, passed):.1f} of {days} days. Draws kept: {got['blocks']} of about {blocks} blocks. Blocks in which the names could not be read at least once: "
            f"{got['blocks_names_unread']}. A block with neither: nobody asked, the whole list failed, or the draw could not be kept. This can not tell which",
            f"open and not held at the start: {got['open_at_start']}. Never drawn by rule: {got['named_at_start']} name somebody, {got['graded_at_start']} were said only "
            f"into graded prompts (one can be both)",
            f"could be drawn: {got['could_be_drawn']}. Drawn since: {got['of_those_drawn']}" + ("" if share is None else f" ({share:.0%})"),
            f"different wants drawn, new ones too: {got['drawn']}. Left out for a name: {got['left_out_for_a_name']}. "
            f"People whose label gives no name: {got['people_unnamed']}",
            f"taken up by Prime from the list: {got['taken_up']}" + (" (unclear: fewer than 5)" if got["taken_up"] < 5 else "")
            + f". All acts Prime took on for a want, offered ones too: {got['take_ons']}",
            f"read as {got['read_as']}"]


def read_live(sql: str) -> tuple[str, str]:
    """(answer, what went wrong). Always as orion_readonly: over TCP where the DSN is set, else by scripts/orion_sql_read.py."""
    if dsn := os.environ.get("ORION_MESH_EDGE_PG_DSN", "").strip():
        from orion.db_readonly import open_readonly_connection

        if (conn := open_readonly_connection(dsn, connect_timeout=8, statement_timeout_ms=60000)) is None:
            return "", "no read-only connection by ORION_MESH_EDGE_PG_DSN"
        try:
            with conn.cursor() as cur:
                cur.execute(sql)
                return json.dumps(cur.fetchone()[0]), ""
        except Exception as exc:  # noqa: BLE001 -- said, and exit 2
            return "", " ".join(str(exc).split())
        finally:
            conn.close()
    done = subprocess.run([sys.executable, str(ROOT / "scripts/orion_sql_read.py"), sql], capture_output=True, text=True)
    return (done.stdout, "") if done.returncode == 0 else ("", done.stderr or done.stdout or "no answer")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--since", type=lambda t: datetime.fromisoformat(t.replace("Z", "+00:00")))
    ap.add_argument("--days", type=int, default=14)
    args = ap.parse_args(argv)
    if args.since is None:
        return simulate()
    if args.since.tzinfo is None:
        ap.error("--since needs a zone, such as Z")
    answer, wrong = read_live(reading_sql(args.since, args.days))
    if wrong:
        print("could not be read: " + wrong.strip()[:300], file=sys.stderr)
        return 2
    passed = (datetime.now(timezone.utc) - args.since).total_seconds() / 86400
    print("\n".join(reading_lines(json.loads(answer), args.days, passed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
