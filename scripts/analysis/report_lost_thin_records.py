#!/usr/bin/env python3
"""Which answered thin turns left a record behind? Read-only, over a finished stretch of days.

    POSTGRES_URI=... python3 scripts/analysis/report_lost_thin_records.py [--days 7]

A thin turn (orion/hub/thin_turn.py) that Orion answered must leave two things under its chat id, by two messages of Hub:

* the decision, on orion:thought:artifact -> a row in thought_decision;
* orion:thin_turn:kept, after which orion-thought and orion-cortex-exec store what they held -> among it, a row in
  chat_stance_belief_log. A stance normally writes one, so its absence is what a lost message looks like from outside. That one write can fail alone.

An answered thin turn is one with a path on its own cockpit record (stage turn_depth) or on its chat row (client_meta). A no
without words has no chat row, so only the first one shows it. A turn that escalated is not here: its thin stance was thrown
away on purpose. Nor is the deeper turn behind a short reply, which is a full turn.

What this can not say:

* why a row is missing. The message was lost, the worker had restarted and held nothing, or the write failed: all three look
  the same here. A worker can not count it either, because to it a lost message and a thrown-away stance are the same silence.
* a turn that lost everything: its cockpit record, its chat row and both messages. For a no without words, the cockpit record
  and the decision are all there is. Only the Hub log has a line then (thin_turn_decision_not_recorded, thin_turn_keep_not_sent).
* what else was held: the attention rows, the metacognition trace, the arcs of the day. They are stored by the same message, but
  a stance does not always have them, so a missing one proves nothing.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any

SETTLE_MINUTES = 10    # a turn younger than this may still be on its way to the tables
# ts and created_at are both without a time zone, in UTC.
SQL = """
WITH answered AS (
  SELECT correlation_id, bool_or(refused) AS refused FROM (
    SELECT correlation_id, raw->>'reason' IN ('stance_refused', 'reply_refused') AS refused FROM cockpit_turn_sighting
     WHERE stage = 'turn_depth' AND raw->>'depth' IN ('thin_reply', 'thin_then_deep') AND raw->>'parent_correlation_id' IS NULL
       AND ts > now() AT TIME ZONE 'UTC' - make_interval(days => %(days)s)
       AND ts < now() AT TIME ZONE 'UTC' - make_interval(mins => %(settle)s)
    UNION ALL
    SELECT correlation_id, client_meta->>'turn_depth_reason' IN ('stance_refused', 'reply_refused') FROM chat_history_log
     WHERE client_meta->>'turn_depth' IN ('thin_reply', 'thin_then_deep') AND client_meta->>'parent_correlation_id' IS NULL
       AND created_at > now() AT TIME ZONE 'UTC' - make_interval(days => %(days)s)
       AND created_at < now() AT TIME ZONE 'UTC' - make_interval(mins => %(settle)s)
  ) seen GROUP BY correlation_id
)
SELECT a.correlation_id, a.refused,
       EXISTS (SELECT 1 FROM thought_decision d WHERE d.correlation_id = a.correlation_id
                AND (NOT a.refused OR coalesce(to_jsonb(d)->>'disposition', 'refuse') = 'refuse')) AS decided,
       EXISTS (SELECT 1 FROM chat_stance_belief_log b WHERE b.correlation_id = a.correlation_id) AS kept
FROM answered a ORDER BY a.correlation_id
"""
# Orion's own login reads thought_decision through a view without this column.
SEES_NO_SQL = "SELECT count(*) = 1 FROM pg_attribute WHERE attrelid = to_regclass('thought_decision') AND attname = 'disposition'"
# The same second question about every other stance in those days: how often is a belief row missing with no thin turn at all?
OTHERS_SQL = """
SELECT count(*) AS stances, count(*) FILTER (WHERE NOT EXISTS (
         SELECT 1 FROM chat_stance_belief_log b WHERE b.correlation_id = d.correlation_id)) AS without_beliefs
FROM (SELECT DISTINCT correlation_id FROM thought_decision
       WHERE created_at > now() AT TIME ZONE 'UTC' - make_interval(days => %(days)s)
         AND created_at < now() AT TIME ZONE 'UTC' - make_interval(mins => %(settle)s)
         AND correlation_id <> ALL(%(thin)s)) d
"""


def read(conn: Any, *, days: int) -> tuple[list[dict], dict]:
    window = {"days": days, "settle": SETTLE_MINUTES}
    turns = [dict(r) for r in conn.exec_driver_sql(SQL, window).mappings()]
    others = conn.exec_driver_sql(OTHERS_SQL, {**window, "thin": [t["correlation_id"] for t in turns]}).mappings().one()
    return turns, {**others, "sees_no": bool(conn.exec_driver_sql(SEES_NO_SQL).scalar())}


def lines(turns: list[dict], others: dict) -> list[str]:
    def count(what: str, missing: list[dict], of: int) -> str:
        return f"{what}: {len(missing)}/{of}" + "".join(f"\n  {t['correlation_id']}" for t in missing)

    noes = [t for t in turns if t["refused"]]
    return [
        f"answered thin turns: {len(turns)}, of them a no from Orion: {len(noes)}",
        count("no decision stored", [t for t in turns if not t["decided"]], len(turns)),
        count("of the noes, not stored as a no" if others["sees_no"] else
              "of the noes, not stored at all (this login can not see whether a stored one says no)",
              [t for t in noes if not t["decided"]], len(noes)),
        count("no belief row (the kept message was lost, or that one write failed)", [t for t in turns if not t["kept"]], len(turns)),
        f"to compare, stances of other turns without a belief row: {others['without_beliefs']}/{others['stances']}",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    uri = os.getenv("POSTGRES_URI", "").strip()
    if not uri:
        print("POSTGRES_URI is not set", file=sys.stderr)
        return 2
    import sqlalchemy

    with sqlalchemy.create_engine(uri).connect() as conn:
        conn.exec_driver_sql("SET TRANSACTION READ ONLY")
        print("\n".join(lines(*read(conn, days=args.days))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
