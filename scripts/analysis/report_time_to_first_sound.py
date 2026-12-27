#!/usr/bin/env python3
"""How long after she stops speaking does she hear anything? Read-only, from hub_spoken_continuer.

One line per surface: how many spoken messages, how many got a sound, the median and p90 seconds from the end of her
speech to that sound, how many made the 2 s target, and why the others got none.

    POSTGRES_URI=... python3 scripts/analysis/report_time_to_first_sound.py [--days 7]

"no_report" means the surface never said what happened, so it is unknown and not silence.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any

SQL = """
WITH c AS (
  SELECT surface, status, coalesce(reason, CASE WHEN status = 'sent' THEN 'no_report' END) AS why,
         extract(epoch FROM played_at - speech_ended_at) AS sec
  FROM hub_spoken_continuer
  WHERE heard_at > now() - make_interval(days => %(days)s)
), whys AS (
  SELECT surface, string_agg(why || '=' || n, ' ' ORDER BY n DESC, why) AS no_sound
  FROM (SELECT surface, why, count(*) AS n FROM c WHERE status <> 'played' GROUP BY 1, 2) w GROUP BY 1
)
SELECT c.surface, count(*) AS spoken, count(sec) AS played,
       round(percentile_cont(0.5) WITHIN GROUP (ORDER BY sec)::numeric, 2) AS median_sec,
       round(percentile_cont(0.9) WITHIN GROUP (ORDER BY sec)::numeric, 2) AS p90_sec,
       count(*) FILTER (WHERE sec <= 2) AS within_2s, max(whys.no_sound) AS no_sound
FROM c LEFT JOIN whys USING (surface) GROUP BY c.surface ORDER BY c.surface
"""


def read(conn: Any, *, days: int) -> list[dict]:
    return [dict(row) for row in conn.exec_driver_sql(SQL, {"days": days}).mappings()]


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
        rows = read(conn, days=args.days)
    if not rows:
        print(f"No spoken message in the last {args.days} days.")
    for r in rows:
        times = f"median={r['median_sec']}s p90={r['p90_sec']}s" if r["played"] else "median=unknown p90=unknown"
        print(f"{r['surface']}: spoken={r['spoken']} played={r['played']} {times} "
              f"within_2s={r['within_2s']} no_sound: {r['no_sound'] or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
