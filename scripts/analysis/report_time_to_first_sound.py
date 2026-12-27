#!/usr/bin/env python3
"""How long after she stops speaking does she hear anything? Read-only, from hub_spoken_continuer.

One line per surface and clock: how many spoken messages, how many got a sound, the median and p90 seconds from the end
of her speech to that sound, how many made the 2 s target, and why the others got none.

    POSTGRES_URI=... python3 scripts/analysis/report_time_to_first_sound.py [--days 7]

The clock is who said when her speech ended (speech_end_from). "surface": the page or the car measured it. "arrival": it
said nothing, so the time starts when the message came in at Hub, and looks shorter than it was. The two are never in one
median.

"no_report" means the surface never said what happened to a sound that was sent, so it is unknown and not silence. Its
share stands beside the median: the median knows only the sounds that were reported.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any

SQL = """
WITH c AS (
  SELECT surface, speech_end_from, status, coalesce(reason, CASE WHEN status = 'sent' THEN 'no_report' END) AS why,
         extract(epoch FROM played_at - speech_ended_at) AS sec, sent_at IS NOT NULL AS sent
  FROM hub_spoken_continuer
  WHERE heard_at > now() - make_interval(days => %(days)s)
), whys AS (
  SELECT surface, speech_end_from, string_agg(why || '=' || n, ' ' ORDER BY n DESC, why) AS no_sound
  FROM (SELECT surface, speech_end_from, why, count(*) AS n FROM c WHERE status <> 'played' GROUP BY 1, 2, 3) w
  GROUP BY 1, 2
)
SELECT c.surface, c.speech_end_from, count(*) AS spoken, count(sec) AS played,
       round(percentile_cont(0.5) WITHIN GROUP (ORDER BY sec)::numeric, 2) AS median_sec,
       round(percentile_cont(0.9) WITHIN GROUP (ORDER BY sec)::numeric, 2) AS p90_sec,
       count(*) FILTER (WHERE sec <= 2) AS within_2s,
       count(*) FILTER (WHERE sent) AS sent, count(*) FILTER (WHERE status = 'sent') AS no_report,
       max(whys.no_sound) AS no_sound
FROM c LEFT JOIN whys USING (surface, speech_end_from)
GROUP BY c.surface, c.speech_end_from ORDER BY c.surface, c.speech_end_from DESC
"""
CLOCKS = {"surface": "from the end of her speech, as the surface measured it",
          "arrival": "from the message's arrival at Hub, so they look shorter than they were"}


def read(conn: Any, *, days: int) -> list[dict]:
    return [dict(row) for row in conn.exec_driver_sql(SQL, {"days": days}).mappings()]


def line(r: dict) -> str:
    times = f"median={r['median_sec']}s p90={r['p90_sec']}s" if r["played"] else "median=unknown p90=unknown"
    share = f"{r['no_report']}/{r['sent']} ({100 * r['no_report'] / r['sent']:.0f}%)" if r["sent"] else "0/0"
    return (f"{r['surface']} [times {CLOCKS[r['speech_end_from']]}]: spoken={r['spoken']} played={r['played']} {times} "
            f"no_report={share} within_2s={r['within_2s']} no_sound: {r['no_sound'] or 'none'}")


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
        print(line(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
