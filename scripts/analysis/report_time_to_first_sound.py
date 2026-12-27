#!/usr/bin/env python3
"""How long after she stops speaking does she hear anything? Read-only, from hub_spoken_continuer.

One line per surface and clock: how many spoken messages, how many got a sound, the median and p90 seconds from the end
of her speech to that sound, how many made the 2 s target, and why the others got none.

    POSTGRES_URI=... python3 scripts/analysis/report_time_to_first_sound.py [--days 14]

The clock is who said when her speech ended (speech_end_from). "surface": the page or the car measured it. "arrival": it
said nothing, so the time starts when the message came in at Hub, and looks shorter than it was. The two are never in one
median.

"no_report" means the surface never said what happened to a sound that was sent, so it is unknown and not silence. Its
share stands beside the median: the median knows only the sounds that were reported. "waiting" is still inside the two
minutes a report may take, and is in no share.

A share over the surface's ceiling (CEILINGS) says OVER THE CEILING. That is a rule for people: nothing switches by itself.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any

# surface -> (share of sent chimes without a report, chimes sent before it says anything). Over it, the chime goes back off:
# nobody can say then whether it helps her. A page reports on the socket that is already open, so what is lost is a page
# that was closed: 1 in 10 is more than that. The car reports over Wi-Fi while it moves, and a drop takes the report with
# it: 1 in 4. At the minimum, a surface that really loses 3 in 100 (page) or 10 in 100 (car) goes over by chance less than
# 1 time in 100.
CEILINGS = {"hub_desktop": (0.10, 50), "hub_embodiment": (0.10, 50), "unknown": (0.10, 50), "car": (0.25, 40)}
SQL = """
WITH c AS (
  SELECT surface, speech_end_from, status,
         CASE status WHEN 'no_report' THEN 'no_report:' || reason WHEN 'sent' THEN 'waiting' ELSE reason END AS why,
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
       count(*) FILTER (WHERE sent AND status <> 'sent') AS sent, count(*) FILTER (WHERE status = 'no_report') AS no_report,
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


def ceilings(rows: list[dict]) -> list[str]:
    """One line per surface, both clocks together: is too much unknown to keep the chime on?"""
    sent: dict[str, list[int]] = {}
    for r in rows:
        both = sent.setdefault(r["surface"], [0, 0])
        both[0] += r["no_report"]
        both[1] += r["sent"]
    out = []
    for surface, (lost, of) in sent.items():
        share, minimum = CEILINGS[surface]
        if of < minimum:
            verdict = f"too few to judge, {minimum} needed"
        else:
            verdict = "OVER THE CEILING: turn the chime off" if lost / of > share else "under the ceiling"
        out.append(f"{surface}: no_report {lost}/{of}, ceiling {share:.0%}: {verdict}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=14)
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
    for text in [line(r) for r in rows] + ceilings(rows):
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
