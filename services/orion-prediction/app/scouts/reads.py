"""What a sentinel reads of the chronicle (issue #5157, tasks C2 and C4). Every read is one bounded SQL statement, as orion_readonly, in a
read-only transaction on its own connection. Never a label: the text of an event is nobody's input here.

Late rows are left out everywhere. A kind's lag is the time within which 95% of its rows arrive. The graded window ends that long
ago, so every row it should hold has come, and a row that took longer is in neither the history nor the window.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np

from app.scouts.forecast import WINDOW_H
from app.scouts.grading import OWN

TIMEOUT_MS = 15_000
MAX_ROWS = 5_000                  # of one window; more and the look says it was cut. The fullest in 28 days held 377.
WINDOW = timedelta(hours=WINDOW_H)
JOIN_ROWS = 2 * 4 * 28            # a kind joins at 2 rows a window over 28 days

KINDS_SQL = """
SELECT source_kind, (occurred_at AT TIME ZONE 'UTC')::date AS day, count(*)::int AS n, min(occurred_at) AS first
FROM orion_scope.temporal_self_event GROUP BY 1, 2 ORDER BY 1, 2
"""
# By arrival, not by event: the newest events' late rows have not come yet, so counting by event would read the lag too short.
LAG_SQL = """
WITH k AS (SELECT occurred_at, ingested_at, source_table FROM orion_scope.temporal_self_event
           WHERE source_kind = %(kind)s AND ingested_at < %(before)s),
     newest AS (SELECT max(ingested_at) AS at FROM k)
SELECT percentile_disc(0.95) WITHIN GROUP (ORDER BY greatest(extract(epoch FROM k.ingested_at - k.occurred_at), 0))::float8 AS lag_s,
       max(k.source_table) AS source_table
FROM k, newest WHERE k.ingested_at >= newest.at - interval '28 days'
"""
HISTORY_SQL = """
SELECT floor(extract(epoch FROM %(end)s - occurred_at) / 3600)::int AS h, count(*)::int AS n, min(occurred_at) AS first,
       max(occurred_at) AS last
FROM orion_scope.temporal_self_event
WHERE source_kind = %(kind)s AND occurred_at < %(start)s
  AND ingested_at - occurred_at <= make_interval(secs => %(lag_s)s)
GROUP BY 1
"""
# A row names the work behind it, or (a run's own row) is named by the run's act.
NAMES_WORK = """(coalesce(correlation_id, '') <> '' OR coalesce(cardinality(related_refs), 0) > 0
  OR payload_json->>'act_id' IS NOT NULL OR payload_json->>'run_id' IS NOT NULL
  OR source_ref IN (SELECT substr(object_ref, 13) FROM orion_scope.grammar_acts WHERE object_ref LIKE 'durable_run:%%'))"""
WINDOW_SQL = f"""
SELECT event_id, occurred_at, source_kind, source_table, source_ref, correlation_id, related_refs,
       payload_json->>'act_id' AS act_id, payload_json->>'run_id' AS run_id, {NAMES_WORK} AS names_work
FROM orion_scope.temporal_self_event
WHERE source_kind = %(kind)s AND occurred_at >= %(start)s AND occurred_at < %(end)s
  AND ingested_at - occurred_at <= make_interval(secs => %(lag_s)s)
ORDER BY occurred_at LIMIT %(limit)s
"""
# The particular acts: what Prime asked for, took on or regulated, what Juniper asked curiosity, and Orion's own chosen looks. Every
# other act on the ledger is routine, so the 28 days of history already hold it. A control arm was never sent: it moved nothing.
ACTS_SQL = """
SELECT a.act_id AS id, a.actor, a.verb, a.object_ref, a.opened_at, a.closed_at, f.focus_id IS NOT NULL AS focus_found,
       f.offered_run_id
FROM orion_scope.grammar_acts a
LEFT JOIN public.curiosity_focus_request f ON a.object_ref = 'curiosity_focus:' || f.focus_id::text
WHERE a.opened_at <= %(until)s AND coalesce(a.closed_at, 'infinity') >= %(since)s
  AND coalesce(a.test_before, '') <> 'holdback:control'
  AND ((a.actor = 'prime' AND (a.verb IN ('ask', 'regulate') OR (a.verb = 'make' AND a.object_ref LIKE 'intention:%%')))
       OR a.actor IN ('orion.look', 'orion.watch_choice'))
UNION ALL
SELECT 'curiosity_focus:' || focus_id::text, 'juniper', 'ask', 'curiosity_focus:' || focus_id::text, offered_at,
       outcome_stamped_at, true, offered_run_id
FROM public.curiosity_focus_request
WHERE origin = 'juniper' AND offered_at <= %(until)s AND coalesce(outcome_stamped_at, 'infinity') >= %(since)s
ORDER BY 5
"""
NAMING_SQL = """
SELECT source_kind, ingested_at, source_ref, correlation_id, related_refs, payload_json->>'act_id' AS act_id,
       payload_json->>'run_id' AS run_id
FROM orion_scope.temporal_self_event
WHERE ingested_at >= %(since)s AND (source_ref = ANY(%(names)s) OR correlation_id = ANY(%(names)s)
  OR payload_json->>'act_id' = ANY(%(names)s) OR payload_json->>'run_id' = ANY(%(names)s)
  OR EXISTS (SELECT 1 FROM unnest(related_refs) r WHERE r = ANY(%(names)s) OR substr(r, strpos(r, ':') + 1) = ANY(%(names)s)))
"""
NAMED_KINDS_SQL = f"""
SELECT source_kind FROM orion_scope.temporal_self_event WHERE occurred_at >= %(since)s
GROUP BY 1 HAVING bool_and({NAMES_WORK})
"""


@dataclass(frozen=True)
class History:
    """One kind, up to the start of the window that will be graded. ``counts[h]``: rows in the hour that ended h hours before the
    window's end. The window's own hours are not read yet."""

    kind: str
    source_table: str
    lag_s: float
    window_start: datetime
    window_end: datetime
    counts: np.ndarray
    first: Optional[datetime]     # the oldest row
    last: Optional[datetime]      # the newest row before the window


class ChronicleReader:
    """``conninfo``: the service's own login, which may SET ROLE orion_readonly."""

    def __init__(self, conninfo: str):
        self.conninfo = conninfo

    def query(self, sql: str, args: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
        import psycopg
        from psycopg.rows import dict_row

        # Its own application_name: SET LOCAL ROLE does not change usename, so the live drift check
        # (scripts/check_postgres_table_writers.py) would take this session's reads for the service's own.
        with psycopg.connect(self.conninfo, autocommit=True, row_factory=dict_row, connect_timeout=10,
                             application_name="orion-prediction-scout") as conn, conn.transaction(force_rollback=True):
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute(f"SET LOCAL statement_timeout = {TIMEOUT_MS}")
            conn.execute("SET LOCAL ROLE orion_readonly")
            return list(conn.execute(sql, args or {}).fetchall())

    def kinds(self) -> tuple[set[str], Optional[datetime]]:
        """The kinds that have, in any 28 days the chronicle still holds, averaged 2 or more rows a window; and its oldest row.
        Any 28 days and not the latest, so a kind never leaves because it went quiet. Never the sentinels' own output (grading.OWN): a
        finding of theirs is a chronicle row too, and watching it would be looking at themselves."""
        days: dict[str, list[tuple[Any, int]]] = {}
        rows = self.query(KINDS_SQL)
        for r in rows:
            days.setdefault(r["source_kind"], []).append((r["day"], r["n"]))
        joined = {k for k, d in days.items() if k not in OWN
                  and any(sum(n for day, n in d if end - timedelta(days=28) < day <= end) >= JOIN_ROWS for end, _ in d)}
        return joined, min((r["first"] for r in rows), default=None)

    def history(self, kind: str, now: datetime) -> History:
        lag = self.query(LAG_SQL, {"kind": kind, "before": now - WINDOW})[0]
        lag_s = float(lag["lag_s"] or 0.0)
        end = now - timedelta(seconds=lag_s)
        start = end - WINDOW
        rows = self.query(HISTORY_SQL, {"kind": kind, "start": start, "end": end, "lag_s": lag_s})
        counts = np.zeros(max((r["h"] for r in rows), default=WINDOW_H - 1) + 1, dtype=int)
        for r in rows:
            counts[r["h"]] += r["n"]
        return History(kind, lag["source_table"] or "", lag_s, start, end, counts,
                       min((r["first"] for r in rows), default=None), max((r["last"] for r in rows), default=None))

    def window(self, h: History) -> list[dict[str, Any]]:
        """At most MAX_ROWS + 1 rows: one more than a look may grade says it was cut."""
        return self.query(WINDOW_SQL, {"kind": h.kind, "start": h.window_start, "end": h.window_end, "lag_s": h.lag_s,
                                       "limit": MAX_ROWS + 1})

    def acts(self, since: datetime, until: datetime) -> list[dict[str, Any]]:
        return self.query(ACTS_SQL, {"since": since, "until": until})

    def naming(self, names: list[str], since: datetime) -> list[dict[str, Any]]:
        """The rows that name one of these acts or runs."""
        return self.query(NAMING_SQL, {"names": names, "since": since}) if names else []

    def named_kinds(self, since: datetime) -> set[str]:
        """The kinds whose every row names the work behind it. Of any other, "no row names this act" proves nothing."""
        return {r["source_kind"] for r in self.query(NAMED_KINDS_SQL, {"since": since})}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


__all__ = ["ChronicleReader", "History", "MAX_ROWS", "WINDOW", "utc_now"]
