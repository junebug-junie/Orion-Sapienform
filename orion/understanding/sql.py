"""The reads behind one Understanding run. Text only: the caller owns the connection (psycopg ``%(name)s`` style).

The benchmark (scripts/analysis/benchmark_understanding_prompt.py) and the durable workflow use the same statements.
All of them are read-only.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

_EVENT_COLUMNS = ("event_id, source_kind, occurred_at, ingested_at, label, verdict, related_refs, payload_json, salience, "
                  "surprise_nats, source_table, source_ref, correlation_id, subject_ref")

# The window is by arrival (ingested_at), so an event that is stored late is still seen once. How old it may be is another
# question, by occurred_at (verify.EVIDENCE_MAX_AGE).
#
# At most this many rows of one kind, the newest to arrive, so a run after a long dark time stays small. NOW_CANDIDATES_SQL
# keeps only a few per kind, and a kind whose newest rows are unreadable would then lose its place. The busiest kind has
# about 560 rows a day (2026-12-23). ``kind_total`` is the count before the cut.
WINDOW_ROWS_PER_KIND = 1000
WINDOW_EVENTS_SQL = f"""
SELECT * FROM (
  SELECT {_EVENT_COLUMNS}, count(*) OVER (PARTITION BY source_kind) AS kind_total,
         row_number() OVER (PARTITION BY source_kind ORDER BY ingested_at DESC, event_id) AS kind_rank
  FROM temporal_self_event
  WHERE ingested_at > %(since)s AND ingested_at <= %(as_of)s AND source_kind = ANY(%(kinds)s)) w
WHERE kind_rank <= {WINDOW_ROWS_PER_KIND}
"""

# Any kind on purpose: the verifier must see that a cited row is of a disallowed kind, not that it is missing.
EVENTS_BY_ID_SQL = f"SELECT {_EVENT_COLUMNS} FROM temporal_self_event WHERE event_id = ANY(%(ids)s)"

# Juniper's own turns that arrived after ``since``. Orion's messages to Juniper are chat_turn events too, with another speaker
# and a blank prompt.
_JUNIPER_TURNS = """
FROM temporal_self_event e JOIN chat_history_log h ON h.id = e.source_ref
WHERE e.source_kind = 'chat_turn' AND e.payload_json->>'speaker' = 'juniper' AND btrim(coalesce(h.prompt, '')) <> ''
  AND e.ingested_at > %(since)s
"""
JUNIPER_TURNS_SQL = f"""
SELECT e.event_id, e.ingested_at {_JUNIPER_TURNS} AND e.ingested_at <= %(until)s
ORDER BY e.ingested_at DESC LIMIT %(n)s
"""
OLDEST_TURN_SQL = f"SELECT min(e.ingested_at) AS at {_JUNIPER_TURNS}"

ARC_SUBJECTS_SQL = "SELECT arc_id, subject_ref FROM temporal_self_arc WHERE arc_id = ANY(%(ids)s)"

# source kind -> (the event column that leads to its body, the statement). Each returns ``ref`` plus the body's columns
# that orion/understanding/evidence.py reads.
BODY_SQL: dict[str, tuple[str, str]] = {
    "chat_turn": ("source_ref", """
SELECT id AS ref, prompt, response, client_meta->'carried' AS carried FROM chat_history_log WHERE id = ANY(%(refs)s)
"""),
    "memory_episode": ("source_ref", """
SELECT memory_id::text AS ref, statement, invalid_at FROM episode_memory WHERE memory_id = ANY(%(uuids)s::uuid[])
"""),
    "curiosity_run": ("source_ref", """
SELECT run_id AS ref, per_prior FROM curiosity_run_outcomes WHERE run_id = ANY(%(refs)s)
"""),
    # A reading event's own source_ref is an act id. Its correlation id names the reading: an older seed is
    # 'reading:<id>', a newer one carries it as request_id. Orion's journal entry hangs on the seed's trace id.
    "reading_turn": ("correlation_id", """
SELECT DISTINCT ON (r.ref) r.ref, j.body
FROM unnest(%(refs)s::text[]) AS r(ref)
JOIN world_pulse_read_seed s ON s.seed_id = 'reading:' || r.ref OR s.request_id::text = r.ref
JOIN journal_entries j ON j.source_ref = 'world_pulse_read:' || s.trace_id
WHERE btrim(coalesce(j.body, '')) <> ''
ORDER BY r.ref, j.created_at DESC
"""),
}

_UUID = re.compile(r"[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def body_params(kind: str, events: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """The parameters of one ``BODY_SQL`` statement. A ref that is no uuid is left out of ``uuids``: it would fail the
    whole read."""
    column = BODY_SQL[kind][0]
    refs = sorted({str(e[column]) for e in events if str(e["source_kind"]) == kind and e.get(column)})
    return {"refs": refs, "uuids": [r for r in refs if _UUID.fullmatch(r)]}


def bodies_by_event(events: Iterable[Mapping[str, Any]],
                    rows: Mapping[str, Iterable[Mapping[str, Any]]]) -> dict[str, Mapping[str, Any]]:
    """event_id -> body row. ``rows``: source kind -> what its statement returned. An event with no body is left out,
    and evidence.py then reads it as unreadable."""
    by_ref = {kind: {str(r["ref"]): r for r in found} for kind, found in rows.items()}
    out: dict[str, Mapping[str, Any]] = {}
    for e in events:
        kind = str(e["source_kind"])
        body = by_ref.get(kind, {}).get(str(e.get(BODY_SQL[kind][0]))) if kind in BODY_SQL else None
        if body is not None:
            out[str(e["event_id"])] = body
    return out
