"""The reads behind one Understanding run. Text only: the caller owns the connection (psycopg ``%(name)s`` style).

The benchmark (scripts/analysis/benchmark_understanding_prompt.py) and the durable workflow use the same statements.
All of them are read-only.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

_EVENT_COLUMNS = ("event_id, source_kind, occurred_at, ingested_at, label, verdict, related_refs, payload_json, salience, "
                  "surprise_nats, source_table, source_ref, correlation_id, subject_ref")

# Every row of the allowed kinds in the window, with no per-kind cut. NOW_CANDIDATES_SQL keeps only a few rows per kind,
# so a kind whose newest rows are unreadable would lose its place to rows that never could be cited.
WINDOW_EVENTS_SQL = f"""
SELECT {_EVENT_COLUMNS} FROM temporal_self_event
WHERE ingested_at > %(since)s AND ingested_at <= %(as_of)s AND source_kind = ANY(%(kinds)s)
"""

# Any kind on purpose: the verifier must see that a cited row is of a disallowed kind, not that it is missing.
EVENTS_BY_ID_SQL = f"SELECT {_EVENT_COLUMNS} FROM temporal_self_event WHERE event_id = ANY(%(ids)s)"

ARC_SUBJECTS_SQL = "SELECT arc_id, subject_ref FROM temporal_self_arc WHERE arc_id = ANY(%(ids)s)"

# source kind -> (the event column that leads to its body, the statement). Each returns ``ref`` plus the body's columns
# that orion/understanding/evidence.py reads.
BODY_SQL: dict[str, tuple[str, str]] = {
    "chat_turn": ("source_ref", """
SELECT id AS ref, prompt, response FROM chat_history_log WHERE id = ANY(%(refs)s)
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
