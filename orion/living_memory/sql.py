"""Reads behind the after-reply reading. Placeholders are psycopg's (``%(name)s``)."""
from __future__ import annotations

from orion.schemas.said import speaker_is_juniper_sql

# One row per answered chat turn with Juniper that was offered at least one stored memory. A turn can hold more than one
# recall (the pre-turn search, ``dig know``), so a memory shown by ANY of them is offered, and never a decoy.
# ``skip``: output refs not to return. Oldest first.
TURNS_SQL = f"""
WITH turn AS (
  SELECT DISTINCT ON (c.correlation_id) c.correlation_id, c.id AS chat_id, c.session_id, c.prompt, c.response,
         c.created_at AT TIME ZONE 'UTC' AS replied_at
  FROM chat_history_log c
  WHERE c.source = 'hub_orion' AND length(coalesce(c.response, '')) > 0 AND length(coalesce(c.prompt, '')) > 0 AND {speaker_is_juniper_sql("c")}
    AND NOT ('chat_history_log:' || c.id = ANY(%(skip)s))
    AND c.created_at > (%(since)s::timestamptz AT TIME ZONE 'UTC') AND c.created_at <= (%(until)s::timestamptz AT TIME ZONE 'UTC')
  ORDER BY c.correlation_id, c.created_at DESC
), offer AS (
  SELECT r.corr_id,
         jsonb_agg(r.lived_trace->'injected_ids' ORDER BY r.created_at) AS injected,
         jsonb_agg(coalesce(  -- best fit first where recall stored the fit (since build 1), else the order it searched in
           (SELECT jsonb_agg(w.row->'id' ORDER BY w.n) FROM jsonb_array_elements(r.lived_trace->'why'->'rows') WITH ORDINALITY w(row, n)),
           r.lived_trace->'candidate_ids', '[]'::jsonb) ORDER BY r.created_at) AS candidates,
         jsonb_agg(r.id::text ORDER BY r.created_at) AS list_ids,
         bool_or(r.lived_status = 'degraded') AS degraded
  FROM recall_telemetry r JOIN turn t ON t.correlation_id = r.corr_id
  WHERE jsonb_array_length(coalesce(r.lived_trace->'injected_ids', '[]'::jsonb)) > 0
  GROUP BY r.corr_id
), picked AS (
  SELECT turn.*, offer.injected, offer.candidates, offer.list_ids, offer.degraded
  FROM turn JOIN offer ON offer.corr_id = turn.correlation_id ORDER BY turn.replied_at LIMIT %(limit)s
)
SELECT t.*,
       -- What this talk had already shown Orion, this turn's weak hits included: never a decoy.
       (SELECT jsonb_agg(coalesce(s.lived_trace->'injected_ids', '[]'::jsonb) || coalesce(s.lived_trace->'weak_ids', '[]'::jsonb))
          FROM chat_history_log e JOIN recall_telemetry s ON s.corr_id = e.correlation_id
          WHERE (e.session_id = t.session_id OR e.correlation_id = t.correlation_id)
            AND e.created_at <= (t.replied_at AT TIME ZONE 'UTC')) AS seen,
       (SELECT coalesce(jsonb_agg(jsonb_build_array(e.prompt, e.response) ORDER BY e.created_at), '[]'::jsonb) FROM (
          SELECT p.prompt, p.response, p.created_at FROM chat_history_log p
          WHERE p.session_id = t.session_id AND p.source = 'hub_orion' AND {speaker_is_juniper_sql("p")} AND p.correlation_id <> t.correlation_id
            AND p.created_at < (t.replied_at AT TIME ZONE 'UTC')
          ORDER BY p.created_at DESC LIMIT 3) e) AS earlier
FROM picked t ORDER BY t.replied_at
"""

# The marks that count: those of the newest reading that could be read, so a repaired reader's reading replaces the older one,
# without the ones Orion voided (``dig unmark``: the newest void or restore of that reply and memory counts).
# Every query over memory_mark says this (written out there, for the grant scan; a test keeps them equal).
CURRENT_MARK = ("m.reading_id = (SELECT u.reading_id FROM memory_use_reading u WHERE u.outpu"
                "t_ref = m.output_ref AND u.status = 'read' ORDER BY u.read_at DESC LIMIT 1)"
                " AND coalesce((SELECT v.action FROM memory_mark_void v WHERE v.outpu"
                "t_ref = m.output_ref AND v.memory_ref = m.memory_ref ORDER BY v.at DESC, v.event_id DESC LIMIT 1), '') <> 'void'")

# The words of a memory by its ref, whatever its status is now: a memory corrected since was still what the reply saw. Not one Juniper
# took back: its words are gone, and the line that stands there instead is nothing the reply saw and nothing she said.
TEXTS_SQL = """
SELECT 'episode_memory:' || m.memory_id AS ref, m.statement AS text, coalesce(m.occurred_at, m.created_at) AS occurred_at
FROM episode_memory m WHERE 'episode_memory:' || m.memory_id = ANY(%(refs)s) AND m.invalid_reason IS DISTINCT FROM 'forgotten'
UNION ALL
SELECT 'stance:' || c.crystallization_id, c.summary, c.created_at
FROM memory_crystallizations c WHERE 'stance:' || c.crystallization_id = ANY(%(refs)s)
UNION ALL
SELECT 'person_fact:' || f.fact_id, p.display_name || ', ' || replace(f.category, '_', ' ') || ': ' || f.value_text, f.created_at
FROM person_fact f JOIN person p ON p.person_id = f.person_id WHERE 'person_fact:' || f.fact_id = ANY(%(refs)s)
"""


def flat(lists: object) -> list[str]:
    """[[a, b], [b, c]] -> [a, b, c]."""
    out: list[str] = []
    for part in lists or []:  # type: ignore[attr-defined]
        for ref in part or []:
            if str(ref) not in out:
                out.append(str(ref))
    return out
