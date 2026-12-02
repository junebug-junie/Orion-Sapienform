"""The integration metric's reads, shared by orion-durable-runs ``GET /temporal-self/integration`` and
``scripts/report_integration_coverage.py`` (and the daily roundup, integration patch 4), so the number
has one definition. SQL strings only (psycopg ``%(name)s`` params, bounds ``lo``/``hi``); the arithmetic is
``orion.temporal_self.now.use_rate``.

Spec: docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md, "The integration metric".
"""

from __future__ import annotations

from orion.schemas.temporal_self import SEED_CITE_MARK, sql_not_seed_cite

# A cite code wrote (citing_ref "...|seed:<ref>", reverie #4090) is not a reader's use: the metric, the cites-made
# count and the reads split count the readers' own cites only. Code cites get their own line (VIA_SEED_SQL).
_MODEL_CITE = sql_not_seed_cite("u.citing_ref")

# Experiences recorded in the window (by when they happened), per source kind.
RATE_KINDS_SQL = """
SELECT source_kind, count(*) AS n FROM temporal_self_event
WHERE occurred_at >= %(lo)s AND occurred_at < %(hi)s GROUP BY source_kind
"""
# Valid uses of those experiences made within 24 h of when they could first be read (ended_at, else
# occurred_at; experience_use holds only valid cites).
RATE_USES_SQL = f"""
SELECT DISTINCT u.event_id, e.source_kind, u.citing_organ
FROM experience_use u JOIN temporal_self_event e ON e.event_id = u.event_id
WHERE e.occurred_at >= %(lo)s AND e.occurred_at < %(hi)s AND {_MODEL_CITE}
  AND u.cited_at < COALESCE((e.payload_json->>'ended_at')::timestamptz, e.occurred_at) + interval '24 hours'
"""
# Valid cites each organ made in the window.
RATE_CITES_MADE_SQL = f"""
SELECT u.citing_organ, count(*) AS n FROM experience_use u
WHERE u.cited_at >= %(lo)s AND u.cited_at < %(hi)s AND {_MODEL_CITE} GROUP BY u.citing_organ
"""
# Cites code wrote via a seed ref (reverie, #4090), per citing organ: shown beside the metric, never in it.
VIA_SEED_SQL = f"""
SELECT u.citing_organ, count(*) AS uses,
  count(DISTINCT split_part(u.citing_ref, '{SEED_CITE_MARK}', 1)) AS runs
FROM experience_use u
WHERE u.cited_at >= %(lo)s AND u.cited_at < %(hi)s AND position('{SEED_CITE_MARK}' IN u.citing_ref) > 0
GROUP BY u.citing_organ
"""
# Now reads per reader organ in the window, split three ways (#3498): cited (a valid use), closed with no cite
# ("read the now and cited nothing": the reader's model ran and used none of it), and not closed (the model never
# saw it: a refusal, a timeout, a preempted turn; a reader that does not close; or a turn still running at report
# time). A row with a use counts as cited even if it predates closed_at. Reads stored before closed_at existed
# (deployed 2026-11-24) read as not closed, so the first day's reports overstate that column.
NOW_READS_SQL = f"""
SELECT s.reader_organ, count(*) AS reads,
  count(*) FILTER (WHERE s.closed_at IS NOT NULL
                     AND NOT EXISTS (SELECT 1 FROM experience_use u WHERE u.shown_id = s.shown_id
                                     AND {_MODEL_CITE})) AS reads_no_cite,
  count(*) FILTER (WHERE s.closed_at IS NULL
                     AND NOT EXISTS (SELECT 1 FROM experience_use u WHERE u.shown_id = s.shown_id
                                     AND {_MODEL_CITE})) AS reads_unclosed
FROM experience_shown s WHERE s.shown_at >= %(lo)s AND s.shown_at < %(hi)s GROUP BY s.reader_organ
"""
