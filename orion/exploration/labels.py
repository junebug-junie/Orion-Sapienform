"""The words a stored ref has: read by Prime's processes section (orion-mind) and by an explorer's model pick (orion-explorer)."""

from __future__ import annotations

# A ref that comes back opened now. Its words can be empty: a chat turn's are not copied into the chronicle. Most memories are not in the
# chronicle either, so their own statement is read, and it wins. One that Orion no longer holds says so first, where no cut reaches it.
LABELS_SQL = """
SELECT DISTINCT ON (ref) ref, kind, label FROM (
SELECT event_id AS ref, source_kind AS kind, label, 1 AS rank FROM temporal_self_event WHERE event_id = ANY(%(refs)s)
UNION ALL
SELECT 'referent:' || node_id, 'thing', min(referent_key), 0 FROM episode_memory_referent
WHERE 'referent:' || node_id = ANY(%(refs)s) GROUP BY 1
UNION ALL
SELECT 'memory_episode:' || memory_id, 'memory', CASE status WHEN 'active' THEN '' WHEN 'superseded' THEN '(replaced) ' ELSE '(' || status || ') ' END || statement, 0
FROM episode_memory WHERE 'memory_episode:' || memory_id = ANY(%(refs)s)
) w ORDER BY ref, rank
"""

__all__ = ["LABELS_SQL"]
