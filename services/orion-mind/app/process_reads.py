"""The reads behind Prime's section WHAT YOUR PROCESSES ARE DOING (orion/prime/processes.py), once for each thought.

Two kinds: HTTP to the services that own the numbers, and read-only SQL with the login of the attention line (PRIME_ATTENTION_SCHEMA_PG_DSN).
Each read stands alone: one that fails leaves its own part unread with the reason, and never fails the thought.

``exploration_work.mode`` is hidden from Orion while the comparison of modes runs. No query here selects it.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable, Iterable, Optional

from orion.prime.processes import WARM_SHOWN, WINDOW_HOURS, ProcessInputs, refs_to_open

CONNECT_TIMEOUT_SEC = 3
STATEMENT_TIMEOUT_MS = 2000
WARM_ASKED = 2 * WARM_SHOWN     # some of them may not open

# What an explorer is doing, has in line, or finished since the last thought.
LOOKS_SQL = """
SELECT work_id, domain, start_ref, state, reason, CASE WHEN jsonb_typeof(steps_json) = 'array' THEN jsonb_array_length(steps_json) ELSE 0 END AS steps,
       (limits_json->>'steps')::int AS steps_max,
       CASE WHEN jsonb_typeof(result_json->'findings') = 'array' THEN jsonb_array_length(result_json->'findings') END AS found
FROM exploration_work
WHERE state IN ('requested', 'admitted', 'running') OR finished_at > %(since)s
ORDER BY coalesce(finished_at, requested_at) DESC
"""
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
# One row a series seen in 7 days. ``rows`` 0: nothing came in the window, so it is missing, not calm.
BODY_SQL = f"""
SELECT payload_json->>'series_id' AS series_id, count(*) FILTER (WHERE occurred_at > %(now)s - interval '{WINDOW_HOURS} hours') AS rows,
       max(surprise_nats) FILTER (WHERE occurred_at > %(now)s - interval '{WINDOW_HOURS} hours') AS nats
FROM temporal_self_event
WHERE source_kind = 'prediction_surprise' AND occurred_at > %(now)s - interval '7 days' AND occurred_at <= %(now)s AND payload_json->>'series_id' IS NOT NULL
GROUP BY 1 ORDER BY 1
"""


def rows(dsn: str, sql: str, args: dict[str, Any]) -> list[dict[str, Any]]:
    """One read-only query. Raises on any failure."""
    import psycopg2
    import psycopg2.extras

    conn = psycopg2.connect(dsn, connect_timeout=CONNECT_TIMEOUT_SEC, options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS}")
    try:
        conn.set_session(readonly=True, autocommit=True)
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, args)
            return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def _words(row: dict[str, Any]) -> str:
    return str(row["label"] or "").strip() or str(row["kind"]).replace("_", " ")


async def read_processes(inputs: ProcessInputs, *, now: datetime, last_thought_at: Optional[datetime], dsn: str, prediction_url: str,
                         read: Callable[[str], Awaitable[tuple[Optional[dict[str, Any]], Optional[str]]]],
                         query: Callable[[str, str, dict[str, Any]], list[dict[str, Any]]] = rows) -> ProcessInputs:
    """Fill what ``inputs`` does not hold yet. The agenda and the warm refs are the caller's."""
    async def sql(text: str, args: dict[str, Any]) -> tuple[Optional[list[dict[str, Any]]], Optional[str]]:
        if not dsn.strip():
            return None, "there is no database address"
        try:
            return await asyncio.to_thread(query, dsn, text, args), None
        except Exception as exc:  # noqa: BLE001 -- this part says it could not be read
            return None, f"{type(exc).__name__}: {' '.join(str(exc).split())[:100]}"

    async def scouts(path: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return await read(f"{prediction_url.rstrip('/')}{path}") if prediction_url.strip() else (None, "there is no address for the sentinels")

    looks, body, census, regions = await asyncio.gather(
        sql(LOOKS_SQL, {"since": last_thought_at or now - timedelta(hours=24)}), sql(BODY_SQL, {"now": now}),
        scouts(f"/scouts/census?hours={WINDOW_HOURS}"), scouts("/scouts/regions"))
    (inputs.looks, inputs.looks_error), (inputs.body, inputs.body_error), (inputs.census, inputs.census_error) = looks, body, census
    if isinstance((regions[0] or {}).get("regions"), list):
        inputs.regions = regions[0]["regions"]
        inputs.regions_error = None
    else:
        inputs.regions_error = regions[1] or "no list of regions in the answer"
    inputs.warm = list(inputs.warm[:WARM_ASKED]) if inputs.warm is not None else None
    refs = _unique([*(inputs.warm or []), *(str(r["start_ref"]) for r in inputs.looks or []), *(k.start_ref for k in (inputs.agenda.looks if inputs.agenda else [])),
                    *(refs_to_open(inputs.agenda) if inputs.agenda else [])])
    found, inputs.labels_error = await sql(LABELS_SQL, {"refs": refs}) if refs else ([], None)
    inputs.labels = {r["ref"]: _words(r) for r in found or []}
    inputs.wordless = {r["ref"] for r in found or [] if not str(r["label"] or "").strip()}
    return inputs


def _unique(refs: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(refs))


__all__ = ["BODY_SQL", "LABELS_SQL", "LOOKS_SQL", "read_processes", "rows"]
