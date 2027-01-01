"""Read the rows the reducer already has. One missing rail is a note, not a guess.

The rollup is required. The other rails are required when their table is there.
A missing table is a read failure on the window, and that rail contributes nothing.
Calls and GPU holds are loaded from six hours before the span, the same lookback
as thought paths, so a path that started before the hour can still be joined.
A call an operator eval made inside its own hold is not loaded: it carries the
hold's name (PR #6129), and the hold's seconds already cover it.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from orion.gpu_pool.priority_ceiling import not_a_hold_child_sql


def load_span(uri: str, start: datetime, end: datetime) -> dict:
    import psycopg2
    import psycopg2.extras

    conn = psycopg2.connect(uri)
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute("SET statement_timeout = 60000")
        bundle = {
            "rollups": _rows(cur, """
                SELECT bucket_start, hops, publishes, partial
                FROM bus_traffic_rollup_5m
                WHERE bucket_start >= %s AND bucket_start < %s
                ORDER BY bucket_start
            """, start, end),
            "calls": _rows(cur, """
                SELECT call_id, recorded_at, holder, model, correlation_id,
                       prompt_tokens, completion_tokens, duration_ms
                FROM llm_call_usage
                WHERE recorded_at >= %s AND recorded_at < %s
            """, start - timedelta(hours=6), end),
            "gpu_events": _rows(cur, """
                SELECT event_id, generated_at, event, holder, role, work_class,
                       held_ms, turn_correlation_id, lease_id
                FROM gpu_pool_events
                WHERE generated_at >= %s AND generated_at < %s
                  AND (holder NOT LIKE 'operator:%%' OR """ + not_a_hold_child_sql() + """)
            """, start - timedelta(hours=6), end),
            "shown": _optional(cur, """
                SELECT reader_organ, shown_at FROM experience_shown
                WHERE shown_at >= %s AND shown_at < %s
            """, start, end),
            "cites": _optional(cur, """
                SELECT u.citing_organ, u.cited_at, u.event_id,
                       e.source_kind, e.occurred_at, e.correlation_id
                FROM experience_use u
                LEFT JOIN temporal_self_event e ON e.event_id = u.event_id
                WHERE u.cited_at >= %s AND u.cited_at < %s
            """, start, end),
            "notifies": _optional(cur, """
                SELECT source_service, created_at FROM notify_requests
                WHERE created_at >= %s AND created_at < %s
            """, start, end),
            "mind_runs": _optional(cur, """
                SELECT created_at_utc FROM mind_runs
                WHERE created_at_utc >= %s AND created_at_utc < %s
            """, start, end),
            "durable": _optional(cur, """
                SELECT run_id, workflow, generated_at FROM substrate_durable_run_state
                WHERE generated_at >= %s AND generated_at < %s
            """, start, end),
            "tracts": _optional(cur, """
                SELECT correlation_id, segment_started_at, ended_at, steps,
                       organ_count, enriched_at
                FROM bus_tract
                WHERE segment_started_at >= %s AND segment_started_at < %s
            """, start - timedelta(hours=6), end),
        }
        bundle["failures"] = [
            name for name in ("shown", "cites", "notifies", "mind_runs", "durable", "tracts")
            if bundle[name] is None
        ]
        for name in bundle["failures"]:
            bundle[name] = []
        return bundle
    finally:
        conn.close()


def previous_for_match(partial: bool | None, concepts: list, edges):
    """A partial window is an undercount. It is not the next window's parent.

    None for the edges means turnover is unknown. An empty edge set means the
    window was stored and had no hops.
    """
    if partial:
        return [], None
    return concepts, edges


def load_previous(uri: str, grain: str, window_start: datetime) -> tuple[list[dict], set[tuple[str, str]] | None]:
    """Concepts and hop edges for the previous window.

    None for the edges means the table is not there yet, so turnover is unknown.
    An empty set means the window was stored and had no hops.
    """
    import psycopg2
    import psycopg2.extras

    conn = psycopg2.connect(uri)
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute("SET statement_timeout = 15000")
        try:
            cur.execute(
                """
                SELECT partial FROM mind_atlas_window
                WHERE grain = %s AND window_start = %s
                """,
                (grain, window_start),
            )
            window = cur.fetchone()
            if window and window["partial"]:
                return [], None
            cur.execute(
                """
                SELECT concept_id, level, members, mass, event
                FROM mind_atlas_concept
                WHERE grain = %s AND window_start = %s
                """,
                (grain, window_start),
            )
            concepts = [dict(row) for row in cur.fetchall()]
            cur.execute(
                """
                SELECT src, dst FROM mind_atlas_contact
                WHERE grain = %s AND bucket_start = %s AND rail = 'bus_hop'
                """,
                (grain, window_start),
            )
            edges = {tuple(sorted((row["src"], row["dst"]))) for row in cur.fetchall()}
        except Exception as exc:
            if "does not exist" in str(exc):
                conn.rollback()
                return [], None
            raise
        return previous_for_match(False, concepts, edges)
    finally:
        conn.close()


def _rows(cur, sql: str, start: datetime, end: datetime) -> list[dict]:
    cur.execute(sql, (start, end))
    return [dict(row) for row in cur.fetchall()]


def _optional(cur, sql: str, start: datetime, end: datetime):
    try:
        return _rows(cur, sql, start, end)
    except Exception as exc:
        if "does not exist" in str(exc):
            cur.connection.rollback()
            return None
        raise
