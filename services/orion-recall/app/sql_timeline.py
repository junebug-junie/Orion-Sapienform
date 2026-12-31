from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

try:
    import psycopg2  # type: ignore
except Exception:  # pragma: no cover - optional at runtime
    psycopg2 = None

try:
    from .settings import settings
except ImportError:  # pragma: no cover - test harness path
    from settings import settings  # type: ignore

try:
    from .chat_source_tagging import SAID_COL, chat_source_tags, render_labeled_chat_text, said_row
except ImportError:  # pragma: no cover - test harness path
    from chat_source_tagging import SAID_COL, chat_source_tags, render_labeled_chat_text, said_row  # type: ignore

logger = logging.getLogger(__name__)


@dataclass
class TimelineItem:
    id: Any
    ts: float
    source: str
    title: Optional[str]
    text: str
    tags: List[str]
    session_id: Optional[str]
    node_id: Optional[str]
    source_ref: Optional[str] = None
    turn_effect_delta: Optional[float] = None


def _parse_spark_meta(raw: Any) -> Dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {}
    return {}


def _extract_turn_effect_delta(meta: Dict[str, Any]) -> Optional[float]:
    if not isinstance(meta, dict):
        return None
    turn_effect = meta.get("turn_effect")
    if not isinstance(turn_effect, dict):
        return None
    turn = turn_effect.get("turn")
    if not isinstance(turn, dict):
        return None
    deltas = []
    for key in ("valence", "energy", "coherence", "novelty"):
        val = turn.get(key)
        if isinstance(val, (int, float)):
            deltas.append(abs(float(val)))
    if not deltas:
        return None
    return max(deltas)


def _connect():
    if psycopg2 is None:
        raise RuntimeError("psycopg2 not available")
    return psycopg2.connect(settings.RECALL_PG_DSN)


def _parse_row(row: Dict[str, Any]) -> TimelineItem:
    tags_raw = row.get("tags")
    tags: List[str] = []
    if isinstance(tags_raw, list):
        tags = [str(t) for t in tags_raw]
    elif tags_raw:
        try:
            parsed = json.loads(tags_raw)
            if isinstance(parsed, list):
                tags = [str(t) for t in parsed]
        except Exception:
            tags = [str(tags_raw)]

    ts_val = row.get("ts")
    try:
        ts = float(ts_val)
    except Exception:
        ts = 0.0
    turn_effect_delta = row.get("turn_effect_delta")
    try:
        turn_effect_delta_val = float(turn_effect_delta) if turn_effect_delta is not None else None
    except Exception:
        turn_effect_delta_val = None

    return TimelineItem(
        id=row.get("id"),
        ts=ts,
        source="sql_timeline",
        title=row.get("title"),
        text=row.get("text") or "",
        tags=tags,
        session_id=row.get("session_id"),
        node_id=row.get("node_id"),
        source_ref=row.get("source_ref"),
        turn_effect_delta=turn_effect_delta_val,
    )


def _epoch(ts_val: Any, default: Optional[float] = None) -> float:
    if ts_val is None:
        return default or datetime.utcnow().timestamp()
    if isinstance(ts_val, datetime):
        return ts_val.timestamp()
    try:
        return datetime.fromisoformat(str(ts_val).replace("Z", "+00:00")).timestamp()
    except Exception:
        return default or datetime.utcnow().timestamp()


def _normalize_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    return " ".join(text.split())


def _is_current_turn_echo(text: Any, active_turn_text: Optional[str]) -> bool:
    active = _normalize_text(active_turn_text)
    if not active:
        return False
    candidate = _normalize_text(text)
    if not candidate:
        return False
    return active in candidate


def _filter_excluded_rows(
    rows: List[Dict[str, Any]],
    *,
    exclude_ids: Optional[List[str]],
    exclude_text: Optional[str],
) -> List[Dict[str, Any]]:
    excluded = {str(v).strip() for v in (exclude_ids or []) if str(v).strip()}
    if not excluded and not exclude_text:
        return rows
    filtered: List[Dict[str, Any]] = []
    suppressed = 0
    for row in rows:
        row_id = str(row.get("id") or "").strip()
        if row_id and row_id in excluded:
            suppressed += 1
            continue
        if _is_current_turn_echo(row.get("text"), exclude_text):
            suppressed += 1
            continue
        filtered.append(row)
    if suppressed:
        logger.info("sql_timeline self-hit suppression suppressed=%s", suppressed)
    return filtered


def _split_table_name(table: str) -> tuple[str, str]:
    if "." in table:
        schema, name = table.split(".", 1)
        return schema.strip('"'), name.strip('"')
    return "public", table.strip('"')


def _table_has_column(cur, table: str, column: str) -> bool:
    schema, name = _split_table_name(table)
    cur.execute(
        """
        SELECT 1
        FROM information_schema.columns
        WHERE table_schema = %s
          AND table_name = %s
          AND column_name = %s
        LIMIT 1
        """,
        (schema, name, column),
    )
    return cur.fetchone() is not None


def _pick_session_col(cur, table: str) -> Optional[str]:
    for column in ("session_id", "correlation_id", "trace_id"):
        if _table_has_column(cur, table, column):
            return column
    return None


def _pick_id_col(cur, table: str) -> Optional[str]:
    for column in ("correlation_id", "id"):
        if _table_has_column(cur, table, column):
            return column
    return None


def _pick_spark_meta_col(cur, table: str) -> Optional[str]:
    for column in ("spark_meta", "spark_meta_rich", "metadata"):
        if _table_has_column(cur, table, column):
            return column
    return None


def _pick_client_meta_col(cur, table: str) -> Optional[str]:
    """chat_history_log's client_meta jsonb column carries
    external_room.platform/external_participant.participant_name, used to
    tell ai-town-sourced rows apart from real Juniper/hub conversation (see
    chat_source_tagging.py). Dynamically detected, not assumed, since this
    branch can in principle run against any table equal to
    RECALL_SQL_CHAT_TABLE, which an operator could point elsewhere."""
    if _table_has_column(cur, table, "client_meta"):
        return "client_meta"
    return None


def _memory_filter_clause(cur, table: str) -> str:
    clauses: List[str] = []
    if settings.RECALL_EXCLUDE_REJECTED and _table_has_column(cur, table, "memory_status"):
        clauses.append("(memory_status IS NULL OR memory_status <> 'rejected')")
    if settings.RECALL_DURABLE_ONLY and _table_has_column(cur, table, "memory_tier"):
        clauses.append("memory_tier = 'durable'")
    if not clauses:
        return ""
    return " AND " + " AND ".join(clauses)


def _should_filter_juniper() -> bool:
    if settings.RECALL_SQL_TIMELINE_REQUIRE_JUNIPER_OBSERVER is None:
        return settings.RECALL_SQL_TIMELINE_TABLE == "collapse_mirror"
    return bool(settings.RECALL_SQL_TIMELINE_REQUIRE_JUNIPER_OBSERVER)


def _juniper_filter_clause() -> str:
    observer_col = settings.RECALL_SQL_TIMELINE_SESSION_COL
    return (
        f"(lower({observer_col}) LIKE 'junip%' "
        f"OR lower({observer_col}) IN ('juniper','june','juniperk','juniperr','juniperfeld'))"
    )


async def fetch_recent_fragments(
    session_id: Optional[str],
    node_id: Optional[str],
    since_minutes: int,
    limit: int,
    *,
    exclude_ids: Optional[List[str]] = None,
    exclude_text: Optional[str] = None,
) -> List[TimelineItem]:
    """
    Fetch recent fragments from the configured SQL timeline source.
    By default this reads chat_history_log (prompt + response). If RECALL_SQL_TIMELINE_TABLE
    is overridden (e.g. collapse_mirror), the legacy timeline columns are used instead.
    """
    def _query() -> List[TimelineItem]:
        conn = _connect()
        try:
            cur = conn.cursor()
            timeline_table = settings.RECALL_SQL_TIMELINE_TABLE
            if timeline_table == settings.RECALL_SQL_CHAT_TABLE:
                logger.debug("sql_timeline: using chat-based timeline source")
                prompt_col = settings.RECALL_SQL_CHAT_TEXT_COL
                response_col = settings.RECALL_SQL_CHAT_RESPONSE_COL
                ts_col = settings.RECALL_SQL_CHAT_CREATED_AT_COL
                id_col = _pick_id_col(cur, timeline_table)
                session_col = _pick_session_col(cur, timeline_table)
                spark_meta_col = _pick_spark_meta_col(cur, timeline_table)
                client_meta_col = _pick_client_meta_col(cur, timeline_table)
                memory_clause = _memory_filter_clause(cur, timeline_table)
                select_row_id = f"{id_col} AS row_id," if id_col else ""
                select_sid = f"{session_col} AS sid," if session_col else ""
                select_spark_meta = f"{spark_meta_col} AS spark_meta," if spark_meta_col else ""
                select_client_meta = f"{client_meta_col} AS client_meta," if client_meta_col else ""
                # AI Town chat-history table split (docs/superpowers/specs/
                # 2026-08-19-aitown-table-split-phase2-recall-migration-design.md):
                # aitown_chat_history_log is column-for-column identical to
                # chat_history_log (gated by a schema-parity test in
                # orion-sql-writer), so the same picked column names apply to
                # both -- no separate introspection pass needed. This is a
                # recency scan, not an id-batch lookup (contrast sql_chat.py's
                # fetch_chat_turn_timestamps/fetch_chat_turns_by_id, which
                # query the two tables separately and merge in Python instead
                # of UNION ALL, specifically to avoid this exact risk) -- kept
                # as UNION ALL here, matching this file's own accepted
                # shape-2/3 tradeoff: while orion-sql-writer's Phase 1
                # dual-write (additive, both tables) is the live write path,
                # a turn present in both tables could occupy two of this
                # query's result slots instead of one. Accepted as a bounded,
                # self-resolving cosmetic risk (a duplicate fragment, not
                # data loss), not eliminated. source_ref is a
                # per-branch literal, not the shared `timeline_table`
                # variable, so each row's real physical origin survives the
                # union instead of every row claiming the primary table.
                aitown_table = settings.RECALL_SQL_AITOWN_CHAT_TABLE
                aitown_memory_clause = _memory_filter_clause(cur, aitown_table)
                params: List[Any] = [since_minutes, since_minutes, limit]
                cur.execute(
                    f"""
                    SELECT
                        {select_row_id}
                        {select_sid}
                        {select_spark_meta}
                        {select_client_meta}
                        {prompt_col} AS prompt,
                        {response_col} AS response,
                        {SAID_COL},
                        {ts_col} AS created_at,
                        '{timeline_table}' AS source_ref
                    FROM {timeline_table} AS t
                    WHERE {ts_col} >= NOW() - INTERVAL '%s minutes'
                      {memory_clause}
                    UNION ALL
                    SELECT
                        {select_row_id}
                        {select_sid}
                        {select_spark_meta}
                        {select_client_meta}
                        {prompt_col} AS prompt,
                        {response_col} AS response,
                        {SAID_COL},
                        {ts_col} AS created_at,
                        '{aitown_table}' AS source_ref
                    FROM {aitown_table} AS t
                    WHERE {ts_col} >= NOW() - INTERVAL '%s minutes'
                      {aitown_memory_clause}
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    params,
                )
                cols = [desc[0] for desc in cur.description]
                rows = [dict(zip(cols, r)) for r in cur.fetchall()]
                formatted: List[TimelineItem] = []
                for row in rows:
                    prompt = (row.get("prompt") or "").strip()
                    response = (row.get("response") or "").strip()
                    prompt, client_meta = said_row(prompt, row.get("client_meta"), row.get("said"))
                    text = render_labeled_chat_text(prompt, response, client_meta)
                    created_at = row.get("created_at")
                    sid = row.get("sid")
                    row_id = row.get("row_id")
                    spark_meta = _parse_spark_meta(row.get("spark_meta"))
                    turn_effect_delta = _extract_turn_effect_delta(spark_meta)
                    tags = chat_source_tags(client_meta, ["chat_timeline"])
                    if sid is not None and str(sid) != "":
                        tags.append("sid_present:true")
                        if session_col:
                            tags.append(f"session_col:{session_col}")
                    row_data = {
                        "id": str(row_id or f"chat_{int(_epoch(created_at))}"),
                        "ts": _epoch(created_at),
                        "text": text,
                        "session_id": str(sid) if sid is not None else None,
                        "node_id": None,
                        "tags": tags,
                        "source_ref": row.get("source_ref") or timeline_table,
                        "turn_effect_delta": turn_effect_delta,
                    }
                    formatted.append(_parse_row(row_data))
                filtered = _filter_excluded_rows(
                    [item.__dict__ for item in formatted],
                    exclude_ids=exclude_ids,
                    exclude_text=exclude_text,
                )
                return [TimelineItem(**row) for row in filtered]

            logger.debug("sql_timeline: using generic timeline source=%s", timeline_table)
            juniper_clause = ""
            if _should_filter_juniper() and timeline_table == "collapse_mirror":
                juniper_clause = f" AND {_juniper_filter_clause()}"
            memory_clause = _memory_filter_clause(cur, timeline_table)
            cur.execute(
                f"""
                SELECT id,
                       {settings.RECALL_SQL_TIMELINE_TS_COL} AS ts,
                       {settings.RECALL_SQL_TIMELINE_TEXT_COL} AS text,
                       {settings.RECALL_SQL_TIMELINE_SESSION_COL} AS session_id,
                       {settings.RECALL_SQL_TIMELINE_NODE_COL} AS node_id,
                       {settings.RECALL_SQL_TIMELINE_TAGS_COL} AS tags
                FROM {timeline_table}
                WHERE {settings.RECALL_SQL_TIMELINE_TS_COL} >= NOW() - INTERVAL '%s minutes'
                  {juniper_clause}
                  {memory_clause}
                ORDER BY {settings.RECALL_SQL_TIMELINE_TS_COL} DESC
                LIMIT %s
                """,
                (since_minutes, limit),
            )
            cols = [desc[0] for desc in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
            for r in rows:
                r["source_ref"] = timeline_table
            parsed = [_parse_row(r) for r in rows]
            filtered = _filter_excluded_rows(
                [item.__dict__ for item in parsed],
                exclude_ids=exclude_ids,
                exclude_text=exclude_text,
            )
            return [TimelineItem(**row) for row in filtered]
        finally:
            conn.close()

    return await asyncio.to_thread(_query)


async def fetch_related_by_entities(
    entities: List[str],
    since_hours: int,
    limit: int,
    *,
    session_id: Optional[str] = None,
    exclude_ids: Optional[List[str]] = None,
    exclude_text: Optional[str] = None,
) -> List[TimelineItem]:
    """
    Fetch fragments mentioning any of the provided entities.
    Defaults to searching recent chat prompt/response history unless the timeline
    table is explicitly set to a legacy source like collapse_mirror.
    """
    if not entities:
        return []

    def _query() -> List[TimelineItem]:
        conn = _connect()
        try:
            cur = conn.cursor()
            timeline_table = settings.RECALL_SQL_TIMELINE_TABLE
            if timeline_table == settings.RECALL_SQL_CHAT_TABLE:
                logger.debug("sql_timeline: using chat-based entity search")
                prompt_col = settings.RECALL_SQL_CHAT_TEXT_COL
                response_col = settings.RECALL_SQL_CHAT_RESPONSE_COL
                ts_col = settings.RECALL_SQL_CHAT_CREATED_AT_COL
                patterns = [f"%{e}%" for e in entities]
                id_col = _pick_id_col(cur, timeline_table)
                session_col = _pick_session_col(cur, timeline_table)
                client_meta_col = _pick_client_meta_col(cur, timeline_table)
                memory_clause = _memory_filter_clause(cur, timeline_table)
                select_row_id = f"{id_col} AS row_id," if id_col else ""
                select_sid = f"{session_col} AS sid," if session_col else ""
                select_client_meta = f"{client_meta_col} AS client_meta," if client_meta_col else ""
                # AI Town chat-history table split -- see fetch_recent_fragments
                # above for the full rationale (identical schema, accepted
                # duplicate-row tradeoff while dual-write is live, per-branch
                # source_ref literal).
                aitown_table = settings.RECALL_SQL_AITOWN_CHAT_TABLE
                aitown_memory_clause = _memory_filter_clause(cur, aitown_table)
                # Both UNION ALL branches share an identical WHERE shape, so
                # the same param triple is repeated once per branch rather
                # than hand-written twice (code review 2026-08-19).
                branch_params = [since_hours, patterns, patterns]
                params: List[Any] = branch_params + branch_params + [limit]
                cur.execute(
                    f"""
                    SELECT
                        {select_row_id}
                        {select_sid}
                        {select_client_meta}
                        {prompt_col} AS prompt,
                        {response_col} AS response,
                        {SAID_COL},
                        {ts_col} AS created_at,
                        '{timeline_table}' AS source_ref
                    FROM {timeline_table} AS t
                    WHERE {ts_col} >= NOW() - INTERVAL '%s hours'
                      AND (
                        {prompt_col} ILIKE ANY (%s)
                        OR {response_col} ILIKE ANY (%s)
                      )
                      {memory_clause}
                    UNION ALL
                    SELECT
                        {select_row_id}
                        {select_sid}
                        {select_client_meta}
                        {prompt_col} AS prompt,
                        {response_col} AS response,
                        {SAID_COL},
                        {ts_col} AS created_at,
                        '{aitown_table}' AS source_ref
                    FROM {aitown_table} AS t
                    WHERE {ts_col} >= NOW() - INTERVAL '%s hours'
                      AND (
                        {prompt_col} ILIKE ANY (%s)
                        OR {response_col} ILIKE ANY (%s)
                      )
                      {aitown_memory_clause}
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    params,
                )
                cols = [desc[0] for desc in cur.description]
                rows = [dict(zip(cols, r)) for r in cur.fetchall()]
                formatted: List[TimelineItem] = []
                for row in rows:
                    prompt = (row.get("prompt") or "").strip()
                    response = (row.get("response") or "").strip()
                    prompt, client_meta = said_row(prompt, row.get("client_meta"), row.get("said"))
                    text = render_labeled_chat_text(prompt, response, client_meta)
                    created_at = row.get("created_at")
                    sid = row.get("sid")
                    row_id = row.get("row_id")
                    tags = chat_source_tags(client_meta, ["chat_timeline"])
                    if sid is not None and str(sid) != "":
                        tags.append("sid_present:true")
                        if session_col:
                            tags.append(f"session_col:{session_col}")
                    row_data = {
                        "id": str(row_id or f"chat_{int(_epoch(created_at))}"),
                        "ts": _epoch(created_at),
                        "text": text,
                        "session_id": str(sid) if sid is not None else None,
                        "node_id": None,
                        "tags": tags,
                        "source_ref": row.get("source_ref") or timeline_table,
                    }
                    formatted.append(_parse_row(row_data))
                filtered = _filter_excluded_rows(
                    [item.__dict__ for item in formatted],
                    exclude_ids=exclude_ids,
                    exclude_text=exclude_text,
                )
                return [TimelineItem(**row) for row in filtered]

            logger.debug("sql_timeline: using generic entity search source=%s", timeline_table)
            placeholders = ", ".join(["%s"] * len(entities))
            juniper_clause = ""
            if _should_filter_juniper() and timeline_table == "collapse_mirror":
                juniper_clause = f" AND {_juniper_filter_clause()}"
            memory_clause = _memory_filter_clause(cur, timeline_table)
            cur.execute(
                f"""
                SELECT id,
                       {settings.RECALL_SQL_TIMELINE_TS_COL} AS ts,
                       {settings.RECALL_SQL_TIMELINE_TEXT_COL} AS text,
                       {settings.RECALL_SQL_TIMELINE_SESSION_COL} AS session_id,
                       {settings.RECALL_SQL_TIMELINE_NODE_COL} AS node_id,
                       {settings.RECALL_SQL_TIMELINE_TAGS_COL} AS tags
                FROM {timeline_table}
                WHERE {settings.RECALL_SQL_TIMELINE_TS_COL} >= NOW() - INTERVAL '%s hours'
                  AND ({settings.RECALL_SQL_TIMELINE_TEXT_COL} ILIKE ANY (ARRAY[{placeholders}]))
                  {juniper_clause}
                  {memory_clause}
                ORDER BY {settings.RECALL_SQL_TIMELINE_TS_COL} DESC
                LIMIT %s
                """,
                (since_hours, *[f"%{e}%" for e in entities], limit),
            )
            cols = [desc[0] for desc in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
            for r in rows:
                r["source_ref"] = timeline_table
            parsed = [_parse_row(r) for r in rows]
            filtered = _filter_excluded_rows(
                [item.__dict__ for item in parsed],
                exclude_ids=exclude_ids,
                exclude_text=exclude_text,
            )
            return [TimelineItem(**row) for row in filtered]
        finally:
            conn.close()

    return await asyncio.to_thread(_query)


async def fetch_exact_fragments(
    tokens: List[str],
    session_id: Optional[str],
    node_id: Optional[str],
    limit: int,
    *,
    since_minutes: Optional[int] = None,
    exclude_ids: Optional[List[str]] = None,
    exclude_text: Optional[str] = None,
) -> List[TimelineItem]:
    if not tokens:
        return []

    def _query() -> List[TimelineItem]:
        timeline_table = settings.RECALL_SQL_TIMELINE_TABLE
        if not timeline_table:
            return []
        conn = _connect()
        try:
            with conn.cursor() as cur:
                if timeline_table == settings.RECALL_SQL_CHAT_TABLE:
                    id_col = _pick_id_col(cur, timeline_table)
                    session_col = _pick_session_col(cur, timeline_table)
                    client_meta_col = _pick_client_meta_col(cur, timeline_table)
                    prompt_col = settings.RECALL_SQL_CHAT_TEXT_COL
                    response_col = settings.RECALL_SQL_CHAT_RESPONSE_COL
                    ts_col = settings.RECALL_SQL_CHAT_CREATED_AT_COL
                    memory_clause = _memory_filter_clause(cur, timeline_table)
                    select_row_id = f"{id_col} AS row_id," if id_col else ""
                    select_sid = f"{session_col} AS sid," if session_col else ""
                    select_client_meta = f"{client_meta_col} AS client_meta," if client_meta_col else ""
                    # AI Town chat-history table split -- see fetch_recent_
                    # fragments above for the full rationale. Each branch
                    # repeats the identical filter_clause/time_clause params
                    # (%s placeholders are positional, not named, so the
                    # second branch's params must be duplicated in the same
                    # order) -- limit appears once at the very end since it
                    # applies to the UNION ALL result, not per-branch.
                    aitown_table = settings.RECALL_SQL_AITOWN_CHAT_TABLE
                    aitown_memory_clause = _memory_filter_clause(cur, aitown_table)
                    params = []
                    term_filters = []
                    for token in tokens:
                        term_filters.append(f"{prompt_col} ILIKE %s")
                        params.append(f"%{token}%")
                        term_filters.append(f"{response_col} ILIKE %s")
                        params.append(f"%{token}%")
                    filter_clause = " OR ".join(term_filters) if term_filters else "TRUE"
                    time_clause = ""
                    if since_minutes is not None and int(since_minutes) > 0:
                        time_clause = f"AND {ts_col} >= NOW() - INTERVAL '%s minutes'"
                        params.append(int(since_minutes))
                    # Second branch: same filter_clause -> same token params
                    # in the same order (code review 2026-08-19: this used
                    # to be a second hand-written loop recomputing byte-
                    # identical values instead of reusing the already-built
                    # list). time_clause is identical too, so its one
                    # trailing param (if present) is already included in
                    # this copy.
                    params.extend(params)
                    params.append(limit)
                    cur.execute(
                        f"""
                        SELECT
                            {select_row_id}
                            {select_sid}
                            {select_client_meta}
                            {prompt_col} AS prompt,
                            {response_col} AS response,
                            {SAID_COL},
                            {ts_col} AS created_at,
                            '{timeline_table}' AS source_ref
                        FROM {timeline_table} AS t
                        WHERE ({filter_clause})
                          {time_clause}
                          {memory_clause}
                        UNION ALL
                        SELECT
                            {select_row_id}
                            {select_sid}
                            {select_client_meta}
                            {prompt_col} AS prompt,
                            {response_col} AS response,
                            {SAID_COL},
                            {ts_col} AS created_at,
                            '{aitown_table}' AS source_ref
                        FROM {aitown_table} AS t
                        WHERE ({filter_clause})
                          {time_clause}
                          {aitown_memory_clause}
                        ORDER BY created_at DESC
                        LIMIT %s
                        """,
                        params,
                    )
                    cols = [desc[0] for desc in cur.description]
                    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
                    formatted: List[TimelineItem] = []
                    for row in rows:
                        prompt = (row.get("prompt") or "").strip()
                        response = (row.get("response") or "").strip()
                        prompt, client_meta = said_row(prompt, row.get("client_meta"), row.get("said"))
                        text = render_labeled_chat_text(prompt, response, client_meta)
                        created_at = row.get("created_at")
                        sid = row.get("sid")
                        row_id = row.get("row_id")
                        tags = chat_source_tags(client_meta, ["chat_timeline"])
                        if sid is not None and str(sid) != "":
                            tags.append("sid_present:true")
                            if session_col:
                                tags.append(f"session_col:{session_col}")
                        row_data = {
                            "id": str(row_id or f"chat_{int(_epoch(created_at))}"),
                            "ts": _epoch(created_at),
                            "text": text,
                            "session_id": str(sid) if sid is not None else None,
                            "node_id": None,
                            "tags": tags,
                            "source_ref": row.get("source_ref") or timeline_table,
                        }
                        formatted.append(_parse_row(row_data))
                    filtered = _filter_excluded_rows(
                        [item.__dict__ for item in formatted],
                        exclude_ids=exclude_ids,
                        exclude_text=exclude_text,
                    )
                    return [TimelineItem(**row) for row in filtered]

                logger.debug("sql_timeline: using generic exact-match source=%s", timeline_table)
                term_filters = []
                params = []
                for token in tokens:
                    term_filters.append(f"{settings.RECALL_SQL_TIMELINE_TEXT_COL} ILIKE %s")
                    params.append(f"%{token}%")
                filter_clause = " OR ".join(term_filters) if term_filters else "TRUE"
                node_clause = ""
                memory_clause = _memory_filter_clause(cur, timeline_table)
                if node_id and settings.RECALL_SQL_TIMELINE_NODE_COL:
                    node_clause = f"AND {settings.RECALL_SQL_TIMELINE_NODE_COL} = %s"
                    params.append(node_id)
                time_clause = ""
                if since_minutes is not None and int(since_minutes) > 0:
                    time_clause = (
                        f"AND {settings.RECALL_SQL_TIMELINE_TS_COL} >= NOW() - INTERVAL '%s minutes'"
                    )
                    params.append(int(since_minutes))
                params.append(limit)
                cur.execute(
                    f"""
                    SELECT id,
                           {settings.RECALL_SQL_TIMELINE_TS_COL} AS ts,
                           {settings.RECALL_SQL_TIMELINE_TEXT_COL} AS text,
                           {settings.RECALL_SQL_TIMELINE_SESSION_COL} AS session_id,
                           {settings.RECALL_SQL_TIMELINE_NODE_COL} AS node_id,
                           {settings.RECALL_SQL_TIMELINE_TAGS_COL} AS tags
                    FROM {timeline_table}
                    WHERE ({filter_clause})
                      {node_clause}
                      {time_clause}
                      {memory_clause}
                    ORDER BY {settings.RECALL_SQL_TIMELINE_TS_COL} DESC
                    LIMIT %s
                    """,
                    params,
                )
                cols = [desc[0] for desc in cur.description]
                rows = [dict(zip(cols, r)) for r in cur.fetchall()]
                for r in rows:
                    r["source_ref"] = timeline_table
                parsed = [_parse_row(r) for r in rows]
                filtered = _filter_excluded_rows(
                    [item.__dict__ for item in parsed],
                    exclude_ids=exclude_ids,
                    exclude_text=exclude_text,
                )
                return [TimelineItem(**row) for row in filtered]
        finally:
            conn.close()

    return await asyncio.to_thread(_query)
