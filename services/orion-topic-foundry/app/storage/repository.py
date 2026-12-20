from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional
from uuid import UUID, uuid4

from psycopg2.extras import Json, RealDictCursor, execute_values

from app.models import DatasetSpec, ModelCreateRequest, RunRecord, SegmentRecord
from app.storage.ddl import (
    BOUNDARY_CACHE_DDL,
    CONVERSATIONS_DDL,
    CONVERSATION_BLOCKS_DDL,
    CONVERSATION_OVERRIDES_DDL,
    DATASETS_DDL,
    DRIFT_DDL,
    EVENTS_DDL,
    EDGES_DDL,
    ENRICHMENT_CACHE_DDL,
    MODEL_EVENTS_DDL,
    MODELS_DDL,
    RUNS_DDL,
    SEGMENTS_DDL,
)
from app.storage.pg import pg_conn


logger = logging.getLogger("orion-topic-foundry.repository")


# Columns added after their tables shipped. ALTER TABLE ... ADD COLUMN IF NOT EXISTS takes an
# ACCESS EXCLUSIVE lock even when the column is already there, so running them on every start
# queued behind any reader: live 2026-10-31 a 27-minute pg_dump held startup at the first ALTER for
# 11+ minutes (and queued every later reader of topic_foundry_runs behind it). Only missing ones run.
ADDED_COLUMNS = (
    ("topic_foundry_runs", "spec_hash", "VARCHAR"),
    ("topic_foundry_runs", "stage", "VARCHAR"),
    ("topic_foundry_segments", "title", "TEXT"),
    ("topic_foundry_segments", "aspects", "JSONB"),
    ("topic_foundry_segments", "sentiment", "JSONB"),
    ("topic_foundry_segments", "meaning", "JSONB"),
    ("topic_foundry_segments", "enrichment", "JSONB"),
    ("topic_foundry_segments", "enriched_at", "TIMESTAMPTZ"),
    ("topic_foundry_segments", "enrichment_version", "TEXT"),
    ("topic_foundry_segments", "snippet", "TEXT"),
    ("topic_foundry_segments", "chars", "INTEGER"),
    ("topic_foundry_segments", "row_ids_count", "INTEGER"),
    ("topic_foundry_segments", "start_at", "TIMESTAMPTZ"),
    ("topic_foundry_segments", "end_at", "TIMESTAMPTZ"),
    ("topic_foundry_models", "enrichment_spec", "JSONB"),
)


# CREATE INDEX IF NOT EXISTS takes a SHARE lock on the table before it checks the name, which
# queues behind any long write transaction; existing ones are skipped the same way.
INDEXES = (
    ("ix_topic_foundry_runs_spec_hash",
     "CREATE INDEX IF NOT EXISTS ix_topic_foundry_runs_spec_hash ON topic_foundry_runs (spec_hash)"),
    ("ix_topic_foundry_segments_aspects",
     "CREATE INDEX IF NOT EXISTS ix_topic_foundry_segments_aspects ON topic_foundry_segments USING GIN (aspects)"),
    ("ix_topic_foundry_segments_run_id_created_at",
     "CREATE INDEX IF NOT EXISTS ix_topic_foundry_segments_run_id_created_at ON topic_foundry_segments (run_id, created_at)"),
)
# A schema change that does have to run waits at most this long for its lock; startup then fails and
# the container restarts, instead of hanging silently behind a backup (gpu-pool store.py does the same).
SCHEMA_LOCK_TIMEOUT = "10s"


def missing_indexes(cur) -> list[str]:
    cur.execute(
        "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema() AND indexname = ANY(%s)",
        ([name for name, _ in INDEXES],),
    )
    present = {row[0] for row in cur.fetchall()}
    return [sql for name, sql in INDEXES if name not in present]


def missing_columns(cur) -> list[tuple[str, str, str]]:
    cur.execute(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema = current_schema() AND table_name = ANY(%s)",
        (sorted({table for table, _, _ in ADDED_COLUMNS}),),
    )
    present = {(row[0], row[1]) for row in cur.fetchall()}
    return [col for col in ADDED_COLUMNS if (col[0], col[1]) not in present]


_DDL_TABLES = (
    ("topic_foundry_datasets", DATASETS_DDL),
    ("topic_foundry_models", MODELS_DDL),
    ("topic_foundry_runs", RUNS_DDL),
    ("topic_foundry_segments", SEGMENTS_DDL),
    ("topic_foundry_boundary_cache", BOUNDARY_CACHE_DDL),
    ("topic_foundry_model_events", MODEL_EVENTS_DDL),
    ("topic_foundry_drift", DRIFT_DDL),
    ("topic_foundry_events", EVENTS_DDL),
    ("topic_foundry_edges", EDGES_DDL),
    ("topic_foundry_conversations", CONVERSATIONS_DDL),
    ("topic_foundry_conversation_blocks", CONVERSATION_BLOCKS_DDL),
    ("topic_foundry_conversation_overrides", CONVERSATION_OVERRIDES_DDL),
    ("topic_foundry_enrichment_cache", ENRICHMENT_CACHE_DDL),
)


def _missing_tables(cur) -> list[tuple[str, str]]:
    missing: list[tuple[str, str]] = []
    for table, ddl in _DDL_TABLES:
        cur.execute("SELECT to_regclass(%s)", (f"public.{table}",))
        row = cur.fetchone()
        if not row or row[0] is None:
            missing.append((table, ddl))
    return missing


def ensure_tables() -> None:
    with pg_conn() as conn:
        with conn.cursor() as cur:
            # CREATE TABLE IF NOT EXISTS still requires CREATE on schema public even when
            # the table already exists. orion_topic_foundry has no CREATE privilege.
            lock_timeout_set = False
            tables = _missing_tables(cur)
            if tables:
                cur.execute(f"SET LOCAL lock_timeout = '{SCHEMA_LOCK_TIMEOUT}'")
                lock_timeout_set = True
            for _table, ddl in tables:
                cur.execute(ddl)
            columns = missing_columns(cur)
            if columns and not lock_timeout_set:
                cur.execute(f"SET LOCAL lock_timeout = '{SCHEMA_LOCK_TIMEOUT}'")
                lock_timeout_set = True
            for table, column, sql_type in columns:
                logger.info("topic_foundry_schema_add_column table=%s column=%s", table, column)
                cur.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {sql_type}")
            indexes = missing_indexes(cur)
            if indexes and not lock_timeout_set:
                cur.execute(f"SET LOCAL lock_timeout = '{SCHEMA_LOCK_TIMEOUT}'")
                lock_timeout_set = True
            for sql in indexes:
                logger.info("topic_foundry_schema_create_index %s", sql.split(" ON ")[0].rsplit(" ", 1)[-1])
                cur.execute(sql)
            if not tables and not columns and not indexes:
                logger.info("boot_ddl_skipped store=topic_foundry reason=objects_present")


def create_dataset(dataset: DatasetSpec) -> None:
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO topic_foundry_datasets (
                    dataset_id, name, source_table, id_column, time_column, text_columns,
                    where_sql, where_params, timezone, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    str(dataset.dataset_id),
                    dataset.name,
                    dataset.source_table,
                    dataset.id_column,
                    dataset.time_column,
                    Json(dataset.text_columns),
                    dataset.where_sql,
                    Json(dataset.where_params or {}),
                    dataset.timezone,
                    dataset.created_at,
                ),
            )


def fetch_dataset(dataset_id: UUID) -> Optional[DatasetSpec]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM topic_foundry_datasets WHERE dataset_id = %s",
                (str(dataset_id),),
            )
            row = cur.fetchone()
    if not row:
        return None
    return DatasetSpec(
        dataset_id=UUID(row["dataset_id"]),
        name=row["name"],
        source_table=row["source_table"],
        id_column=row["id_column"],
        time_column=row["time_column"],
        text_columns=row["text_columns"],
        where_sql=row.get("where_sql"),
        where_params=row.get("where_params") or None,
        timezone=row["timezone"],
        created_at=row["created_at"],
    )


def list_datasets(*, limit: int = 200) -> List[DatasetSpec]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM topic_foundry_datasets ORDER BY created_at DESC LIMIT %s",
                (limit,),
            )
            rows = cur.fetchall() or []
    return [
        DatasetSpec(
            dataset_id=UUID(row["dataset_id"]),
            name=row["name"],
            source_table=row["source_table"],
            id_column=row["id_column"],
            time_column=row["time_column"],
            text_columns=row["text_columns"],
            where_sql=row.get("where_sql"),
            where_params=row.get("where_params") or None,
            timezone=row["timezone"],
            created_at=row["created_at"],
        )
        for row in rows
    ]


def create_model(model_id: UUID, request: ModelCreateRequest, created_at: datetime) -> None:
    enrichment_spec = request.enrichment_spec.model_dump(mode="json") if request.enrichment_spec else None
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO topic_foundry_models (
                    model_id, name, version, stage, dataset_id, model_spec, windowing_spec, enrichment_spec, metadata, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    str(model_id),
                    request.name,
                    request.version,
                    request.stage,
                    str(request.dataset_id),
                    Json(request.model_spec.model_dump(mode="json")),
                    Json(request.windowing_spec.model_dump(mode="json")),
                    Json(enrichment_spec) if enrichment_spec is not None else None,
                    Json(request.metadata),
                    created_at,
                ),
            )


def fetch_model_versions(name: str) -> List[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT model_id, name, version, stage, created_at
                FROM topic_foundry_models
                WHERE name = %s
                ORDER BY created_at DESC
                """,
                (name,),
            )
            rows = cur.fetchall() or []
    return rows


def fetch_model(model_id: UUID) -> Optional[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM topic_foundry_models WHERE model_id = %s",
                (str(model_id),),
            )
            return cur.fetchone()


def list_models(*, name: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
    query = "SELECT * FROM topic_foundry_models"
    params: List[Any] = []
    if name:
        query += " WHERE name = %s"
        params.append(name)
    query += " ORDER BY created_at DESC LIMIT %s"
    params.append(limit)
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, params)
            return cur.fetchall() or []


def fetch_active_model_by_name(name: str) -> Optional[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT * FROM topic_foundry_models
                WHERE name = %s AND stage = 'active'
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (name,),
            )
            return cur.fetchone()


# zlib.crc32(b"topic_foundry_vector_host_mill") & 0x7FFFFFFF.
# The mask keeps the key in the positive signed-32 range. Postgres takes a bigint.
VECTOR_HOST_MILL_ADVISORY_LOCK_KEY = 1315557284

# Holders older than this do not block the mill (issue #4479). Live complete
# train spans peaked ~3.6 h; 4 h leaves margin without waiting on a restart.
DEFAULT_MILL_HOLDER_MAX_AGE_SEC = 14400

_RUN_INSERT_SQL = """
INSERT INTO topic_foundry_runs (
    run_id, model_id, dataset_id, specs, spec_hash, status, stage, stats, artifact_paths,
    created_at, started_at, completed_at, error
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

# A queued run has not started, so its stage may still be empty. A running run holds
# the shared vector-host mill while it is embedding (stage missing or "training")
# or while drift holds it (stage "mill_hold"). Enriching reads segments that are
# already written; it does not embed.
# Age bound: coalesce(started_at, created_at) must be newer than now() - max_age.
_MILL_HOLDER_SQL = """
SELECT * FROM topic_foundry_runs
WHERE (
   status = 'queued'
   OR (
     status = 'running'
     AND (
       stage IS NULL
       OR btrim(stage) = ''
       OR lower(stage) = 'training'
       OR lower(stage) = 'mill_hold'
     )
   )
)
AND coalesce(started_at, created_at) > (now() - make_interval(secs => %s))
ORDER BY created_at ASC
LIMIT 1
"""


def _mill_holder_max_age_sec(max_age_sec: Optional[int] = None) -> int:
    # Floor at 1s: 0 would make every row "aged out" of the mill check and
    # treat the mill as permanently free while residue still exists.
    if max_age_sec is not None:
        return max(1, int(max_age_sec))
    try:
        from app.settings import settings

        return max(1, int(settings.topic_foundry_mill_holder_max_age_sec))
    except Exception:  # noqa: BLE001 — settings import must not break repository load
        return DEFAULT_MILL_HOLDER_MAX_AGE_SEC


def _run_insert_params(run: RunRecord) -> tuple:
    return (
        str(run.run_id),
        str(run.model_id),
        str(run.dataset_id),
        Json(run.specs.model_dump(mode="json")),
        run.spec_hash,
        run.status,
        run.stage,
        Json(run.stats),
        Json(run.artifact_paths),
        run.created_at,
        run.started_at,
        run.completed_at,
        run.error,
    )


def _insert_run(cur, run: RunRecord) -> None:
    cur.execute(_RUN_INSERT_SQL, _run_insert_params(run))


def create_run(run: RunRecord) -> None:
    """Insert a run with **no** mill check.

    Do **not** call this from a request path. ``POST /runs/train`` must use
    ``create_run_if_mill_free`` so a second train cannot race onto the shared
    vector-host mill. Kept for tests and internal recovery helpers that already
    hold their own concurrency story.
    """
    with pg_conn() as conn:
        with conn.cursor() as cur:
            _insert_run(cur, run)


def fetch_vector_host_mill_holder(
    *, max_age_sec: Optional[int] = None
) -> Optional[Dict[str, Any]]:
    """Oldest run that still needs the shared vector-host embedder, if any.

    Rows older than ``max_age_sec`` (default from settings / 4 h) do not count
    as holders — a stranded SIGKILL residue must not pin the mill forever
    (issue #4479).
    """
    age = _mill_holder_max_age_sec(max_age_sec)
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(_MILL_HOLDER_SQL, (age,))
            row = cur.fetchone()
            return dict(row) if row else None


def create_run_if_mill_free(
    run: RunRecord, *, max_age_sec: Optional[int] = None
) -> Optional[Dict[str, Any]]:
    """Insert ``run`` unless another run already holds the vector-host mill.

    The advisory lock and the holder read share one transaction, so two train
    requests cannot both observe an empty mill and both insert. Returns the
    holding row when the mill is busy, otherwise None after the insert.
    """
    age = _mill_holder_max_age_sec(max_age_sec)
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                (VECTOR_HOST_MILL_ADVISORY_LOCK_KEY,),
            )
            cur.execute(_MILL_HOLDER_SQL, (age,))
            holder = cur.fetchone()
            if holder:
                return dict(holder)
            _insert_run(cur, run)
            return None


def delete_run(run_id: UUID) -> None:
    """Remove a run row (used to release ephemeral mill holds such as drift)."""
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM topic_foundry_runs WHERE run_id = %s", (str(run_id),))


def update_run(run: RunRecord) -> None:
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE topic_foundry_runs
                SET status = %s,
                    stage = %s,
                    stats = %s,
                    artifact_paths = %s,
                    started_at = %s,
                    completed_at = %s,
                    error = %s
                WHERE run_id = %s
                """,
                (
                    run.status,
                    run.stage,
                    Json(run.stats),
                    Json(run.artifact_paths),
                    run.started_at,
                    run.completed_at,
                    run.error,
                    str(run.run_id),
                ),
            )


def fetch_run(run_id: UUID) -> Optional[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM topic_foundry_runs WHERE run_id = %s", (str(run_id),))
            return cur.fetchone()


def fetch_run_by_spec_hash(spec_hash: str, *, complete_within_secs: int = 0) -> Optional[Dict[str, Any]]:
    """Find a run that makes a new run with this ``spec_hash`` redundant.

    A queued or running run always counts. A complete run counts only when it
    completed within the last ``complete_within_secs`` seconds (0 = never).

    Before 2026-10-30 only queued/running runs counted, so a finished run did
    not stop an identical new one. Hub runs a training tick on every restart,
    and spec_hash 569e0f36f1 trained six times on 2026-10-29 alone.
    """
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT * FROM topic_foundry_runs
                WHERE spec_hash = %s
                  AND (
                    status IN ('queued', 'running')
                    OR (
                      %s > 0
                      AND status = 'complete'
                      AND completed_at >= NOW() - make_interval(secs => %s)
                    )
                  )
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (spec_hash, int(complete_within_secs), int(complete_within_secs)),
            )
            return cur.fetchone()


def fetch_latest_completed_run(model_id: UUID) -> Optional[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT * FROM topic_foundry_runs
                WHERE model_id = %s AND status = 'complete'
                ORDER BY completed_at DESC NULLS LAST, created_at DESC
                LIMIT 1
                """,
                (str(model_id),),
            )
            return cur.fetchone()


def list_runs(*, limit: int = 50) -> List[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM topic_foundry_runs ORDER BY created_at DESC LIMIT %s",
                (limit,),
            )
            return cur.fetchall() or []


def list_non_terminal_runs() -> List[Dict[str, Any]]:
    """Every run still sitting in a non-terminal status.

    Only meaningful at process start -- see app/services/run_recovery.py's
    module docstring for why such a row is always restart residue.
    """
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            # Predicate built from run_recovery's own constant, not hardcoded
            # literals: the two must never disagree about what "non-terminal"
            # means, or runs in the missing status sit un-reaped forever.
            from app.services.run_recovery import NON_TERMINAL_STATUSES

            cur.execute(
                "SELECT * FROM topic_foundry_runs WHERE status = ANY(%s) ORDER BY created_at ASC",
                (sorted(NON_TERMINAL_STATUSES),),
            )
            return cur.fetchall() or []


def list_runs_paginated(
    *,
    limit: int,
    offset: int,
    status: Optional[str] = None,
    stage: Optional[str] = None,
    model_name: Optional[str] = None,
) -> tuple[List[Dict[str, Any]], Optional[int]]:
    filters: List[str] = []
    params: List[Any] = []
    if status:
        filters.append("r.status = %s")
        params.append(status)
    if stage:
        filters.append("r.stage = %s")
        params.append(stage)
    if model_name:
        filters.append("m.name = %s")
        params.append(model_name)
    where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""
    query = f"""
        SELECT
            r.*,
            m.name AS model_name,
            m.version AS model_version,
            m.stage AS model_stage,
            d.name AS dataset_name,
            d.source_table AS dataset_source_table
        FROM topic_foundry_runs r
        JOIN topic_foundry_models m ON r.model_id = m.model_id
        JOIN topic_foundry_datasets d ON r.dataset_id = d.dataset_id
        {where_clause}
        ORDER BY r.created_at DESC
        LIMIT %s OFFSET %s
    """
    count_query = f"""
        SELECT COUNT(*) AS total
        FROM topic_foundry_runs r
        JOIN topic_foundry_models m ON r.model_id = m.model_id
        JOIN topic_foundry_datasets d ON r.dataset_id = d.dataset_id
        {where_clause}
    """
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, params + [limit, offset])
            rows = cur.fetchall() or []
            cur.execute(count_query, params)
            total_row = cur.fetchone()
            total = int(total_row["total"]) if total_row else None
    return rows, total


def insert_segments(segments: Iterable[SegmentRecord]) -> None:
    rows = [
        (
            str(seg.segment_id),
            str(seg.run_id),
            seg.size,
            Json(seg.provenance),
            seg.label,
            seg.topic_id,
            seg.topic_prob,
            seg.is_outlier,
            seg.title,
            Json(seg.aspects) if seg.aspects is not None else None,
            Json(seg.sentiment) if seg.sentiment is not None else None,
            Json(seg.meaning) if seg.meaning is not None else None,
            Json(seg.enrichment) if seg.enrichment is not None else None,
            seg.enriched_at,
            seg.enrichment_version,
            seg.snippet,
            seg.chars,
            seg.row_ids_count,
            seg.start_at,
            seg.end_at,
            seg.created_at,
        )
        for seg in segments
    ]
    if not rows:
        return
    with pg_conn() as conn:
        with conn.cursor() as cur:
            execute_values(
                cur,
                """
                INSERT INTO topic_foundry_segments (
                    segment_id, run_id, size, provenance, label, topic_id, topic_prob, is_outlier, title, aspects,
                    sentiment, meaning, enrichment, enriched_at, enrichment_version, snippet, chars, row_ids_count,
                    start_at, end_at, created_at
                ) VALUES %s
                """,
                rows,
            )


def fetch_segments(
    run_id: UUID,
    *,
    aspect: Optional[str] = None,
    has_enrichment: Optional[bool] = None,
    q: Optional[str] = None,
    sort_by: str = "created_at",
    sort_dir: str = "desc",
    limit: Optional[int] = None,
    offset: Optional[int] = None,
) -> List[Dict[str, Any]]:
    sort_fields = {
        "start_at": "start_at",
        "end_at": "end_at",
        "size": "size",
        "friction": "COALESCE((sentiment->>'friction')::float, 0)",
        "valence": "COALESCE((sentiment->>'valence')::float, 0)",
        "created_at": "created_at",
    }
    order_field = sort_fields.get(sort_by, "created_at")
    order_dir = "ASC" if sort_dir.lower() == "asc" else "DESC"
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            query = "SELECT * FROM topic_foundry_segments WHERE run_id = %s"
            params: List[Any] = [str(run_id)]
            if has_enrichment is True:
                query += " AND enriched_at IS NOT NULL"
            elif has_enrichment is False:
                query += " AND enriched_at IS NULL"
            if aspect:
                query += " AND aspects @> %s::jsonb"
                params.append(json.dumps([aspect]))
            if q:
                query += " AND (title ILIKE %s OR aspects::text ILIKE %s OR snippet ILIKE %s)"
                like = f"%{q}%"
                params.extend([like, like, like])
            query += f" ORDER BY {order_field} {order_dir} NULLS LAST"
            if limit is not None:
                query += " LIMIT %s"
                params.append(limit)
            if offset:
                query += " OFFSET %s"
                params.append(offset)
            cur.execute(query, params)
            return cur.fetchall() or []


def count_segments(
    run_id: UUID,
    *,
    aspect: Optional[str] = None,
    has_enrichment: Optional[bool] = None,
    q: Optional[str] = None,
) -> int:
    with pg_conn() as conn:
        with conn.cursor() as cur:
            query = "SELECT COUNT(*) FROM topic_foundry_segments WHERE run_id = %s"
            params: List[Any] = [str(run_id)]
            if has_enrichment is True:
                query += " AND enriched_at IS NOT NULL"
            elif has_enrichment is False:
                query += " AND enriched_at IS NULL"
            if aspect:
                query += " AND aspects @> %s::jsonb"
                params.append(json.dumps([aspect]))
            if q:
                query += " AND (title ILIKE %s OR aspects::text ILIKE %s OR snippet ILIKE %s)"
                like = f"%{q}%"
                params.extend([like, like, like])
            cur.execute(query, params)
            row = cur.fetchone()
            return int(row[0]) if row else 0


def list_topics(
    run_id: UUID,
    *,
    limit: int = 200,
    offset: int = 0,
) -> tuple[List[Dict[str, Any]], Optional[int]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT topic_id,
                       COUNT(*) AS count,
                       SUM(CASE WHEN is_outlier THEN 1 ELSE 0 END) AS outliers
                FROM topic_foundry_segments
                WHERE run_id = %s
                GROUP BY topic_id
                ORDER BY count DESC
                LIMIT %s OFFSET %s
                """,
                (str(run_id), limit, offset),
            )
            rows = cur.fetchall() or []
            cur.execute(
                "SELECT COUNT(DISTINCT topic_id) AS total FROM topic_foundry_segments WHERE run_id = %s",
                (str(run_id),),
            )
            total_row = cur.fetchone()
            total = int(total_row["total"]) if total_row else None
    return rows, total


def fetch_topic_segments(
    run_id: UUID,
    topic_id: int,
    *,
    limit: int = 200,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            query = "SELECT * FROM topic_foundry_segments WHERE run_id = %s AND topic_id = %s"
            params: List[Any] = [str(run_id), topic_id]
            query += " ORDER BY created_at DESC LIMIT %s OFFSET %s"
            params.extend([limit, offset])
            cur.execute(query, params)
            return cur.fetchall() or []


def list_aspect_counts(run_id: UUID) -> List[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT jsonb_array_elements_text(aspects) AS key, COUNT(*) AS count
                FROM topic_foundry_segments
                WHERE run_id = %s AND aspects IS NOT NULL
                GROUP BY key
                ORDER BY count DESC
                """,
                (str(run_id),),
            )
            return cur.fetchall() or []


def segment_facets(
    run_id: UUID,
    *,
    aspect: Optional[str] = None,
    has_enrichment: Optional[bool] = None,
    q: Optional[str] = None,
) -> Dict[str, Any]:
    base_query = "FROM topic_foundry_segments WHERE run_id = %s"
    params: List[Any] = [str(run_id)]
    if has_enrichment is True:
        base_query += " AND enriched_at IS NOT NULL"
    elif has_enrichment is False:
        base_query += " AND enriched_at IS NULL"
    if aspect:
        base_query += " AND aspects @> %s::jsonb"
        params.append(json.dumps([aspect]))
    if q:
        base_query += " AND (title ILIKE %s OR aspects::text ILIKE %s OR snippet ILIKE %s)"
        like = f"%{q}%"
        params.extend([like, like, like])

    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                f"""
                SELECT key, COUNT(*) AS count
                FROM (
                    SELECT jsonb_array_elements_text(aspects) AS key
                    {base_query} AND aspects IS NOT NULL
                ) expanded
                WHERE key IS NOT NULL AND key <> ''
                GROUP BY key
                ORDER BY count DESC
                """,
                params,
            )
            aspects = [dict(row) for row in cur.fetchall() or []]

            cur.execute(
                f"""
                SELECT key, COUNT(*) AS count
                FROM (
                    SELECT (meaning->>'intent') AS key
                    {base_query} AND meaning ? 'intent'
                ) expanded
                WHERE key IS NOT NULL AND key <> ''
                GROUP BY key
                ORDER BY count DESC
                """,
                params,
            )
            intents = [dict(row) for row in cur.fetchall() or []]

            cur.execute(
                f"""
                SELECT
                    CASE
                        WHEN COALESCE((sentiment->>'friction')::float, 0) <= 0.3 THEN '0-0.3'
                        WHEN COALESCE((sentiment->>'friction')::float, 0) <= 0.7 THEN '0.3-0.7'
                        ELSE '0.7-1.0'
                    END AS key,
                    COUNT(*) AS count
                {base_query}
                GROUP BY key
                ORDER BY key
                """,
                params,
            )
            friction = [dict(row) for row in cur.fetchall() or []]

            cur.execute(
                f"SELECT COUNT(*) AS total, COUNT(enriched_at) AS enriched {base_query}",
                params,
            )
            totals_row = cur.fetchone() or {}

    return {
        "aspects": aspects,
        "intents": intents,
        "friction_buckets": friction,
        "totals": {
            "segments": int(totals_row.get("total") or 0),
            "enriched": int(totals_row.get("enriched") or 0),
        },
    }


def fetch_segment(segment_id: UUID) -> Optional[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM topic_foundry_segments WHERE segment_id = %s",
                (str(segment_id),),
            )
            return cur.fetchone()


def fetch_enrichment_cache(cache_keys: List[str]) -> Dict[str, Dict[str, Any]]:
    """Return ``{cache_key: enrichment}`` for every key already in the cache."""
    keys = sorted({k for k in cache_keys if k})
    if not keys:
        return {}
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT cache_key, enrichment FROM topic_foundry_enrichment_cache WHERE cache_key = ANY(%s)",
                (keys,),
            )
            return {row["cache_key"]: row["enrichment"] for row in (cur.fetchall() or [])}


def insert_enrichment_cache(cache_key: str, *, enrichment: Dict[str, Any], enricher: str) -> None:
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO topic_foundry_enrichment_cache (cache_key, enricher, enrichment)
                VALUES (%s, %s, %s)
                ON CONFLICT (cache_key) DO UPDATE
                SET enrichment = EXCLUDED.enrichment,
                    enricher = EXCLUDED.enricher,
                    created_at = NOW()
                """,
                (cache_key, enricher, Json(enrichment)),
            )


def update_segment_enrichment(segment_id: UUID, *, enrichment: Dict[str, Any], enrichment_version: str) -> None:
    enriched_at = utc_now()
    enrichment["enriched_at"] = enriched_at.isoformat()
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE topic_foundry_segments
                SET title = %s,
                    aspects = %s,
                    sentiment = %s,
                    meaning = %s,
                    enrichment = %s,
                    enriched_at = %s,
                    enrichment_version = %s
                WHERE segment_id = %s
                """,
                (
                    enrichment.get("title"),
                    Json(enrichment.get("aspects")),
                    Json(enrichment.get("sentiment")),
                    Json(enrichment.get("meaning")),
                    Json(enrichment),
                    enriched_at,
                    enrichment_version,
                    str(segment_id),
                ),
            )


def mark_segment_deferred(segment_id: UUID, *, deferrals: int) -> None:
    """Record that a segment's enrichment was deferred `deferrals` times (Orion's review of #4265, r3 Q5).

    Only on a segment that is still unenriched: enrichment_version = 'deferred:<n>', enriched_at stays
    NULL, so every reader that keys on enriched_at still sees "not enriched". The count survives a
    restart, which is what lets the per-segment cap end a segment that defers every pass."""
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE topic_foundry_segments
                SET enrichment_version = %s
                WHERE segment_id = %s AND enriched_at IS NULL
                """,
                (f"{DEFERRED_VERSION_PREFIX}{int(deferrals)}", str(segment_id)),
            )


# enrichment_version of a segment whose enrichment was deferred n times and is still unenriched.
DEFERRED_VERSION_PREFIX = "deferred:"


def fetch_boundary_cache(cache_key: str) -> Optional[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM topic_foundry_boundary_cache WHERE cache_key = %s",
                (cache_key,),
            )
            return cur.fetchone()


def insert_boundary_cache(
    *,
    cache_key: str,
    run_id: Optional[UUID],
    spec_hash: Optional[str],
    dataset_id: Optional[UUID],
    model_id: Optional[UUID],
    boundary_index: int,
    context_hash: str,
    decision: Dict[str, Any],
) -> None:
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO topic_foundry_boundary_cache (
                    cache_key, run_id, spec_hash, dataset_id, model_id,
                    boundary_index, context_hash, decision
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (cache_key) DO NOTHING
                """,
                (
                    cache_key,
                    str(run_id) if run_id else None,
                    spec_hash,
                    str(dataset_id) if dataset_id else None,
                    str(model_id) if model_id else None,
                    boundary_index,
                    context_hash,
                    Json(decision),
                ),
            )


def insert_drift_record(
    *,
    drift_id: UUID,
    model_id: UUID,
    window_start: datetime,
    window_end: datetime,
    js_divergence: float,
    outlier_pct: float,
    threshold_js: Optional[float],
    threshold_outlier: Optional[float],
    topic_shares: Dict[str, Any],
    created_at: datetime,
    window_label: Optional[str] = None,
) -> None:
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO topic_foundry_drift (
                    drift_id, model_id, window_start, window_end, js_divergence, outlier_pct,
                    threshold_js, threshold_outlier, topic_shares, created_at, window_label
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    str(drift_id),
                    str(model_id),
                    window_start,
                    window_end,
                    js_divergence,
                    outlier_pct,
                    threshold_js,
                    threshold_outlier,
                    Json(topic_shares),
                    created_at,
                    window_label,
                ),
            )


def list_drift_records(model_name: str, *, limit: int = 50) -> List[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT drift.*
                FROM topic_foundry_drift drift
                JOIN topic_foundry_models model ON drift.model_id = model.model_id
                WHERE model.name = %s
                ORDER BY drift.created_at DESC
                LIMIT %s
                """,
                (model_name, limit),
            )
            return cur.fetchall() or []


def replace_edges_for_run(*, run_id: UUID, edges: List[Dict[str, Any]]) -> None:
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM topic_foundry_edges
                WHERE segment_id IN (
                    SELECT segment_id FROM topic_foundry_segments WHERE run_id = %s
                )
                """,
                (str(run_id),),
            )
            for edge in edges:
                cur.execute(
                    """
                    INSERT INTO topic_foundry_edges (
                        edge_id, segment_id, subject, predicate, object, confidence, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        str(edge["edge_id"]),
                        str(edge["segment_id"]),
                        edge["subject"],
                        edge["predicate"],
                        edge["object"],
                        edge["confidence"],
                        edge["created_at"],
                    ),
                )


def list_edges(run_id: UUID, *, limit: int = 200) -> List[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT edge.*
                FROM topic_foundry_edges edge
                JOIN topic_foundry_segments seg ON edge.segment_id = seg.segment_id
                WHERE seg.run_id = %s
                ORDER BY edge.created_at DESC
                LIMIT %s
                """,
                (str(run_id), limit),
            )
            return cur.fetchall() or []


def list_edges_filtered(
    run_id: UUID,
    *,
    q: Optional[str],
    predicate: Optional[str],
    limit: int = 200,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    query = """
        SELECT edge.*
        FROM topic_foundry_edges edge
        JOIN topic_foundry_segments seg ON edge.segment_id = seg.segment_id
        WHERE seg.run_id = %s
    """
    params: List[Any] = [str(run_id)]
    if predicate:
        query += " AND edge.predicate = %s"
        params.append(predicate)
    if q:
        query += " AND (edge.subject ILIKE %s OR edge.object ILIKE %s)"
        like = f"%{q}%"
        params.extend([like, like])
    query += " ORDER BY edge.created_at DESC LIMIT %s OFFSET %s"
    params.extend([limit, offset])
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, params)
            return cur.fetchall() or []


def create_event(
    *,
    event_id: UUID,
    kind: str,
    run_id: Optional[UUID],
    model_id: Optional[UUID],
    drift_id: Optional[UUID],
    payload: Optional[Dict[str, Any]],
    bus_status: Optional[str],
    bus_error: Optional[str],
    created_at: datetime,
) -> None:
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO topic_foundry_events (
                    event_id, kind, run_id, model_id, drift_id, payload, bus_status, bus_error, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    str(event_id),
                    kind,
                    str(run_id) if run_id else None,
                    str(model_id) if model_id else None,
                    str(drift_id) if drift_id else None,
                    Json(payload) if payload is not None else None,
                    bus_status,
                    bus_error,
                    created_at,
                ),
            )


def list_events(
    *,
    limit: int = 100,
    offset: int = 0,
    kind: Optional[str] = None,
) -> List[Dict[str, Any]]:
    query = "SELECT * FROM topic_foundry_events"
    params: List[Any] = []
    if kind:
        query += " WHERE kind = %s"
        params.append(kind)
    query += " ORDER BY created_at DESC LIMIT %s OFFSET %s"
    params.extend([limit, offset])
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, params)
            return cur.fetchall() or []


def create_model_event(
    *,
    event_id: UUID,
    model_id: UUID,
    name: str,
    version: str,
    from_stage: Optional[str],
    to_stage: str,
    reason: Optional[str],
    created_at: datetime,
) -> None:
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO topic_foundry_model_events (
                    event_id, model_id, name, version, from_stage, to_stage, reason, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    str(event_id),
                    str(model_id),
                    name,
                    version,
                    from_stage,
                    to_stage,
                    reason,
                    created_at,
                ),
            )


def promote_model_stage(
    *,
    model_id: UUID,
    to_stage: str,
    reason: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM topic_foundry_models WHERE model_id = %s FOR UPDATE", (str(model_id),))
            model = cur.fetchone()
            if not model:
                return None
            from_stage = model.get("stage")
            name = model["name"]
            version = model["version"]
            now = utc_now()

            if to_stage == "active":
                cur.execute(
                    """
                    SELECT model_id, name, version, stage FROM topic_foundry_models
                    WHERE name = %s AND stage = 'active' AND model_id <> %s
                    FOR UPDATE
                    """,
                    (name, str(model_id)),
                )
                active_rows = cur.fetchall() or []
                for row in active_rows:
                    cur.execute(
                        "UPDATE topic_foundry_models SET stage = %s WHERE model_id = %s",
                        ("candidate", row["model_id"]),
                    )
                    cur.execute(
                        """
                        INSERT INTO topic_foundry_model_events (
                            event_id, model_id, name, version, from_stage, to_stage, reason, created_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            str(uuid4()),
                            str(row["model_id"]),
                            row["name"],
                            row["version"],
                            row.get("stage"),
                            "candidate",
                            f"Demoted due to promotion of {name}:{version} to active.",
                            now,
                        ),
                    )

            if from_stage != to_stage:
                cur.execute(
                    "UPDATE topic_foundry_models SET stage = %s WHERE model_id = %s",
                    (to_stage, str(model_id)),
                )
                cur.execute(
                    """
                    INSERT INTO topic_foundry_model_events (
                        event_id, model_id, name, version, from_stage, to_stage, reason, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        str(uuid4()),
                        str(model_id),
                        name,
                        version,
                        from_stage,
                        to_stage,
                        reason,
                        now,
                    ),
                )
            cur.execute("SELECT * FROM topic_foundry_models WHERE model_id = %s", (str(model_id),))
            return cur.fetchone()
def replace_conversations(dataset_id: UUID, conversations: List[Dict[str, Any]]) -> None:
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM topic_foundry_conversation_blocks WHERE conversation_id IN (SELECT conversation_id FROM topic_foundry_conversations WHERE dataset_id = %s)", (str(dataset_id),))
            cur.execute("DELETE FROM topic_foundry_conversations WHERE dataset_id = %s", (str(dataset_id),))
            for convo in conversations:
                cur.execute(
                    """
                    INSERT INTO topic_foundry_conversations (
                        conversation_id, dataset_id, observed_start_at, observed_end_at, block_count, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (
                        str(convo["conversation_id"]),
                        str(dataset_id),
                        convo.get("observed_start_at"),
                        convo.get("observed_end_at"),
                        convo.get("block_count", 0),
                        convo.get("created_at"),
                    ),
                )
                for block in convo.get("blocks", []):
                    cur.execute(
                        """
                        INSERT INTO topic_foundry_conversation_blocks (
                            conversation_id, block_index, row_ids, timestamps, role_summary, text_snippet
                        ) VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            str(convo["conversation_id"]),
                            block["block_index"],
                            Json(block["row_ids"]),
                            Json(block["timestamps"]),
                            block.get("role_summary"),
                            block.get("text_snippet"),
                        ),
                    )


def list_conversations(
    dataset_id: UUID,
    *,
    start_at: Optional[datetime] = None,
    end_at: Optional[datetime] = None,
    limit: int = 200,
) -> List[Dict[str, Any]]:
    query = "SELECT * FROM topic_foundry_conversations WHERE dataset_id = %s"
    params: List[Any] = [str(dataset_id)]
    if start_at:
        query += " AND observed_end_at >= %s"
        params.append(start_at)
    if end_at:
        query += " AND observed_start_at <= %s"
        params.append(end_at)
    query += " ORDER BY observed_start_at ASC LIMIT %s"
    params.append(limit)
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, params)
            return cur.fetchall() or []


def fetch_conversation(conversation_id: UUID) -> Optional[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM topic_foundry_conversations WHERE conversation_id = %s",
                (str(conversation_id),),
            )
            convo = cur.fetchone()
            if not convo:
                return None
            cur.execute(
                "SELECT * FROM topic_foundry_conversation_blocks WHERE conversation_id = %s ORDER BY block_index",
                (str(conversation_id),),
            )
            convo["blocks"] = cur.fetchall() or []
            return convo


def create_conversation_override(
    *,
    override_id: UUID,
    dataset_id: UUID,
    kind: str,
    payload: Dict[str, Any],
    reason: Optional[str],
    created_at: datetime,
) -> None:
    with pg_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO topic_foundry_conversation_overrides (
                    override_id, dataset_id, kind, payload, reason, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    str(override_id),
                    str(dataset_id),
                    kind,
                    Json(payload),
                    reason,
                    created_at,
                ),
            )


def list_conversation_overrides(dataset_id: UUID) -> List[Dict[str, Any]]:
    with pg_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM topic_foundry_conversation_overrides WHERE dataset_id = %s ORDER BY created_at",
                (str(dataset_id),),
            )
            return cur.fetchall() or []


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
