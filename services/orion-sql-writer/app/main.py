from __future__ import annotations

import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.db import Base, engine
from orion.db.guarded_ddl import GuardedDDL
from app.settings import settings
from app.worker import build_hunter
from app.api_notify import router as notify_router

logging.basicConfig(
    level=logging.INFO,
    format="[SQL_WRITER] %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger("sql-writer")

_OFFICE_ENV_REQUIRED_COLUMN_SHAPES = {
    "office_eco2_ppm": ("integer", "YES"),
    "office_tvoc_ppb": ("integer", "YES"),
    "air_warming": ("boolean", "YES"),
    "office_pm1_ug_m3": ("integer", "YES"),
    "office_pm25_ug_m3": ("integer", "YES"),
    "office_pm10_ug_m3": ("integer", "YES"),
    "office_lux": ("double precision", "YES"),
    "light_saturated": ("boolean", "YES"),
}


def _ensure_office_env_columns() -> None:
    """Establish the columns required by the live office-sample write path.

    These statements deliberately have their own transaction and no warning-only
    exception handler. If a deploy overlaps a long-held table lock, startup must
    fail before Hunter subscribes rather than route every office sample into the
    fallback table with ``UndefinedColumn``.
    """
    with engine.begin() as conn:
        ddl = GuardedDDL(conn.exec_driver_sql, lambda q: conn.exec_driver_sql(q).fetchall())
        ddl("ALTER TABLE IF EXISTS office_env_sample ADD COLUMN IF NOT EXISTS office_eco2_ppm INTEGER;")
        ddl("ALTER TABLE IF EXISTS office_env_sample ADD COLUMN IF NOT EXISTS office_tvoc_ppb INTEGER;")
        ddl("ALTER TABLE IF EXISTS office_env_sample ADD COLUMN IF NOT EXISTS air_warming BOOLEAN;")
        ddl("ALTER TABLE IF EXISTS office_env_sample ADD COLUMN IF NOT EXISTS office_pm1_ug_m3 INTEGER;")
        ddl("ALTER TABLE IF EXISTS office_env_sample ADD COLUMN IF NOT EXISTS office_pm25_ug_m3 INTEGER;")
        ddl("ALTER TABLE IF EXISTS office_env_sample ADD COLUMN IF NOT EXISTS office_pm10_ug_m3 INTEGER;")
        ddl("ALTER TABLE IF EXISTS office_env_sample ADD COLUMN IF NOT EXISTS office_lux DOUBLE PRECISION;")
        ddl("ALTER TABLE IF EXISTS office_env_sample ADD COLUMN IF NOT EXISTS light_saturated BOOLEAN;")
        actual_shapes = {
            row[0]: (row[1], row[2])
            for row in conn.exec_driver_sql(
                """
                SELECT column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = current_schema()
                  AND table_name = 'office_env_sample'
                """
            ).fetchall()
        }
        invalid = {
            column: {"expected": expected, "actual": actual_shapes.get(column)}
            for column, expected in _OFFICE_ENV_REQUIRED_COLUMN_SHAPES.items()
            if actual_shapes.get(column) != expected
        }
        if invalid:
            raise RuntimeError(f"office_env_sample required column shape mismatch after boot DDL: {invalid}")
    logger.info(
        "office_env_sample required columns ensured; boot DDL ran=%d skipped=%d",
        ddl.ran,
        ddl.skipped,
    )


def _missing_model_tables(bind) -> list[str]:
    """Model tables absent from public on Postgres; empty list skips create_all."""
    if bind.dialect.name != "postgresql":
        return sorted(Base.metadata.tables)
    if not Base.metadata.tables:
        return []
    from sqlalchemy import text

    missing: list[str] = []
    with bind.connect() as conn:
        for table in Base.metadata.tables.values():
            if conn.execute(text("SELECT to_regclass(:rel)"), {"rel": f"public.{table.name}"}).scalar() is None:
                missing.append(table.name)
    return sorted(missing)


def _needs_create_all(bind) -> bool:
    """True when Base.metadata.create_all should run.

    On Postgres, CREATE TABLE IF NOT EXISTS still needs CREATE on schema public even
    for tables that already exist; orion_sql_writer has no CREATE privilege.
    """
    if bind.dialect.name != "postgresql":
        return True
    if not Base.metadata.tables:
        return True
    return bool(_missing_model_tables(bind))


def _ensure_base_schema(bind) -> None:
    """Run Base.metadata.create_all only when needed; re-raise 42501 on missing Postgres tables."""
    if bind.dialect.name == "postgresql" and Base.metadata.tables:
        missing = _missing_model_tables(bind)
        if not missing:
            logger.info("boot_ddl_skipped store=sql_writer_create_all reason=objects_present")
            return
        logger.error(
            "boot_ddl_missing store=sql_writer_create_all missing_tables=%s",
            ",".join(missing),
        )
    try:
        Base.metadata.create_all(bind=bind)
        logger.info("🛠️  Ensured DB schema is present")
    except Exception as e:
        pgcode = getattr(getattr(e, "orig", None), "pgcode", None)
        if pgcode == "42501" or "permission denied" in str(e).lower():
            raise
        logger.warning("Schema init warning: %s", e)


def check_chat_columns(db_engine) -> None:
    """Tell the worker which boot-checked columns each chat table has: turn_origin
    (manual_migration_explore_talk_v1.sql) and speaker, speaker_basis, door
    (manual_migration_chat_history_speaker_v1.sql). Until a column is there, chat turns still write and
    its stamp is omitted: a missing column must not fail the whole insert. A failed check omits them all."""
    from app import worker as _worker

    present: dict[str, set[str]] = {"chat_history_log": set(), "aitown_chat_history_log": set()}
    try:
        with db_engine.connect() as conn:
            for table, column in conn.exec_driver_sql(
                "SELECT table_name, column_name FROM information_schema.columns "
                "WHERE table_name IN ('chat_history_log', 'aitown_chat_history_log')"
            ).fetchall():
                present[table].add(column)
    except Exception as e:
        logger.error("chat column check failed, stamps are omitted: %s", e)
        _worker.set_chat_columns_ready(chat=(), town=())
        return
    _worker.set_chat_columns_ready(chat=present["chat_history_log"], town=present["aitown_chat_history_log"])
    missing = [c for c in _worker.BOOT_CHECKED_CHAT_COLUMNS if c not in present["chat_history_log"]]
    if missing:
        logger.error(
            "chat_history_log columns MISSING: %s -- turns still write, the stamps are omitted; apply "
            "manual_migration_explore_talk_v1.sql and manual_migration_chat_history_speaker_v1.sql "
            "in services/orion-sql-db", ", ".join(missing)
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure schema exists
    _ensure_base_schema(engine)

    _ensure_office_env_columns()

    try:
        with engine.begin() as conn:
            # Skips DDL the catalog already satisfies: ADD COLUMN IF NOT EXISTS and CREATE INDEX IF
            # NOT EXISTS lock the table even when there is nothing to do (orion/db/guarded_ddl.py).
            ddl = GuardedDDL(conn.exec_driver_sql, lambda q: conn.exec_driver_sql(q).fetchall())
            # ROADMAP B1. This MUST be applied before the writer serves traffic: _write_row
            # filters payload keys against the mapper's columns, so the moment
            # BiometricsSummarySQL declares `measurements` the key enters the INSERT. Against
            # a database without the column that is psycopg2 UndefinedColumn -> ProgrammingError,
            # and the only handlers here catch IntegrityError -- so ALL biometrics-summary
            # persistence would stop, not just the new field, while the bus publish and the Hub
            # panel keep looking healthy. Boot-time DDL is the existing convention for exactly
            # this hazard (the chat_* statements below), so it lives here rather than in a
            # hand-applied file an operator has to remember.
            ddl(
                "ALTER TABLE IF EXISTS orion_biometrics_summary "
                "ADD COLUMN IF NOT EXISTS measurements JSONB;"
            )
            # Same hazard again: BiometricsSummarySQL declares the binding-constraint pair, so
            # both columns enter every biometrics-summary INSERT.
            ddl(
                "ALTER TABLE IF EXISTS orion_biometrics_summary "
                "ADD COLUMN IF NOT EXISTS peak_pressure DOUBLE PRECISION;"
            )
            ddl(
                "ALTER TABLE IF EXISTS orion_biometrics_summary "
                "ADD COLUMN IF NOT EXISTS peak_pressure_channel TEXT;"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS orion_biometrics_summary_node_ts_idx "
                "ON orion_biometrics_summary (node, timestamp);"
            )
            # Same hazard as `measurements` above: the mapper declares these columns, so they
            # enter every home_cooling_sample INSERT and must exist before the writer serves.
            ddl(
                "ALTER TABLE IF EXISTS home_cooling_sample ADD COLUMN IF NOT EXISTS stale BOOLEAN;"
            )
            ddl(
                "ALTER TABLE IF EXISTS home_cooling_sample ADD COLUMN IF NOT EXISTS sample_age_sec DOUBLE PRECISION;"
            )
            ddl(
                "ALTER TABLE chat_message ADD COLUMN IF NOT EXISTS correlation_id TEXT;"
            )
            ddl(
                "ALTER TABLE chat_message ADD COLUMN IF NOT EXISTS trace_id TEXT;"
            )
            ddl(
                "ALTER TABLE chat_message ADD COLUMN IF NOT EXISTS memory_status TEXT;"
            )
            ddl(
                "ALTER TABLE chat_message ADD COLUMN IF NOT EXISTS memory_tier TEXT;"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_chat_message_corr_id ON chat_message (correlation_id);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_chat_message_corr_role_ts ON chat_message (correlation_id, role, timestamp);"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS memory_status TEXT;"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS memory_tier TEXT;"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS memory_reason TEXT;"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS thought_process TEXT;"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS client_meta JSONB;"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS llm_uncertainty_source TEXT;"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS llm_mean_logprob DOUBLE PRECISION;"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS llm_min_logprob DOUBLE PRECISION;"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS llm_mean_top1_margin DOUBLE PRECISION;"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS llm_low_margin_token_count INTEGER;"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS llm_low_logprob_token_count INTEGER;"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS llm_unstable_span_count INTEGER;"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS llm_uncertainty_available BOOLEAN;"
            )
            ddl(
                "ALTER TABLE chat_history_log ADD COLUMN IF NOT EXISTS response_identity TEXT;"
            )
            ddl(
                "ALTER TABLE IF EXISTS aitown_chat_history_log ADD COLUMN IF NOT EXISTS response_identity TEXT;"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_chat_history_log_mem_status ON chat_history_log (memory_status);"
            )
            # 2026-08-26: JuniperMultimodalAffectSQL gained chat_correlation_id
            # (Hub's per-chat-turn affect bracket). Same hazard the ROADMAP B1
            # comment at the top of this block spells out: the moment the model
            # declares the column, _write_row's column-filter lets the key into
            # the INSERT, and against a database lacking it that is an
            # UndefinedColumn ProgrammingError -- which the handlers here do not
            # catch, so ALL juniper_multimodal_affect_log persistence would stop
            # while the bus publish and the Hub panel kept looking healthy.
            ddl(
                "ALTER TABLE IF EXISTS juniper_multimodal_affect_log "
                "ADD COLUMN IF NOT EXISTS chat_correlation_id TEXT;"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_juniper_multimodal_affect_chat_corr "
                "ON juniper_multimodal_affect_log (chat_correlation_id);"
            )
            # 2026-08-26: vision backend. Same UndefinedColumn hazard as the
            # block immediately above -- the model declaring these is what
            # lets _write_row put them in the INSERT, so the DDL has to land
            # first or ALL persistence for this table stops silently while the
            # bus publish keeps looking healthy.
            for _affect_col, _affect_type in (
                ("backend", "TEXT"),
                ("affect", "JSONB"),
                ("face_detection", "JSONB"),
                ("timings", "JSONB"),
                ("frames_used", "INTEGER"),
            ):
                ddl(
                    "ALTER TABLE IF EXISTS juniper_multimodal_affect_log "
                    f"ADD COLUMN IF NOT EXISTS {_affect_col} {_affect_type};"
                )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS orion_metacognitive_trace (
                    trace_id TEXT PRIMARY KEY,
                    correlation_id TEXT NOT NULL,
                    session_id TEXT NULL,
                    message_id TEXT NULL,
                    trace_role TEXT NOT NULL,
                    trace_stage TEXT NOT NULL,
                    content TEXT NOT NULL,
                    model TEXT NOT NULL,
                    token_count INT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_orion_metacog_trace_corr ON orion_metacognitive_trace (correlation_id);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_orion_metacog_trace_created_at ON orion_metacognitive_trace (created_at);"
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS chat_response_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    target_turn_id TEXT NULL,
                    target_message_id TEXT NULL,
                    target_correlation_id TEXT NULL,
                    target_artifact_ref TEXT NULL,
                    target_key TEXT NULL,
                    session_id TEXT NULL,
                    user_id TEXT NULL,
                    feedback_value TEXT NOT NULL,
                    categories TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
                    free_text TEXT NULL,
                    source TEXT NULL,
                    ui_context JSONB NULL,
                    submission_fingerprint TEXT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_chat_response_feedback_turn_id ON chat_response_feedback (target_turn_id);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_chat_response_feedback_message_id ON chat_response_feedback (target_message_id);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_chat_response_feedback_corr_id ON chat_response_feedback (target_correlation_id);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_chat_response_feedback_target_key ON chat_response_feedback (target_key);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_chat_response_feedback_session_id ON chat_response_feedback (session_id);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_chat_response_feedback_user_id ON chat_response_feedback (user_id);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_chat_response_feedback_value ON chat_response_feedback (feedback_value);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_chat_response_feedback_created_at ON chat_response_feedback (created_at);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_chat_response_feedback_fingerprint ON chat_response_feedback (submission_fingerprint);"
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS social_room_turns (
                    turn_id TEXT PRIMARY KEY,
                    correlation_id TEXT NULL,
                    session_id TEXT NULL,
                    user_id TEXT NULL,
                    source TEXT NOT NULL,
                    profile TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    text TEXT NOT NULL,
                    recall_profile TEXT NULL,
                    trace_verb TEXT NULL,
                    tags JSONB NULL,
                    concept_evidence JSONB NULL,
                    grounding_state JSONB NULL,
                    redaction JSONB NULL,
                    client_meta JSONB NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_social_room_turns_session_id ON social_room_turns (session_id);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_social_room_turns_corr_id ON social_room_turns (correlation_id);"
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS external_room_messages (
                    event_id TEXT PRIMARY KEY,
                    correlation_id TEXT NULL,
                    platform TEXT NOT NULL,
                    room_id TEXT NOT NULL,
                    thread_id TEXT NULL,
                    direction TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    transport_message_id TEXT NOT NULL,
                    reply_to_message_id TEXT NULL,
                    sender_id TEXT NOT NULL,
                    sender_name TEXT NULL,
                    sender_kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL,
                    observed_at TEXT NOT NULL,
                    transport_ts TEXT NULL,
                    raw_payload JSONB NULL,
                    metadata JSONB NULL,
                    delivery_ok BOOLEAN NULL,
                    delivery_error TEXT NULL,
                    skip_reason TEXT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_external_room_messages_room_id ON external_room_messages (room_id);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_external_room_messages_transport_msg_id ON external_room_messages (transport_message_id);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_external_room_messages_corr_id ON external_room_messages (correlation_id);"
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS external_room_participants (
                    participant_ref TEXT PRIMARY KEY,
                    platform TEXT NOT NULL,
                    room_id TEXT NOT NULL,
                    participant_id TEXT NOT NULL,
                    participant_name TEXT NULL,
                    participant_kind TEXT NOT NULL,
                    last_message_id TEXT NULL,
                    last_seen_at TEXT NOT NULL,
                    metadata JSONB NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_external_room_participants_room_id ON external_room_participants (room_id);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_external_room_participants_platform ON external_room_participants (platform);"
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS journal_entries (
                    entry_id TEXT PRIMARY KEY,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    author TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    title TEXT NULL,
                    body TEXT NOT NULL,
                    source_kind TEXT NULL,
                    source_ref TEXT NULL,
                    correlation_id TEXT NULL
                );
                """
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_journal_entries_created_at ON journal_entries (created_at);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_journal_entries_correlation_id ON journal_entries (correlation_id);"
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS journal_entry_index (
                    entry_id TEXT PRIMARY KEY,
                    created_at TIMESTAMPTZ NOT NULL,
                    author TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    title TEXT NULL,
                    body TEXT NOT NULL,
                    source_kind TEXT NULL,
                    source_ref TEXT NULL,
                    correlation_id TEXT NULL,
                    trigger_kind TEXT NULL,
                    trigger_summary TEXT NULL,
                    conversation_frame TEXT NULL,
                    task_mode TEXT NULL,
                    identity_salience TEXT NULL,
                    answer_strategy TEXT NULL,
                    stance_summary TEXT NULL,
                    active_identity_facets JSONB NULL,
                    active_growth_axes JSONB NULL,
                    active_relationship_facets JSONB NULL,
                    social_posture JSONB NULL,
                    reflective_themes JSONB NULL,
                    active_tensions JSONB NULL,
                    dream_motifs JSONB NULL,
                    response_hazards JSONB NULL
                );
                """
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_journal_entry_index_created_at ON journal_entry_index (created_at);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_journal_entry_index_mode ON journal_entry_index (mode);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_journal_entry_index_source_kind ON journal_entry_index (source_kind);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_journal_entry_index_trigger_kind ON journal_entry_index (trigger_kind);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_journal_entry_index_author ON journal_entry_index (author);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_journal_entry_index_source_ref ON journal_entry_index (source_ref);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_journal_entry_index_correlation_id ON journal_entry_index (correlation_id);"
            )
            ddl(
                "ALTER TABLE journal_entry_index ADD COLUMN IF NOT EXISTS llm_uncertainty JSONB;"
            )
            # 2026-10-13 transport baseline close reasons (TransportBaselineHourlyV1.
            # conditions_closed). create_all does not add columns to an existing
            # table, and _write_row would put the key in the INSERT -- same hazard
            # as orion_biometrics_summary.measurements above.
            ddl(
                "ALTER TABLE IF EXISTS transport_baseline_hourly ADD COLUMN IF NOT EXISTS conditions_closed JSON;"
            )
            # 2026-10-13 degraded replies (TransportBaselineHourlyV1.degraded_count),
            # same hazard. Nullable: rows written before this have no such reading.
            ddl(
                "ALTER TABLE IF EXISTS transport_baseline_hourly ADD COLUMN IF NOT EXISTS degraded_count INTEGER;"
            )
            ddl(
                "ALTER TABLE journal_entry_index ADD COLUMN IF NOT EXISTS llm_mean_logprob DOUBLE PRECISION;"
            )
            ddl(
                "ALTER TABLE journal_entry_index ADD COLUMN IF NOT EXISTS llm_mean_top1_margin DOUBLE PRECISION;"
            )
            ddl(
                "ALTER TABLE journal_entry_index ADD COLUMN IF NOT EXISTS llm_unstable_span_count INTEGER;"
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS evidence_units (
                    unit_id TEXT PRIMARY KEY,
                    unit_kind TEXT NOT NULL,
                    source_family TEXT NOT NULL,
                    source_kind TEXT NOT NULL,
                    source_ref TEXT NOT NULL,
                    correlation_id TEXT NULL,
                    parent_unit_id TEXT NULL,
                    sibling_prev_id TEXT NULL,
                    sibling_next_id TEXT NULL,
                    title TEXT NULL,
                    summary TEXT NULL,
                    body TEXT NULL,
                    facets JSONB NOT NULL DEFAULT '[]'::jsonb,
                    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NULL
                );
                """
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_evidence_units_created_at ON evidence_units (created_at);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_evidence_units_unit_kind ON evidence_units (unit_kind);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_evidence_units_source_family ON evidence_units (source_family);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_evidence_units_source_kind ON evidence_units (source_kind);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_evidence_units_source_ref ON evidence_units (source_ref);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_evidence_units_correlation_id ON evidence_units (correlation_id);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_evidence_units_parent_unit_id ON evidence_units (parent_unit_id);"
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_run (
                    run_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    date TEXT NOT NULL,
                    requested_by TEXT NULL,
                    dry_run TEXT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NULL
                );
                """
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_digest (
                    run_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    date TEXT NOT NULL,
                    executive_summary TEXT NOT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_digest_item (
                    item_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    confidence TEXT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl("CREATE INDEX IF NOT EXISTS idx_world_pulse_digest_item_run_id ON world_pulse_digest_item (run_id);")
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_article (
                    article_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl("CREATE INDEX IF NOT EXISTS idx_world_pulse_article_run_id ON world_pulse_article (run_id);")
            ddl("CREATE INDEX IF NOT EXISTS idx_world_pulse_article_source_id ON world_pulse_article (source_id);")
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_article_cluster (
                    cluster_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    article_count TEXT NOT NULL DEFAULT '0',
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl("CREATE INDEX IF NOT EXISTS idx_world_pulse_cluster_run_id ON world_pulse_article_cluster (run_id);")
            ddl("CREATE INDEX IF NOT EXISTS idx_world_pulse_cluster_category ON world_pulse_article_cluster (category);")
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_claim (
                    claim_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    topic_id TEXT NULL,
                    promotion_status TEXT NOT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_event (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_entity (
                    entity_id TEXT PRIMARY KEY,
                    canonical_name TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_situation_brief (
                    topic_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    tracking_status TEXT NOT NULL,
                    current_assessment TEXT NOT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL
                );
                """
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_situation_change (
                    change_id TEXT PRIMARY KEY,
                    topic_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    change_type TEXT NOT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL
                );
                """
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_learning_delta (
                    learning_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    topic_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL
                );
                """
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_worth_reading (
                    reading_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL
                );
                """
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_worth_watching (
                    watch_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL
                );
                """
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_context_capsule (
                    capsule_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL
                );
                """
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_publish_status (
                    status_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    state TEXT NOT NULL,
                    detail TEXT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS mind_runs (
                    mind_run_id TEXT PRIMARY KEY,
                    correlation_id TEXT NOT NULL,
                    session_id TEXT NULL,
                    trigger TEXT NOT NULL,
                    ok BOOLEAN NOT NULL,
                    error_code TEXT NULL,
                    snapshot_hash TEXT NOT NULL DEFAULT '',
                    router_profile_id TEXT NOT NULL DEFAULT '',
                    result_jsonb JSONB NOT NULL,
                    request_summary_jsonb JSONB NOT NULL,
                    redaction_profile_id TEXT NULL,
                    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_mind_runs_correlation_id ON mind_runs (correlation_id);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_mind_runs_created_at ON mind_runs (created_at_utc DESC);"
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS world_pulse_hub_message (
                    message_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    date TEXT NOT NULL,
                    executive_summary TEXT NOT NULL,
                    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    schema_version TEXT NOT NULL DEFAULT 'v1',
                    created_at TIMESTAMPTZ NOT NULL
                );
                """
            )
            ddl(
                """
                CREATE TABLE IF NOT EXISTS action_outcomes (
                    action_id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    success BOOLEAN NULL,
                    visual_outcome TEXT NULL,
                    surprise DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    observed_at TIMESTAMPTZ NULL,
                    correlation_id TEXT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            ddl(
                "ALTER TABLE action_outcomes ADD COLUMN IF NOT EXISTS visual_outcome TEXT NULL;"
            )
            # Composite covers the read query (WHERE subject=? ORDER BY observed_at DESC);
            # a standalone subject index would be redundant with this prefix.
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_action_outcomes_subject_observed_at ON action_outcomes (subject, observed_at DESC);"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_action_outcomes_correlation_id ON action_outcomes (correlation_id);"
            )
            # drive_audits table (CREATE/ALTER/INDEX boot DDL) removed
            # 2026-08-13, same patch as the Hub Drives Analytics tab removal
            # (docs/superpowers/pr-reports/2026-08-13-remove-hub-drives-
            # analytics-tab-pr.md). Review finding: the table had already
            # been dropped out-of-band (snapshotted first,
            # /tmp/drive_audits_drop_2026-08-13/), but this boot DDL was
            # left in place -- `CREATE TABLE IF NOT EXISTS` unconditionally
            # on every startup would have silently resurrected an empty
            # table on the next orion-sql-writer restart, undoing the drop.
            # The rest of the write-path wiring (worker.py's DriveAuditSQL
            # model/MODEL_MAP/INSERT_ONLY_MODELS entries, settings.py's
            # route-map + subscribe-channel-default entries, .env_example,
            # and orion/bus/channels.yaml's orion:memory:drives:audit entry)
            # was deliberately left in place at that time and fully removed
            # in a same-day follow-up patch (docs/superpowers/pr-reports/
            # 2026-08-13-untangle-drive-audit-sql-writer-pr.md).
            ddl(
                "ALTER TABLE bus_fallback_log ADD COLUMN IF NOT EXISTS created_at_ts TIMESTAMPTZ;"
            )
            conn.exec_driver_sql(
                """
                UPDATE bus_fallback_log
                SET created_at_ts = CASE
                  WHEN created_at IS NULL OR btrim(created_at) = '' THEN NULL
                  WHEN created_at ~ '^\\d{4}-' THEN created_at::timestamptz
                  WHEN created_at ~ '^\\d+(\\.\\d+)?$' THEN to_timestamp(created_at::double precision)
                  ELSE NULL
                END
                WHERE created_at_ts IS NULL;
                """
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_bus_fallback_log_created_at_ts ON bus_fallback_log (created_at_ts);"
            )
            ddl(
                """
                CREATE INDEX IF NOT EXISTS idx_bus_fallback_log_kind_created_at_ts
                ON bus_fallback_log (kind, created_at_ts);
                """
            )
            conn.exec_driver_sql(
                """
                DELETE FROM spark_telemetry st
                WHERE telemetry_id NOT IN (
                  SELECT DISTINCT ON (correlation_id) telemetry_id
                  FROM spark_telemetry
                  WHERE correlation_id IS NOT NULL AND btrim(correlation_id) <> ''
                  ORDER BY correlation_id, timestamp DESC NULLS LAST, telemetry_id ASC
                );
                """
            )
            ddl(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS uq_spark_telemetry_correlation_id
                ON spark_telemetry (correlation_id);
                """
            )
        logger.info("🧬 chat_message correlation/trace columns ensured; boot DDL ran=%d skipped=%d (already satisfied)",
                    ddl.ran, ddl.skipped)
        retention_days = int(getattr(settings, "metacog_trace_retention_days", 0) or 0)
        if retention_days > 0:
            with engine.begin() as conn:
                conn.exec_driver_sql(
                    "DELETE FROM orion_metacognitive_trace WHERE created_at < (NOW() - (%s || ' days')::INTERVAL);",
                    (str(retention_days),),
                )
            logger.info("🧹 Applied metacog trace retention window=%s days", retention_days)
        logger.info(
            "ℹ️ grammar index idx_grammar_events_source_created: apply via "
            "services/orion-sql-db/manual_migration_grammar_atlas.sql (CONCURRENTLY if table is large)"
        )
    except Exception as e:
        logger.warning("chat_message migration warning: %s", e)

    # Walkway camera (2026-09-24): vision_events.stream_id. Its own
    # transaction, NOT the long bootstrap block above -- that block has been
    # seen rolling back whole on a LockNotAvailable, and its single handler
    # only warns. Verified after, not assumed: until the column exists the
    # worker strips stream_id from vision_events writes (the column is
    # deferred on the ORM, so nothing else touches it) and room readers treat
    # those NULL rows as not-room after the legacy cutoff -- fail closed.
    # The manual migration (manual_migration_walkway_camera_v1.sql) is the
    # required deploy step; this is the safety net.
    try:
        with engine.begin() as conn:
            # Skips DDL the catalog already satisfies: ADD COLUMN IF NOT EXISTS and CREATE INDEX IF
            # NOT EXISTS lock the table even when there is nothing to do (orion/db/guarded_ddl.py).
            ddl = GuardedDDL(conn.exec_driver_sql, lambda q: conn.exec_driver_sql(q).fetchall())
            conn.exec_driver_sql("SET LOCAL lock_timeout = '10s';")
            ddl(
                "ALTER TABLE IF EXISTS vision_events ADD COLUMN IF NOT EXISTS stream_id TEXT;"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS vision_events_stream_created_idx "
                "ON vision_events (stream_id, created_at);"
            )
    except Exception as e:
        logger.error("vision_events.stream_id migration failed: %s -- apply "
                     "services/orion-sql-db/manual_migration_walkway_camera_v1.sql", e)
    try:
        from app import worker as _worker

        with engine.connect() as conn:
            has_col = conn.exec_driver_sql(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_name = 'vision_events' AND column_name = 'stream_id';"
            ).first() is not None
        _worker.set_vision_events_stream_id_ready(has_col)
        if not has_col:
            logger.error("vision_events.stream_id MISSING -- vision events are written without a camera "
                         "and room readers will ignore them; apply manual_migration_walkway_camera_v1.sql")
    except Exception as e:
        logger.error("vision_events.stream_id check failed: %s", e)

    check_chat_columns(engine)

    # Deliberately NOT inside the long bootstrap transaction above, and
    # verified rather than assumed. Backs
    # orion/substrate/metacog_trend_signals.py::latest_biometrics_induction_by_node,
    # a LATERAL "newest row per node" read that the Hub's Biometrics card
    # polls every 10s per node.
    #
    # Two reasons this cannot ride along with the block above. First, that
    # block runs ~700 statements under one engine.begin() with a single
    # swallowing handler, so an unrelated earlier failure rolls this index
    # back too. Second -- and this is why the check exists at all -- losing
    # the index does NOT surface as a timeout anywhere: measured live
    # 2026-09-03, the read still completes in 163ms (1 node) / 422ms (3
    # nodes) with every index path disabled, well inside the Hub's 2000ms
    # statement_timeout. It just quietly seq-scans a 247MB table six times a
    # minute forever. Nothing else would ever report it, so this says so.
    try:
        with engine.begin() as conn:
            # Skips DDL the catalog already satisfies: ADD COLUMN IF NOT EXISTS and CREATE INDEX IF
            # NOT EXISTS lock the table even when there is nothing to do (orion/db/guarded_ddl.py).
            ddl = GuardedDDL(conn.exec_driver_sql, lambda q: conn.exec_driver_sql(q).fetchall())
            ddl(
                "CREATE INDEX IF NOT EXISTS orion_biometrics_induction_node_ts_idx "
                "ON orion_biometrics_induction (node, timestamp DESC);"
            )
        with engine.connect() as conn:
            present = conn.exec_driver_sql(
                "SELECT 1 FROM pg_indexes "
                "WHERE indexname = 'orion_biometrics_induction_node_ts_idx';"
            ).first()
        if present:
            logger.info("🔎 orion_biometrics_induction_node_ts_idx present")
        else:
            logger.error(
                "orion_biometrics_induction_node_ts_idx MISSING after CREATE INDEX -- "
                "latest_biometrics_induction_by_node will silently sequential-scan "
                "orion_biometrics_induction on every Hub biometrics poll"
            )
    except Exception as e:
        logger.error("biometrics induction index migration failed: %s", e)

    # Own transaction + verify (same hazard as biometrics induction index above).
    # Backs orion/grammar/act_ledger.py::_juniper_chat_in_window (issue #4295 quiet void):
    # EXISTS over ingress hops in (opened_at, horizon_at]. Live 2026-12-07: seq scan of
    # ~198k rows took 227s (Orion PR #4532 r2); SQL_WRITER_DB_STATEMENT_TIMEOUT_MS=30000
    # cancels the probe, _isolated returns unread, quiet void never fires. Partial index
    # on ingress seq-0 by ts makes the window probe an index range.
    try:
        with engine.begin() as conn:
            ddl = GuardedDDL(conn.exec_driver_sql, lambda q: conn.exec_driver_sql(q).fetchall())
            ddl(
                "CREATE INDEX IF NOT EXISTS cockpit_turn_sighting_ingress_ts_idx "
                "ON cockpit_turn_sighting (ts) "
                "WHERE stage = 'ingress' AND seq = 0;"
            )
        with engine.connect() as conn:
            present = conn.exec_driver_sql(
                "SELECT 1 FROM pg_indexes "
                "WHERE indexname = 'cockpit_turn_sighting_ingress_ts_idx';"
            ).first()
        if present:
            logger.info("🔎 cockpit_turn_sighting_ingress_ts_idx present")
        else:
            logger.error(
                "cockpit_turn_sighting_ingress_ts_idx MISSING after CREATE INDEX -- "
                "output_used quiet-void probe will hit statement_timeout and never void"
            )
    except Exception as e:
        logger.error("cockpit_turn_sighting ingress ts index migration failed: %s", e)

    # Deliberately NOT inside the long bootstrap transaction above (review
    # finding). That block runs ~700 statements under one engine.begin() with a
    # single swallowing handler, so any earlier statement failing rolls the
    # whole thing back -- including this ALTER -- while
    # app/models/chat_response_feedback.py has ALREADY declared the column. The
    # ORM would then put target_artifact_ref in every INSERT, Postgres would
    # raise UndefinedColumn, only IntegrityError is handled downstream, and ALL
    # chat feedback persistence would stop with a green health check and one
    # warning line among hundreds. Its own transaction, its own handler.
    try:
        with engine.begin() as conn:
            # Skips DDL the catalog already satisfies: ADD COLUMN IF NOT EXISTS and CREATE INDEX IF
            # NOT EXISTS lock the table even when there is nothing to do (orion/db/guarded_ddl.py).
            ddl = GuardedDDL(conn.exec_driver_sql, lambda q: conn.exec_driver_sql(q).fetchall())
            ddl(
                "ALTER TABLE chat_response_feedback "
                "ADD COLUMN IF NOT EXISTS target_artifact_ref TEXT NULL;"
            )
            ddl(
                "CREATE INDEX IF NOT EXISTS idx_chat_response_feedback_artifact_ref "
                "ON chat_response_feedback (target_artifact_ref);"
            )
    except Exception as e:
        logger.warning("chat_response_feedback artifact_ref migration warning: %s", e)

    # Own transaction, own handler -- same hazard as the chat_response_feedback ALTER
    # above. app/models/biometrics_cluster.py has ALREADY declared measurements_by_node,
    # so the moment this deploys, _write_row's generic key-to-column filter puts it in
    # every INSERT for BiometricsClusterSQL. Against a live Postgres without the column
    # that is UndefinedColumn -> ProgrammingError, and only IntegrityError is handled
    # downstream -- so ALL biometrics-cluster persistence would stop, not just the new
    # field, while the bus publish and the Hub's wattage cards keep looking healthy.
    try:
        with engine.begin() as conn:
            # Skips DDL the catalog already satisfies: ADD COLUMN IF NOT EXISTS and CREATE INDEX IF
            # NOT EXISTS lock the table even when there is nothing to do (orion/db/guarded_ddl.py).
            ddl = GuardedDDL(conn.exec_driver_sql, lambda q: conn.exec_driver_sql(q).fetchall())
            ddl(
                "ALTER TABLE IF EXISTS orion_biometrics_cluster "
                "ADD COLUMN IF NOT EXISTS measurements_by_node JSONB;"
            )
    except Exception as e:
        logger.warning("orion_biometrics_cluster measurements_by_node migration warning: %s", e)

    # 2026-09-10 (docs/superpowers/specs/2026-09-10-self-report-tool-discipline-design.md,
    # "Observability, prerequisite to trusting either patch"). Same
    # UndefinedColumn hazard as every block above: ChatStanceBeliefLogSQL now
    # declares interaction_regime/task_mode, so the moment this deploys,
    # _write_row's generic key-to-column filter puts them in every
    # chat_stance_belief_log INSERT. Against a live Postgres without the
    # columns that is UndefinedColumn -> ProgrammingError, which the handlers
    # here do not catch -- ALL chat_stance_belief_log persistence (not just
    # the new fields) would stop while the bus publish kept looking healthy.
    try:
        with engine.begin() as conn:
            # Skips DDL the catalog already satisfies: ADD COLUMN IF NOT EXISTS and CREATE INDEX IF
            # NOT EXISTS lock the table even when there is nothing to do (orion/db/guarded_ddl.py).
            ddl = GuardedDDL(conn.exec_driver_sql, lambda q: conn.exec_driver_sql(q).fetchall())
            ddl(
                "ALTER TABLE IF EXISTS chat_stance_belief_log "
                "ADD COLUMN IF NOT EXISTS interaction_regime TEXT;"
            )
            ddl(
                "ALTER TABLE IF EXISTS chat_stance_belief_log "
                "ADD COLUMN IF NOT EXISTS task_mode TEXT;"
            )
    except Exception as e:
        logger.warning("chat_stance_belief_log interaction_regime/task_mode migration warning: %s", e)

    # Epic 0a: raw classifier vs effective regime/mode. Same UndefinedColumn
    # hazard as the block above — a missing column fails every insert, not
    # just the classification rows. Literals here (not a loop over an import)
    # so test_boot_ddl_guarded can see every guarded statement.
    try:
        with engine.begin() as conn:
            ddl = GuardedDDL(conn.exec_driver_sql, lambda q: conn.exec_driver_sql(q).fetchall())
            ddl(
                "ALTER TABLE IF EXISTS chat_stance_belief_log "
                "ADD COLUMN IF NOT EXISTS raw_interaction_regime TEXT;"
            )
            ddl(
                "ALTER TABLE IF EXISTS chat_stance_belief_log "
                "ADD COLUMN IF NOT EXISTS raw_task_mode TEXT;"
            )
            ddl(
                "ALTER TABLE IF EXISTS chat_stance_belief_log "
                "ADD COLUMN IF NOT EXISTS classification_mutated BOOLEAN;"
            )
    except Exception as e:
        logger.warning("chat_stance_belief_log classification mutation migration warning: %s", e)

    # Epic 1: needs_self_model_check. Same UndefinedColumn hazard — a missing
    # column fails every belief insert. Literal here so the boot guard can
    # see the statement. Matches NEEDS_SELF_MODEL_CHECK_COLUMN_DDL.
    # Fail boot loud (Orion PR #4533 r3): warn-and-continue left every stance
    # belief insert dark if the ALTER never landed.
    try:
        with engine.begin() as conn:
            ddl = GuardedDDL(conn.exec_driver_sql, lambda q: conn.exec_driver_sql(q).fetchall())
            ddl(
                "ALTER TABLE IF EXISTS chat_stance_belief_log "
                "ADD COLUMN IF NOT EXISTS needs_self_model_check BOOLEAN;"
            )
            present = conn.exec_driver_sql(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_name = 'chat_stance_belief_log' "
                "AND column_name = 'needs_self_model_check'"
            ).fetchone()
            if present is None:
                raise RuntimeError(
                    "chat_stance_belief_log.needs_self_model_check missing after ALTER"
                )
    except Exception as e:
        logger.error(
            "chat_stance_belief_log needs_self_model_check migration failed: %s", e
        )
        raise

    # drive_audits retention startup job removed 2026-08-13 (same patch that
    # fully untangled DriveAuditSQL's write path) -- the table and its boot
    # DDL are both gone, so a DELETE against it was dead weight even guarded
    # by the try/except. See settings.py for the matching field removal.

    # NO STARTUP RETENTION PASS. Deliberate, 2026-08-20 -- this used to be four synchronous
    # blocking blocks here (grammar_events, grammar_edges, grammar_atoms,
    # substrate_organ_emissions), each with 100-batch/120s caps.
    #
    # Three problems, all measured live:
    #   1. It ran on the event loop, before `svc.start()` below, so it delayed not just
    #      readiness but the BUS SUBSCRIPTION, which is a far worse failure than retention
    #      starting a minute late. The ~260s figure is carried forward from
    #      docs/superpowers/pr-reports/2026-08-20-grammar-retention-periodic-pr.md ("observed
    #      ~260s across four tables"), not re-measured here -- the old container is gone. What
    #      IS measured on this branch: boot is now 4.6s (container start 17:34:15.209 ->
    #      "Application startup complete" 17:34:19.844).
    #   2. It could not converge anyway. Retention that runs only at process start deletes a
    #      fixed amount per restart against continuous arrival; that is the entire reason
    #      app/grammar_retention_loop.py exists.
    #   3. It was drifting out of step with the periodic path. It hand-listed four tables
    #      while GRAMMAR_RETENTION_TABLES had six, so grammar_traces and
    #      substrate_proposal_frames were startup-exempt by omission and the divergence had to
    #      be pinned by a test rather than being impossible.
    #
    # The periodic loop reaches the same steady state within one interval of boot and, with
    # the cycle budget below, is strictly more capable than the startup pass ever was. One
    # retention path, not two.
    task: asyncio.Task | None = None
    write_health_task: asyncio.Task | None = None
    gpu_pool_event_stream_task: asyncio.Task | None = None
    gpu_pool_event_queue = None
    if settings.orion_bus_enabled:
        svc = build_hunter()
        logger.info("🚀 starting Hunter")
        logger.info("🧲 sql-writer subscribing to channels: %s", settings.effective_subscribe_channels)
        task = asyncio.create_task(svc.start())
        # #3920: gpu_pool_events from the durable stream, not pub/sub (app/durable_stream_intake.py).
        if settings.gpu_pool_event_stream_enabled:
            from app.durable_stream_intake import DurableStreamIntake
            from app.worker import handle_envelope as _handle_envelope
            from orion.core.bus.work_queue import RedisStreamWorkQueue

            # RedisStreamWorkQueue logs every read and ack at INFO; ~33k pool events a day.
            _quiet = logging.getLogger("sql-writer.durable_stream_intake.queue")
            _quiet.setLevel(logging.WARNING)
            # Socket timeouts + keepalive: a half-open connection must not hang XREADGROUP (BLOCK 5 s)
            # forever with no error. socket_timeout stays above the block time.
            import redis.asyncio as _aioredis
            _pool_event_client = _aioredis.from_url(
                settings.orion_bus_url, decode_responses=False, socket_timeout=15, socket_connect_timeout=5,
                socket_keepalive=True, health_check_interval=30,
            )
            gpu_pool_event_queue = RedisStreamWorkQueue(settings.orion_bus_url, client=_pool_event_client,
                                                        logger_=_quiet)

            async def _gpu_pool_event_handler(env):
                await _handle_envelope(env, bus=svc.bus)

            gpu_pool_event_intake = DurableStreamIntake(
                queue=gpu_pool_event_queue,
                stream=settings.gpu_pool_event_stream_key,
                group=settings.gpu_pool_event_stream_group,
                consumer=f"sql-writer-{settings.node_name or 'athena'}",
                dlq_stream=settings.gpu_pool_event_stream_dlq,
                handler=_gpu_pool_event_handler,
                dlq_after_sec=settings.gpu_pool_event_stream_dlq_after_sec,
            )
            gpu_pool_event_stream_task = asyncio.create_task(gpu_pool_event_intake.run_forever())
            logger.info("gpu_pool_event stream intake ON stream=%s group=%s",
                        settings.gpu_pool_event_stream_key, settings.gpu_pool_event_stream_group)
        else:
            logger.info("gpu_pool_event stream intake OFF: pub/sub orion:gpu_pool:event "
                        "(SQL_WRITER_GPU_POOL_EVENT_STREAM_ENABLED=false)")
        # Storage-write organ: the writer's own per-window write outcomes on
        # orion:grammar:event (app/write_health.py). Publishes through the
        # Hunter's own bus connection; a window published before it connects is
        # dropped with a warning, never queued.
        if settings.sql_writer_write_health_enabled:
            from app import write_health
            from app.worker import grammar_queue_snapshot

            write_health.set_enabled(True)
            write_health_task = asyncio.create_task(
                write_health.run_window_publisher(
                    lambda: svc.bus,
                    writer_node=settings.node_name,
                    window_sec=settings.sql_writer_write_health_window_sec,
                    queue_depth=lambda: int(grammar_queue_snapshot().get("total_depth") or 0),
                )
            )
            logger.info(
                "storage-write organ ON window_sec=%s writer=%s",
                settings.sql_writer_write_health_window_sec,
                settings.node_name,
            )
        else:
            logger.info("storage-write organ OFF (SQL_WRITER_WRITE_HEALTH_ENABLED=false)")
    else:
        logger.warning("Bus disabled; writer will be idle.")

    # Backlog watcher for bus_fallback_log. Independent of orion_bus_enabled on
    # purpose: the rows it reads are already in Postgres, and a writer with the
    # bus disabled still has a backlog worth reporting.
    watch_task: asyncio.Task | None = None
    if settings.sql_writer_fallback_watch_enabled:
        from app.fallback_watch import fallback_watch_loop

        watch_task = asyncio.create_task(fallback_watch_loop(settings))
    else:
        logger.warning(
            "bus_fallback_log backlog watcher DISABLED "
            "(SQL_WRITER_FALLBACK_WATCH_ENABLED=false); unrouted events will accumulate silently"
        )

    # Periodic retention. Retention itself already existed and worked per-run; its only
    # trigger was process start, so it could never converge against continuous arrival.
    # See app/grammar_retention_loop.py for the measured numbers.
    retention_task: asyncio.Task | None = None
    if float(getattr(settings, "grammar_retention_interval_sec", 0.0) or 0.0) > 0:
        from app.grammar_retention_loop import grammar_retention_loop

        retention_task = asyncio.create_task(grammar_retention_loop(settings))
    else:
        logger.warning(
            "periodic grammar retention DISABLED (GRAMMAR_RETENTION_INTERVAL_SEC=0); "
            "retention runs only at startup, which cannot keep up with arrival"
        )

    # Act ledger (rung 2): materialise act events + grade closed acts; resolver closes by horizon.
    from orion.grammar.act_ledger import configure_act_energy_cost, configure_act_workspace_binding
    from orion.grammar.ledger import configure_act_ledger

    configure_act_ledger(bool(getattr(settings, "sql_writer_act_ledger_enabled", True)))
    configure_act_workspace_binding(bool(getattr(settings, "sql_writer_act_workspace_binding_enabled", True)))
    configure_act_energy_cost(bool(getattr(settings, "sql_writer_act_energy_cost_enabled", True)))
    from orion.grammar.act_ledger import configure_body_traverse_posterior

    configure_body_traverse_posterior(bool(getattr(settings, "orion_body_traverse_posterior", False)))
    from orion.grammar.act_ledger import configure_world_body_stamp_max_age

    configure_world_body_stamp_max_age(
        float(getattr(settings, "attention_world_body_stamp_max_age_sec", 360.0))
    )
    from orion.grammar.reply_base_rate import configure_reply_base_rate

    configure_reply_base_rate(bool(getattr(settings, "sql_writer_act_reply_base_rate_enabled", True)))
    from orion.grammar.act_ledger import set_rest_lookup
    from orion.rest_mode.store import RestReader

    # Rest mode (orion/rest_mode): an act that made nothing while Orion's model host was powered down on purpose is void.
    set_rest_lookup(RestReader(settings.orion_bus_url).llm_rest_share)
    act_resolver_task: asyncio.Task | None = None
    if bool(getattr(settings, "sql_writer_act_ledger_enabled", True)) and float(
            getattr(settings, "sql_writer_act_resolver_interval_sec", 0.0) or 0.0) > 0:
        from app.act_resolver_loop import act_resolver_loop

        act_resolver_task = asyncio.create_task(act_resolver_loop(settings))
    else:
        logger.info("act ledger resolver DISABLED (SQL_WRITER_ACT_LEDGER_ENABLED / SQL_WRITER_ACT_RESOLVER_INTERVAL_SEC)")
    # World-action settle scoring (moved from the retired feedback runtime, 2026-11-04). The loop
    # itself logs DISABLED and returns when SQL_WRITER_WORLD_SETTLEMENT_INTERVAL_SEC <= 0.
    from app.world_settlement_loop import world_settlement_loop

    world_settlement_task: asyncio.Task | None = asyncio.create_task(world_settlement_loop(settings))

    # Hourly kWh per Orion power source, kept after raw watts are pruned (Hub Orion energy tab).
    from app.orion_energy_rollup import orion_energy_rollup_loop

    orion_energy_rollup_task: asyncio.Task | None = asyncio.create_task(orion_energy_rollup_loop(settings))

    # Hourly rest / sponsored / metered / unattributed energy per host (energy allowance input).
    from app.orion_energy_attribution import orion_energy_attribution_loop

    orion_energy_attribution_task: asyncio.Task | None = asyncio.create_task(orion_energy_attribution_loop(settings))

    # Body economy weight source (a): act -> output -> cited arc -> decision (read-only rollup).
    from app.act_downstream_use import act_downstream_use_loop

    act_downstream_use_task: asyncio.Task | None = asyncio.create_task(act_downstream_use_loop(settings))

    # Goal episode verdicts (act consequence bets Patch 2): completed / failed / void + the failure discount state.
    # The loop itself logs DISABLED and returns when FIELD_GOAL_VERDICT_INTERVAL_SEC <= 0.
    from app.field_goal_verdict import field_goal_verdict_loop

    field_goal_verdict_task: asyncio.Task | None = asyncio.create_task(field_goal_verdict_loop(settings))

    # Replays events shed with error='grammar queue full' back into the ledger once the
    # grammar lanes are idle. See app/grammar_fallback_drain.py.
    drain_task: asyncio.Task | None = None
    if float(getattr(settings, "sql_writer_grammar_drain_interval_sec", 0.0) or 0.0) > 0:
        from app.grammar_fallback_drain import grammar_fallback_drain_loop

        drain_task = asyncio.create_task(grammar_fallback_drain_loop(settings))
    else:
        logger.warning(
            "grammar fallback drain DISABLED (SQL_WRITER_GRAMMAR_DRAIN_INTERVAL_SEC=0); "
            "events shed on queue overflow stay in bus_fallback_log"
        )

    # Object-permanence sweep -- see app/vision_object_permanence.py. Timer-
    # driven because a departure is a non-event: nothing frame-triggered can
    # ever detect one.
    vision_permanence_task: asyncio.Task | None = None
    if float(getattr(settings, "vision_permanence_sweep_interval_sec", 0.0) or 0.0) > 0:
        from app.vision_object_permanence_loop import vision_object_permanence_loop

        vision_permanence_task = asyncio.create_task(vision_object_permanence_loop(settings))
    else:
        logger.info(
            "vision object-permanence sweep DISABLED (VISION_PERMANENCE_SWEEP_INTERVAL_SEC=0)"
        )

    # Walkway camera reducers -- see app/vision_individuals.py and
    # app/vision_rhythm.py. Both are clocked (absence and "the usual thing did
    # not happen" are non-events) and back off with a clear log line while the
    # walkway migration is not applied.
    vision_individuals_task: asyncio.Task | None = None
    if float(getattr(settings, "vision_individuals_interval_sec", 0.0) or 0.0) > 0:
        from app.vision_individuals_loop import vision_individuals_loop

        vision_individuals_task = asyncio.create_task(vision_individuals_loop(settings))
    else:
        logger.info("vision individuals reducer DISABLED (VISION_INDIVIDUALS_INTERVAL_SEC=0)")
    # Hub's "delete saved pictures" and the per-camera expiry (app/vision_saved_delete_loop.py, issue #5753).
    from app.vision_saved_delete_loop import vision_saved_delete_loop

    vision_saved_delete_task = asyncio.create_task(vision_saved_delete_loop(settings))
    vision_rhythm_task: asyncio.Task | None = None
    if float(getattr(settings, "vision_rhythm_interval_sec", 0.0) or 0.0) > 0:
        from app.vision_rhythm_loop import vision_rhythm_loop

        vision_rhythm_task = asyncio.create_task(vision_rhythm_loop(settings))
    else:
        logger.info("vision rhythm learner DISABLED (VISION_RHYTHM_INTERVAL_SEC=0)")
    vision_expect_task: asyncio.Task | None = None
    # Only alongside the rhythm loop: with the learner off, nothing grades or
    # emits expectations, and a refresh would steer on stale open windows.
    if vision_rhythm_task is not None and float(
            getattr(settings, "vision_expect_refresh_interval_sec", 0.0) or 0.0) > 0:
        from app.vision_rhythm_loop import vision_expect_refresh_loop

        vision_expect_task = asyncio.create_task(vision_expect_refresh_loop(settings))
    else:
        logger.info("vision expect-key refresh DISABLED (VISION_EXPECT_REFRESH_INTERVAL_SEC=0)")

    # Walkway motion stories (app/vision_motion_loop.py). Hub-only until
    # Juniper's spot-check passes; nothing in Orion's cognition reads them.
    vision_motion_task: asyncio.Task | None = None
    if bool(getattr(settings, "vision_motion_stories_enabled", False)) and float(
            getattr(settings, "vision_motion_story_interval_sec", 0.0) or 0.0) > 0:
        from app.vision_motion_loop import vision_motion_loop

        vision_motion_task = asyncio.create_task(vision_motion_loop(settings))
    else:
        logger.info("vision motion stories DISABLED (VISION_MOTION_STORIES_ENABLED=false or interval 0)")

    # One frame per camera per hour, kept N days (app/vision_hourly_frames.py).
    vision_hourly_frames_task: asyncio.Task | None = None
    if bool(getattr(settings, "vision_hourly_frames_enabled", False)) and float(
            getattr(settings, "vision_hourly_frames_interval_sec", 0.0) or 0.0) > 0:
        from app.vision_hourly_frames import vision_hourly_frames_loop

        vision_hourly_frames_task = asyncio.create_task(vision_hourly_frames_loop(settings))
    else:
        logger.info("vision hourly frames DISABLED (VISION_HOURLY_FRAMES_ENABLED=false or interval 0)")

    # Walkway rollups by hour/day/week/month (app/vision_rollup_loop.py).
    vision_rollup_task: asyncio.Task | None = None
    if bool(getattr(settings, "vision_rollup_enabled", False)) and float(
            getattr(settings, "vision_rollup_interval_sec", 0.0) or 0.0) > 0:
        from app.vision_rollup_loop import vision_rollup_loop

        vision_rollup_task = asyncio.create_task(vision_rollup_loop(settings))
    else:
        logger.info("vision rollups DISABLED (VISION_ROLLUP_ENABLED=false or interval 0)")

    # Street continuity across the door and walkway cameras (app/vision_handoff_loop.py).
    vision_handoff_task: asyncio.Task | None = None
    if bool(getattr(settings, "vision_handoff_enabled", False)) and float(
            getattr(settings, "vision_handoff_interval_sec", 0.0) or 0.0) > 0:
        from app.vision_handoff_loop import vision_handoff_loop

        vision_handoff_task = asyncio.create_task(vision_handoff_loop(settings))
    else:
        logger.info("vision handoff loop DISABLED (VISION_HANDOFF_ENABLED=false or interval 0)")
    # Attention as the want competition, patch 2: each open camera ask posts an event want to the
    # body economy (app/ask_event_wants.py). Shadow; Prime reads the funded ones.
    ask_event_wants_task: asyncio.Task | None = None
    if float(getattr(settings, "ask_event_wants_interval_sec", 0.0) or 0.0) > 0:
        from app.ask_event_wants import ask_event_wants_loop

        ask_event_wants_task = asyncio.create_task(ask_event_wants_loop(settings))
    else:
        logger.info("ask event wants loop DISABLED (ASK_EVENT_WANTS_INTERVAL_SEC=0)")
    # Office sessions: one row per visit to a room camera (app/vision_office_sessions_loop.py).
    vision_office_sessions_task: asyncio.Task | None = None
    if bool(getattr(settings, "vision_office_sessions_enabled", False)) and float(
            getattr(settings, "vision_office_sessions_interval_sec", 0.0) or 0.0) > 0:
        from app.vision_office_sessions_loop import vision_office_sessions_loop

        vision_office_sessions_task = asyncio.create_task(vision_office_sessions_loop(settings))
    else:
        logger.info("vision office sessions DISABLED (VISION_OFFICE_SESSIONS_ENABLED=false or interval 0)")

    try:
        yield
    finally:
        pending = [
            t for t in (task, gpu_pool_event_stream_task, write_health_task, watch_task, retention_task, drain_task, vision_permanence_task,
                        vision_individuals_task, vision_saved_delete_task, vision_rhythm_task, vision_expect_task, act_resolver_task, world_settlement_task,
                        vision_motion_task, vision_rollup_task, vision_handoff_task, orion_energy_rollup_task,
                        orion_energy_attribution_task, vision_hourly_frames_task,
                        act_downstream_use_task, ask_event_wants_task, vision_office_sessions_task,
                        field_goal_verdict_task)
            if t is not None
        ]
        for background in pending:
            background.cancel()
        if pending:
            # gather(return_exceptions=True) rather than a loop of
            # `suppress(Exception)`: CancelledError derives from BaseException,
            # not Exception, so suppress(Exception) does NOT catch it. The bus
            # chassis's start() has no CancelledError handler, so awaiting it
            # re-raised out of the loop and the SECOND task was never cancelled
            # at all -- left pending at loop close, possibly mid-DB-query.
            await asyncio.gather(*pending, return_exceptions=True)
        if gpu_pool_event_queue is not None:
            try:
                await gpu_pool_event_queue.close()
                await gpu_pool_event_queue.client.aclose()   # our own client: the queue does not own it
            except Exception:  # noqa: BLE001 -- shutdown best-effort
                logger.warning("gpu_pool_event stream queue close failed", exc_info=True)


app = FastAPI(
    title=settings.service_name,
    version=settings.service_version,
    lifespan=lifespan,
)

app.include_router(notify_router, prefix="/api/notify-read", tags=["notify-read"])

@app.get("/health")
def health():
    from app.grammar_truth import build_grammar_operational_snapshot

    snap = build_grammar_operational_snapshot()
    route_map_degraded = settings.route_map_degraded
    return {
        "ok": snap["ok"] and not route_map_degraded,
        "degraded": bool(snap["degraded"] or route_map_degraded),
        "route_map_degraded": route_map_degraded,
        "service": settings.service_name,
        "version": settings.service_version,
    }


@app.get("/act/ledger")
def act_ledger(days: float = 7.0):
    """Act ledger debug surface (rung 2): per (verb, actor) opened/closed/expired,
    share closed inside the horizon, outcome rate vs predicted, mean |error|."""
    from app.db import session_factory
    from orion.grammar.act_ledger import ledger_summary

    sess = session_factory()
    try:
        return ledger_summary(sess, days=max(0.01, min(float(days), 90.0)))
    finally:
        sess.close()


@app.get("/grammar/truth")
def grammar_truth():
    from app.grammar_truth import build_grammar_truth_snapshot

    return build_grammar_truth_snapshot()
