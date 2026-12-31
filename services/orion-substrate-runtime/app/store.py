from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from datetime import datetime, timedelta, timezone
from typing import Any, NamedTuple


class EndogenousCuriosityPersistResult(NamedTuple):
    """Result of writing one endogenous curiosity candidate set."""

    candidate_set_id: str
    gate_lineage_persisted: bool

logger = logging.getLogger("orion.substrate.store")

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from psycopg2.extras import Json

from app.settings import Settings, get_settings
from app.cursor_gaps import TailSeedRecord, record_tail_seed
from orion.schemas.biometrics_projection import (
    ActiveNodePressureProjectionV1,
    NodeBiometricsProjectionV1,
)
from orion.schemas.execution_projection import ExecutionTrajectoryProjectionV1
from orion.schemas.transport_projection import TransportBusProjectionV1
from orion.schemas.grammar import GrammarEventV1
from orion.schemas.organ_emission import OrganEmissionV1
from orion.schemas.reduction_receipt import ReductionReceiptV1
from orion.schemas.codebase_delta import CodebaseDeltaV1
from orion.substrate.prediction_error import CodebaseMassBaseline, PerceptionEmbeddingBaseline
from orion.vision.stream_ids import is_url_like, strip_userinfo
from orion.core.schemas.substrate_episodes import EpisodeSummaryV1
from orion.schemas.attention_frame import AttentionBroadcastProjectionV1
from orion.schemas.attention_self_model import AttentionSelfModelV1
from orion.schemas.field_attention_frame import FieldAttentionFrameV1
from orion.schemas.system_one_appraisal import SystemOneAppraisalFrameV1

from orion.substrate.biometrics_loop.constants import GRAMMAR_CURSOR_NAME
from orion.substrate.execution_loop.constants import (
    EXECUTION_GRAMMAR_CURSOR_NAME,
    EXECUTION_SOURCE_SERVICES,
)
from orion.substrate.transport_loop.constants import (
    TRANSPORT_BUS_PROJECTION_ID,
    TRANSPORT_GRAMMAR_CURSOR_NAME,
    TRANSPORT_SOURCE_SERVICE,
)
from orion.substrate.chat_loop.constants import (
    CHAT_GRAMMAR_CURSOR_NAME,
    CHAT_SOURCE_SERVICE,
    CHAT_TRACE_PREFIX,
)
from orion.schemas.chat_projection import ChatSessionProjectionV1
from orion.substrate.route_loop.constants import (
    ROUTE_GRAMMAR_CURSOR_NAME,
    ROUTE_SOURCE_SERVICE,
    ROUTE_TRACE_PREFIX,
)
from orion.schemas.route_projection import RouteArbitrationProjectionV1
from orion.schemas.llm_inference_projection import LlmInferenceProjectionV1
from orion.schemas.vision_organ_projection import VisionOrganProjectionV1
from orion.substrate.vision_organ_loop.constants import (
    VISION_ORGAN_GRAMMAR_CURSOR_NAME,
    VISION_ORGAN_PROJECTION_ID,
    VISION_ORGAN_SOURCE_SERVICE,
    VISION_ORGAN_TRACE_PREFIX,
)
from orion.substrate.llm_inference_loop.constants import (
    LLM_INFERENCE_GRAMMAR_CURSOR_NAME,
    LLM_INFERENCE_PROJECTION_ID,
    LLM_INFERENCE_SOURCE_SERVICE,
    LLM_INFERENCE_TRACE_PREFIX,
)
from orion.schemas.storage_write_projection import StorageWriteProjectionV1
from orion.substrate.storage_write_loop.constants import (
    STORAGE_WRITE_GRAMMAR_CURSOR_NAME,
    STORAGE_WRITE_PROJECTION_ID,
    STORAGE_WRITE_SOURCE_SERVICE,
    STORAGE_WRITE_TRACE_PREFIX,
)

EXECUTION_GRAMMAR_SOURCE_SERVICES = tuple(EXECUTION_SOURCE_SERVICES)

GRAMMAR_CURSOR_REGISTRY: dict[str, tuple[tuple[str, ...], str]] = {
    GRAMMAR_CURSOR_NAME: (("orion-biometrics",), "biometrics.node:"),
    EXECUTION_GRAMMAR_CURSOR_NAME: (EXECUTION_GRAMMAR_SOURCE_SERVICES, "cortex.exec:"),
    TRANSPORT_GRAMMAR_CURSOR_NAME: (("orion-bus",), "bus.transport:"),
    CHAT_GRAMMAR_CURSOR_NAME: ((CHAT_SOURCE_SERVICE,), "hub.chat:"),
    ROUTE_GRAMMAR_CURSOR_NAME: ((ROUTE_SOURCE_SERVICE,), ROUTE_TRACE_PREFIX),
    LLM_INFERENCE_GRAMMAR_CURSOR_NAME: ((LLM_INFERENCE_SOURCE_SERVICE,), LLM_INFERENCE_TRACE_PREFIX),
    STORAGE_WRITE_GRAMMAR_CURSOR_NAME: ((STORAGE_WRITE_SOURCE_SERVICE,), STORAGE_WRITE_TRACE_PREFIX),
    VISION_ORGAN_GRAMMAR_CURSOR_NAME: ((VISION_ORGAN_SOURCE_SERVICE,), VISION_ORGAN_TRACE_PREFIX),
}
from orion.substrate.biometrics_loop.lineage import emission_touches_node, receipt_touches_node
from orion.substrate.receipts.retention import (
    ReceiptRetentionSettings,
    classify_receipt,
    compact_receipt_json,
    payload_byte_length,
    payload_fingerprint,
    primary_delta_id,
    primary_event_id,
    primary_reducer_name,
    retention_expires_at,
)


def _sanitize_url_stream_id(stream_id: str) -> str:
    """Last line of defense for substrate_perception_embedding_baseline:
    a stream_id is a camera name, never a source URL. The caller already
    resolves a name (orion.vision.stream_ids.safe_camera_name); if a URL
    still arrives, its userinfo (the camera password) is stripped before it
    can be written or queried. Walkway spec 2026-09-22: ~480k rows were
    written with the full RTSP URL, password included."""
    if is_url_like(stream_id):
        logger.warning("substrate_perception_baseline_url_stream_id_sanitized")
        return strip_userinfo(stream_id)
    return stream_id


class AlarmReadMisuse(Exception):
    """A caller passed a non-alarm node to the alarm-only read SQL. A code bug, never a DB outage:
    a caller logs it apart from a transient read failure (#4187 Orion r1 Q4).

    A direct Exception subclass on purpose, not a ValueError: worker.py has many
    ``except ValueError`` blocks for bad input, and one of them around a future alarm read
    would swallow this bug as a routine parse failure."""


def _require_alarm_signal_node(node_id: str) -> None:
    """The alarm read SQL carries no scale predicate, so it is for the alarms only. A camera's
    history is read current scale only (PE retire Patch 3)."""
    from orion.substrate.signal_history import SIGNAL_KIND_ALARM, signal_kind_for

    if signal_kind_for(node_id) != SIGNAL_KIND_ALARM:
        raise AlarmReadMisuse(f"alarm signal-history SQL is for alarm nodes only, not {node_id!r}")


def _retention_settings_from_app(settings: Settings) -> ReceiptRetentionSettings:
    return ReceiptRetentionSettings(
        success_minutes=settings.receipt_retention_success_minutes,
        error_hours=settings.receipt_retention_error_hours,
        full_payload_success=settings.receipt_full_payload_success,
        full_payload_sample_rate=settings.receipt_full_payload_sample_rate,
    )


def _build_receipt_insert_params(
    receipt: ReductionReceiptV1,
    *,
    retention_settings: ReceiptRetentionSettings,
    rng_value: float,
    force_metadata: bool,
    now: datetime | None = None,
) -> dict[str, Any]:
    clock = now or datetime.now(timezone.utc)
    if clock.tzinfo is None:
        clock = clock.replace(tzinfo=timezone.utc)

    classification = classify_receipt(
        receipt, settings=retention_settings, rng_value=rng_value
    )
    is_full = classification.is_full_payload and not force_metadata
    receipt_json = compact_receipt_json(receipt, is_full_payload=is_full)
    if force_metadata and classification.receipt_kind != "error":
        is_full = False
        receipt_json = compact_receipt_json(receipt, is_full_payload=False)

    expires_at = retention_expires_at(
        classification, settings=retention_settings, now=clock
    )

    return {
        "receipt_id": receipt.receipt_id,
        "organ_id": receipt.organ_id,
        "emission_id": receipt.emission_id,
        "receipt_json": receipt_json,
        "created_at": clock,
        "receipt_kind": classification.receipt_kind,
        "receipt_status": classification.receipt_status,
        "event_id": primary_event_id(receipt),
        "delta_id": primary_delta_id(receipt),
        "reducer_name": primary_reducer_name(receipt),
        "stream_name": None,
        "payload_hash": payload_fingerprint(receipt),
        "payload_bytes": payload_byte_length(receipt_json),
        "is_full_payload": is_full,
        "expires_at": expires_at,
    }


def _trace_id_like_pattern(trace_prefix: str) -> str:
    return f"{trace_prefix}%"


def _cursor_lag_seconds(last_created_at: datetime | None) -> float:
    if last_created_at is None:
        return float("inf")
    ts = last_created_at
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - ts).total_seconds())


# A Postgres that vanished mid-query is noticed in about a minute, not the two
# hours the kernel waits by default. A query that is only slow is left alone.
_DEAD_PEER_ARGS = {
    "connect_timeout": 10,
    "keepalives_idle": 30,
    "keepalives_interval": 10,
    "keepalives_count": 3,
    # Milliseconds. Keepalives are not sent while our own data is still
    # unacknowledged, so a peer that vanished as we sent needs this one.
    "tcp_user_timeout": 60000,
}


def dead_peer_connect_args(postgres_uri: str) -> dict[str, int]:
    return dict(_DEAD_PEER_ARGS) if postgres_uri.startswith("postgres") else {}


class BiometricsSubstrateStore:
    def load_cabinet_points(self, *, since: datetime, until: datetime) -> list:
        """athena's cabinet_temp_c readings (orion/autonomy/cabinet_heat.py's shared read)."""
        from orion.autonomy.cabinet_heat import load_cabinet_points

        with self._engine.connect() as conn:
            return load_cabinet_points(conn, since=since, until=until)

    def __init__(self, postgres_uri: str) -> None:
        self._engine: Engine = create_engine(
            postgres_uri,
            pool_pre_ping=True,
            json_serializer=json.dumps,
            json_deserializer=json.loads,
            connect_args=dead_peer_connect_args(postgres_uri),
        )

    def _seed_grammar_cursor_at_tail(
        self,
        conn: Any,
        *,
        cursor_name: str,
        source_services: tuple[str, ...],
        trace_prefix: str,
        reason: str,
        prior_created_at: datetime | None = None,
        prior_event_id: str | None = None,
        operator_initiated: bool = False,
    ) -> None:
        trace_like = _trace_id_like_pattern(trace_prefix)
        tail = conn.execute(
            text(
                """
                SELECT created_at, event_id
                FROM grammar_events
                WHERE source_service = ANY(:source_services)
                  AND trace_id LIKE :trace_like
                ORDER BY created_at DESC, event_id DESC
                LIMIT 1
                """
            ),
            {
                "source_services": list(source_services),
                "trace_like": trace_like,
            },
        ).mappings().first()

        now = datetime.now(timezone.utc)
        seeded_created_at = tail["created_at"] if tail else now
        seeded_event_id = tail["event_id"] if tail else ""
        self._write_grammar_cursor(
            conn,
            cursor_name=cursor_name,
            created_at=seeded_created_at,
            event_id=seeded_event_id,
        )
        if not operator_initiated:
            record_tail_seed(
                TailSeedRecord(
                    cursor_name=cursor_name,
                    reason=reason,
                    at=now,
                    prior_created_at=prior_created_at,
                    prior_event_id=prior_event_id,
                    seeded_created_at=seeded_created_at,
                    seeded_event_id=seeded_event_id,
                )
            )

    def _write_grammar_cursor(
        self,
        conn: Any,
        *,
        cursor_name: str,
        created_at: datetime,
        event_id: str,
    ) -> None:
        now = datetime.now(timezone.utc)
        conn.execute(
            text(
                """
                INSERT INTO substrate_reduction_cursor (
                    cursor_name, last_event_created_at, last_event_id, updated_at
                ) VALUES (
                    :cursor_name, :created_at, :event_id, :updated_at
                )
                ON CONFLICT (cursor_name) DO UPDATE SET
                    last_event_created_at = EXCLUDED.last_event_created_at,
                    last_event_id = EXCLUDED.last_event_id,
                    updated_at = EXCLUDED.updated_at
                """
            ),
            {
                "cursor_name": cursor_name,
                "created_at": created_at,
                "event_id": event_id,
                "updated_at": now,
            },
        )

    def _ensure_grammar_cursor_at_tail(
        self,
        conn: Any,
        *,
        cursor_name: str,
        source_services: tuple[str, ...],
        trace_prefix: str,
        max_lag_sec: float,
        tail_seed_on_lag: bool,
    ) -> None:
        row = conn.execute(
            text(
                """
                SELECT last_event_created_at, last_event_id
                FROM substrate_reduction_cursor
                WHERE cursor_name = :cursor_name
                """
            ),
            {"cursor_name": cursor_name},
        ).mappings().first()
        if not row or not row["last_event_created_at"]:
            self._seed_grammar_cursor_at_tail(
                conn,
                cursor_name=cursor_name,
                source_services=source_services,
                trace_prefix=trace_prefix,
                reason="cold_start",
            )
            return

        lag_sec = _cursor_lag_seconds(row["last_event_created_at"])
        if tail_seed_on_lag and lag_sec > max_lag_sec:
            self._seed_grammar_cursor_at_tail(
                conn,
                cursor_name=cursor_name,
                source_services=source_services,
                trace_prefix=trace_prefix,
                reason="lag_exceeded",
                prior_created_at=row["last_event_created_at"],
                prior_event_id=row["last_event_id"],
            )
        elif lag_sec > max_lag_sec:
            logger.warning(
                "substrate_cursor_lag cursor=%s lag_sec=%.0f max_lag_sec=%.0f "
                "tail_seed_on_lag=false continuing_from_stored_cursor",
                cursor_name,
                lag_sec,
                max_lag_sec,
            )

    def _fetch_grammar_events(
        self,
        *,
        cursor_name: str,
        source_services: tuple[str, ...],
        trace_prefix: str,
        limit: int,
    ) -> list[GrammarEventV1]:
        trace_like = _trace_id_like_pattern(trace_prefix)
        app_settings = get_settings()
        max_lag_sec = float(app_settings.substrate_cursor_lag_resync_hours) * 3600.0
        with self._engine.begin() as conn:
            self._ensure_grammar_cursor_at_tail(
                conn,
                cursor_name=cursor_name,
                source_services=source_services,
                trace_prefix=trace_prefix,
                max_lag_sec=max_lag_sec,
                tail_seed_on_lag=app_settings.substrate_cursor_tail_seed_on_lag,
            )
            row = conn.execute(
                text(
                    """
                    SELECT last_event_created_at, last_event_id
                    FROM substrate_reduction_cursor
                    WHERE cursor_name = :cursor_name
                    """
                ),
                {"cursor_name": cursor_name},
            ).mappings().first()
            if not row or not row["last_event_created_at"]:
                return []

            rows = conn.execute(
                text(
                    """
                    SELECT event_id, event_json, created_at
                    FROM grammar_events
                    WHERE source_service = ANY(:source_services)
                      AND trace_id LIKE :trace_like
                      AND (
                        created_at > :cursor_ts
                        OR (created_at = :cursor_ts AND event_id > :cursor_id)
                      )
                    ORDER BY created_at ASC, event_id ASC
                    LIMIT :limit
                    """
                ),
                {
                    "source_services": list(source_services),
                    "trace_like": trace_like,
                    "cursor_ts": row["last_event_created_at"],
                    "cursor_id": row["last_event_id"] or "",
                    "limit": limit,
                },
            ).mappings().all()

        events: list[GrammarEventV1] = []
        for r in rows:
            payload = r["event_json"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            events.append(GrammarEventV1.model_validate(payload))
        return events

    def fetch_biometrics_grammar_events(self, *, limit: int = 50) -> list[GrammarEventV1]:
        return self._fetch_grammar_events(
            cursor_name=GRAMMAR_CURSOR_NAME,
            source_services=("orion-biometrics",),
            trace_prefix="biometrics.node:",
            limit=limit,
        )

    def fetch_execution_grammar_events(self, *, limit: int = 50) -> list[GrammarEventV1]:
        return self._fetch_grammar_events(
            cursor_name=EXECUTION_GRAMMAR_CURSOR_NAME,
            source_services=EXECUTION_GRAMMAR_SOURCE_SERVICES,
            trace_prefix="cortex.exec:",
            limit=limit,
        )

    def fetch_transport_grammar_events(self, *, limit: int = 50) -> list[GrammarEventV1]:
        return self._fetch_grammar_events(
            cursor_name=TRANSPORT_GRAMMAR_CURSOR_NAME,
            source_services=("orion-bus",),
            trace_prefix="bus.transport:",
            limit=limit,
        )

    def fetch_transport_trace_events(self, trace_id: str, *, limit: int = 2000) -> list[GrammarEventV1]:
        """Every stored orion-bus event of one bus.transport trace, in cursor
        order. Used only when a cursor batch cut an observer window in two, so
        the transport reducer can reduce the whole tick instead of a piece
        (orion/substrate/transport_loop/reducer.py). Indexed on trace_id."""
        with self._engine.begin() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT event_json
                    FROM grammar_events
                    WHERE trace_id = :trace_id
                      AND source_service = :source_service
                    ORDER BY created_at ASC, event_id ASC
                    LIMIT :limit
                    """
                ),
                {"trace_id": trace_id, "source_service": TRANSPORT_SOURCE_SERVICE, "limit": limit},
            ).mappings().all()
        if len(rows) >= limit:
            # A truncated trace can lose its tick_completed, and then every
            # split piece of it is held. Live traces are 13 events.
            logger.warning("transport_trace_reload_truncated trace_id=%s limit=%d", trace_id, limit)
        events: list[GrammarEventV1] = []
        for r in rows:
            payload = r["event_json"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            events.append(GrammarEventV1.model_validate(payload))
        return events

    def fetch_chat_grammar_events(self, *, limit: int = 100) -> list[GrammarEventV1]:
        return self._fetch_grammar_events(
            cursor_name=CHAT_GRAMMAR_CURSOR_NAME,
            source_services=(CHAT_SOURCE_SERVICE,),
            trace_prefix=CHAT_TRACE_PREFIX,
            limit=limit,
        )

    def fetch_route_grammar_events(self, *, limit: int = 100) -> list[GrammarEventV1]:
        return self._fetch_grammar_events(
            cursor_name=ROUTE_GRAMMAR_CURSOR_NAME,
            source_services=(ROUTE_SOURCE_SERVICE,),
            trace_prefix=ROUTE_TRACE_PREFIX,
            limit=limit,
        )

    def fetch_llm_inference_grammar_events(self, *, limit: int = 200) -> list[GrammarEventV1]:
        return self._fetch_grammar_events(
            cursor_name=LLM_INFERENCE_GRAMMAR_CURSOR_NAME,
            source_services=(LLM_INFERENCE_SOURCE_SERVICE,),
            trace_prefix=LLM_INFERENCE_TRACE_PREFIX,
            limit=limit,
        )

    def fetch_vision_organ_grammar_events(self, *, limit: int = 200) -> list[GrammarEventV1]:
        return self._fetch_grammar_events(
            cursor_name=VISION_ORGAN_GRAMMAR_CURSOR_NAME,
            source_services=(VISION_ORGAN_SOURCE_SERVICE,),
            trace_prefix=VISION_ORGAN_TRACE_PREFIX,
            limit=limit,
        )

    def advance_vision_organ_cursor(self, *, event_id: str, created_at: datetime) -> None:
        self._advance_named_cursor(
            cursor_name=VISION_ORGAN_GRAMMAR_CURSOR_NAME,
            event_id=event_id,
            created_at=created_at,
        )

    def advance_llm_inference_cursor(self, *, event_id: str, created_at: datetime) -> None:
        self._advance_named_cursor(
            cursor_name=LLM_INFERENCE_GRAMMAR_CURSOR_NAME,
            event_id=event_id,
            created_at=created_at,
        )

    def fetch_storage_write_grammar_events(self, *, limit: int = 200) -> list[GrammarEventV1]:
        return self._fetch_grammar_events(
            cursor_name=STORAGE_WRITE_GRAMMAR_CURSOR_NAME,
            source_services=(STORAGE_WRITE_SOURCE_SERVICE,),
            trace_prefix=STORAGE_WRITE_TRACE_PREFIX,
            limit=limit,
        )

    def advance_storage_write_cursor(self, *, event_id: str, created_at: datetime) -> None:
        self._advance_named_cursor(
            cursor_name=STORAGE_WRITE_GRAMMAR_CURSOR_NAME,
            event_id=event_id,
            created_at=created_at,
        )

    def _advance_named_cursor(self, *, cursor_name: str, event_id: str, created_at: datetime) -> None:
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_reduction_cursor (
                        cursor_name, last_event_created_at, last_event_id, updated_at
                    ) VALUES (
                        :cursor_name, :created_at, :event_id, :updated_at
                    )
                    ON CONFLICT (cursor_name) DO UPDATE SET
                        last_event_created_at = EXCLUDED.last_event_created_at,
                        last_event_id = EXCLUDED.last_event_id,
                        updated_at = EXCLUDED.updated_at
                    """
                ),
                {
                    "cursor_name": cursor_name,
                    "created_at": created_at,
                    "event_id": event_id,
                    "updated_at": now,
                },
            )

    def advance_cursor(self, *, event_id: str, created_at: datetime) -> None:
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_reduction_cursor (
                        cursor_name, last_event_created_at, last_event_id, updated_at
                    ) VALUES (
                        :cursor_name, :created_at, :event_id, :updated_at
                    )
                    ON CONFLICT (cursor_name) DO UPDATE SET
                        last_event_created_at = EXCLUDED.last_event_created_at,
                        last_event_id = EXCLUDED.last_event_id,
                        updated_at = EXCLUDED.updated_at
                    """
                ),
                {
                    "cursor_name": GRAMMAR_CURSOR_NAME,
                    "created_at": created_at,
                    "event_id": event_id,
                    "updated_at": now,
                },
            )

    def advance_execution_cursor(self, *, event_id: str, created_at: datetime) -> None:
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_reduction_cursor (
                        cursor_name, last_event_created_at, last_event_id, updated_at
                    ) VALUES (
                        :cursor_name, :created_at, :event_id, :updated_at
                    )
                    ON CONFLICT (cursor_name) DO UPDATE SET
                        last_event_created_at = EXCLUDED.last_event_created_at,
                        last_event_id = EXCLUDED.last_event_id,
                        updated_at = EXCLUDED.updated_at
                    """
                ),
                {
                    "cursor_name": EXECUTION_GRAMMAR_CURSOR_NAME,
                    "created_at": created_at,
                    "event_id": event_id,
                    "updated_at": now,
                },
            )

    def advance_transport_cursor(self, *, event_id: str, created_at: datetime) -> None:
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_reduction_cursor (
                        cursor_name, last_event_created_at, last_event_id, updated_at
                    ) VALUES (
                        :cursor_name, :created_at, :event_id, :updated_at
                    )
                    ON CONFLICT (cursor_name) DO UPDATE SET
                        last_event_created_at = EXCLUDED.last_event_created_at,
                        last_event_id = EXCLUDED.last_event_id,
                        updated_at = EXCLUDED.updated_at
                    """
                ),
                {
                    "cursor_name": TRANSPORT_GRAMMAR_CURSOR_NAME,
                    "created_at": created_at,
                    "event_id": event_id,
                    "updated_at": now,
                },
            )

    def advance_chat_cursor(self, *, event_id: str, created_at: datetime) -> None:
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_reduction_cursor (
                        cursor_name, last_event_created_at, last_event_id, updated_at
                    ) VALUES (
                        :cursor_name, :created_at, :event_id, :updated_at
                    )
                    ON CONFLICT (cursor_name) DO UPDATE SET
                        last_event_created_at = EXCLUDED.last_event_created_at,
                        last_event_id = EXCLUDED.last_event_id,
                        updated_at = EXCLUDED.updated_at
                    """
                ),
                {
                    "cursor_name": CHAT_GRAMMAR_CURSOR_NAME,
                    "created_at": created_at,
                    "event_id": event_id,
                    "updated_at": now,
                },
            )

    def advance_route_cursor(self, *, event_id: str, created_at: datetime) -> None:
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_reduction_cursor (
                        cursor_name, last_event_created_at, last_event_id, updated_at
                    ) VALUES (
                        :cursor_name, :created_at, :event_id, :updated_at
                    )
                    ON CONFLICT (cursor_name) DO UPDATE SET
                        last_event_created_at = EXCLUDED.last_event_created_at,
                        last_event_id = EXCLUDED.last_event_id,
                        updated_at = EXCLUDED.updated_at
                    """
                ),
                {
                    "cursor_name": ROUTE_GRAMMAR_CURSOR_NAME,
                    "created_at": created_at,
                    "event_id": event_id,
                    "updated_at": now,
                },
            )

    def _load_projection(self, table: str, projection_id: str, model: type) -> Any:
        with self._engine.connect() as conn:
            row = conn.execute(
                text(
                    f"""
                    SELECT projection_json FROM {table}
                    WHERE projection_id = :projection_id
                    """
                ),
                {"projection_id": projection_id},
            ).mappings().first()
        if not row:
            return None
        payload = row["projection_json"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        return model.model_validate(payload)

    def _save_projection(
        self,
        table: str,
        projection: Any,
        *,
        projection_json: dict | None = None,
        keep_newest: bool = False,
    ) -> bool:
        """``keep_newest``: leave the stored row alone when it is newer than this one.
        False when that happened, so nothing was stored."""
        now = datetime.now(timezone.utc)
        guard = f"WHERE {table}.generated_at <= EXCLUDED.generated_at" if keep_newest else ""
        payload = projection.model_dump(mode="json") if projection_json is None else projection_json
        with self._engine.begin() as conn:
            result = conn.execute(
                text(
                    f"""
                    INSERT INTO {table} (projection_id, generated_at, projection_json, created_at)
                    VALUES (:projection_id, :generated_at, :projection_json, :created_at)
                    ON CONFLICT (projection_id) DO UPDATE SET
                        generated_at = EXCLUDED.generated_at,
                        projection_json = EXCLUDED.projection_json
                    {guard}
                    """
                ),
                {
                    "projection_id": projection.projection_id,
                    "generated_at": projection.generated_at,
                    "projection_json": Json(payload),
                    "created_at": now,
                },
            )
        if keep_newest and result.rowcount == 0:
            # One of these is a late write. Many in a row mean the stored row is
            # dated in the future (a clock jump) and the projection is frozen.
            logger.warning(
                "substrate_projection_older_write_skipped table=%s generated_at=%s",
                table,
                projection.generated_at,
            )
            return False
        return True

    @staticmethod
    def _broadcast_json(projection: AttentionBroadcastProjectionV1, *, include_world_body_hold: bool) -> dict:
        from orion.substrate.world_body_hold import broadcast_row

        return broadcast_row(projection, include_hold=include_world_body_hold)

    def load_attention_broadcast(
        self, projection_id: str = "substrate.attention.broadcast.v1"
    ) -> AttentionBroadcastProjectionV1 | None:
        return self._load_projection(
            "substrate_attention_broadcast_projection",
            projection_id,
            AttentionBroadcastProjectionV1,
        )

    def save_attention_broadcast(
        self, projection: AttentionBroadcastProjectionV1, *, include_world_body_hold: bool = False
    ) -> bool:
        """False when the stored row is newer and was kept."""
        return self._save_projection(
            "substrate_attention_broadcast_projection",
            projection,
            projection_json=self._broadcast_json(
                projection, include_world_body_hold=include_world_body_hold
            ),
            # A contest whose save hung can land after a newer one (issue #5004).
            keep_newest=True,
        )

    def save_attention_broadcast_history(
        self,
        projection: AttentionBroadcastProjectionV1,
        *,
        retention_hours: float,
        include_world_body_hold: bool = False,
    ) -> None:
        """Append one broadcast-history row per tick; prunes rows beyond retention.

        Companion to the singleton `substrate_attention_broadcast_projection`
        table (see `save_attention_broadcast` above), which is overwritten in
        place every tick and therefore carries no queryable history. This
        table exists so historical replay (e.g.
        `scripts/analysis/measure_ast_hot_reducer.py`) can search real
        `voluntary_override` events across ticks instead of only the current
        snapshot.
        """
        generated_at = projection.generated_at
        # projection_id is a constant default ("substrate.attention.broadcast.v1")
        # across ticks, so this digest is effectively keyed on generated_at alone
        # -- kept in the hash input for forward-compat if that ever changes, not
        # because it adds independence today. Real ticks are always >=
        # attention_broadcast_interval_sec apart (default 30s), so generated_at
        # alone is sufficient to make redelivery of the same tick idempotent.
        digest = hashlib.sha256(
            f"{generated_at.isoformat()}|{projection.projection_id}".encode("utf-8")
        ).hexdigest()[:24]
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_attention_broadcast_log (
                        log_id, generated_at, projection_json, created_at
                    ) VALUES (
                        :log_id, :generated_at, :projection_json, :created_at
                    )
                    ON CONFLICT (log_id) DO NOTHING
                    """
                ),
                {
                    "log_id": f"broadcast-{digest}",
                    "generated_at": generated_at,
                    "projection_json": Json(
                        self._broadcast_json(
                            projection, include_world_body_hold=include_world_body_hold
                        )
                    ),
                    "created_at": now,
                },
            )
            conn.execute(
                text(
                    f"""
                    DELETE FROM substrate_attention_broadcast_log
                    WHERE generated_at < now() - interval '{float(retention_hours)} hours'
                    """
                ),
            )

    def save_prediction_error_history_samples(
        self, samples: list[tuple[str, datetime, float]]
    ) -> int:
        """Append (node_id, observed_at, value) readings; idempotent on the PK.

        `substrate_node_prediction_error_history` (manual_migration_node_
        prediction_error_history_v1.sql) is keyed (node_id, observed_at), so
        re-recording a node whose observed_at has not moved is a no-op even if
        the in-process "moved since last sample" check is bypassed (restart,
        failed write retried next tick).

        A moved signal node (the alarms, PE retire Patch 2) is never written here: its row is
        dropped with a warning, so no caller can put an alarm back in the prediction-error table
        (kill means kill). Its home is substrate_node_signal_history.
        """
        from orion.substrate.signal_history import is_moved_signal_node

        moved = [row[0] for row in samples if is_moved_signal_node(row[0])]
        if moved:
            logger.warning(
                "substrate_pe_history_moved_node_refused node_ids=%s rows=%d",
                ",".join(sorted(set(moved))), len(moved),
            )
            samples = [row for row in samples if not is_moved_signal_node(row[0])]
        if not samples:
            return 0
        params = [
            {"node_id": node_id, "observed_at": observed_at, "value": float(value)}
            for node_id, observed_at, value in samples
        ]
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_node_prediction_error_history (
                        node_id, observed_at, value
                    ) VALUES (
                        :node_id, :observed_at, :value
                    )
                    ON CONFLICT (node_id, observed_at) DO NOTHING
                    """
                ),
                params,
            )
        return len(params)

    def fetch_prediction_error_history(
        self, *, since: datetime
    ) -> list[tuple[str, datetime, float]]:
        """All readings with observed_at >= since, oldest first per node.

        The moved nodes (alarms, cameras) come from the signal table only, every other node from
        the PE table (orion/prediction/signal_history_sql.py HISTORY_WITH_MOVED_SOURCE_SQL)."""
        from orion.prediction.signal_history_sql import HISTORY_WITH_MOVED_SOURCE_SQL

        with self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    f"""
                    SELECT node_id, observed_at, value
                    FROM {HISTORY_WITH_MOVED_SOURCE_SQL}
                    WHERE observed_at >= :since
                    ORDER BY node_id, observed_at
                    """
                ),
                {"since": since},
            ).fetchall()
        return [(str(r[0]), r[1], float(r[2])) for r in rows]

    def fetch_chat_turn_times(self, *, since: datetime) -> list[datetime]:
        """Juniper's chat turns since `since`, for world-first attention's
        chat source (query shared via orion.attention.world_first so every
        contest counts the same turns). chat_history_log.created_at is naive
        UTC."""
        from orion.attention.world_first import CHAT_TURN_TIMES_SQL

        with self._engine.connect() as conn:
            rows = conn.execute(
                text(CHAT_TURN_TIMES_SQL),
                {"since": since.astimezone(timezone.utc).replace(tzinfo=None)},
            ).fetchall()
        return [
            r[0] if r[0].tzinfo is not None else r[0].replace(tzinfo=timezone.utc)
            for r in rows
        ]

    def fetch_latest_chat_turn(self, *, since: datetime) -> tuple[str, datetime, str] | None:
        """Juniper's newest chat turn since `since` as (id, created_at, prompt),
        or None. Same turn definition as fetch_chat_turn_times (shared WHERE in
        orion.attention.world_first). Evidence for the world:chat candidate:
        the text goes onto the candidate only, never into a log line."""
        from orion.attention.world_first import CHAT_LATEST_TURN_SQL

        with self._engine.connect() as conn:
            row = conn.execute(
                text(CHAT_LATEST_TURN_SQL),
                {"since": since.astimezone(timezone.utc).replace(tzinfo=None)},
            ).fetchone()
        if not row:
            return None
        created_at = row[1]
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        return (str(row[0]), created_at, str(row[2] or ""))

    def fetch_hub_browse_inputs(self) -> tuple[datetime | None, str | None, str | None]:
        """Hub browse freshness from substrate_hub_presence.presence_json.

        Returns ``(last_browse_at, browse_path, absent_reason)``. ``last_browse_at`` is
        reconstructed from ``last_browse_age_sec`` when the row is fresh; ``None`` browse with no
        absent reason means simply not browsing recently.

        Rows whose ``updated_at`` is older than ``HUB_PRESENCE_STALE_SEC`` (default 1 h)
        read as absent, not calmly quiet (Orion PR #4627 r2 q6).
        """
        stale_sec = float(os.environ.get("HUB_PRESENCE_STALE_SEC", "3600") or 3600)
        with self._engine.connect() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT presence_json, updated_at FROM substrate_hub_presence
                    WHERE presence_id = 'hub' ORDER BY updated_at DESC LIMIT 1
                    """
                )
            ).fetchone()
        if not row:
            return None, None, "hub presence row missing"
        payload = row[0] if isinstance(row[0], dict) else {}
        if not isinstance(payload, dict):
            try:
                import json

                payload = json.loads(row[0] or "{}")
            except Exception:  # noqa: BLE001
                return None, None, "hub presence json unreadable"
        updated_at = row[1]
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        row_age = (now - updated_at).total_seconds()
        path = str(payload.get("browse_path") or "").strip() or None
        if row_age > stale_sec:
            return None, path, f"hub presence stale ({int(row_age)}s)"
        age = payload.get("last_browse_age_sec")
        if age is None:
            return None, path, None
        try:
            age_f = float(age)
        except (TypeError, ValueError):
            return None, path, None
        last_browse_at = updated_at - timedelta(seconds=age_f)
        return last_browse_at, path, None

    def fetch_play_inputs(self, *, now: datetime):
        """world:play (game company patch 4): (sittings or None, the open sitting's watch or None, absent
        reason or None). orion.attention.play_read.read_play_inputs, shared with the other contest."""
        from orion.attention.play_read import read_play_inputs

        return read_play_inputs(self._engine, now=now)

    def fetch_reactions(self, *, now: datetime) -> Any:
        """What organs made of thoughts that won attention, last 8 days (orion/attention/reactions.py)."""
        from orion.attention.reactions import (
            CITED_SQL, READ_BACK, REPLICA_SQL, WON_BACK, WON_SQL, build_reactions, cited_from_rows, replica_objections, replies_unread,
        )

        params = {"since": now - READ_BACK, "now": now}
        with self._engine.connect() as conn:
            cited = conn.execute(text(CITED_SQL), params).mappings().all()
            replica = conn.execute(text(REPLICA_SQL), params).mappings().all()
            won = conn.execute(text(WON_SQL), {"recent": now - WON_BACK}).scalars().all()
        return build_reactions([*cited_from_rows(cited), *replica_objections(replica)], unread=replies_unread(replica), won=won,
                               read={"cites": len(cited), "replica_thoughts": len(replica)})

    def fetch_arousal_spell_rows(self, *, now: datetime) -> list[dict[str, Any]]:
        """Every stored change of arousal level, last 45 days (orion/feeling/shift.py)."""
        from orion.feeling.shift import READ_BACK, SPELL_ROWS_SQL_NAMED

        with self._engine.connect() as conn:
            rows = conn.execute(text(SPELL_ROWS_SQL_NAMED), {"since": now - READ_BACK, "until": now}).mappings().all()
        return [dict(r) for r in rows]

    def fetch_accepted_reading_link_events(
        self, *, since: datetime
    ) -> list[tuple[datetime, str, str]]:
        """Accepted reading-link materializations for world-first attention.

        This is the same actor/state/materialization definition as the
        unseeded-link curiosity query, without its idempotency filter. The
        caller caches the bounded 7-day result for one minute.
        """
        from orion.substrate.link_accepted_seeds import (
            ACCEPTED_READING_LINK_TIMES_SQL,
            accepted_reading_link_events_params,
            projection_edge_id,
        )

        lookback_hours = max(0.0, (datetime.now(timezone.utc) - since).total_seconds() / 3600.0)
        with self._engine.connect() as conn:
            rows = conn.execute(
                text(ACCEPTED_READING_LINK_TIMES_SQL),
                accepted_reading_link_events_params(lookback_hours=lookback_hours),
            ).mappings().all()
        events: list[tuple[datetime, str, str]] = []
        for row in rows:
            ts = row.get("materialized_at")
            if ts is None:
                continue
            assertion_id = str(row.get("assertion_id") or "")
            edge_ids = row.get("edge_ids") or []
            if isinstance(edge_ids, str):
                edge_ids = json.loads(edge_ids)
            if not assertion_id or projection_edge_id(assertion_id) not in [str(e) for e in edge_ids]:
                continue
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            subject = str(row.get("subject_node_id") or "")
            obj = str(row.get("object_node_id") or "")
            if not subject or not obj or subject == obj:
                continue
            events.append(
                (ts, subject, obj)
            )
        return events

    def prune_prediction_error_history(self, *, older_than: datetime) -> int:
        with self._engine.begin() as conn:
            result = conn.execute(
                text(
                    """
                    DELETE FROM substrate_node_prediction_error_history
                    WHERE observed_at < :older_than
                    """
                ),
                {"older_than": older_than},
            )
            return int(result.rowcount or 0)

    # --- substrate_node_signal_history (manual_migration_node_signal_history_v1.sql) -----------
    # The five non-PE nodes (alarms, camera scene change; orion/substrate/signal_history.py).
    # Patch 1 of PR #3781 added it beside the PE table. Patch 2: the alarms live only here
    # (read signal-table-only since #3831).

    def save_signal_history_samples(
        self, samples: list[tuple]
    ) -> int:
        """Append (node_id, observed_at, value, kind, scale) readings; idempotent on the PK.

        A 4-tuple (no scale) is written as scale 'v1' (an alarm). Patch 3 needs the ``scale``
        column (manual_migration_node_signal_history_scale_v1.sql)."""
        if not samples:
            return 0
        from orion.substrate.signal_history import INSERT_SIGNAL_HISTORY_SQL, SCALE_V1

        params = [
            {
                "node_id": row[0],
                "observed_at": row[1],
                "value": float(row[2]),
                "kind": row[3],
                "scale": row[4] if len(row) > 4 else SCALE_V1,
            }
            for row in samples
        ]
        with self._engine.begin() as conn:
            conn.execute(text(INSERT_SIGNAL_HISTORY_SQL), params)
        return len(params)

    def prune_signal_history(self, *, older_than: datetime) -> int:
        from orion.substrate.signal_history import PRUNE_SIGNAL_HISTORY_SQL

        with self._engine.begin() as conn:
            result = conn.execute(text(PRUNE_SIGNAL_HISTORY_SQL), {"older_than": older_than})
            return int(result.rowcount or 0)

    def count_alarm_signal_history(self, *, node_id: str, since: datetime) -> int:
        """How many readings one alarm has since `since`, signal table (strain warm-up count)."""
        from orion.substrate.signal_history import ALARM_COUNT_SINCE_SQL

        _require_alarm_signal_node(node_id)
        with self._engine.connect() as conn:
            row = conn.execute(
                text(ALARM_COUNT_SINCE_SQL), {"since": since, "node_id": node_id}
            ).fetchone()
        return int(row[0] or 0) if row else 0

    def fetch_alarm_event_times(
        self, *, node_id: str, since: datetime
    ) -> list[datetime]:
        """observed_at of one alarm's non-zero readings since `since`, signal table, oldest first
        (strain news rebuilds its budget from these after a restart)."""
        from orion.substrate.signal_history import ALARM_EVENT_TIMES_SQL

        _require_alarm_signal_node(node_id)
        with self._engine.connect() as conn:
            rows = conn.execute(
                text(ALARM_EVENT_TIMES_SQL), {"since": since, "node_id": node_id}
            ).fetchall()
        return [r[0] if r[0].tzinfo is not None else r[0].replace(tzinfo=timezone.utc) for r in rows]

    def save_system_one_appraisal(
        self, frame: SystemOneAppraisalFrameV1, *, retention_hours: float
    ) -> None:
        """Append one behavior-inert System One appraisal frame and prune history.

        `substrate_system_one_appraisal` is single-writer storage owned by
        this service. The frame id is deterministic over its source snapshots,
        question set, and model, so retrying the same source tick is idempotent.
        """
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_system_one_appraisal (
                        frame_id, generated_at, expires_at, provider, model_id,
                        source_broadcast_projection_id,
                        source_field_attention_frame_id,
                        frame_json, created_at
                    ) VALUES (
                        :frame_id, :generated_at, :expires_at, :provider, :model_id,
                        :source_broadcast_projection_id,
                        :source_field_attention_frame_id,
                        :frame_json, :created_at
                    )
                    ON CONFLICT (frame_id) DO NOTHING
                    """
                ),
                {
                    "frame_id": frame.frame_id,
                    "generated_at": frame.generated_at,
                    "expires_at": frame.expires_at,
                    "provider": frame.provider,
                    "model_id": frame.model_id,
                    "source_broadcast_projection_id": (
                        frame.input_state.source_broadcast_projection_id
                    ),
                    "source_field_attention_frame_id": (
                        frame.input_state.source_field_attention_frame_id
                    ),
                    "frame_json": Json(frame.model_dump(mode="json")),
                    "created_at": now,
                },
            )
            conn.execute(
                text(
                    f"""
                    DELETE FROM substrate_system_one_appraisal
                    WHERE generated_at < now() - interval '{float(retention_hours)} hours'
                    """
                )
            )

    def load_latest_system_one_appraisal(self) -> SystemOneAppraisalFrameV1 | None:
        try:
            with self._engine.connect() as conn:
                row = conn.execute(
                    text(
                        """
                        SELECT frame_json
                        FROM substrate_system_one_appraisal
                        ORDER BY generated_at DESC
                        LIMIT 1
                        """
                    )
                ).mappings().first()
            if not row:
                return None
            payload = row["frame_json"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            if not isinstance(payload, dict):
                return None
            return SystemOneAppraisalFrameV1.model_validate(payload)
        except Exception:
            logger.exception("substrate_system_one_appraisal_load_failed")
            return None

    def get_latest_field_attention_frame(self) -> FieldAttentionFrameV1 | None:
        """Latest row from `substrate_attention_frames`, or None.

        Cross-service read: that table is `orion-attention-runtime`'s
        exclusively-owned live field lane (2s poll cadence) -- this store
        never writes to it, only reads the latest snapshot for
        `reduce_attention_self_model()`'s `field_frame` argument.
        """
        try:
            with self._engine.connect() as conn:
                row = conn.execute(
                    text(
                        """
                        SELECT frame_json FROM substrate_attention_frames
                        ORDER BY generated_at DESC LIMIT 1
                        """
                    )
                ).mappings().first()
            if not row:
                return None
            payload = row["frame_json"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            if not isinstance(payload, dict):
                return None
            return FieldAttentionFrameV1.model_validate(payload)
        except Exception:
            logger.exception("substrate_attention_self_model_field_frame_load_failed")
            return None

    def get_latest_codebase_mass_baseline(self) -> CodebaseMassBaseline:
        """Latest row from `substrate_codebase_mass_baseline`, or a fresh
        cold-start baseline if none exists yet (a real, honest "no history
        yet" state -- not an error, matches every other domain's own
        cold-start handling in orion/substrate/prediction_error.py)."""
        try:
            with self._engine.connect() as conn:
                row = conn.execute(
                    text(
                        """
                        SELECT baseline_json FROM substrate_codebase_mass_baseline
                        ORDER BY generated_at DESC LIMIT 1
                        """
                    )
                ).mappings().first()
            if not row:
                return CodebaseMassBaseline()
            payload = row["baseline_json"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            if not isinstance(payload, dict):
                return CodebaseMassBaseline()
            return CodebaseMassBaseline.from_json_dict(payload)
        except Exception:
            logger.exception("substrate_codebase_mass_baseline_load_failed")
            return CodebaseMassBaseline()

    def save_codebase_mass_baseline(
        self, baseline: CodebaseMassBaseline, *, retention_days: float
    ) -> None:
        """Append one CodebaseMassBaseline row per real consumer tick; prunes
        rows beyond retention.

        `substrate_codebase_mass_baseline` has exactly one writer in the
        whole repo -- this method, called only from
        `_codebase_delta_listener_loop()`'s message handler. Same
        single-writer, brand-new-table reasoning as
        `save_attention_self_model()` above (see that method's own
        docstring) -- confirmed necessary here specifically because the
        originally-proposed alternative (piggyback on
        `node:substrate.codebase`'s own metadata) was verified wrong: see
        `manual_migration_codebase_mass_baseline_v1.sql`'s own comment.
        """
        generated_at = datetime.now(timezone.utc)
        digest = hashlib.sha256(
            f"{generated_at.isoformat()}|{json.dumps(baseline.to_json_dict(), sort_keys=True)}".encode("utf-8")
        ).hexdigest()[:24]
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_codebase_mass_baseline (
                        baseline_id, generated_at, baseline_json, created_at
                    ) VALUES (
                        :baseline_id, :generated_at, :baseline_json, :created_at
                    )
                    ON CONFLICT (baseline_id) DO NOTHING
                    """
                ),
                {
                    "baseline_id": f"codebase-mass-baseline-{digest}",
                    "generated_at": generated_at,
                    "baseline_json": Json(baseline.to_json_dict()),
                    "created_at": generated_at,
                },
            )
            conn.execute(
                text(
                    f"""
                    DELETE FROM substrate_codebase_mass_baseline
                    WHERE generated_at < now() - interval '{float(retention_days)} days'
                    """
                ),
            )

    def save_codebase_delta_log(
        self, event: CodebaseDeltaV1, *, score: float, retention_days: float
    ) -> None:
        """Append one raw event_json row per real CodebaseDeltaV1 event
        actually consumed; prunes rows beyond retention.

        Like `save_receipt`'s `_prediction_error_receipt` call (ungated since
        2026-09-25) this writes unconditionally, every tick -- it exists to give a future Hub
        analytics tab a complete real history of git/pr/graph deltas, not
        just the moments that crossed the surprise threshold. Also distinct
        from `save_codebase_mass_baseline` above, which only ever holds the
        running EWMA state (ewma/variance/n), not the raw per-tick payload
        (real commit counts, line churn, PR numbers, graph deltas).

        `substrate_codebase_delta_log` has exactly one writer in the whole
        repo -- this method, called only from
        `_codebase_delta_listener_loop()`'s message handler. Same
        single-writer, brand-new-table reasoning as `save_attention_self_model()`
        below.
        """
        observed_at = event.observed_at
        digest = hashlib.sha256(
            f"{observed_at.isoformat()}|{event.domain}|{json.dumps(event.model_dump(mode='json'), sort_keys=True)}".encode(
                "utf-8"
            )
        ).hexdigest()[:24]
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_codebase_delta_log (
                        event_id, domain, observed_at, score, event_json, created_at
                    ) VALUES (
                        :event_id, :domain, :observed_at, :score, :event_json, :created_at
                    )
                    ON CONFLICT (event_id) DO NOTHING
                    """
                ),
                {
                    "event_id": f"codebase-delta-{digest}",
                    "domain": event.domain,
                    "observed_at": observed_at,
                    "score": float(score),
                    "event_json": Json(event.model_dump(mode="json")),
                    "created_at": now,
                },
            )
            conn.execute(
                text(
                    f"""
                    DELETE FROM substrate_codebase_delta_log
                    WHERE observed_at < now() - interval '{float(retention_days)} days'
                    """
                ),
            )

    def get_latest_perception_embedding_baseline(self, stream_id: str) -> PerceptionEmbeddingBaseline:
        """Latest row from `substrate_perception_embedding_baseline` for this
        camera stream, or a fresh cold-start baseline if none exists yet --
        same "no history yet is a real, honest state, not an error"
        convention as `get_latest_codebase_mass_baseline` above.

        Keyed by `stream_id` (unlike the codebase-mass baseline, which is
        global) -- each camera stream's own running EWMA embedding must stay
        independent; mixing two streams' visual content into one baseline
        would produce a meaningless average vector.
        """
        stream_id = _sanitize_url_stream_id(stream_id)
        try:
            with self._engine.connect() as conn:
                row = conn.execute(
                    text(
                        """
                        SELECT baseline_json FROM substrate_perception_embedding_baseline
                        WHERE stream_id = :stream_id
                        ORDER BY generated_at DESC LIMIT 1
                        """
                    ),
                    {"stream_id": stream_id},
                ).mappings().first()
            if not row:
                return PerceptionEmbeddingBaseline()
            payload = row["baseline_json"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            if not isinstance(payload, dict):
                return PerceptionEmbeddingBaseline()
            return PerceptionEmbeddingBaseline.from_json_dict(payload)
        except Exception:
            logger.exception("substrate_perception_embedding_baseline_load_failed")
            return PerceptionEmbeddingBaseline()

    def save_perception_embedding_baseline(
        self, stream_id: str, baseline: PerceptionEmbeddingBaseline, *, retention_days: float
    ) -> None:
        """Append one PerceptionEmbeddingBaseline row per real embedding-
        bearing vision artifact consumed for this stream; prunes rows beyond
        retention.

        `substrate_perception_embedding_baseline` has exactly one writer in
        the whole repo -- this method, called only from
        `_handle_perception_prediction_error_message()`. Same single-writer,
        brand-new-table reasoning as `save_codebase_mass_baseline` above (see
        `manual_migration_perception_embedding_baseline_v1.sql`'s own
        comment): no existing reducer projection has anywhere to durably
        carry a per-stream running embedding vector, and piggybacking on
        `node:substrate.perception`'s own ConceptNodeV1.metadata would hit
        the identical problem `save_codebase_mass_baseline`'s docstring
        already documents for that node's sibling (`_write_prediction_error_
        node()` builds a fresh metadata dict every call from a narrow,
        dynamics-engine-owned key allowlist).

        The retention DELETE below is scoped to `stream_id` (review finding:
        an unscoped DELETE would prune rows for every stream on any single
        stream's save, so an infrequently-active stream's only row could be
        silently deleted by an unrelated busy stream's tick, forcing an
        unnecessary cold-start reseed).
        """
        stream_id = _sanitize_url_stream_id(stream_id)
        generated_at = datetime.now(timezone.utc)
        digest = hashlib.sha256(
            f"{stream_id}|{generated_at.isoformat()}|{json.dumps(baseline.to_json_dict(), sort_keys=True)}".encode(
                "utf-8"
            )
        ).hexdigest()[:24]
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_perception_embedding_baseline (
                        baseline_id, stream_id, generated_at, baseline_json, created_at
                    ) VALUES (
                        :baseline_id, :stream_id, :generated_at, :baseline_json, :created_at
                    )
                    ON CONFLICT (baseline_id) DO NOTHING
                    """
                ),
                {
                    "baseline_id": f"perception-embedding-baseline-{digest}",
                    "stream_id": stream_id,
                    "generated_at": generated_at,
                    "baseline_json": Json(baseline.to_json_dict()),
                    "created_at": generated_at,
                },
            )
            conn.execute(
                text(
                    f"""
                    DELETE FROM substrate_perception_embedding_baseline
                    WHERE stream_id = :stream_id
                      AND generated_at < now() - interval '{float(retention_days)} days'
                    """
                ),
                {"stream_id": stream_id},
            )

    def load_scene_change_stage2(self, node_id: str) -> dict | None:
        """The saved stage-2 history of a camera scene-change node (PE retire Patch 3), or None.

        Kept in substrate_perception_embedding_baseline under stream_id
        ``scene_change_stage2|<node_id>`` (orion/substrate/scene_change.py stage2_store_key): one
        row per node, no schema change. Raises on a DB error, so the caller can tell "nothing
        saved" (None) from "could not read" and never overwrite a saved history it failed to load."""
        from orion.substrate.scene_change import stage2_store_key

        with self._engine.connect() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT baseline_json FROM substrate_perception_embedding_baseline
                    WHERE stream_id = :stream_id
                    ORDER BY generated_at DESC LIMIT 1
                    """
                ),
                {"stream_id": stage2_store_key(node_id)},
            ).mappings().first()
        if not row:
            return None
        payload = row["baseline_json"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        return payload if isinstance(payload, dict) else None

    def save_scene_change_stage2(self, node_id: str, payload: dict) -> None:
        """Replace the saved stage-2 history of a camera node (one row per node: the new row is
        inserted, then every older row of the same key is deleted, in one transaction)."""
        from orion.substrate.scene_change import stage2_store_key

        key = stage2_store_key(node_id)
        generated_at = datetime.now(timezone.utc)
        digest = hashlib.sha256(
            f"{key}|{generated_at.isoformat()}".encode("utf-8")
        ).hexdigest()[:24]
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_perception_embedding_baseline (
                        baseline_id, stream_id, generated_at, baseline_json, created_at
                    ) VALUES (
                        :baseline_id, :stream_id, :generated_at, :baseline_json, :created_at
                    )
                    ON CONFLICT (baseline_id) DO NOTHING
                    """
                ),
                {
                    "baseline_id": f"scene-change-stage2-{digest}",
                    "stream_id": key,
                    "generated_at": generated_at,
                    "baseline_json": Json(payload),
                    "created_at": generated_at,
                },
            )
            conn.execute(
                text(
                    """
                    DELETE FROM substrate_perception_embedding_baseline
                    WHERE stream_id = :stream_id AND generated_at < :generated_at
                    """
                ),
                {"stream_id": key, "generated_at": generated_at},
            )

    def save_attention_self_model(
        self, model: AttentionSelfModelV1, *, retention_hours: float
    ) -> None:
        """Append one AttentionSelfModelV1 row per attention-broadcast tick;
        prunes rows beyond retention.

        `substrate_attention_self_model` has exactly one writer in the whole
        repo -- this method, called only from `_attention_broadcast_tick()`'s
        self-model block. Deliberately a brand-new table rather than a field
        added to any existing row: this repo has a documented, repeated
        failure class of a tick clobbering a field it doesn't exclusively
        own (execution_load cross-lane stomp PR #1338, orion-field-digester's
        generic decay clobber, SubstrateDynamicsEngine.tick()'s bus_synaptic
        clobber PR #1449) -- a table with a single writer and no pre-existing
        occupant makes that failure class structurally impossible here.
        """
        generated_at = model.generated_at
        digest = hashlib.sha256(generated_at.isoformat().encode("utf-8")).hexdigest()[:24]
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_attention_self_model (
                        model_id, generated_at, self_model_json, created_at
                    ) VALUES (
                        :model_id, :generated_at, :self_model_json, :created_at
                    )
                    ON CONFLICT (model_id) DO NOTHING
                    """
                ),
                {
                    "model_id": f"self-model-{digest}",
                    "generated_at": generated_at,
                    "self_model_json": Json(model.model_dump(mode="json")),
                    "created_at": now,
                },
            )
            conn.execute(
                text(
                    f"""
                    DELETE FROM substrate_attention_self_model
                    WHERE generated_at < now() - interval '{float(retention_hours)} hours'
                    """
                ),
            )

    def load_unseeded_reading_resonances(self, *, lookback_hours: float) -> list[dict[str, Any]]:
        from orion.substrate.resonance_seeds import UNSEEDED_RESONANCE_SQL
        with self._engine.connect() as conn:
            return [dict(r) for r in conn.execute(text(UNSEEDED_RESONANCE_SQL), {
                "lookback_hours": lookback_hours,
                "marker": json.dumps([{"notes": ["source:reading_resonance"]}]),
            }).mappings().all()]

    def load_unseeded_accepted_reading_links(
        self, *, lookback_hours: float, limit: int
    ) -> list[dict[str, Any]]:
        """Accepted, applied reading links with no stored link-accepted seed yet.

        Read-only. Joins ``substrate_graph_journal`` (same database) to this
        service's own candidate table for idempotency; see
        orion/substrate/link_accepted_seeds.py. Raises on DB errors so the
        caller can record why no link seeds were minted.
        """
        from orion.substrate.link_accepted_seeds import (
            ACCEPTED_UNSEEDED_LINKS_SQL,
            accepted_links_params,
        )

        with self._engine.connect() as conn:
            rows = conn.execute(
                text(ACCEPTED_UNSEEDED_LINKS_SQL),
                accepted_links_params(lookback_hours=lookback_hours, limit=limit),
            ).mappings().all()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            if isinstance(item.get("edge_ids"), str):
                item["edge_ids"] = json.loads(item["edge_ids"])
            out.append(item)
        return out

    def save_endogenous_curiosity_candidates(
        self,
        signals: list[Any],
        *,
        gate: dict[str, Any] | None = None,
        retention_hours: float = 720.0,
        require_gate_lineage: bool = False,
    ) -> EndogenousCuriosityPersistResult:
        """Persist one bounded candidate set for the felt-state curiosity lane.

        Inserts a single row whose ``candidates_json`` is the JSON array of the
        provided signals, optionally with System One admission ``gate_json``,
        then prunes rows older than ``retention_hours``. Caller caps the list;
        this method is a plain writer.

        When ``gate`` is provided but the ``gate_json`` column is unavailable,
        falls back to a legacy INSERT and returns
        ``gate_lineage_persisted=False`` so a causal noop veto can fail open.
        When ``require_gate_lineage`` is True and lineage cannot be stored,
        still performs the legacy candidates write (so Hub readers keep seeing
        seeds) but reports ``gate_lineage_persisted=False``.
        """
        now = datetime.now(timezone.utc)
        candidates = [sig.model_dump(mode="json") for sig in signals]
        digest = hashlib.sha256(
            "|".join([now.isoformat()] + sorted(str(c.get("signal_id", "")) for c in candidates)).encode("utf-8")
        ).hexdigest()[:24]
        candidate_set_id = f"curiosity-{digest}"
        gate_payload = dict(gate) if gate is not None else None
        if gate_payload is not None:
            gate_payload.setdefault("candidate_set_id", candidate_set_id)
        retention = max(1.0, float(retention_hours))

        def _insert_and_prune(conn, *, with_gate: bool) -> None:
            if with_gate:
                conn.execute(
                    text(
                        """
                        INSERT INTO substrate_endogenous_curiosity_candidates (
                            candidate_set_id, generated_at, candidates_json, gate_json, created_at
                        ) VALUES (
                            :candidate_set_id, :generated_at, :candidates_json, :gate_json, :created_at
                        )
                        ON CONFLICT (candidate_set_id) DO NOTHING
                        """
                    ),
                    {
                        "candidate_set_id": candidate_set_id,
                        "generated_at": now,
                        "candidates_json": Json(candidates),
                        "gate_json": Json(gate_payload) if gate_payload is not None else None,
                        "created_at": now,
                    },
                )
            else:
                conn.execute(
                    text(
                        """
                        INSERT INTO substrate_endogenous_curiosity_candidates (
                            candidate_set_id, generated_at, candidates_json, created_at
                        ) VALUES (
                            :candidate_set_id, :generated_at, :candidates_json, :created_at
                        )
                        ON CONFLICT (candidate_set_id) DO NOTHING
                        """
                    ),
                    {
                        "candidate_set_id": candidate_set_id,
                        "generated_at": now,
                        "candidates_json": Json(candidates),
                        "created_at": now,
                    },
                )
            conn.execute(
                text(
                    f"""
                    DELETE FROM substrate_endogenous_curiosity_candidates
                    WHERE generated_at < now() - interval '{retention} hours'
                    """
                ),
            )

        try:
            with self._engine.begin() as conn:
                _insert_and_prune(conn, with_gate=True)
            return EndogenousCuriosityPersistResult(
                candidate_set_id=candidate_set_id,
                gate_lineage_persisted=True,
            )
        except Exception as exc:
            message = str(exc).lower().replace(" ", "")
            if "gate_json" not in message and "undefinedcolumn" not in message:
                raise
            logger.warning(
                "substrate_endogenous_curiosity_gate_json_unavailable fallback_legacy_insert "
                "require_gate_lineage=%s",
                require_gate_lineage,
            )
            with self._engine.begin() as conn:
                _insert_and_prune(conn, with_gate=False)
            return EndogenousCuriosityPersistResult(
                candidate_set_id=candidate_set_id,
                gate_lineage_persisted=False,
            )

    def save_coalition_dwell(self, projection: AttentionBroadcastProjectionV1) -> None:
        """Append one dwell row per broadcast tick; prunes rows older than 24h."""
        generated_at = projection.generated_at
        attended = sorted(str(node_id) for node_id in projection.attended_node_ids)
        digest = hashlib.sha256(
            "|".join([generated_at.isoformat()] + attended).encode("utf-8")
        ).hexdigest()[:24]
        dwell_ticks = int(projection.dwell_ticks)
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_coalition_dwell_log (
                        dwell_id, generated_at, coalition_ids, candidate_ticks,
                        active, dwell_ticks, salience_trend, created_at
                    ) VALUES (
                        :dwell_id, :generated_at, :coalition_ids, :candidate_ticks,
                        :active, :dwell_ticks, :salience_trend, :created_at
                    )
                    ON CONFLICT (dwell_id) DO NOTHING
                    """
                ),
                {
                    "dwell_id": f"dwell-{digest}",
                    "generated_at": generated_at,
                    "coalition_ids": Json(list(projection.attended_node_ids)),
                    "candidate_ticks": dwell_ticks,
                    "active": dwell_ticks > 0,
                    "dwell_ticks": dwell_ticks,
                    "salience_trend": float(projection.coalition_stability_score),
                    "created_at": now,
                },
            )
            conn.execute(
                text(
                    """
                    DELETE FROM substrate_coalition_dwell_log
                    WHERE generated_at < now() - interval '24 hours'
                    """
                ),
            )

    def save_brain_frame(self, frame, retention_hours: int = 24) -> None:
        """Append one brain-frame row per tick; prune rows beyond retention."""
        now = datetime.now(timezone.utc)
        payload = frame.model_dump(mode="json")
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_brain_frame_log (
                        frame_id, tick_seq, generated_at, phase, frame_json, created_at
                    ) VALUES (
                        :frame_id, :tick_seq, :generated_at, :phase, :frame_json, :created_at
                    )
                    ON CONFLICT (frame_id) DO NOTHING
                    """
                ),
                {
                    "frame_id": frame.frame_id,
                    "tick_seq": int(frame.tick_seq),
                    "generated_at": frame.generated_at,
                    "phase": frame.phase,
                    "frame_json": Json(payload),
                    "created_at": now,
                },
            )
            conn.execute(
                text(
                    f"""
                    DELETE FROM substrate_brain_frame_log
                    WHERE generated_at < now() - interval '{int(retention_hours)} hours'
                    """
                ),
            )

    def load_brain_frames_tail(self, limit: int = 1) -> list[dict]:
        """Return the most-recent N frame payloads, ascending by generated_at."""
        limit = max(1, min(int(limit), 120))
        with self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT frame_json FROM substrate_brain_frame_log
                    ORDER BY generated_at DESC LIMIT :limit
                    """
                ),
                {"limit": limit},
            ).mappings().all()
        frames = [self._coerce_frame_json(r["frame_json"]) for r in rows]
        frames.reverse()
        return frames

    def load_brain_frames_range(self, start, end, max_frames: int = 240) -> list[dict]:
        """Return frames in [start, end], downsampled to at most max_frames, ascending."""
        max_frames = max(1, min(int(max_frames), 2000))
        with self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT frame_json FROM substrate_brain_frame_log
                    WHERE generated_at >= :start AND generated_at <= :end
                    ORDER BY generated_at ASC
                    """
                ),
                {"start": start, "end": end},
            ).mappings().all()
        frames = [self._coerce_frame_json(r["frame_json"]) for r in rows]
        if len(frames) <= max_frames:
            return frames
        step = len(frames) / max_frames
        return [frames[int(i * step)] for i in range(max_frames)]

    def brain_frame_window(self) -> dict:
        """Return retention bounds + earliest/latest frame ts + current phase."""
        with self._engine.connect() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT
                      min(generated_at) AS earliest,
                      max(generated_at) AS latest,
                      count(*) AS n
                    FROM substrate_brain_frame_log
                    """
                ),
            ).mappings().first()
            phase_row = conn.execute(
                text(
                    """
                    SELECT phase FROM substrate_brain_frame_log
                    ORDER BY generated_at DESC LIMIT 1
                    """
                ),
            ).mappings().first()
        earliest = row["earliest"] if row else None
        latest = row["latest"] if row else None
        return {
            "earliest": earliest.isoformat() if hasattr(earliest, "isoformat") else earliest,
            "latest": latest.isoformat() if hasattr(latest, "isoformat") else latest,
            "frame_count": int(row["n"]) if row else 0,
            "phase": (phase_row["phase"] if phase_row else None),
        }

    @staticmethod
    def _coerce_frame_json(value):
        if isinstance(value, str):
            return json.loads(value)
        return value

    def load_node_biometrics(self, projection_id: str) -> NodeBiometricsProjectionV1 | None:
        return self._load_projection(
            "substrate_node_biometrics_projection",
            projection_id,
            NodeBiometricsProjectionV1,
        )

    def save_node_biometrics(self, projection: NodeBiometricsProjectionV1) -> None:
        self._save_projection("substrate_node_biometrics_projection", projection)

    def load_active_pressure(self, projection_id: str) -> ActiveNodePressureProjectionV1 | None:
        return self._load_projection(
            "substrate_active_node_pressure_projection",
            projection_id,
            ActiveNodePressureProjectionV1,
        )

    def save_active_pressure(self, projection: ActiveNodePressureProjectionV1) -> None:
        self._save_projection("substrate_active_node_pressure_projection", projection)

    def load_execution_trajectory(
        self, projection_id: str
    ) -> ExecutionTrajectoryProjectionV1 | None:
        return self._load_projection(
            "substrate_execution_trajectory_projection",
            projection_id,
            ExecutionTrajectoryProjectionV1,
        )

    def save_execution_trajectory(self, projection: ExecutionTrajectoryProjectionV1) -> None:
        self._save_projection("substrate_execution_trajectory_projection", projection)

    def load_chat_session_projection(
        self, projection_id: str
    ) -> ChatSessionProjectionV1 | None:
        return self._load_projection(
            "substrate_chat_session_projection",
            projection_id,
            ChatSessionProjectionV1,
        )

    def save_chat_session_projection(self, projection: ChatSessionProjectionV1) -> None:
        self._save_projection("substrate_chat_session_projection", projection)

    def load_route_arbitration(
        self, projection_id: str
    ) -> RouteArbitrationProjectionV1 | None:
        return self._load_projection(
            "substrate_route_arbitration_projection",
            projection_id,
            RouteArbitrationProjectionV1,
        )

    def save_route_arbitration(self, projection: RouteArbitrationProjectionV1) -> None:
        self._save_projection("substrate_route_arbitration_projection", projection)

    def load_llm_inference_projection(
        self, projection_id: str = LLM_INFERENCE_PROJECTION_ID
    ) -> LlmInferenceProjectionV1 | None:
        return self._load_projection(
            "substrate_llm_inference_projection",
            projection_id,
            LlmInferenceProjectionV1,
        )

    def save_llm_inference_projection(self, projection: LlmInferenceProjectionV1) -> None:
        self._save_projection("substrate_llm_inference_projection", projection)

    def load_storage_write_projection(
        self, projection_id: str = STORAGE_WRITE_PROJECTION_ID
    ) -> StorageWriteProjectionV1 | None:
        return self._load_projection(
            "substrate_storage_write_projection",
            projection_id,
            StorageWriteProjectionV1,
        )

    def save_storage_write_projection(self, projection: StorageWriteProjectionV1) -> None:
        self._save_projection("substrate_storage_write_projection", projection)

    def load_vision_organ_projection(
        self, projection_id: str = VISION_ORGAN_PROJECTION_ID
    ) -> VisionOrganProjectionV1 | None:
        return self._load_projection(
            "substrate_vision_organ_projection",
            projection_id,
            VisionOrganProjectionV1,
        )

    def save_vision_organ_projection(self, projection: VisionOrganProjectionV1) -> None:
        self._save_projection("substrate_vision_organ_projection", projection)

    def load_transport_bus_projection(
        self, projection_id: str = TRANSPORT_BUS_PROJECTION_ID
    ) -> TransportBusProjectionV1 | None:
        with self._engine.connect() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT projection_json FROM substrate_transport_bus_projection
                    WHERE projection_id = :projection_id
                    """
                ),
                {"projection_id": projection_id},
            ).mappings().first()
        if not row:
            return None
        payload = row["projection_json"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        return TransportBusProjectionV1.model_validate(payload)

    def save_transport_bus_projection(self, projection: TransportBusProjectionV1) -> None:
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_transport_bus_projection (
                        projection_id, projection_json, updated_at
                    ) VALUES (
                        :projection_id, :projection_json, :updated_at
                    )
                    ON CONFLICT (projection_id) DO UPDATE SET
                        projection_json = EXCLUDED.projection_json,
                        updated_at = EXCLUDED.updated_at
                    """
                ),
                {
                    "projection_id": projection.projection_id,
                    "projection_json": Json(projection.model_dump(mode="json")),
                    "updated_at": projection.updated_at,
                },
            )

    def save_receipt(self, receipt: ReductionReceiptV1) -> None:
        from app.receipt_pruner import get_cached_pressure_state

        s = get_settings()
        retention_settings = _retention_settings_from_app(s)
        disk_critical, table_critical = get_cached_pressure_state()
        force_metadata = (
            s.receipt_emergency_metadata_only and (disk_critical or table_critical)
        )

        params = _build_receipt_insert_params(
            receipt,
            retention_settings=retention_settings,
            rng_value=random.random(),
            force_metadata=force_metadata,
        )
        insert_params = {
            **params,
            "receipt_json": Json(params["receipt_json"]),
        }

        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_reduction_receipts (
                        receipt_id, organ_id, emission_id, receipt_json, created_at,
                        receipt_kind, receipt_status, event_id, delta_id, reducer_name,
                        stream_name, payload_hash, payload_bytes, is_full_payload,
                        expires_at
                    ) VALUES (
                        :receipt_id, :organ_id, :emission_id, :receipt_json, :created_at,
                        :receipt_kind, :receipt_status, :event_id, :delta_id, :reducer_name,
                        :stream_name, :payload_hash, :payload_bytes, :is_full_payload,
                        :expires_at
                    )
                    ON CONFLICT (receipt_id) DO NOTHING
                    """
                ),
                insert_params,
            )

    def fetch_receipts_between(
        self,
        *,
        start: datetime,
        end: datetime,
        limit: int = 500,
    ) -> list[ReductionReceiptV1]:
        """Receipts in [start, end] for episodic consolidation, oldest first.

        Metadata-only rows (compact receipt_json) still validate — absent event
        lists default to empty. Unparseable rows are skipped, not fatal.
        """
        with self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT receipt_json FROM substrate_reduction_receipts
                    WHERE created_at >= :start AND created_at <= :end
                    ORDER BY created_at ASC, receipt_id ASC
                    LIMIT :limit
                    """
                ),
                {"start": start, "end": end, "limit": limit},
            ).mappings().all()
        receipts: list[ReductionReceiptV1] = []
        for row in rows:
            payload = row["receipt_json"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            try:
                receipts.append(ReductionReceiptV1.model_validate(payload))
            except Exception:
                logger.warning("substrate_receipt_parse_failed", exc_info=True)
        return receipts

    def save_episode_summary(self, episode: EpisodeSummaryV1) -> bool:
        """Insert a proposal-marked episode; idempotent on episode_id."""
        with self._engine.begin() as conn:
            result = conn.execute(
                text(
                    """
                    INSERT INTO substrate_episode_summaries (
                        episode_id, status, window_start, window_end,
                        episode_json, created_at
                    ) VALUES (
                        :episode_id, :status, :window_start, :window_end,
                        :episode_json, :created_at
                    )
                    ON CONFLICT (episode_id) DO NOTHING
                    """
                ),
                {
                    "episode_id": episode.episode_id,
                    "status": episode.status,
                    "window_start": episode.window_start,
                    "window_end": episode.window_end,
                    "episode_json": Json(episode.model_dump(mode="json")),
                    "created_at": episode.created_at,
                },
            )
            return bool(result.rowcount)

    def fetch_recent_episode_summaries(self, *, limit: int = 20) -> list[EpisodeSummaryV1]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT episode_json FROM substrate_episode_summaries
                    ORDER BY window_end DESC
                    LIMIT :limit
                    """
                ),
                {"limit": limit},
            ).mappings().all()
        episodes: list[EpisodeSummaryV1] = []
        for row in rows:
            payload = row["episode_json"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            try:
                episodes.append(EpisodeSummaryV1.model_validate(payload))
            except Exception:
                logger.warning("substrate_episode_parse_failed", exc_info=True)
        return episodes

    def prune_episode_summaries(self, *, older_than: datetime) -> int:
        with self._engine.begin() as conn:
            result = conn.execute(
                text(
                    """
                    DELETE FROM substrate_episode_summaries
                    WHERE created_at < :older_than
                    """
                ),
                {"older_than": older_than},
            )
            return int(result.rowcount or 0)

    def save_emission(self, emission: OrganEmissionV1) -> None:
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_organ_emissions (
                        emission_id, organ_id, invocation_id, emission_json, created_at
                    ) VALUES (
                        :emission_id, :organ_id, :invocation_id, :emission_json, :created_at
                    )
                    ON CONFLICT (emission_id) DO NOTHING
                    """
                ),
                {
                    "emission_id": emission.emission_id,
                    "organ_id": emission.organ_id,
                    "invocation_id": emission.invocation_id,
                    "emission_json": Json(emission.model_dump(mode="json")),
                    "created_at": now,
                },
            )

    def latest_emission_for_node(self, node_id: str) -> OrganEmissionV1 | None:
        with self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT emission_json FROM substrate_organ_emissions
                    WHERE organ_id = 'biometrics_pressure'
                    ORDER BY created_at DESC
                    LIMIT 50
                    """
                ),
            ).mappings().all()
        for row in rows:
            payload = row["emission_json"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            emission = OrganEmissionV1.model_validate(payload)
            if emission_touches_node(emission, node_id):
                return emission
        return None

    def latest_receipt_for_node(self, node_id: str) -> ReductionReceiptV1 | None:
        with self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT receipt_json FROM substrate_reduction_receipts
                    ORDER BY created_at DESC
                    LIMIT 50
                    """
                ),
            ).mappings().all()
        for row in rows:
            payload = row["receipt_json"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            receipt = ReductionReceiptV1.model_validate(payload)
            if receipt_touches_node(receipt, node_id):
                return receipt
        return None

    def load_receipt(self, receipt_id: str) -> ReductionReceiptV1 | None:
        with self._engine.connect() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT receipt_json FROM substrate_reduction_receipts
                    WHERE receipt_id = :receipt_id
                    """
                ),
                {"receipt_id": receipt_id},
            ).mappings().first()
        if not row:
            return None
        payload = row["receipt_json"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        return ReductionReceiptV1.model_validate(payload)

    def grammar_cursor_metrics(self, cursor_name: str) -> dict[str, Any]:
        """Pending backlog and stream lag for a grammar reducer cursor."""
        spec = GRAMMAR_CURSOR_REGISTRY.get(cursor_name)
        if spec is None:
            raise ValueError(f"unknown cursor_name: {cursor_name}")
        source_services, trace_prefix = spec
        trace_like = _trace_id_like_pattern(trace_prefix)

        with self._engine.connect() as conn:
            cursor_row = conn.execute(
                text(
                    """
                    SELECT last_event_created_at, last_event_id
                    FROM substrate_reduction_cursor
                    WHERE cursor_name = :cursor_name
                    """
                ),
                {"cursor_name": cursor_name},
            ).mappings().first()
            head_row = conn.execute(
                text(
                    """
                    SELECT created_at, event_id
                    FROM grammar_events
                    WHERE source_service = ANY(:source_services)
                      AND trace_id LIKE :trace_like
                    ORDER BY created_at DESC, event_id DESC
                    LIMIT 1
                    """
                ),
                {"source_services": list(source_services), "trace_like": trace_like},
            ).mappings().first()

            pending = 0
            if cursor_row and cursor_row["last_event_created_at"]:
                pending = int(
                    conn.execute(
                        text(
                            """
                            SELECT COUNT(*)
                            FROM grammar_events
                            WHERE source_service = ANY(:source_services)
                              AND trace_id LIKE :trace_like
                              AND (
                                created_at > :cursor_ts
                                OR (
                                  created_at = :cursor_ts
                                  AND event_id > :cursor_id
                                )
                              )
                            """
                        ),
                        {
                            "source_services": list(source_services),
                            "trace_like": trace_like,
                            "cursor_ts": cursor_row["last_event_created_at"],
                            "cursor_id": cursor_row["last_event_id"] or "",
                        },
                    ).scalar()
                    or 0
                )

        cursor_ts = cursor_row["last_event_created_at"] if cursor_row else None
        cursor_wall_lag = _cursor_lag_seconds(cursor_ts) if cursor_ts else None
        stream_lag: float | None = None
        if cursor_ts and head_row and head_row["created_at"]:
            head_ts = head_row["created_at"]
            if head_ts.tzinfo is None:
                head_ts = head_ts.replace(tzinfo=timezone.utc)
            cts = cursor_ts if cursor_ts.tzinfo else cursor_ts.replace(tzinfo=timezone.utc)
            stream_lag = max(0.0, (head_ts - cts).total_seconds())

        return {
            "cursor_name": cursor_name,
            "pending_backlog": pending,
            "stream_lag_sec": None if stream_lag == float("inf") else stream_lag,
            "cursor_wall_lag_sec": None if cursor_wall_lag == float("inf") else cursor_wall_lag,
            "head_event_created_at": (
                head_row["created_at"].isoformat() if head_row and head_row["created_at"] else None
            ),
            "head_event_id": head_row["event_id"] if head_row else None,
        }

    def cursor_positions(self) -> list[dict[str, Any]]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT cursor_name, last_event_created_at, last_event_id, updated_at
                    FROM substrate_reduction_cursor
                    ORDER BY cursor_name
                    """
                ),
            ).mappings().all()
        out: list[dict[str, Any]] = []
        for row in rows:
            last_at = row["last_event_created_at"]
            lag_sec = _cursor_lag_seconds(last_at) if last_at else None
            out.append(
                {
                    "cursor_name": row["cursor_name"],
                    "last_event_created_at": last_at.isoformat() if last_at else None,
                    "last_event_id": row["last_event_id"],
                    "updated_at": row["updated_at"].isoformat() if row["updated_at"] else None,
                    "lag_sec": None if lag_sec == float("inf") else lag_sec,
                }
            )
        return out

    def reset_grammar_cursor(
        self,
        *,
        cursor_name: str,
        mode: str,
        at_timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Operator recovery: reset reducer cursor. Caller must validate auth/mode/name."""
        spec = GRAMMAR_CURSOR_REGISTRY.get(cursor_name)
        if spec is None:
            raise ValueError(f"unknown cursor_name: {cursor_name}")
        source_services, trace_prefix = spec
        trace_like = _trace_id_like_pattern(trace_prefix)
        mode_norm = mode.strip().lower()

        def _finish(
            *,
            prior_created_at: str | None,
            prior_event_id: str | None,
            new_created_at: datetime,
            new_event_id: str,
            history_may_be_skipped: bool,
            extra: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            out: dict[str, Any] = {
                "cursor_name": cursor_name,
                "mode": mode_norm,
                "prior_created_at": prior_created_at,
                "prior_event_id": prior_event_id,
                "new_created_at": new_created_at.isoformat(),
                "new_event_id": new_event_id,
                "history_may_be_skipped": history_may_be_skipped,
            }
            if extra:
                out.update(extra)
            return out

        with self._engine.begin() as conn:
            prior_row = conn.execute(
                text(
                    """
                    SELECT last_event_created_at, last_event_id
                    FROM substrate_reduction_cursor
                    WHERE cursor_name = :cursor_name
                    """
                ),
                {"cursor_name": cursor_name},
            ).mappings().first()
            prior_created_at = (
                prior_row["last_event_created_at"].isoformat()
                if prior_row and prior_row["last_event_created_at"]
                else None
            )
            prior_event_id = prior_row["last_event_id"] if prior_row else None

            if mode_norm == "earliest":
                row = conn.execute(
                    text(
                        """
                        SELECT created_at, event_id
                        FROM grammar_events
                        WHERE source_service = ANY(:source_services)
                          AND trace_id LIKE :trace_like
                        ORDER BY created_at ASC, event_id ASC
                        LIMIT 1
                        """
                    ),
                    {"source_services": list(source_services), "trace_like": trace_like},
                ).mappings().first()
                created_at = datetime(1970, 1, 1, tzinfo=timezone.utc)
                event_id = ""
                self._write_grammar_cursor(
                    conn,
                    cursor_name=cursor_name,
                    created_at=created_at,
                    event_id=event_id,
                )
                return _finish(
                    prior_created_at=prior_created_at,
                    prior_event_id=prior_event_id,
                    new_created_at=created_at,
                    new_event_id=event_id,
                    history_may_be_skipped=False,
                    extra={
                        "first_event_created_at": row["created_at"].isoformat() if row else None,
                        "first_event_id": row["event_id"] if row else None,
                    },
                )

            if mode_norm == "tail":
                self._seed_grammar_cursor_at_tail(
                    conn,
                    cursor_name=cursor_name,
                    source_services=source_services,
                    trace_prefix=trace_prefix,
                    reason="operator_tail_reset",
                    operator_initiated=True,
                )
                row = conn.execute(
                    text(
                        """
                        SELECT last_event_created_at, last_event_id
                        FROM substrate_reduction_cursor
                        WHERE cursor_name = :cursor_name
                        """
                    ),
                    {"cursor_name": cursor_name},
                ).mappings().one()
                return _finish(
                    prior_created_at=prior_created_at,
                    prior_event_id=prior_event_id,
                    new_created_at=row["last_event_created_at"],
                    new_event_id=row["last_event_id"] or "",
                    history_may_be_skipped=True,
                )

            if mode_norm == "timestamp":
                if at_timestamp is None:
                    raise ValueError("timestamp mode requires at_timestamp")
                if at_timestamp.tzinfo is None:
                    raise ValueError("timestamp must be timezone-aware")
                row = conn.execute(
                    text(
                        """
                        SELECT created_at, event_id
                        FROM grammar_events
                        WHERE source_service = ANY(:source_services)
                          AND trace_id LIKE :trace_like
                          AND created_at <= :at_ts
                        ORDER BY created_at DESC, event_id DESC
                        LIMIT 1
                        """
                    ),
                    {
                        "source_services": list(source_services),
                        "trace_like": trace_like,
                        "at_ts": at_timestamp,
                    },
                ).mappings().first()
                if not row:
                    created_at = datetime(1970, 1, 1, tzinfo=timezone.utc)
                    event_id = ""
                else:
                    created_at = row["created_at"]
                    event_id = row["event_id"]
                self._write_grammar_cursor(
                    conn,
                    cursor_name=cursor_name,
                    created_at=created_at,
                    event_id=event_id,
                )
                return _finish(
                    prior_created_at=prior_created_at,
                    prior_event_id=prior_event_id,
                    new_created_at=created_at,
                    new_event_id=event_id,
                    history_may_be_skipped=True,
                    extra={"at_timestamp": at_timestamp.isoformat()},
                )

        raise ValueError(f"unsupported cursor reset mode: {mode}")

    def grammar_event_created_at(self, event_id: str) -> datetime | None:
        with self._engine.connect() as conn:
            row = conn.execute(
                text("SELECT created_at FROM grammar_events WHERE event_id = :event_id"),
                {"event_id": event_id},
            ).mappings().first()
        if not row:
            return None
        created_at = row["created_at"]
        if created_at.tzinfo is None:
            return created_at.replace(tzinfo=timezone.utc)
        return created_at

    def latest_receipt(self) -> ReductionReceiptV1 | None:
        with self._engine.connect() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT receipt_json FROM substrate_reduction_receipts
                    ORDER BY created_at DESC
                    LIMIT 1
                    """
                ),
            ).mappings().first()
        if not row:
            return None
        payload = row["receipt_json"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        return ReductionReceiptV1.model_validate(payload)

    def save_quarantine(
        self,
        *,
        reducer_key: str,
        cursor_name: str,
        event_id: str,
        trace_id: str | None,
        reason: str,
    ) -> str:
        quarantine_id = f"quarantine:{reducer_key}:{event_id}"
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_reducer_quarantine (
                        quarantine_id, reducer_key, cursor_name, event_id,
                        trace_id, reason, quarantined_at
                    ) VALUES (
                        :quarantine_id, :reducer_key, :cursor_name, :event_id,
                        :trace_id, :reason, :quarantined_at
                    )
                    ON CONFLICT (quarantine_id) DO UPDATE SET
                        reason = EXCLUDED.reason,
                        trace_id = COALESCE(EXCLUDED.trace_id, substrate_reducer_quarantine.trace_id)
                    """
                ),
                {
                    "quarantine_id": quarantine_id,
                    "reducer_key": reducer_key,
                    "cursor_name": cursor_name,
                    "event_id": event_id,
                    "trace_id": trace_id,
                    "reason": reason,
                    "quarantined_at": now,
                },
            )
        return quarantine_id

    def quarantine_summary(
        self,
        *,
        examples_per_reducer: int = 10,
    ) -> dict[str, Any]:
        with self._engine.connect() as conn:
            count_rows = conn.execute(
                text(
                    """
                    SELECT cursor_name, COUNT(*) AS unacked_count
                    FROM substrate_reducer_quarantine
                    WHERE acknowledged_at IS NULL
                    GROUP BY cursor_name
                    """
                ),
            ).mappings().all()
            example_rows = conn.execute(
                text(
                    """
                    SELECT reducer_key, cursor_name, event_id, trace_id, reason,
                           quarantined_at, acknowledged_at
                    FROM substrate_reducer_quarantine
                    WHERE acknowledged_at IS NULL
                    ORDER BY quarantined_at DESC
                    """
                ),
            ).mappings().all()

        unack_by_cursor: dict[str, int] = {
            row["cursor_name"]: int(row["unacked_count"]) for row in count_rows
        }
        unack_by_reducer: dict[str, int] = {}
        examples_by_reducer: dict[str, list[dict[str, Any]]] = {}
        for row in example_rows:
            reducer_key = row["reducer_key"]
            unack_by_reducer[reducer_key] = unack_by_reducer.get(reducer_key, 0) + 1
            bucket = examples_by_reducer.setdefault(reducer_key, [])
            if len(bucket) >= examples_per_reducer:
                continue
            bucket.append(
                {
                    "event_id": row["event_id"],
                    "trace_id": row["trace_id"],
                    "reason": row["reason"],
                    "quarantined_at": (
                        row["quarantined_at"].isoformat() if row["quarantined_at"] else None
                    ),
                }
            )

        quarantine_by_reducer: dict[str, dict[str, Any]] = {}
        for reducer_key, examples in examples_by_reducer.items():
            quarantine_by_reducer[reducer_key] = {
                "unacknowledged_count": unack_by_reducer.get(reducer_key, 0),
                "recent_examples": examples,
            }
        for reducer_key, count in unack_by_reducer.items():
            if reducer_key not in quarantine_by_reducer:
                quarantine_by_reducer[reducer_key] = {
                    "unacknowledged_count": count,
                    "recent_examples": [],
                }

        return {
            "unacknowledged_quarantine_count_by_reducer": unack_by_reducer,
            "unacknowledged_quarantine_count_by_cursor": unack_by_cursor,
            "quarantine_by_reducer": quarantine_by_reducer,
        }

    def acknowledge_quarantine(
        self,
        *,
        cursor_name: str,
        event_id: str | None,
        ack_all: bool,
        actor: str,
    ) -> int:
        now = datetime.now(timezone.utc)
        with self._engine.begin() as conn:
            if ack_all:
                result = conn.execute(
                    text(
                        """
                        UPDATE substrate_reducer_quarantine
                        SET acknowledged_at = :now, acknowledged_by = :actor
                        WHERE cursor_name = :cursor_name
                          AND acknowledged_at IS NULL
                        """
                    ),
                    {
                        "now": now,
                        "actor": actor,
                        "cursor_name": cursor_name,
                    },
                )
                return int(result.rowcount or 0)

            if not event_id:
                raise ValueError("event_id required unless ack_all=true")
            result = conn.execute(
                text(
                    """
                    UPDATE substrate_reducer_quarantine
                    SET acknowledged_at = :now, acknowledged_by = :actor
                    WHERE cursor_name = :cursor_name
                      AND event_id = :event_id
                      AND acknowledged_at IS NULL
                    """
                ),
                {
                    "now": now,
                    "actor": actor,
                    "cursor_name": cursor_name,
                    "event_id": event_id,
                },
            )
            return int(result.rowcount or 0)
