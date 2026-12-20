from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
import json
import sqlite3
from typing import Any

from orion.core.schemas.substrate_review_telemetry import (
    GraphReviewCalibrationRecommendationV1,
    GraphReviewCalibrationRequestV1,
    GraphReviewTelemetryQueryV1,
    GraphReviewTelemetryRecordV1,
    GraphReviewTelemetrySummaryV1,
)


@dataclass
class GraphReviewTelemetryRecorder:
    max_records: int = 2000
    sql_db_path: str | None = None
    postgres_url: str | None = None
    _records: list[GraphReviewTelemetryRecordV1] = field(default_factory=list)
    _source_kind: str = field(default="memory", init=False)
    _last_error: str | None = field(default=None, init=False)
    _engine_cache: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.postgres_url:
            try:
                self._ensure_postgres_schema()
                self._load_from_postgres()
                self._source_kind = "postgres"
                return
            except Exception as exc:
                self._last_error = str(exc)
                self._source_kind = "fallback"
        if self.sql_db_path:
            self._ensure_sql_schema()
            self._load_from_sql()
            self._source_kind = "sqlite"

    def source_kind(self) -> str:
        return self._source_kind

    def degraded(self) -> bool:
        return self._source_kind == "fallback" or self._last_error is not None

    def last_error(self) -> str | None:
        return self._last_error

    def record(self, entry: GraphReviewTelemetryRecordV1) -> None:
        self._records.append(entry)
        if len(self._records) > self.max_records:
            self._records = self._records[-self.max_records :]
        if self.sql_db_path:
            self._insert_sql(entry)
            self._trim_sql()

        if self.postgres_url:
            try:
                self._insert_postgres(entry)
                self._trim_postgres()
                self._source_kind = "postgres"
                self._last_error = None
                return
            except Exception as exc:
                self._source_kind = "fallback"
                self._last_error = str(exc)
        if self.sql_db_path:
            self._insert_sql(entry)
            self._trim_sql()

    def query(self, query: GraphReviewTelemetryQueryV1) -> list[GraphReviewTelemetryRecordV1]:
        records, _ = self.query_with_attrition(query)
        return records

    def query_with_attrition(
        self, query: GraphReviewTelemetryQueryV1
    ) -> tuple[list[GraphReviewTelemetryRecordV1], dict[str, Any]]:
        """query(), plus a stage-by-stage account of what each filter dropped.

        A consumer that fetches zero rows cannot otherwise tell "the store is
        empty" from "my filter can never match anything in it". The substrate
        mutation scheduler sat in the second state for five weeks while
        reporting the first: 1,358 rows in the store, every one of them failing
        exactly one of its two filter conditions, logged forever as
        `signals_processed: 0`. See
        docs/superpowers/specs/2026-08-30-mutation-signal-starvation-finding.md.

        Costs one store load, the same as query() -- the histograms are computed
        from the rows already in hand, not a second round trip.
        """
        records = self._records
        if self.postgres_url:
            try:
                records = self._load_from_postgres()
                self._source_kind = "postgres"
                self._last_error = None
            except Exception as exc:
                self._source_kind = "fallback"
                self._last_error = str(exc)
        elif self.sql_db_path:
            records = self._load_from_sql()

        total_records = len(records)
        # Unbounded on purpose: invocation_surface and target_zone are closed
        # Literals enforced by pydantic on every write and read path, so these
        # histograms are structurally capped at 2 and 5 keys. A cap here would be
        # ceremony that can never fire.
        surface_histogram = Counter(str(r.invocation_surface or "unknown") for r in records)
        zone_histogram = Counter(str(r.target_zone or "unknown") for r in records)
        dropped_by: dict[str, int] = {}

        def _apply(field: str, predicate) -> None:
            nonlocal records
            before = len(records)
            records = [r for r in records if predicate(r)]
            dropped = before - len(records)
            if dropped:
                dropped_by[field] = dropped

        if query.since is not None:
            _apply("since", lambda r: r.selected_at >= query.since)
        if query.invocation_surface is not None:
            _apply("invocation_surface", lambda r: r.invocation_surface == query.invocation_surface)
        if query.target_zone is not None:
            _apply("target_zone", lambda r: r.target_zone == query.target_zone)
        if query.subject_ref is not None:
            _apply("subject_ref", lambda r: r.subject_ref == query.subject_ref)
        if query.queue_item_id is not None:
            _apply("queue_item_id", lambda r: r.queue_item_id == query.queue_item_id)
        if query.outcome is not None:
            _apply("outcome", lambda r: r.execution_outcome == query.outcome)
        if query.frontier_followup_invoked is not None:
            _apply(
                "frontier_followup_invoked",
                lambda r: r.frontier_followup_invoked == query.frontier_followup_invoked,
            )
        records = sorted(records, key=lambda r: r.selected_at, reverse=True)
        matched = len(records)
        matched_zone_histogram = Counter(str(r.target_zone or "unknown") for r in records)
        returned = records[: query.limit]
        attrition = {
            "total_records": total_records,
            "matched": matched,
            "returned": len(returned),
            "limit": query.limit,
            "dropped_by": dropped_by,
            "surface_histogram": dict(surface_histogram),
            "zone_histogram": dict(zone_histogram),
            # Zones among the rows that PASSED the other filters but before the
            # limit slice. A caller whose own downstream zone filter drops
            # everything needs this to tell "no usable rows exist" from "usable
            # rows exist but the limit sliced them off the end" -- the whole-store
            # histogram above cannot, because it also counts rows this query
            # already rejected.
            "matched_zone_histogram": dict(matched_zone_histogram),
            # Distinguishes the three ways a consumer legitimately sees zero.
            "starved": bool(total_records > 0 and matched == 0),
        }
        return returned, attrition

    def summary(self, query: GraphReviewTelemetryQueryV1) -> GraphReviewTelemetrySummaryV1:
        records = self.query(query)
        outcome_counts = Counter(r.execution_outcome for r in records)
        zone_counts = Counter((r.target_zone or "unknown") for r in records)
        surface_counts = Counter(r.invocation_surface for r in records)
        frontier_counts = Counter("invoked" if r.frontier_followup_invoked else "not_invoked" for r in records)

        resolution_cycles = [
            r.cycle_count_before
            for r in records
            if r.cycle_count_before is not None and r.execution_outcome in {"executed", "terminated", "suppressed"}
        ]
        runtime_ms = [r.runtime_duration_ms for r in records]

        notes = ["bounded_telemetry_summary_v1"]
        if self.degraded() and self._last_error:
            notes.append("degraded_source_fallback")

        return GraphReviewTelemetrySummaryV1(
            total_executions=outcome_counts.get("executed", 0),
            total_noops=outcome_counts.get("noop", 0),
            total_suppressed=outcome_counts.get("suppressed", 0),
            total_terminated=outcome_counts.get("terminated", 0),
            total_failed=outcome_counts.get("failed", 0),
            outcome_counts=dict(outcome_counts),
            zone_counts=dict(zone_counts),
            surface_counts=dict(surface_counts),
            frontier_followup_counts=dict(frontier_counts),
            avg_cycles_before_resolution=(sum(resolution_cycles) / len(resolution_cycles)) if resolution_cycles else 0.0,
            avg_runtime_duration_ms=(sum(runtime_ms) / len(runtime_ms)) if runtime_ms else 0.0,
            query_metadata={
                "limit": query.limit,
                "since": query.since.isoformat() if isinstance(query.since, datetime) else None,
                "source_kind": self.source_kind(),
            },
            notes=notes,
        )

    def _ensure_sql_schema(self) -> None:
        if not self.sql_db_path:
            return
        with sqlite3.connect(self.sql_db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS substrate_review_telemetry (
                    telemetry_id TEXT PRIMARY KEY,
                    selected_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _insert_sql(self, entry: GraphReviewTelemetryRecordV1) -> None:
        if not self.sql_db_path:
            return
        with sqlite3.connect(self.sql_db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO substrate_review_telemetry(telemetry_id, selected_at, payload_json)
                VALUES (?, ?, ?)
                """,
                (
                    entry.telemetry_id,
                    entry.selected_at.isoformat(),
                    json.dumps(entry.model_dump(mode="json"), ensure_ascii=False, sort_keys=True),
                ),
            )
            conn.commit()

    def _trim_sql(self) -> None:
        if not self.sql_db_path:
            return
        with sqlite3.connect(self.sql_db_path) as conn:
            conn.execute(
                """
                DELETE FROM substrate_review_telemetry
                WHERE telemetry_id IN (
                    SELECT telemetry_id FROM substrate_review_telemetry
                    ORDER BY selected_at DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (self.max_records,),
            )
            conn.commit()

    def _load_from_sql(self) -> list[GraphReviewTelemetryRecordV1]:
        if not self.sql_db_path:
            return list(self._records)
        with sqlite3.connect(self.sql_db_path) as conn:
            rows = conn.execute("SELECT payload_json FROM substrate_review_telemetry ORDER BY selected_at ASC").fetchall()
        self._records = [
            GraphReviewTelemetryRecordV1.model_validate(json.loads(payload_json))
            for (payload_json,) in rows
        ][-self.max_records :]
        return list(self._records)

    def _engine(self):
        """One pool for the life of the store (see mutation_control_surface._engine).

        A per-call create_engine() left one idle connection open per call until
        garbage collection; the hub's 30 s autonomy loop pushed it to 149
        Postgres connections on 2026-11-02.
        """
        if self._engine_cache is None:
            from sqlalchemy import create_engine

            self._engine_cache = create_engine(self.postgres_url, pool_pre_ping=True)
        return self._engine_cache

    def _ensure_postgres_schema(self) -> None:
        if not self.postgres_url:
            return
        import logging
        from sqlalchemy import text

        engine = self._engine()
        dialect = getattr(getattr(engine, "dialect", None), "name", None)
        with engine.begin() as conn:
            if (
                dialect in (None, "postgresql")
                and conn.execute(
                    text("SELECT to_regclass(:rel)"),
                    {"rel": "public.substrate_review_telemetry"},
                ).scalar()
                is not None
            ):
                logging.getLogger(__name__).info("boot_ddl_skipped store=review_telemetry reason=objects_present")
                return
            conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS substrate_review_telemetry (
                        telemetry_id TEXT PRIMARY KEY,
                        selected_at TIMESTAMPTZ NOT NULL,
                        payload_json JSONB NOT NULL
                    )
                    """
                )
            )

    def _insert_postgres(self, entry: GraphReviewTelemetryRecordV1) -> None:
        if not self.postgres_url:
            return
        from sqlalchemy import text

        engine = self._engine()
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO substrate_review_telemetry(telemetry_id, selected_at, payload_json)
                    VALUES (:telemetry_id, :selected_at, CAST(:payload_json AS JSONB))
                    ON CONFLICT (telemetry_id) DO UPDATE SET
                      selected_at = EXCLUDED.selected_at,
                      payload_json = EXCLUDED.payload_json
                    """
                ),
                {
                    "telemetry_id": entry.telemetry_id,
                    "selected_at": entry.selected_at,
                    "payload_json": json.dumps(entry.model_dump(mode="json"), ensure_ascii=False, sort_keys=True),
                },
            )

    def _trim_postgres(self) -> None:
        if not self.postgres_url:
            return
        from sqlalchemy import text

        engine = self._engine()
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    DELETE FROM substrate_review_telemetry
                    WHERE telemetry_id IN (
                        SELECT telemetry_id FROM substrate_review_telemetry
                        ORDER BY selected_at DESC
                        OFFSET :max_records
                    )
                    """
                ),
                {"max_records": self.max_records},
            )

    def _load_from_postgres(self) -> list[GraphReviewTelemetryRecordV1]:
        if not self.postgres_url:
            return list(self._records)
        from sqlalchemy import text

        engine = self._engine()
        with engine.begin() as conn:
            rows = conn.execute(
                text("SELECT payload_json::text FROM substrate_review_telemetry ORDER BY selected_at ASC")
            ).fetchall()
        self._records = [
            GraphReviewTelemetryRecordV1.model_validate(json.loads(payload_json))
            for (payload_json,) in rows
        ][-self.max_records :]
        return list(self._records)


class GraphReviewCalibrationAnalyzer:
    def recommend(
        self,
        *,
        summary: GraphReviewTelemetrySummaryV1,
        request: GraphReviewCalibrationRequestV1 | None = None,
    ) -> list[GraphReviewCalibrationRecommendationV1]:
        policy = request or GraphReviewCalibrationRequestV1()
        total = sum(summary.outcome_counts.values())
        if total < policy.min_sample_size:
            return [
                GraphReviewCalibrationRecommendationV1(
                    recommendation_type="hold",
                    target_parameter="review_policy",
                    current_value="unchanged",
                    suggested_value="unchanged",
                    rationale="insufficient telemetry sample size",
                    sample_size=total,
                    confidence=0.2,
                    notes=["insufficient_data"],
                )
            ]

        recommendations: list[GraphReviewCalibrationRecommendationV1] = []
        suppression_ratio = summary.total_suppressed / total
        requeue_ratio = (summary.outcome_counts.get("executed", 0) / total) if total else 0.0
        failure_ratio = summary.total_failed / total

        if suppression_ratio > policy.high_suppression_ratio:
            recommendations.append(
                GraphReviewCalibrationRecommendationV1(
                    recommendation_type="increase_suppression_threshold",
                    target_parameter="suppress_after_low_value_cycles",
                    current_value="current",
                    suggested_value="+1",
                    rationale="suppression ratio indicates premature suppression churn",
                    sample_size=total,
                    confidence=0.72,
                )
            )

        if requeue_ratio > policy.high_requeue_ratio:
            recommendations.append(
                GraphReviewCalibrationRecommendationV1(
                    recommendation_type="increase_cadence_interval",
                    target_parameter="normal_revisit_seconds",
                    current_value="current",
                    suggested_value="+20%",
                    rationale="high repeated execution ratio suggests cadence may be too aggressive",
                    sample_size=total,
                    confidence=0.68,
                )
            )

        if failure_ratio > policy.high_failure_ratio:
            recommendations.append(
                GraphReviewCalibrationRecommendationV1(
                    recommendation_type="decrease_max_cycles",
                    target_parameter="max_cycles_*",
                    current_value="current",
                    suggested_value="-1",
                    rationale="high failure ratio suggests reducing repeated runtime attempts",
                    sample_size=total,
                    confidence=0.74,
                )
            )

        if not recommendations:
            recommendations.append(
                GraphReviewCalibrationRecommendationV1(
                    recommendation_type="hold",
                    target_parameter="review_policy",
                    current_value="unchanged",
                    suggested_value="unchanged",
                    rationale="telemetry indicates balanced loop behavior",
                    sample_size=total,
                    confidence=0.7,
                    notes=["no_change_recommended"],
                )
            )

        return recommendations
