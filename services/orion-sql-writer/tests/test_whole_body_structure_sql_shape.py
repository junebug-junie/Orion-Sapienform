"""Shape checks for the Layer 2 write path (Patch 4, issue #3291). No Postgres required.

Bus -> sql-writer -> SQL: `WholeBodyStructureSQL` is in MODEL_MAP and INSERT_ONLY_MODELS, the
kind is routed in DEFAULT_ROUTE_MAP and in .env_example (the env alias replaces the default), the
channel is subscribed in both, the columns equal the shared column tuple the Hub reads, and the
90-day prune keeps recent rows.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from orion.schemas.causal_geometry import (  # noqa: E402
    WHOLE_BODY_STRUCTURE_SQL_COLUMNS,
    StructureFeatureV1,
    WholeBodyStructureV1,
)

from app.models.whole_body_structure import WholeBodyStructureSQL, prune_old_structure_rows  # noqa: E402
from app.settings import DEFAULT_ROUTE_MAP, Settings  # noqa: E402
from app.worker import INSERT_ONLY_MODELS, MODEL_MAP  # noqa: E402

CHANNEL = "orion:causal_geometry:structure"
KIND = "causal.geometry.structure.v1"
END = datetime(2026, 12, 9, 9, tzinfo=timezone.utc)


def _row(end: datetime = END) -> WholeBodyStructureV1:
    feat = StructureFeatureV1(
        observed=1.2, null_mean=0.9, null_sd=0.2, z=1.5, p_real=0.95, n_null=20,
        null_min_gap_buckets=55, channels=16, channels_by_group={"body": 16}, gate_verdict="keep",
    )
    return WholeBodyStructureV1(
        structure_id=f"wbs:{end.isoformat()}",
        generated_at=end,
        window_start=end - timedelta(hours=24),
        window_end=end,
        span_start=end - timedelta(days=7),
        body_coupling=feat,
        body_mind_coupling=None,
        source_row_counts={"orion_biometrics_summary": 100},
        notes=["body_mind_coupling: needs both groups (body=16, mind=0)"],
    )


def _sql_kwargs(row: WholeBodyStructureV1) -> dict:
    data = row.model_dump()
    keys = {attr.key for attr in inspect(WholeBodyStructureSQL).attrs}
    return {k: v for k, v in data.items() if k in keys}


def _env_line(prefix: str) -> str:
    for line in (SERVICE_ROOT / ".env_example").read_text().splitlines():
        if line.startswith(prefix):
            return line
    raise AssertionError(f"{prefix} not in .env_example")


def test_routes_and_subscriptions_in_code_and_operator_contract() -> None:
    assert DEFAULT_ROUTE_MAP[KIND] == "WholeBodyStructureSQL"
    assert MODEL_MAP["WholeBodyStructureSQL"] == (WholeBodyStructureSQL, WholeBodyStructureV1)
    assert CHANNEL in Settings.model_fields["sql_writer_subscribe_channels"].default
    assert f'"{KIND}":"WholeBodyStructureSQL"' in _env_line("SQL_WRITER_ROUTE_MAP_JSON=")
    assert f'"{CHANNEL}"' in _env_line("SQL_WRITER_SUBSCRIBE_CHANNELS=")
    assert WholeBodyStructureSQL in INSERT_ONLY_MODELS


def test_columns_equal_the_shared_tuple_the_hub_reads() -> None:
    assert {a.key for a in inspect(WholeBodyStructureSQL).attrs} == set(WHOLE_BODY_STRUCTURE_SQL_COLUMNS)
    assert set(WHOLE_BODY_STRUCTURE_SQL_COLUMNS) == set(WholeBodyStructureV1.model_fields) - {"schema_version"}


def test_write_redelivery_and_prune_on_sqlite() -> None:
    engine = create_engine("sqlite://")
    WholeBodyStructureSQL.__table__.create(bind=engine)
    Session = sessionmaker(bind=engine)
    with Session() as s:
        s.add(WholeBodyStructureSQL(**_sql_kwargs(_row())))
        s.commit()
        s.add(WholeBodyStructureSQL(**_sql_kwargs(_row())))  # same hour delivered twice
        try:
            s.commit()
            raise AssertionError("duplicate structure_id must hit the primary key")
        except IntegrityError:
            s.rollback()
        stored = s.query(WholeBodyStructureSQL).one()
        assert stored.body_coupling["z"] == 1.5 and stored.body_mind_coupling is None
        for days in (30, 89, 91, 200):
            s.add(WholeBodyStructureSQL(**_sql_kwargs(_row(END - timedelta(days=days)))))
        s.commit()
        assert prune_old_structure_rows(s) == 2
        s.commit()
        assert s.query(WholeBodyStructureSQL).count() == 3


def test_a_degraded_hour_is_replaced_once_by_a_clean_row(monkeypatch) -> None:
    """The real _write_row path: a degraded hour can be replaced by one clean row, and not again."""
    from sqlalchemy.orm import scoped_session

    import app.worker as worker

    engine = create_engine("sqlite://")
    WholeBodyStructureSQL.__table__.create(bind=engine)
    factory = scoped_session(sessionmaker(bind=engine))
    monkeypatch.setattr(worker, "get_session", factory)
    monkeypatch.setattr(worker, "remove_session", factory.remove)
    try:
        degraded = _row().model_copy(update={
            "notes": ["window's last bucket was never stored (bus or body)"],
            "source_row_counts": {
                "meta:window_bus_buckets_missing": 37,
                "meta:window_body_buckets_missing": 0,
            },
        })
        assert worker._write_row(WholeBodyStructureSQL, degraded.model_dump()) is True
        # The writer drops its session after each message. A second delivery of the
        # same degraded hour is still a skip.
        factory.remove()
        assert worker._write_row(WholeBodyStructureSQL, degraded.model_dump()) is False

        clean = degraded.model_copy(update={
            "notes": [],
            "source_row_counts": {
                "meta:window_bus_buckets_missing": 6,
                "meta:window_body_buckets_missing": 0,
            },
            "body_coupling": degraded.body_coupling.model_copy(update={"z": 4.0}),
        })
        factory.remove()
        assert worker._write_row(WholeBodyStructureSQL, clean.model_dump()) is True
        factory.remove()
        stored = factory().query(WholeBodyStructureSQL).one()
        assert stored.body_coupling["z"] == 4.0
        assert stored.notes == []

        again = clean.model_copy(update={
            "body_coupling": clean.body_coupling.model_copy(update={"z": 9.0}),
        })
        factory.remove()
        assert worker._write_row(WholeBodyStructureSQL, again.model_dump()) is False
        factory.remove()
        stored = factory().query(WholeBodyStructureSQL).one()
        assert stored.body_coupling["z"] == 4.0
    finally:
        factory.remove()


def test_a_clean_hour_is_replaced_when_the_new_row_has_fewer_holes(monkeypatch) -> None:
    from sqlalchemy.orm import scoped_session

    import app.worker as worker

    engine = create_engine("sqlite://")
    WholeBodyStructureSQL.__table__.create(bind=engine)
    factory = scoped_session(sessionmaker(bind=engine))
    monkeypatch.setattr(worker, "get_session", factory)
    monkeypatch.setattr(worker, "remove_session", factory.remove)
    counts = {"meta:window_bus_buckets_missing": 60, "meta:window_body_buckets_missing": 0}
    try:
        stored = _row().model_copy(update={"source_row_counts": counts, "notes": []})
        assert worker._write_row(WholeBodyStructureSQL, stored.model_dump()) is True
        factory.remove()
        worse = stored.model_copy(update={
            "source_row_counts": {"meta:window_bus_buckets_missing": 70, "meta:window_body_buckets_missing": 0},
            "body_coupling": stored.body_coupling.model_copy(update={"z": 9.0}),
        })
        assert worker._write_row(WholeBodyStructureSQL, worse.model_dump()) is False
        factory.remove()
        better = stored.model_copy(update={
            "source_row_counts": {"meta:window_bus_buckets_missing": 50, "meta:window_body_buckets_missing": 0},
            "body_coupling": stored.body_coupling.model_copy(update={"z": 4.0}),
        })
        assert worker._write_row(WholeBodyStructureSQL, better.model_dump()) is True
        factory.remove()
        row = factory().query(WholeBodyStructureSQL).one()
        assert row.body_coupling["z"] == 4.0
        assert row.source_row_counts["meta:window_bus_buckets_missing"] == 50
    finally:
        factory.remove()


def test_postgres_unique_violation_reaches_the_replace(monkeypatch) -> None:
    """SQLite reports the duplicate as text. Postgres reports pgcode 23505. Both must replace."""
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import scoped_session

    import app.worker as worker

    class _Pg(Exception):
        def __init__(self) -> None:
            super().__init__("sqlstate only")
            self.pgcode = "23505"

    engine = create_engine("sqlite://")
    WholeBodyStructureSQL.__table__.create(bind=engine)
    factory = scoped_session(sessionmaker(bind=engine))
    monkeypatch.setattr(worker, "get_session", factory)
    monkeypatch.setattr(worker, "remove_session", factory.remove)
    try:
        degraded = _row().model_copy(update={
            "notes": ["window's last bucket was never stored (bus or body)"],
            "source_row_counts": {
                "meta:window_bus_buckets_missing": 37,
                "meta:window_body_buckets_missing": 0,
            },
        })
        assert worker._write_row(WholeBodyStructureSQL, degraded.model_dump()) is True
        factory.remove()
        sess = factory()
        real_commit = sess.commit

        def commit_with_pgcode() -> None:
            sess.commit = real_commit
            raise IntegrityError("INSERT", {}, _Pg())

        sess.commit = commit_with_pgcode
        clean = degraded.model_copy(update={
            "notes": [],
            "source_row_counts": {
                "meta:window_bus_buckets_missing": 6,
                "meta:window_body_buckets_missing": 0,
            },
            "body_coupling": degraded.body_coupling.model_copy(update={"z": 4.0}),
        })
        assert "unique constraint" not in "sqlstate only"
        assert "duplicate key" not in "sqlstate only"
        assert worker._write_row(WholeBodyStructureSQL, clean.model_dump()) is True
        factory.remove()
        stored = factory().query(WholeBodyStructureSQL).one()
        assert stored.body_coupling["z"] == 4.0
        assert stored.notes == []
    finally:
        factory.remove()


def test_replace_locks_the_row_on_postgres() -> None:
    from app.models.whole_body_structure import replace_degraded_structure_row

    class _Dialect:
        name = "postgresql"

    class _Bind:
        dialect = _Dialect()

    class _Sess:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict | None]] = []

        def get_bind(self):
            return _Bind()

        def execute(self, stmt, params=None):
            self.calls.append((str(stmt), params))

        def get(self, model, key):
            return None

    sess = _Sess()
    assert replace_degraded_structure_row(sess, {"structure_id": "wbs:x"}) is False
    assert len(sess.calls) == 1
    assert "pg_advisory_xact_lock" in sess.calls[0][0]
    assert sess.calls[0][1] == {"row_id": "wbs:x"}


def test_migration_file_matches_the_model_columns() -> None:
    sql = (REPO_ROOT / "services/orion-sql-db/manual_migration_whole_body_structure_hourly_v1.sql").read_text()
    assert "CREATE TABLE IF NOT EXISTS whole_body_structure_hourly" in sql
    for col in WHOLE_BODY_STRUCTURE_SQL_COLUMNS:
        assert f"    {col} " in sql
