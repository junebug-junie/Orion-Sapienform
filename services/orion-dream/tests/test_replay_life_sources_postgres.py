"""Want SQL and orion_dream SELECT grants against isolated Postgres.

Checking that SQL text contains a WHERE proves nothing about which rows come
back. These tests apply the real migrations, run LIFE_SOURCE_QUERIES, and
apply the Patch 1 GRANT file.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

NOW = datetime(2027, 1, 1, 8, 0, tzinfo=timezone.utc)
SINCE = NOW - timedelta(hours=9)
REPO = Path(__file__).resolve().parents[3]
SQL_DB = REPO / "services/orion-sql-db"
GRANT_SQL = REPO / "scripts/sql/2027-01-01_grant_orion_dream_life_replay.sql"
LIFE_TABLES = (
    "orion_want_event",
    "orion_project",
    "orion_project_step",
    "reverie_visual_chain",
    "reverie_question",
    "retro_play_sessions",
)
MIGRATIONS = (
    "manual_migration_orion_want_v1.sql",
    "manual_migration_orion_project_v1.sql",
    "manual_migration_orion_want_life_v1.sql",
    "manual_migration_orion_project_v2.sql",
    "manual_migration_reverie_visual_chain.sql",
    "manual_migration_reverie_question.sql",
    "manual_migration_retro_play_sessions_v1.sql",
)


def _uri():
    uri = (
        os.environ.get("DREAM_LIFE_TEST_POSTGRES_URI")
        or os.environ.get("CURIOSITY_COMPACTION_TEST_POSTGRES_URI")
        or os.environ.get("TEST_POSTGRES_DSN")
    )
    if not uri:
        pytest.skip("no isolated *_test Postgres URI")
    db = make_url(uri).database or ""
    assert db.endswith("_test"), "isolated test database required"
    return uri


def _statements(sql: str) -> list[str]:
    parts, buf = [], []
    for line in sql.splitlines():
        stripped = line.strip()
        if stripped.startswith("--") or not stripped:
            continue
        buf.append(line)
        if stripped.endswith(";"):
            parts.append("\n".join(buf))
            buf = []
    if buf:
        parts.append("\n".join(buf))
    return parts


def _apply_sql(conn, sql: str) -> None:
    # One statement at a time: psycopg2 wraps a multi-statement execute in a
    # transaction, and project v2 uses CREATE INDEX CONCURRENTLY.
    for statement in _statements(sql):
        conn.execute(text(statement))


@pytest.fixture
def pg():
    uri = _uri()
    schema = "dream_life_" + uuid4().hex
    role = "dream_life_" + uuid4().hex[:12]
    password = "life" + uuid4().hex
    admin = create_engine(uri)
    db = reader = None
    try:
        with admin.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.execute(text(f'CREATE SCHEMA "{schema}"'))
            conn.execute(text(f'SET search_path TO "{schema}"'))
            for name in MIGRATIONS:
                _apply_sql(conn, (SQL_DB / name).read_text())
            conn.execute(text(f"CREATE ROLE {role} LOGIN PASSWORD '{password}' NOSUPERUSER"))
            conn.execute(text(f'GRANT USAGE ON SCHEMA "{schema}" TO {role}'))
            grant_sql = GRANT_SQL.read_text().replace("public.", f'"{schema}".').replace(
                "TO orion_dream;", f"TO {role};"
            )
            _apply_sql(conn, grant_sql)
        db = create_engine(uri, connect_args={"options": f"-c search_path={schema}"})
        role_uri = make_url(uri).set(username=role, password=password)
        reader = create_engine(role_uri, connect_args={"options": f"-c search_path={schema}"})
        yield {"admin": admin, "db": db, "reader": reader, "schema": schema, "role": role}
    finally:
        if reader is not None:
            reader.dispose()
        if db is not None:
            db.dispose()
        with admin.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
            conn.execute(text(f"DROP ROLE IF EXISTS {role}"))
        admin.dispose()


def test_want_sql_drops_a_want_whose_later_head_is_dropped_or_met(pg):
    from app.cycle_store import LIFE_SOURCE_QUERIES

    spoken = NOW - timedelta(hours=2)
    closed = NOW - timedelta(hours=1)
    with pg["db"].begin() as conn:
        conn.execute(text("""
            INSERT INTO orion_want_event
                (event_id, want_id, action, words, because, status, at, stored_at)
            VALUES
                ('e1', 'keep', 'spoke', 'keep the tray honest', 'fixture', 'active', :spoken, :spoken),
                ('e2', 'gone', 'spoke', 'already dropped', 'fixture', 'active', :spoken, :spoken),
                ('e3', 'gone', 'dropped', 'already dropped', 'fixture', 'dropped', :closed, :closed),
                ('e4', 'done', 'spoke', 'already met', 'fixture', 'active', :spoken, :spoken),
                ('e5', 'done', 'met', 'already met', 'fixture', 'met', :closed, :closed),
                ('e6', 'held', 'spoke', 'still held', 'fixture', 'active', :spoken, :spoken),
                ('e7', 'held', 'held', 'still held', 'fixture', 'active', :closed, :closed)
        """), {"spoken": spoken, "closed": closed})
        rows = conn.execute(
            text(LIFE_SOURCE_QUERIES["want"]),
            {"since": SINCE, "until": NOW, "limit": 20},
        ).mappings().all()
    assert sorted(r["want_id"] for r in rows) == ["held", "keep"]
    assert {r["head_status"] for r in rows} == {"active"}


def test_orion_dream_can_select_the_six_life_tables_after_the_grant_file(pg):
    with pg["reader"].connect() as conn:
        for table in LIFE_TABLES:
            conn.execute(text(f"SELECT 1 FROM {table} LIMIT 1"))
    with pg["admin"].connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(text(
            f'REVOKE SELECT ON "{pg["schema"]}".orion_want_event FROM {pg["role"]}'
        ))
    with pg["reader"].connect() as conn:
        with pytest.raises(Exception):
            conn.execute(text("SELECT 1 FROM orion_want_event LIMIT 1"))


def test_grant_file_still_names_orion_dream_not_readonly():
    grant_sql = GRANT_SQL.read_text()
    for table in LIFE_TABLES:
        assert f"GRANT SELECT ON public.{table} TO orion_dream;" in grant_sql
        assert "TO orion_readonly" not in grant_sql
