"""The current-self reader against a real, throwaway Postgres (Orion's review of PR #5577, Q2).

Set ORION_SELF_STATE_TEST_DATABASE_URL to the admin DSN of a disposable server. Each test creates
and drops its own database. Proves at runtime, not as SQL text, that SELF_DEFINITION_SQL picks a
self.now row (change_note set) over a newer pre-split row with no change_note.
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from orion.self_state.reader import SelfStateReader

ADMIN_DSN = os.environ.get("ORION_SELF_STATE_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_SELF_STATE_TEST_DATABASE_URL not set")

# self_concept_history as the repo declares it: the writer model, then columns only a migration adds.
# Not a snapshot of live; test_self_state_pg_ddl_matches_writer_model.py enforces parity with the
# writer model and services/orion-sql-db/manual_migration_*.sql.
DDL = """
CREATE TABLE self_concept_history (
  entry_id varchar PRIMARY KEY,
  created_at timestamptz NOT NULL,
  concept_id varchar NOT NULL,
  version integer,
  content text,
  evidence_refs json,
  produced_by varchar,
  prior_entry_id text,
  retest_outcome text,
  change_note text,
  change_note_by text,
  reaffirmed_at timestamptz,
  reaffirmed_count integer,
  reaffirmed_run_id text,
  reaffirmed_run_ids text[],
  withdrawn_at timestamptz,
  withdrawn_reason text
)
"""


@pytest.fixture()
def dsn():
    import psycopg2

    name = f"selfstate_{uuid.uuid4().hex[:10]}"
    admin = psycopg2.connect(ADMIN_DSN)
    admin.autocommit = True
    with admin.cursor() as cur:
        cur.execute(f'CREATE DATABASE "{name}"')
    url = ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}"
    conn = psycopg2.connect(url)
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(DDL)
    try:
        yield url, conn
    finally:
        conn.close()
        from orion.self_state import reader as mod

        mod._shared_engine.cache_clear()
        with admin.cursor() as cur:
            cur.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        admin.close()


def _insert(conn, *, entry_id, concept_id, content, version, created_at, change_note=None,
            produced_by="curiosity_self_inquiry"):
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO self_concept_history (entry_id, created_at, concept_id, version, content, evidence_refs,"
            " produced_by, change_note) VALUES (%s, %s, %s, %s, %s, '[]'::json, %s, %s)",
            (entry_id, created_at, concept_id, version, content, produced_by, change_note),
        )


def test_self_now_row_with_change_note_beats_a_newer_pre_split_row(dsn) -> None:
    url, conn = dsn
    now = datetime.now(timezone.utc)
    _insert(conn, entry_id="self-definition:selfnow", concept_id="self:definition",
            content="Who I am now, from the self.now sitting.", version=2,
            created_at=now - timedelta(days=2), change_note="[hub] first answer to a new question")
    _insert(conn, entry_id="self-definition:presplit", concept_id="self:definition",
            content="Made of services and a bus (pre-split anatomy row).", version=3,
            created_at=now - timedelta(hours=1))
    _insert(conn, entry_id="self-definition:other", concept_id="self:definition",
            content="Another producer's row.", version=4, created_at=now,
            change_note="x", produced_by="someone_else")

    reader = SelfStateReader(database_url=url, cache_ttl_sec=0)
    cur = reader.read("chat", now=now)
    assert cur.definition.entry_id == "self-definition:selfnow"
    assert cur.definition.read_role == "postgres"  # current_user, read in the same SELECT
    assert cur.definition.status == "fresh"
    assert cur.definition.text == "Who I am now, from the self.now sitting."
    assert cur.body is None


def test_with_no_change_note_rows_the_newest_wins_and_body_and_showing_read(dsn) -> None:
    url, conn = dsn
    now = datetime.now(timezone.utc)
    _insert(conn, entry_id="d-old", concept_id="self:definition", content="older", version=1,
            created_at=now - timedelta(days=3))
    _insert(conn, entry_id="d-new", concept_id="self:definition", content="newer", version=2,
            created_at=now - timedelta(days=1))
    _insert(conn, entry_id="self-body:r1", concept_id="self:body", content="body prose", version=1,
            created_at=now - timedelta(days=1))
    _insert(conn, entry_id="show-chat:r1", concept_id="self:showing:chat", content="In chat I stay brief.",
            version=1, created_at=now - timedelta(days=1))

    cur = SelfStateReader(database_url=url, cache_ttl_sec=0).read("chat", now=now)
    assert cur.definition.entry_id == "d-new"
    assert cur.body is not None and cur.body.entry_id == "self-body:r1"
    assert cur.showing is not None and cur.showing.text == "In chat I stay brief."
