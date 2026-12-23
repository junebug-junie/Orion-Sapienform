"""Every attempt at a chat message can be found from the message id, against a REAL Postgres (issues #5655, #5699).

The real migrations, the real turn-record writer, Orion's real view and grant, and the reads as ``orion_readonly``.
``ORION_TEST_PG_URI`` must be a throwaway database: this DROPs the chat tables, the turn record and orion_scope.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for entry in (REPO, REPO / "services/orion-sql-writer"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))
SQL = REPO / "services/orion-sql-db"
PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
PROMISE = {"quote": "I will read it tonight.", "force": "commits", "done_when": "the read is in this chat"}


@pytest.fixture
def db():
    psycopg2 = pytest.importorskip("psycopg2")
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from app.models.harness_turn_trace import HarnessTurnTraceSQL

    conn = psycopg2.connect(PG)
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute("DROP SCHEMA IF EXISTS orion_scope CASCADE; CREATE SCHEMA orion_scope")
    cur.execute("DROP TABLE IF EXISTS chat_turn_path, chat_reply_refusal, chat_history_log, aitown_chat_history_log, "
                "harness_turn_trace, cockpit_turn_sighting CASCADE")
    cur.execute("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'")
    if cur.fetchone() is None:
        cur.execute("CREATE ROLE orion_readonly")
    cur.execute("GRANT USAGE ON SCHEMA orion_scope TO orion_readonly")
    cur.execute("CREATE FUNCTION orion_scope.strip_arm_keys(jsonb) RETURNS jsonb LANGUAGE sql AS 'SELECT $1'")
    cur.execute("CREATE TABLE cockpit_turn_sighting (correlation_id text, seq int, ts timestamptz, stage text, "
                "visor_line text, status text, summary jsonb, raw jsonb, producer text, created_at timestamptz)")
    cur.execute("CREATE TABLE chat_history_log (id varchar primary key, correlation_id text, session_id text, "
                "prompt text, response text, created_at timestamp default now())")
    engine = create_engine(PG)
    HarnessTurnTraceSQL.__table__.create(engine)
    cur.execute("ALTER TABLE harness_turn_trace DROP COLUMN chat_correlation_id")    # as it is live before the migration
    # The view Orion has today, so the test proves the new file can replace it in place.
    cur.execute("CREATE VIEW orion_scope.harness_turn_trace AS SELECT correlation_id, created_at, updated_at, "
                "run_artifact, verdict_molecule, outcome_molecule, closure, workflow FROM public.harness_turn_trace")
    for _ in range(2):
        for name in ("chat_turn_path", "chat_turn_attempts", "chat_turn_attempts_index"):
            cur.execute((SQL / f"manual_migration_{name}_v1.sql").read_text())
        for name in ("2026-12-11_blind_turn_record_arm_keys", "2026-12-22_grant_orion_readonly_chat_turn_path",
                     "2026-12-23_grant_orion_readonly_chat_reply_outcomes"):
            cur.execute((REPO / f"scripts/sql/{name}.sql").read_text())
    with Session(engine) as sess:
        yield cur, sess
    engine.dispose()
    conn.close()


def _attempt(sess, turn_id, message_id=None, **extra):
    from app.harness_turn_trace_persist import upsert_harness_turn_trace
    from orion.schemas.harness_finalize import HarnessRunV1

    run = HarnessRunV1(correlation_id=turn_id, chat_correlation_id=message_id, final_text=f"text of {turn_id}",
                       finalize_ran=True, step_count=1, compliance_verdict="completed", grounding_status="ok")
    assert upsert_harness_turn_trace(sess, {**run.model_dump(mode="json"), **extra})


def test_orion_finds_every_attempt_from_the_message_id_the_refused_one_too(db):
    cur, sess = db
    _attempt(sess, "t1", "m1")
    _attempt(sess, "t2", "m1")
    _attempt(sess, "other", "m2")
    _attempt(sess, "live-turn")
    # A later piece of the same turn's record, and a re-sent artifact with no message id, must not blank it.
    from app.harness_turn_trace_persist import upsert_harness_turn_trace

    upsert_harness_turn_trace(sess, {"schema_version": "harness.post_turn.closure.v1", "correlation_id": "t1"})
    _attempt(sess, "t2")
    cur.execute("INSERT INTO chat_reply_refusal (turn_id, chat_correlation_id, run_id, attempt, reason) "
                "VALUES ('t1', 'm1', 'chat-m1', 1, 'later_attempt_saved')")
    cur.execute("INSERT INTO chat_turn_path (chat_correlation_id, path, session_id, unanswered_reason) "
                "VALUES ('m3', 'live', 's1', 'never_started')")
    cur.execute("SET ROLE orion_readonly; SET search_path = orion_scope, public")
    try:
        cur.execute("SELECT t.correlation_id, t.run_artifact ->> 'final_text', f.reason FROM harness_turn_trace t "
                    "LEFT JOIN chat_reply_refusal f ON f.turn_id = t.correlation_id "
                    "WHERE t.chat_correlation_id = 'm1' ORDER BY t.created_at")
        assert cur.fetchall() == [("t1", "text of t1", "later_attempt_saved"), ("t2", "text of t2", None)]
        cur.execute("SELECT chat_correlation_id, unanswered_reason FROM chat_turn_path WHERE unanswered_reason IS NOT NULL")
        assert cur.fetchall() == [("m3", "never_started")]
    finally:
        cur.execute("RESET ROLE; RESET search_path")
    cur.execute("SELECT has_any_column_privilege('orion_readonly', 'chat_reply_refusal', 'INSERT, UPDATE'), "
                "has_table_privilege('orion_readonly', 'public.harness_turn_trace', 'SELECT')")
    assert cur.fetchone() == (False, False)


def _fetch(ref):
    asyncpg = pytest.importorskip("asyncpg")
    from orion.prime.intention_sources import turn_promise

    async def go():
        conn = await asyncpg.connect(PG)
        try:
            row = await turn_promise.fetch(conn, ref)
            return row, turn_promise.adapt(ref, row, why="I said so")
        finally:
            await conn.close()

    return asyncio.run(go())


def test_a_promise_in_a_durable_reply_reaches_the_chat_it_was_made_in(db):
    cur, sess = db
    for turn_id, message_id in (("t1", "m1"), ("t2", "m1"), ("live-turn", None)):
        _attempt(sess, turn_id, message_id, reflection={"promises_made": [PROMISE]})
    cur.execute("INSERT INTO chat_history_log (id, correlation_id, session_id, prompt, response, reply_turn_id) VALUES "
                "('m1', 'm1', 's1', 'read it?', 'yes', 't2'), ('live-turn', 'live-turn', 's2', 'and this?', 'yes', NULL)")
    for ref, session in (("turn:t2", "s1"), ("turn:m1", "s1"), ("turn:live-turn", "s2")):
        row, source = _fetch(ref)
        assert row["session_id"] == session and source.route_target == session, ref
    # The attempt whose words were never the saved reply: Juniper was not told, so there is nothing to carry out.
    row, source = _fetch("turn:t1")
    assert row is None and isinstance(source, str)
