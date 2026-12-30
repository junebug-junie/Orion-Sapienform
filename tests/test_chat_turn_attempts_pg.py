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


def _statements(path):
    lines = [line for line in path.read_text().splitlines() if not line.lstrip().startswith("--")]
    return [part for part in "\n".join(lines).split(";") if part.strip()]


@pytest.fixture
def db():
    psycopg2 = pytest.importorskip("psycopg2")
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from app.models.harness_turn_trace import HarnessTurnTraceSQL
    from orion.sql_migration_drift import auto_apply_refusals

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
        # In file name order: a deploy applies them so, and stops at the first failure.
        names = sorted(p.name for p in SQL.glob("manual_migration_chat_turn_path_*.sql"))
        assert len(names) == 4
        for name in names:
            assert auto_apply_refusals((SQL / name).read_text()) == [], name    # so the pull applies it by itself
            for statement in _statements(SQL / name):    # one by one: CONCURRENTLY can not share a transaction
                cur.execute(statement)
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
    cur.execute("INSERT INTO chat_turn_path (chat_correlation_id, path, session_id, message, unanswered_reason) "
                "VALUES ('m3', 'live', 's1', 'where are you?', 'never_started')")
    cur.execute("SET ROLE orion_readonly; SET search_path = orion_scope, public")
    try:
        cur.execute("SELECT t.correlation_id, t.run_artifact ->> 'final_text', f.reason FROM harness_turn_trace t "
                    "LEFT JOIN chat_reply_refusal f ON f.turn_id = t.correlation_id "
                    "WHERE t.chat_correlation_id = 'm1' ORDER BY t.created_at")
        assert cur.fetchall() == [("t1", "text of t1", "later_attempt_saved"), ("t2", "text of t2", None)]
        cur.execute("SELECT chat_correlation_id, message, unanswered_reason FROM chat_turn_path WHERE unanswered_reason IS NOT NULL")
        assert cur.fetchall() == [("m3", "where are you?", "never_started")]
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
    for ref, session, turn in (("turn:t2", "s1", "t2"), ("turn:m1", "s1", "t2"), ("turn:live-turn", "s2", "live-turn")):
        row, source = _fetch(ref)
        assert row["session_id"] == session and source.route_target == session, ref
        assert source.quote_ref == f"harness_turn_trace:{turn}#promises_made[0]"
    # The attempt whose words were never the saved reply: Juniper was not told, so there is nothing to carry out.
    row, source = _fetch("turn:t1")
    assert row is None and isinstance(source, str)


def test_the_readers_find_the_chat_of_a_saved_attempt(db):
    """The promise report, a want's words and the dig lookup each start from a turn id (review of issue #5655)."""
    import scripts.report_promise_ledger as report
    from orion.dig import digs, wants

    t1, t2, m1 = (f"{n}0000000-0000-4000-8000-000000000001" for n in (1, 2, 3))
    cur, sess = db
    for turn in (t1, t2):
        _attempt(sess, turn, m1, reflection={"promises_made": [PROMISE]})
    _attempt(sess, "live-turn", reflection={"promises_made": [PROMISE]})
    cur.execute("ALTER TABLE chat_history_log ADD COLUMN client_meta jsonb, ADD COLUMN source text, ADD COLUMN speaker text, "
                "ADD COLUMN speaker_basis text, ADD COLUMN door text")
    cur.execute("INSERT INTO chat_history_log (id, correlation_id, session_id, prompt, response, reply_turn_id, source) "
                "VALUES (%s, %s, 's1', 'read it?', 'yes', %s, 'hub_orion'), "
                "('live-turn', 'live-turn', 's2', 'and this?', 'yes', NULL, 'hub_orion')",
                (m1, m1, t2))
    cur.execute(report.JUDGED_SQL, {"since": "2000-01-01"})
    names = [d[0] for d in cur.description]
    rows = [dict(zip(names, r)) for r in cur.fetchall()]
    assert [(r["correlation_id"], r["chat_correlation_id"]) for r in rows] == [(t2, m1), ("live-turn", "live-turn")]
    cur.execute(digs.lookup_sql([t2, m1]))
    assert [r[3] for r in cur.fetchall()] == [m1, m1]
    cur.execute("DROP TABLE IF EXISTS orion_want_event")
    cur.execute((SQL / "manual_migration_orion_want_v1.sql").read_text())
    cur.execute("INSERT INTO orion_want_event (event_id, want_id, action, words, because, status, at, turn_corr) "
                "VALUES ('e1', 'want_0123456789ab', 'spoke', 'a walk', 'the air', 'active', now(), %s)", (t2,))
    cur.execute(wants.show_sql("want_0123456789ab"))
    assert cur.fetchone()[0]["prompt"] == "read it?"


def test_an_accepted_offer_is_matched_to_the_durable_reply_that_made_it():
    import scripts.report_promise_ledger as report

    offer = {**PROMISE, "offer": True}
    turns = [{"correlation_id": "t2", "chat_correlation_id": "m1", "made": [offer]},
             {"correlation_id": "m2", "chat_correlation_id": "m2", "accepted": [PROMISE["quote"]],
              "prev_correlation_id": "m1", "prev_is_juniper": True}]
    out = report.offers_summary(turns)
    assert (out["accepted"], out["accepted_no_prior"], out["accepted_unmatched"]) == (1, 0, 0)


def test_the_refusal_table_holds_the_two_reasons_and_one_row_per_turn(db):
    import psycopg2

    from app.models.chat_reply_refusal import ChatReplyRefusalSQL

    cur, _ = db

    def constraints():
        cur.execute("SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conrelid = 'chat_reply_refusal'::regclass ORDER BY 1")
        return [name for name, _ in cur.fetchall()]

    insert = "INSERT INTO chat_reply_refusal (turn_id, chat_correlation_id, reason) VALUES (%s, 'm1', %s)"
    migrated = constraints()
    assert migrated == ["chat_reply_refusal_pkey", "chat_reply_refusal_reason_check"]
    cur.execute(insert, ("t1", "another_writer_saved"))
    cur.execute(insert, ("t2", "later_attempt_saved"))
    for row, error in ((("t3", "other"), psycopg2.errors.CheckViolation), (("t1", "later_attempt_saved"), psycopg2.errors.UniqueViolation)):
        with pytest.raises(error):
            cur.execute(insert, row)
    # orion-sql-writer makes a missing table from its model at boot: the same constraints.
    from sqlalchemy import create_engine

    cur.execute("DROP TABLE chat_reply_refusal")
    engine = create_engine(PG)
    ChatReplyRefusalSQL.__table__.create(engine)
    engine.dispose()
    assert constraints() == migrated
