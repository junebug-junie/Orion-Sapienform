"""Orion's wants against a real Postgres (issue #4693, Orion review round 2): the real migration (twice), the real
sql-writer model and row builder, and dig's real head / count SQL. Skipped without ORION_TEST_PG_URI (a throwaway
database: the test creates and drops its own schema). CI: .github/workflows/orion-sql-writer-tests.yml."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")

REPO = Path(__file__).resolve().parents[3]
MIGRATION = REPO / "services" / "orion-sql-db" / "manual_migration_orion_want_v1.sql"
T = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)


def _ev(**kw):
    from orion.schemas.orion_want import OrionWantEventV1

    base = {"want_id": "want_aaaaaaaaaaaa", "because": "why", "turn_corr": "turn-1"}
    return OrionWantEventV1(**{**base, **kw})


def test_the_real_ddl_stamps_each_row_and_one_change_settles_a_race():
    sqlalchemy = pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg2")
    from sqlalchemy.orm import Session

    from app.models.orion_want import OrionWantEventSQL, orion_want_event_row
    from orion.dig import wants as W

    schema = "orion_want_test_" + uuid4().hex[:10]
    admin = sqlalchemy.create_engine(DSN, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
    engine = sqlalchemy.create_engine(DSN, connect_args={"options": f"-csearch_path={schema}"})
    try:
        with engine.begin() as c:
            c.exec_driver_sql(MIGRATION.read_text(encoding="utf-8"))
            c.exec_driver_sql(MIGRATION.read_text(encoding="utf-8"))  # twice: changes nothing
            # The two tables dig's reads join (only the columns they read).
            c.exec_driver_sql("CREATE TABLE chat_history_log (correlation_id text, session_id text, "
                              "created_at timestamp, prompt text, response text, reply_turn_id text)")
            c.exec_driver_sql("CREATE TABLE harness_turn_trace (correlation_id text, workflow text, created_at timestamp)")

        spoke = _ev(action="spoke", words="a quiet hour", status="active", at=T)
        # Two turns answer the spoke at once: the drop's turn clock reads LATER, the change's earlier.
        drop = _ev(action="dropped", words="a quiet hour", status="dropped", at=T + timedelta(minutes=9),
                   supersedes_event_id=spoke.event_id)
        change = _ev(action="changed", words="a quiet hour, outside", status="active", at=T + timedelta(minutes=1),
                     supersedes_event_id=spoke.event_id)
        # ONE transaction for all three (the hard case for a now() default): the writer path, the model's own row.
        with Session(engine) as s:
            for ev in (spoke, drop, change):
                s.add(OrionWantEventSQL(**orion_want_event_row(ev)))
                s.flush()
                s.execute(sqlalchemy.text("SELECT pg_sleep(0.002)"))
            s.commit()

        def q(sql):
            with engine.connect() as c:
                return [r[0] if isinstance(r[0], dict) else json.loads(r[0]) for r in c.exec_driver_sql(sql)]

        stamps = [r["stored_at"] for r in q(
            "SELECT row_to_json(t) FROM (SELECT event_id, stored_at FROM orion_want_event ORDER BY stored_at) t")]
        assert len(set(stamps)) == 3  # clock_timestamp(): per row, not the transaction's start
        (head,) = q(W.head_sql("want_aaaaaaaaaaaa"))
        assert head["event_id"] == drop.event_id and head["n_heads"] == 2  # a drop wins a race
        assert [o["event_id"] for o in head["other_heads"]] == [change.event_id]
        with engine.connect() as c:
            counts = c.exec_driver_sql(W.active_counts_sql()).mappings().one()
        assert (counts["active"], counts["raced"]) == (0, 1)

        # One change settles it: it supersedes the shown head and also the other head.
        settle = _ev(action="changed", words="a quiet hour, at dusk", status="active", at=T + timedelta(minutes=20),
                     supersedes_event_id=drop.event_id, also_supersedes=[change.event_id])
        with Session(engine) as s:
            s.add(OrionWantEventSQL(**orion_want_event_row(settle)))
            s.commit()
        (head,) = q(W.head_sql("want_aaaaaaaaaaaa"))
        assert head["event_id"] == settle.event_id and head["n_heads"] == 1 and head["other_heads"] == []
        assert head["also_supersedes"] == [change.event_id]
        with engine.connect() as c:
            counts = c.exec_driver_sql(W.active_counts_sql()).mappings().one()
        assert (counts["active"], counts["raced"]) == (1, 0)
        events = q(W.show_sql("want_aaaaaaaaaaaa"))
        assert len(events) == 4  # every version stays in the history
        (w,) = W.fold_wants(events)  # the fold over the real rows agrees with the SQL head
        assert w["current"]["event_id"] == settle.event_id and w["heads"] == 1
        (row,) = q(W.list_sql())
        assert row["want_id"] == "want_aaaaaaaaaaaa" and row["n_heads"] == 1

        # A change-vs-change race in one transaction: no drop to win, so the store clock decides. The turn clocks
        # (at) read the other way round; the head must be the change stored last.
        b0 = _ev(want_id="want_bbbbbbbbbbbb", action="spoke", words="b", status="active", at=T)
        first = _ev(want_id="want_bbbbbbbbbbbb", action="changed", words="b, first stored", status="active",
                    at=T + timedelta(minutes=9), supersedes_event_id=b0.event_id)
        last = _ev(want_id="want_bbbbbbbbbbbb", action="changed", words="b, last stored", status="active",
                   at=T + timedelta(minutes=1), supersedes_event_id=b0.event_id)
        with Session(engine) as s:
            for ev in (b0, first, last):
                s.add(OrionWantEventSQL(**orion_want_event_row(ev)))
                s.flush()
                s.execute(sqlalchemy.text("SELECT pg_sleep(0.002)"))
            s.commit()
        (head,) = q(W.head_sql("want_bbbbbbbbbbbb"))
        assert head["event_id"] == last.event_id and head["n_heads"] == 2
        (w,) = W.fold_wants(q(W.show_sql("want_bbbbbbbbbbbb")))
        assert w["current"]["event_id"] == last.event_id and w["heads"] == 2
    finally:
        engine.dispose()
        with admin.connect() as c:
            c.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        admin.dispose()
