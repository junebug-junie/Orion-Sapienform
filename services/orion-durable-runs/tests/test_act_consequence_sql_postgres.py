"""The act-consequence readers' SQL on a REAL Postgres (Orion's review of PR #5979, question 7).

The switch ships off, so nothing live runs these queries. Checks on the SQL's text missed that psycopg refuses the drop
query outright (a bare percent sign beside parameters). Here each query runs through the driver its service uses.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). The test makes its own schema.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

T = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
DDL = """
CREATE TABLE grammar_acts (act_id text primary key, actor text, verb text, signal_id text, correlation_id text,
  opened_at timestamptz, created_at timestamptz, closed_at timestamptz, outcome_value float, outcome_note text,
  outcome_source text);
CREATE TABLE temporal_self_event (event_id text primary key, correlation_id text, source_kind text,
  occurred_at timestamptz, label text, verdict text, surprise_nats float, payload_json jsonb);
CREATE TABLE experience_use (event_id text, citing_organ text, citing_ref text, cited_at timestamptz);
CREATE TABLE act_downstream_use (act_id text, used boolean, first_use_at timestamptz, site text);
CREATE TABLE field_goal_episode (episode_id text, field_target_id text, first_ts timestamptz, last_ts timestamptz,
  verdict text, verdict_at timestamptz);
"""


@pytest.fixture
def schema():
    import psycopg

    name = "act_cons_" + uuid4().hex[:10]
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{name}"')
        conn.execute(f'SET search_path TO "{name}"')
        conn.execute(DDL)
        try:
            yield name, conn
        finally:
            conn.execute(f'DROP SCHEMA "{name}" CASCADE')


def add_act(conn, act_id, *, value, source, note, nats=None, closed=T - timedelta(hours=1), verb="make",
            actor="thought.painting", signal="output_used"):
    opened = closed - timedelta(hours=2)
    conn.execute("INSERT INTO grammar_acts VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                 (act_id, actor, verb, signal, f"corr-{act_id}", opened, opened, closed, value, note, source))
    conn.execute("INSERT INTO temporal_self_event VALUES (%s,%s,'action_outcome',%s,null,%s,%s,%s::jsonb)",
                 (f"action_outcome:{act_id}", f"corr-{act_id}", closed, f"claim_upheld={'true' if value else 'false'}",
                  nats, json.dumps({"act_id": act_id, "target_id": actor, "signal_id": signal})))
    return opened


def add_output(conn, act_id, opened, *cites):
    """The act's own-organ experience, and who cited it: (organ, citing_ref)."""
    conn.execute("INSERT INTO temporal_self_event VALUES (%s,%s,'visual_run',%s)", (f"paint:{act_id}", f"corr-{act_id}", opened))
    for organ, ref in cites:
        conn.execute("INSERT INTO experience_use VALUES (%s,%s,%s,%s)",
                     (f"paint:{act_id}", organ, ref, opened + timedelta(minutes=5)))


def fill(conn):
    opened = add_act(conn, "used", value=1.0, source="resolver", note="used: another organ cited this", nats=4.2)
    # A seed cite was written by code, and a cite of the grade row is not a use of the output.
    add_output(conn, "used", opened, ("reverie", "run:1"), ("dream", "run:3|seed:x"))
    conn.execute("INSERT INTO experience_use VALUES ('action_outcome:used','curiosity','run:2',%s)", (opened + timedelta(minutes=6),))
    conn.execute("INSERT INTO act_downstream_use VALUES ('used', true, %s, 'journal')", (opened + timedelta(minutes=8),))
    opened = add_act(conn, "unused", value=0.0, source="expired", note="unused: output was observable", nats=0.2)
    add_output(conn, "unused", opened)
    # Nothing was there to use. The two producer closes carry a real surprise, larger than any use close.
    add_act(conn, "void", value=0.0, source="expired", note="void:unobservable no link path")
    add_act(conn, "failed", value=0.0, source="producer", note="failed: PoolTimeout", nats=4.0)
    add_act(conn, "nothing_made", value=0.0, source="producer", note="status=completed hypotheses=0", nats=3.0)


def test_durable_runs_reads_the_citing_counts_and_the_drop_closes(schema):
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    from app.temporal_self_store import ExperienceStore
    from orion.act_consequence import citing_organs_by_actor, readers_by_actor, use_drop_rows_from_closes

    name, conn = schema
    fill(conn)

    async def go():
        async with AsyncConnectionPool(DSN, min_size=1, max_size=1, open=False, kwargs={
                "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                "options": f"-c search_path={name}"}) as pool:
            return await ExperienceStore(pool).act_citing_and_drops(as_of=T)

    citing, closes = asyncio.run(go())
    assert readers_by_actor(citing) == {"thought.painting": {"reverie": 1, "journal": 1}}
    assert citing_organs_by_actor(citing) == {"thought.painting": {"reverie": 1}}
    assert {r["act_id"] for r in closes} == {"used", "unused"}
    (row,) = use_drop_rows_from_closes(closes, as_of=T, citing={})
    assert (row["this_week"]["n"], row["this_week"]["used"]) == (2, 1)
    assert row["this_week"]["by_reader"] == {"reverie": 1, "journal": 1}


def test_mind_runs_the_same_citing_query_through_psycopg2(schema):
    import psycopg2
    import psycopg2.extras

    from orion.act_consequence import (CITING_BY_ACTOR_SQL, GOAL_EPISODE_SQL, TRACK_EVENTS_SQL, citing_sql_params,
                                       readers_by_actor)
    from orion.integration.organs import load_organs

    name, conn = schema
    fill(conn)
    lo = T - timedelta(days=14)
    mind = psycopg2.connect(DSN, options=f"-c search_path={name}")
    try:
        with mind.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(CITING_BY_ACTOR_SQL, citing_sql_params(load_organs(), lo=lo, as_of=T))
            assert readers_by_actor(cur.fetchall()) == {"thought.painting": {"reverie": 1, "journal": 1}}
            cur.execute(GOAL_EPISODE_SQL)
            assert cur.fetchone() is None
            cur.execute(TRACK_EVENTS_SQL, {"lo": lo, "as_of": T})
            assert len(cur.fetchall()) == 5
    finally:
        mind.close()


def test_the_seed_is_the_top_surprise_among_closes_that_had_an_output(schema):
    """A failed run and a run that made nothing are the most surprising rows here, and neither may ask
    "I expected my output to be used and none were. Why?"."""
    from orion.act_consequence import TOP_SURPRISE_ACTION_OUTCOME_SQL

    _, conn = schema
    fill(conn)
    day = {"lo": T - timedelta(hours=12), "hi": T}
    assert conn.execute(TOP_SURPRISE_ACTION_OUTCOME_SQL, day).fetchone()[0] == "action_outcome:used"
    # NaN / +Infinity sort above finite numbers in Postgres float8; they must not mask finite surprises.
    add_act(conn, "badnan", value=1.0, source="resolver", note="used: another organ cited this", nats=float("nan"))
    assert conn.execute(TOP_SURPRISE_ACTION_OUTCOME_SQL, day).fetchone()[0] == "action_outcome:used"
    add_act(conn, "mild", value=1.0, source="resolver", note="used: another organ cited this", nats=1.5)
    conn.execute("DELETE FROM temporal_self_event WHERE event_id = 'action_outcome:used'")
    # 1.5 nats is a real surprise and still under hunger’s ln 10 bar, so it is not a seed.
    assert conn.execute(TOP_SURPRISE_ACTION_OUTCOME_SQL, day).fetchone() is None
    conn.execute("DELETE FROM temporal_self_event WHERE event_id IN ('action_outcome:unused', 'action_outcome:mild', 'action_outcome:badnan')")
    assert conn.execute(TOP_SURPRISE_ACTION_OUTCOME_SQL, day).fetchone() is None


def test_the_goodhart_cite_rate_is_the_used_share_of_output_used_acts(schema, monkeypatch):
    import orion.act_consequence as ac
    from orion.dig import organs
    from psycopg.rows import dict_row

    name, conn = schema
    monkeypatch.setattr(ac, "ACT_CONSEQUENCE_READERS_LIVE", True)
    sql = organs.queries(date(2026, 12, 25))["goodhart"]
    fill(conn)
    add_act(conn, "said", value=1.0, source="resolver", note="", verb="say", actor="hub.chat", signal="juniper_replied")
    with conn.cursor(row_factory=dict_row) as cur:
        rows = {r["pair"]: r for r in cur.execute(sql).fetchall()}
        say = rows["say_juniper_replied"]
        assert (say["recent_n"], say["recent_hit"], say["prior_n"]) == (1, 1, 0)
        assert float(say["cite_recent"]) == 0.5  # used and unused; not void, failed or nothing_made
        assert say["cite_prior"] is None
        # An act Orion is looking back at has its value covered (orion_scope.grammar_acts). It is left out, not counted as a miss.
        add_act(conn, "said_covered", value=None, source=None, note="covered", verb="say", actor="hub.chat", signal="juniper_replied")
        add_act(conn, "made_covered", value=None, source=None, note="covered")
        again = {r["pair"]: r for r in cur.execute(sql).fetchall()}["say_juniper_replied"]
        assert (again["recent_n"], again["recent_hit"], float(again["cite_recent"])) == (1, 1, 0.5)
        # Events and cites that have nothing to do with those acts do not move it.
        conn.execute("INSERT INTO temporal_self_event SELECT 'x:'||g, null, 'chat_turn', %s FROM generate_series(1, 50) g", (T,))
        conn.execute("INSERT INTO experience_use SELECT 'x:'||g, 'curiosity', 'run:9', %s FROM generate_series(1, 9) g", (T,))
        assert float(cur.execute(sql).fetchone()["cite_recent"]) == 0.5
