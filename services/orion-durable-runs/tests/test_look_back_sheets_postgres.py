"""The look-back's own statements (orion/look_back/gather.py) through its own reader, on a real Postgres with the live column
types. The other tests answer them from lists, so a wrong column, a wrong cast or a badly bound parameter would pass there.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI does). Every row is invented."""
from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("psycopg")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1])]

import psycopg  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402
from psycopg.types.json import Jsonb  # noqa: E402
from psycopg_pool import AsyncConnectionPool  # noqa: E402

from app.look_back_poll import reader  # noqa: E402
from orion.look_back import gather as g  # noqa: E402

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

NOW = datetime(2027, 3, 20, 17, 0, tzinfo=timezone.utc)
AT = NOW - timedelta(days=5)
TABLES = """
CREATE TABLE grammar_acts (act_id varchar PRIMARY KEY, actor varchar, verb varchar, object_ref text, goal_ref text, correlation_id varchar,
  opened_at timestamptz, closed_at timestamptz, outcome_source varchar, outcome_note text);
CREATE TABLE journal_entries (entry_id varchar, created_at timestamptz, title varchar, body text NOT NULL, source_ref varchar);
CREATE TABLE curiosity_focus_request (focus_id uuid, question text, why text, created_at timestamptz, offered_at timestamptz, offered_run_id text);
CREATE TABLE curiosity_run_outcomes (run_id text, completed_at timestamptz, realized_nats double precision, per_prior jsonb);
CREATE TABLE experience_use (use_id text, event_id text, citing_organ text, cited_at timestamptz);
CREATE TABLE chat_history_log (correlation_id varchar, prompt text, response text, created_at timestamp, speaker text, speaker_basis text, door text);
CREATE TABLE temporal_self_event (event_id text, source_kind text, source_ref text, correlation_id text);
CREATE TABLE reverie_visual_chain (chain_id text, created_at timestamptz, chain_json jsonb);
CREATE TABLE personality_choice (lane text, occurred_at timestamptz, alternatives jsonb, chosen jsonb);
CREATE TABLE act_links (from_act_id text, to_act_id text, kind text);
"""


def fill(conn):
    def put(table, **row):
        conn.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('%s' for _ in row)})", list(row.values()))

    def act(i, actor, verb, ref=None, **kw):
        put("grammar_acts", **{**dict(act_id=i, actor=actor, verb=verb, object_ref=ref, correlation_id=f"corr-{i}", opened_at=AT, closed_at=AT,
                                      outcome_source="producer", outcome_note="settled: it lives"), **kw})
    later = AT + timedelta(hours=5)
    act("a_concern", "prime", "predict", "concern:k1")
    act("a_run", "durable.curiosity_investigate", "infer", "run:r1")
    act("a_message", "hub.outreach", "say")
    act("a_painting", "thought.painting", "make")
    act("x_want", "prime", "predict", "concern:k2", goal_ref="want:w")
    act("x_ask", "prime", "ask"), act("x_replica", "curiosity.replica", "infer")
    act("x_plan", "prime", "predict", "curiosity_replica_plan:p"), act("x_young", "prime", "predict", "concern:k3", opened_at=NOW - timedelta(days=1))
    act("later_act", "prime", "predict", "concern:k9", opened_at=later), act("later_replica", "curiosity.replica", "infer", opened_at=later)
    for to in ("later_act", "later_replica"):
        put("act_links", from_act_id="a_concern", to_act_id=to, kind="caused")
        put("act_links", from_act_id=to, to_act_id="a_run", kind="cites")
    put("personality_choice", lane="prime", occurred_at=AT, alternatives=Jsonb([{"key": "k1", "text": "Is the lemon tree"}]),
        chosen=Jsonb({"key": "k1", "text": "Is the lemon tree alive after the frost?"}))
    put("journal_entries", entry_id="j1", created_at=AT, title="Moss", body="I read 100% of the moss book.", source_ref="curiosity:r1")
    put("journal_entries", entry_id="j2", created_at=later, title="After", body="Moss again, see r1 and k1.", source_ref=None)
    put("curiosity_focus_request", focus_id=uuid4(), question="How does moss drink?", why="It was dry.", created_at=AT, offered_at=AT, offered_run_id="r1")
    put("curiosity_focus_request", focus_id=uuid4(), question="What did run r1 miss?", why=None, created_at=later)
    put("curiosity_run_outcomes", run_id="r1", completed_at=AT, realized_nats=0.5, per_prior=Jsonb([{"prior_id": "p1", "kind": "formed"}]))
    put("curiosity_run_outcomes", run_id="r2", completed_at=later, realized_nats=0.5,
        per_prior=Jsonb([{"prior_id": "p1", "kind": "tested", "before": 0.5, "after": 0.8}]))
    put("experience_use", use_id="u1", event_id="curiosity_run:r1", citing_organ="chat", cited_at=later)
    naive = AT.replace(tzinfo=None)
    put("chat_history_log", correlation_id="corr-a_message", prompt="", response="The seedlings are up.", created_at=naive)
    put("chat_history_log", correlation_id="c2", prompt="Lovely!", response="Yes.", created_at=naive + timedelta(minutes=30))
    put("chat_history_log", correlation_id="c0", prompt="Too early v1", response="No.", created_at=naive - timedelta(minutes=30))
    put("temporal_self_event", event_id="e1", source_kind="visual_run", source_ref="v1", correlation_id="corr-a_painting")
    put("reverie_visual_chain", chain_id="v1", created_at=AT, chain_json=Jsonb({"prompt": "a lit window", "description": "A house at night."}))
    put("chat_history_log", correlation_id="c3", prompt="I liked v1", response="Me too.", created_at=naive + timedelta(hours=1))


def test_every_statement_runs_and_each_family_makes_its_sheet():
    schema = "look_back_" + uuid4().hex

    async def scenario():
        # A session far from UTC: the chat times have no zone, and are read as UTC all the same.
        async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                "autocommit": True, "row_factory": dict_row, "options": f"-c search_path={schema} -c timezone=Asia/Tokyo"}) as pool:
            fetch = reader(pool)
            acts = {a["act_id"]: a for a in await g.eligible_acts(fetch, NOW)}
            assert set(acts) == {"a_concern", "a_run", "a_message", "a_painting", "later_act"}
            with pytest.raises(g.NoFacts, match="concern_no_words"):
                await g.build_sheet(fetch, acts.pop("later_act"), now=NOW)
            sheets = {i: await g.build_sheet(fetch, a, now=NOW) for i, a in acts.items()}
            with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
                await fetch("INSERT INTO act_links VALUES ('a', 'b', 'c') RETURNING *", {})
            assert (await g.act_by_id(fetch, "x_want"))["goal_ref"] == "want:w"
            return sheets

    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}; SET search_path = {schema}; {TABLES}")
        try:
            fill(conn)
            sheets = asyncio.run(scenario())
        finally:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")
    refs = {i: [r.ref.split(":")[0] for r in s.after] for i, s in sheets.items()}
    assert sheets["a_concern"].meant == "Is the lemon tree alive after the frost?" and sheets["a_concern"].came.startswith("It closed on ") and "it lives" not in str(sheets["a_concern"])
    assert sorted(refs["a_concern"]) == ["act", "journal"]
    assert "How does moss drink?" in sheets["a_run"].meant and "100% of the moss book" in sheets["a_run"].came
    assert sorted(refs["a_run"]) == ["act", "curiosity_focus", "curiosity_run", "experience_use", "journal"]
    assert [r.ref for r in sheets["a_message"].after] == ["chat_turn:c2", "chat_turn:c3"]
    assert "a lit window" in sheets["a_painting"].meant and refs["a_painting"] == ["chat_turn"]
    assert not any(g.has_mark(r.text) for s in sheets.values() for r in s.after) and "later_replica" not in str(sheets)
