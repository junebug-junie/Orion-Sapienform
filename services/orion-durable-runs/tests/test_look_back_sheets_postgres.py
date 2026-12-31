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
from orion.prime.project_concerns import concern_id_for  # noqa: E402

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
CREATE TABLE chat_history_log (correlation_id varchar, prompt text, response text, created_at timestamp, session_id varchar, client_meta jsonb, source varchar,
    speaker text, speaker_basis text, door text);
CREATE TABLE temporal_self_event (event_id text, source_kind text, source_ref text, correlation_id text, occurred_at timestamptz, payload_json jsonb);
CREATE TABLE reverie_visual_chain (chain_id text, created_at timestamptz, chain_json jsonb);
CREATE TABLE personality_choice (lane text, occurred_at timestamptz, alternatives jsonb, chosen jsonb);
CREATE TABLE act_links (from_act_id text, to_act_id text, kind text);
CREATE TABLE durable_run_workflow (run_id text, workflow text, created_at timestamptz, terminal text);
CREATE TABLE orion_letter_input (correlation_id text, reply_text text, stored_at timestamptz, used_by_letter_date date);
CREATE TABLE orion_day_letter (letter_date date, created_at timestamptz, emailed_at timestamptz);
CREATE TABLE orion_project (project_id text, title text, why text);
CREATE TABLE orion_project_step (step_id text, project_id text, correlation_id text, produced smallint, artifact text, note text, closed_at timestamptz);
CREATE TABLE reverie_question (question_id text, created_at timestamptz, question text, seed_refs text[]);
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
    # One concern with everything a run can leave. Its words are stored behind the name of the place they came from.
    act("a_worked", "prime", "predict", "prime_concern:00112233445566aa")
    act("took", "prime", "make", "intention:00112233445566aa", closed_at=AT + timedelta(hours=1),
        outcome_note="pull request https://github.com/some/repo/pull/71")
    act("ran", "durable.intention", "make", "durable_run:intention-00112233445566aa", closed_at=AT + timedelta(hours=1), outcome_note="failed: Timeout")
    act("x_other_run", "prime", "make", "intention:99", closed_at=AT)
    put("act_links", from_act_id="took", to_act_id="ran", kind="caused"), put("act_links", from_act_id="later_act", to_act_id="took", kind="cites")
    put("personality_choice", lane="prime", occurred_at=AT, alternatives=Jsonb([{"key": "a.source::00112233445566aa", "text": "Oil the hinge."}]), chosen=None)
    put("durable_run_workflow", run_id="intention-00112233445566aa", terminal="failed")
    put("orion_letter_input", correlation_id="corr-ran", reply_text="I went out.\nFOUND: The hinge is dry.", stored_at=later, used_by_letter_date=later.date())
    put("orion_day_letter", letter_date=later.date(), created_at=later, emailed_at=later)
    put("orion_project_step", step_id="s1", project_id="proj_door", correlation_id="corr-ran", produced=1, artifact="abc", note='commit: "oil"', closed_at=later)
    put("chat_history_log", correlation_id="corr-ran", prompt="", response="Oiled.", created_at=later.replace(tzinfo=None), session_id="t1")
    # Hub's own text, sent when she presses Rest: the next one in that chat, the next one after every message, and it names a picture.
    put("chat_history_log", correlation_id="rest", prompt="Sent by a button. v1", response="Good night.", source="hub_rest_note", session_id="t1",
        created_at=later.replace(tzinfo=None) + timedelta(seconds=1))
    put("chat_history_log", correlation_id="rest_auto", prompt="Sent by a button, or a program.", response="", session_id="t1", created_at=later.replace(tzinfo=None) + timedelta(seconds=2))
    put("chat_history_log", correlation_id="rest0", prompt="Sent by a button.", response="Good night.", source="hub_rest_note",
        created_at=AT.replace(tzinfo=None) + timedelta(seconds=1))
    put("chat_history_log", correlation_id="c8", source="hub_orion", prompt="Thanks!", response="Yes.", created_at=later.replace(tzinfo=None) + timedelta(minutes=1), session_id="t1")
    put("temporal_self_event", event_id="chore:71:done", source_kind="chore", occurred_at=later,
        payload_json=Jsonb({"pr_url": "https://github.com/some/repo/pull/71", "merged_at": "2027-03-16T09:00:00Z"}))
    # One about a project, whose words are only there.
    cid = concern_id_for("proj_door", AT, set())
    act("a_project", "prime", "predict", f"prime_concern:{cid}"), put("orion_project", project_id="proj_door", title="The garden door", why="It squeaks.")
    # One whose words stand only in Prime's note.
    act("a_quoted", "prime", "predict", "prime_concern:k7")
    act("woke", "prime", "infer", outcome_note="woke: 1 thing I hold waits for my decision: k7 'A read about rust stops' | held=1")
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
    put("chat_history_log", correlation_id="c2", source="hub_orion", prompt="Lovely!", response="Yes.", created_at=naive + timedelta(minutes=30))
    put("chat_history_log", correlation_id="c0", prompt="Too early v1", response="No.", created_at=naive - timedelta(minutes=30))
    put("reverie_visual_chain", chain_id="v2", created_at=later, chain_json=Jsonb({"prompt": "A house at night. A bird.", "description": "A bird."}))
    put("reverie_question", question_id="q1", created_at=later, question="Who lives there?", seed_refs=["reverie_visual_chain:v1"])
    put("chat_history_log", correlation_id="c4", prompt="", response="Look, a house.", created_at=naive + timedelta(hours=2),
        client_meta=Jsonb({"attachments": [{"sha256": "f00d"}]}))
    put("chat_history_log", correlation_id="c5", prompt="", response="Only Orion was shown it.", created_at=naive + timedelta(hours=2),
        client_meta=Jsonb({"attach": {"sha256": "f00d", "state": "missing"}}))
    put("temporal_self_event", event_id="e1", source_kind="visual_run", source_ref="v1", correlation_id="corr-a_painting")
    put("reverie_visual_chain", chain_id="v1", created_at=AT, chain_json=Jsonb({"prompt": "a lit window", "description": "A house at night.", "artifact_sha256": "f00d"}))
    put("chat_history_log", correlation_id="c3", source="hub_orion", prompt="I liked v1", response="Me too.", created_at=naive + timedelta(hours=1))
    # Somebody else, and a voice at the car that is only taken for hers. Each one is the next message everywhere, names the picture, and was shown it.
    for i, who in enumerate((("unknown", "none", "game"), ("juniper", "assumed", "car"))):
        for j, at in enumerate((naive, later.replace(tzinfo=None))):
            put("chat_history_log", correlation_id=f"else{i}{j}", source="hub_orion", prompt="A stranger's words on v1.", response="It is v1.", session_id="t1",
                created_at=at + timedelta(seconds=3 + i), client_meta=Jsonb({"attachments": [{"sha256": "f00d"}]}),
                speaker=who[0], speaker_basis=who[1], door=who[2])


def test_every_statement_runs_and_each_family_makes_its_sheet():
    schema = "look_back_" + uuid4().hex

    async def scenario():
        # A session far from UTC: the chat times have no zone, and are read as UTC all the same.
        async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                "autocommit": True, "row_factory": dict_row, "options": f"-c search_path={schema} -c timezone=Asia/Tokyo"}) as pool:
            fetch = reader(pool)
            acts = {a["act_id"]: a for a in await g.eligible_acts(fetch, NOW)}
            assert set(acts) == {"a_concern", "a_run", "a_message", "a_painting", "a_worked", "a_project", "a_quoted", "later_act"}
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
    assert "button" not in str(sheets) and not [r.ref for s in sheets.values() for r in s.after if r.ref.startswith("chat_turn:rest")]
    assert "stranger" not in str(sheets) and "chat_turn:else" not in str(sheets)
    assert [r.ref for r in sheets["a_message"].after] == ["chat_turn:c2", "chat_turn:c3", "chat_turn:c8"]
    assert "a lit window" in sheets["a_painting"].meant and sorted(refs["a_painting"]) == ["chat_turn", "chat_turn", "chat_turn", "picture", "reverie_question"]
    worked = sheets["a_worked"]
    assert worked.meant == "Oil the hinge." and "No run was started" not in worked.came and "No run was started" in sheets["a_concern"].came
    assert sorted(r.ref for r in worked.after) == sorted(["durable_run:intention-00112233445566aa", "pull_request:71", "chore:71:done", "letter_input:corr-ran",
        f"day_letter:{(AT + timedelta(hours=5)).date()}", "project_step:s1", "chat_turn:corr-ran", "chat_turn:c8", "act:took", "act:later_act"])
    assert "The hinge is dry." in str(worked) and "Timeout" not in str(worked)
    assert sheets["a_project"].meant == "The garden door: It squeaks." and refs["a_project"] == ["project_step"]
    assert sheets["a_quoted"].meant.startswith("A read about rust stops …")
    assert not any(g.has_mark(r.text) for s in sheets.values() for r in s.after) and "later_replica" not in str(sheets)
