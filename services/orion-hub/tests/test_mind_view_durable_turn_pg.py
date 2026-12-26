"""A chat turn that a durable run answered is one exchange in the Mind view, through the REAL SQL of the routes.

Seen live 2026-12-25: the words and the storage are under the message's id, and the work is under the run's id
(harness_turn_trace.chat_correlation_id names the message). The replay read only the first and showed step 10 alone.

Runs only when ``ORION_TEST_PG_URI`` points at a throwaway database. It works in a schema of its own and drops it.
"""
from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import mind_view_routes as mr  # noqa: E402

PG = os.getenv("ORION_TEST_PG_URI", "")
DDL = (
    "CREATE TABLE temporal_self_event (event_id text, source_kind text, correlation_id text, occurred_at timestamptz, label text, verdict text, payload_json jsonb)",
    "CREATE TABLE bus_tract (correlation_id text, segment_started_at timestamptz, ended_at timestamptz, steps jsonb, step_count int, truncated bool, closed_by text, calls jsonb, gpu jsonb)",
    "CREATE TABLE chat_history_log (correlation_id text, prompt text, response text, created_at timestamptz)",
    "CREATE TABLE harness_turn_trace (correlation_id text, chat_correlation_id text, created_at timestamp, updated_at timestamp)",
)


@pytest.fixture()
def client(monkeypatch):
    if not PG:
        pytest.skip("ORION_TEST_PG_URI not set (throwaway Postgres only)")
    from sqlalchemy import create_engine, text

    engine, schema = create_engine(PG), "mind_durable_" + uuid.uuid4().hex[:8]
    with engine.connect() as conn:
        def run(sql, params=None, *_a):
            got = conn.execute(text(sql), params or {})
            return [dict(r) for r in got.mappings()] if got.returns_rows else []

        def path(corr, ago, lasts, steps, tokens):
            run("INSERT INTO bus_tract VALUES (:c, now() - make_interval(secs => :a), now() - make_interval(secs => :b), CAST(:s AS jsonb), :n, false, 'idle', CAST(:k AS jsonb), '[]')",
                {"c": corr, "a": ago, "b": ago - lasts, "n": len(steps), "k": json.dumps([{"holder": "orion-mind", "prompt_tokens": tokens}]),
                 "s": json.dumps([{"offset_ms": o, "organ": "orion-hub", "channel": c} for o, c in steps])})

        def record(run_id, turn, first, last=None):
            """The run's record: first and last written this many seconds ago."""
            run("INSERT INTO harness_turn_trace VALUES (:r, :t, (now() - make_interval(secs => :a)) AT TIME ZONE 'UTC', (now() - make_interval(secs => :b)) AT TIME ZONE 'UTC')",
                {"r": run_id, "t": turn, "a": first, "b": first if last is None else last})

        def row(kind, corr, ago):
            run("INSERT INTO temporal_self_event VALUES (:e, :k, :c, now() - make_interval(secs => :a), :k, NULL, '{}')",
                {"e": uuid.uuid4().hex, "k": kind, "c": corr, "a": ago})

        # Not UTC on purpose: the record's times have no zone and are UTC, whatever the reader's session says.
        for sql in (f"CREATE SCHEMA {schema}", f"SET search_path TO {schema}",
                    "SET TIME ZONE 'America/Denver'", *DDL):
            run(sql)
        path("turn", 1000, 2, [(0, "orion:thought:request")], 1)
        path("run-1", 999, 300, [(0, "orion:harness:run:step"), (300000, "orion:harness:run:step")], 10)
        path("run-2", 600, 200, [(0, "orion:harness:run:step"), (200000, "orion:harness:run:result")], 100)
        path("turn", 401, 9, [(9000, "orion:harness:verdict:artifact")], 0)
        path("other", 700, 5, [(0, "orion:harness:run:step")], 5)
        row("chat_turn", "turn", 400)
        row("attention_row", "run-1", 990)
        row("attention_row", "other", 700)
        run("INSERT INTO chat_history_log VALUES ('turn', 'hello', 'hi', now())")
        for args in (("run-1", "turn", 699), ("run-2", "turn", 400), ("other", None, 0)):
            record(*args)
        monkeypatch.setattr(mr, "_rows", run)
        app = FastAPI()
        app.include_router(mr.router)
        client = TestClient(app)
        client.path, client.row, client.run, client.record = path, row, run, record
        yield client
        conn.rollback()  # the schema was never committed
    engine.dispose()


@pytest.mark.parametrize("asked", ["turn", "run-1", "run-2"])
def test_a_replay_holds_the_turn_and_every_run_that_answered_it(client, asked):
    got = client.get(f"/api/mind-view/replay/{asked}").json()
    assert (got["correlation_id"], got["runs"], got["chat"]["prompt"]) == ("turn", ["run-1", "run-2"], "hello")
    assert set(got["lit"]) == {"t3", "t6", "t8", "t10"} and got["counts"]["stored"] == 6
    assert got["work"]["tokens"] == 111 and [e["kind"] for e in got["events"]] == ["attention_row", "chat_turn"]
    assert [b.get("hole") or b["target"] for b in got["beats"]] == ["t3", "t6", "pause", "t6", "t10", "t8"]


def test_the_list_shows_one_exchange_with_the_steps_of_all_its_ids(client):
    got = {e["corr"]: e for e in client.get("/api/mind-view/exchanges").json()["exchanges"]}
    assert set(got) == {"turn", "other"}
    assert (got["turn"]["lane"], got["turn"]["steps"], got["turn"]["rows"], round(got["turn"]["seconds"])) == ("chat", 6, 2, 608)
    assert (got["other"]["lane"], got["other"]["steps"]) == ("background", 1)
    assert [e["steps"] for e in client.get("/api/mind-view/exchanges?lane=chat").json()["exchanges"]] == [6]


def _listed(client, corr):
    return next(e for e in client.get("/api/mind-view/exchanges").json()["exchanges"] if e["corr"] == corr)


def test_a_turn_is_not_settled_until_the_path_of_its_run_is_stored(client):
    """The turn's first steps are stored minutes before the run's. Live plays an exchange once, so it has to wait."""
    client.path("new", 300, 2, [(0, "orion:thought:request")], 0)
    client.row("attention_row", "new-run", 290)  # the chat_turn row reaches the now later
    client.record("new-run", "new", 290, 60)
    got = _listed(client, "new")
    assert (got["settled"], got["steps"], got["lane"]) == (False, 1, "chat")
    client.path("new-run", 295, 236, [(0, "orion:harness:run:step")], 0)
    assert _listed(client, "new")["settled"] is False  # the turn's own closing steps are still to come
    client.path("new", 59, 10, [(0, "orion:harness:verdict:artifact")], 0)
    got = _listed(client, "new")
    assert (got["settled"], got["steps"]) == (True, 3)


@pytest.mark.parametrize("last, settled", [(135, True), (100, False)])
def test_a_late_piece_of_the_record_does_not_hold_a_whole_turn_back(client, last, settled):
    """Live: the last write came up to 15 s after the path's end. Much later than that, the path may still be growing."""
    client.path("slow", 400, 250, [(0, "orion:thought:request")], 0)
    client.path("slow-run", 399, 249, [(0, "orion:harness:run:step")], 0)
    client.row("attention_row", "slow-run", 390)
    client.record("slow-run", "slow", 150, last)
    assert _listed(client, "slow")["settled"] is settled


def test_a_path_that_the_recorder_lost_is_not_waited_for_for_ever(client):
    client.row("attention_row", "lost-run", 500)
    client.path("lost", 500, 2, [(0, "orion:thought:request")], 0)
    client.record("lost-run", "lost", 310)
    assert (_listed(client, "lost")["settled"], _listed(client, "lost")["run_short"]) == (True, True)  # no longer waited for, and it says so
    assert (_listed(client, "turn")["run_short"], _listed(client, "other")["run_short"]) == (False, False)
    got = client.get("/api/mind-view/replay/lost").json()
    assert (got["runs"], got["runs_short"]) == (["lost-run"], ["lost-run"])
    assert client.get("/api/mind-view/replay/turn").json()["runs_short"] == []


@pytest.mark.parametrize("ends, first, last, short", [
    (300, 300, 230, False),  # the record got a late piece after the last step (live: 4f795fec, 15 s)
    (312, 300, 300, False),  # the record was written some seconds late (live: up to 12.5 s)
    (440, 300, 300, True),   # the recorder stopped before the run did (live: 46648fd2, 141 s)
])
def test_a_path_is_called_not_whole_only_when_it_stops_well_before_the_record(client, ends, first, last, short):
    client.path("late-run", ends + 100, 100, [(0, "orion:harness:run:step")], 0)
    client.path("late", ends, 2, [(0, "orion:thought:request")], 0)
    client.row("attention_row", "late-run", 350)
    client.record("late-run", "late", first, last)
    assert _listed(client, "late")["run_short"] is short
    assert client.get("/api/mind-view/replay/late").json()["runs_short"] == (["late-run"] if short else [])


def test_a_turn_that_is_still_being_answered_is_not_listed_from_its_first_steps(client):
    """No row of the now carries the message's id before its answer is stored. The run stands alone until then."""
    client.path("busy", 200, 2, [(0, "orion:thought:request")], 0)
    client.path("busy-run", 199, 40, [(0, "orion:harness:run:step")], 0)
    client.row("attention_row", "busy-run", 190)
    got = {e["corr"]: e["lane"] for e in client.get("/api/mind-view/exchanges").json()["exchanges"]}
    assert "busy" not in got and got["busy-run"] == "background"


def test_a_clock_fault_does_not_hold_a_turn_back(client):
    client.run("UPDATE harness_turn_trace SET updated_at = updated_at + interval '7 hours' WHERE correlation_id = 'run-2'")
    assert _listed(client, "turn")["settled"] is True


def test_a_very_long_path_keeps_its_newest_part_and_says_so(client, monkeypatch):
    assert client.get("/api/mind-view/replay/turn").json()["older_cut"] is False
    monkeypatch.setattr(mr, "MAX_STRETCHES", 2)
    got = client.get("/api/mind-view/replay/turn").json()
    assert got["older_cut"] is True and set(got["lit"]) == {"t6", "t10", "t8"}
    assert got["runs_short"] == []  # run-1 is left out of this replay, and is stored to its end


def test_an_exchange_of_one_id_is_as_it_was(client):
    got = client.get("/api/mind-view/replay/other").json()
    assert (got["correlation_id"], got["runs"], got["counts"]["stored"]) == ("other", [], 1)
