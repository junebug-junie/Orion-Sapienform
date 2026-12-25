"""Expecting on the prediction side: what is offered, placed and settled, and how it is scored.

The Postgres half needs ORION_SCOUT_TEST_DSN, a disposable database (CI provides one). Each test works in a schema of its own."""
from __future__ import annotations

import os
import re
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app import mind_expectations as mx
from app.settings import Settings
from app.store import PostgresStore
from orion.schemas.expecting import (
    ExpectationClaimRefV1, ExpectationGuessV1, ExpectationItemV1, ExpectationMenuRequestV1, ExpectationPairV1, ExpectationPlaceRequestV1,
)

REPO = Path(__file__).resolve().parents[3]
MIGRATION = REPO / "services/orion-sql-db/manual_migration_mind_expectation_v1.sql"
DSN = os.environ.get("ORION_SCOUT_TEST_DSN", "")
postgres = pytest.mark.skipif(not DSN, reason="isolated ORION_SCOUT_TEST_DSN required")
NOW = datetime(2026, 12, 24, 20, 0, tzinfo=timezone.utc)
H, D = timedelta(hours=1), timedelta(days=1)

READ_TABLES = """
CREATE TABLE chat_message (id text PRIMARY KEY, session_id text, correlation_id text, role text, timestamp timestamptz);
CREATE TABLE temporal_self_event (event_id text PRIMARY KEY, source_kind text, occurred_at timestamptz, ingested_at timestamptz,
  correlation_id text, payload_json jsonb NOT NULL DEFAULT '{}'::jsonb);
CREATE TABLE episode_memory (memory_id uuid PRIMARY KEY, occurred_at timestamptz, created_at timestamptz);
CREATE TABLE episode_memory_referent (memory_id uuid, referent_key text);
CREATE TABLE grammar_acts (act_id text PRIMARY KEY, signal_id text, actor text, verb text, object_ref text, test_before text, opened_at timestamptz,
  horizon_at timestamptz, closed_at timestamptz, outcome_value float8, outcome_source text, outcome_note text);
CREATE TABLE orion_ask (ask_id text PRIMARY KEY, question text);
CREATE TABLE harness_turn_trace (correlation_id text, run_artifact jsonb);
"""


class Clock:
    def __init__(self, at=NOW):
        self.at = at

    def __call__(self):
        return self.at


@contextmanager
def world():
    import psycopg

    assert "test" in DSN.rsplit("/", 1)[-1]
    schema = f"mx_{os.getpid()}_{os.urandom(3).hex()}"
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    store = PostgresStore(f"{DSN}?options=-csearch_path%3D{schema}")
    try:
        with store.pool.connection() as conn:
            conn.execute(READ_TABLES, prepare=False)
            conn.execute(MIGRATION.read_text(), prepare=False)
        clock = Clock()
        yield mx.MindExpectations(store, clock), clock, lambda sql, *a: put(store, sql, *a)
    finally:
        store.pool.close()
        with psycopg.connect(DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


def put(store, sql, *args):
    with store.pool.connection() as conn:
        cur = conn.execute(sql, args or None)
        return cur.fetchall() if cur.description else None


def item(key="juniper_3h", family="juniper_message", usual=0.5, n=28, hours=3, **more):
    return ExpectationItemV1(key=key, family=family, text=f"{key} happens", usual=usual, usual_n=n, deadline=NOW + hours * H, **more)


def pair(it, word="more", other="none", claim="c1"):
    refs = [ExpectationClaimRefV1(claim_id=claim, root_claim_id=claim)] if claim else []
    return ExpectationPairV1(item=it, with_picture=ExpectationGuessV1(word=word, why="because", claims=refs),
                             without_picture=ExpectationGuessV1(word=other))


def ask(run, *pairs):
    return ExpectationPlaceRequestV1(run_id=run, version_id=f"uv_{run}", model_id="qwen-9b", pairs=list(pairs))


def results(q):
    return {r["item_key"]: r for r in q("SELECT e.item_key, e.stated_p, r.* FROM mind_expectation e JOIN mind_expectation_result r USING (expectation_id) "
                                        "WHERE e.picture_shown")}


def test_it_is_built_switched_off_and_the_switch_says_the_replay_said_no():
    assert Settings.model_fields["understanding_expecting_enabled"].default is False
    env = (REPO / "services/orion-prediction/.env_example").read_text()
    assert "\nUNDERSTANDING_EXPECTING_ENABLED=false\n" in env and "said NO" in env.split("UNDERSTANDING_EXPECTING_ENABLED=")[0][-700:]


def test_the_tables_and_the_code_name_the_same_columns():
    sql = MIGRATION.read_text()
    for table, columns in mx.TABLES.items():
        body = re.search(rf"CREATE TABLE IF NOT EXISTS {table} \((.*?)\n\);", sql, re.S).group(1)
        assert tuple(re.findall(r"^    ([a-z_]+) (?:text|timestamptz|jsonb|double|boolean|integer)", body, re.M)) == columns


def test_a_camera_that_was_off_for_half_the_window_proves_nothing():
    notes = [{"at": NOW - 5 * H, "state": "off"}, {"at": NOW + 1 * H, "state": "on"}, {"at": NOW + 3 * H, "state": "off"}]
    assert mx.off_share(notes, NOW, NOW + 4 * H) == pytest.approx(0.5) and mx.off_share([], NOW, NOW + H) == 0.0


@postgres
def test_the_menu_is_read_from_what_was_stored_before_now():
    with world() as (m, clock, q):
        for k in range(1, 31):
            if k % 2:
                q("INSERT INTO chat_message VALUES (%s, 's', NULL, 'user', %s)", f"m{k}", NOW - k * D + H)
            q("INSERT INTO temporal_self_event VALUES (%s, 'prime_thought', %s, %s)", f"t{k}", NOW - k * D, NOW - k * D)
            q("INSERT INTO grammar_acts VALUES (%s, 'artifact_produced', 'prime', 'predict', 'prime_concern:old', NULL, %s, %s, %s, %s, 'resolver', NULL)",
              f"a{k}", NOW - k * D, NOW - k * D + 12 * H, NOW - k * D + 11 * H, float(k % 2))
        q("INSERT INTO chat_message VALUES ('own', 'orion_journal', NULL, 'user', %s)", NOW - H)
        q("INSERT INTO grammar_acts VALUES ('open', 'artifact_produced', 'prime', 'predict', 'prime_concern:k1', NULL, %s, %s, NULL, NULL, NULL, NULL)", NOW - H, NOW + 5 * H)
        menu = m.menu(ExpectationMenuRequestV1(run_id="r1", concerns={"prime_concern:k1": "is the fan loud?"}))
        assert menu.at == NOW and menu.last_message_at == NOW - D + H, "a session of Orion's own is not Juniper writing"
        assert "juniper_3h" in {i.key for i in menu.items}
        [concern] = [i for i in menu.items if i.act_id == "open"]
        assert "is the fan loud?" in concern.text and concern.orion_can_cause
        assert not [i for i in m.menu(ExpectationMenuRequestV1(run_id="r1")).items if i.act_id], "no words, no guess about it"


@postgres
def test_at_most_three_are_placed_each_with_its_comparison_and_never_twice():
    with world() as (m, clock, q):
        items = [item(f"k{i}") for i in range(5)]
        got = m.place(ask("r1", *[pair(i, claim=f"c{n}") for n, i in enumerate(items)], pair(item("same"), "none", "none", None),
                          pair(item("late", hours=-1), claim="c9")))
        assert len(got.expectation_ids) == 3 and got.skipped == {"cap": 2, "as_usual": 1, "too_late": 1}
        assert q("SELECT count(*) AS n FROM mind_expectation")[0]["n"] == 6
        rows = q("SELECT * FROM mind_expectation ORDER BY picture_shown")
        assert all(r["claims"] == [] and r["stated_p"] == pytest.approx(0.5) for r in rows[:3]), "the comparison names no claim"
        assert all(r["claims"] and r["stated_p"] == pytest.approx(2 / 3) and r["reason"] == "because" for r in rows[3:])
        again = m.place(ask("r1", *[pair(i, "less") for i in items]))
        assert sorted(again.expectation_ids) == sorted(got.expectation_ids) and q("SELECT count(*) AS n FROM mind_expectation")[0]["n"] == 6
        assert m.menu(ExpectationMenuRequestV1(run_id="r1")).already_placed == 3


@postgres
def test_an_open_guess_holds_its_thing_and_its_claim():
    with world() as (m, clock, q):
        m.place(ask("r1", pair(item("k1"), claim="c1")))
        got = m.place(ask("r2", pair(item("k1"), claim="c2"), pair(item("k2"), claim="c1"), pair(item("k3"), "none", "less", None)))
        assert len(got.expectation_ids) == 1 and got.skipped == {"already_open": 1, "claim_in_an_open_guess": 1}


@postgres
def test_a_quiet_window_is_did_not_happen_and_with_the_camera_off_it_is_unknown():
    with world() as (m, clock, q):
        office = item("office_session_24h", "office_session", hours=4)
        m.place(ask("r1", pair(office)))
        clock.at = NOW + 5 * H
        assert m.settle_due()["counts"] == {"waiting": 2}, "a late row may still come"
        clock.at = NOW + 7 * H
        assert m.settle_due()["counts"] == {"did_not_happen": 2} and m.settle_due()["due"] == 0
        got = results(q)["office_session_24h"]
        assert got["weight"] < 0 and got["surprise"] == pytest.approx(1.0986, abs=1e-3)
    with world() as (m, clock, q):
        q("INSERT INTO temporal_self_event VALUES ('sw', 'camera_switch', %s, %s, NULL, '{\"stream_id\": \"carbon\", \"state\": \"off\"}')", NOW - H, NOW - H)
        m.place(ask("r1", pair(item("office_session_24h", "office_session", hours=4))))
        clock.at = NOW + 7 * H
        m.settle_due()
        got = results(q)["office_session_24h"]
        assert got["result"] == "unknown" and "camera" in got["unknown_why"] and got["weight"] is None and got["surprise"] is None


@postgres
def test_what_happened_before_the_guess_or_after_its_window_does_not_settle_it():
    with world() as (m, clock, q):
        q("INSERT INTO episode_memory VALUES ('00000000-0000-0000-0000-000000000001', %s, %s)", NOW - H, NOW + H)  # stored later, about earlier
        q("INSERT INTO episode_memory VALUES ('00000000-0000-0000-0000-000000000002', %s, %s)", NOW + H, NOW + 2 * H)
        for n, key in ((1, "topic:old"), (2, "topic:new")):
            q("INSERT INTO episode_memory_referent VALUES (%s, %s)", f"00000000-0000-0000-0000-00000000000{n}", key)
        q("INSERT INTO chat_message VALUES ('m1', 's', 'corr', 'user', %s)", NOW + H)
        q("INSERT INTO temporal_self_event VALUES ('chat_turn:x', 'chat_turn', %s, %s, 'corr')", NOW + H, NOW + H)
        m.place(ask("r1", pair(item("topic:topic:old", "topic:topic:old"), claim="c1"), pair(item("topic:topic:new", "topic:topic:new"), claim="c2"),
                    pair(item(), claim="c3")))
        clock.at = NOW + 20 * H
        m.settle_due()
        got = results(q)
        assert (got["topic:topic:old"]["result"], got["topic:topic:new"]["result"]) == ("did_not_happen", "happened")
        assert got["topic:topic:new"]["seen_ref"] == "memory_episode:00000000-0000-0000-0000-000000000002"
        assert (got["juniper_3h"]["result"], got["juniper_3h"]["seen_ref"]) == ("happened", "chat_turn:x")


@postgres
def test_an_act_is_settled_by_the_ledger_and_expired_is_unknown_not_a_miss():
    with world() as (m, clock, q):
        for name, value, source in (("kept", 1.0, "resolver"), ("gone", 0.0, "expired"), ("never", None, None)):
            q("INSERT INTO grammar_acts VALUES (%s, 'promise_kept', 'hub.promise', 'say', NULL, NULL, %s, %s, %s, %s, %s, NULL)",
              name, NOW - H, NOW + H, NOW + H if source else None, value, source)
        m.place(ask("r1", *[pair(item(f"act:{n}", "promise", hours=1, act_id=n, orion_can_cause=True), claim=n) for n in ("kept", "gone", "never")]))
        clock.at = NOW + 4 * H
        m.settle_due()
        got = results(q)
        assert (got["act:kept"]["result"], got["act:gone"]["result"]) == ("happened", "unknown") and "act:never" not in got
        clock.at = NOW + 8 * D
        m.settle_due()
        got = results(q)["act:never"]
        assert (got["result"], got["unknown_why"], got["weight"]) == ("unknown", "nobody could settle it in 7 days", None)
        report = m.report(28)
        assert (report["placed"], report["open"], report["unknown"]) == (3, 0, 2) and report["main"]["counted"] == 0
        assert report["things_orion_can_cause"]["counted"] == 1 and report["verdict"].startswith("unclear") and "no." in report["replay"]
        assert len(m.of_version("uv_r1")) == 6


@postgres
def test_a_missing_table_is_named_and_stops_only_this():
    with world() as (m, clock, q):
        m.store.check_schema(mx.TABLES)
        with pytest.raises(Exception, match="mind_expectation_nowhere"):
            m.store.check_schema({"mind_expectation_nowhere": ("a",)})


def rows_of(n, word, other, happened, *, usual=0.5):
    out = []
    for i in range(n):
        at = NOW + (i // 4) * D + (i % 4) * 4 * H
        for shown, w in ((True, word), (False, other)):
            out.append({"pair_id": f"p{i}", "picture_shown": shown, "family": "juniper_message", "orion_can_cause": False, "usual": usual, "word": w,
                        "stated_p": mx.stated_chance(usual, w), "claims": [], "placed_at": at, "deadline": at + 3 * H,
                        "result": "happened" if happened(i) else "did_not_happen"})
    return out


def test_the_verdict_needs_a_gain_over_all_three_and_a_picture_that_only_says_more_gets_no_credit():
    # The usual rate ran low (as it did in the replay): always saying "more" then beats it, and that is not the picture's doing.
    import random

    drawn = random.Random(7)
    often = [drawn.random() < 0.8 for _ in range(160)]
    low = mx.score(rows_of(160, "more", "none", lambda i: often[i]))
    gain = low["main"]["picture_against_usual"]
    by_hand = sum(mx.weight(0.5, 2 / 3, x) for x in often) / 160  # the mean weight, but for days with fewer results
    assert gain["gain_per_result"] == pytest.approx(by_hand, abs=0.02) and gain["p"] < 0.05 and not low["verdict"].startswith("yes")
    knows = []
    for i, r in enumerate(rows_of(160, "none", "none", lambda i: i % 3 == 0)):
        if r["picture_shown"]:
            r = {**r, "word": "more" if r["result"] == "happened" else "less"}
            r["stated_p"] = mx.stated_chance(0.5, r["word"])
        knows.append(r)
    assert mx.score(knows)["verdict"].startswith("yes")
    assert mx.score(rows_of(160, "more", "none", lambda i: i % 3 == 0))["verdict"].startswith("no")
    assert mx.score(rows_of(40, "more", "none", lambda i: True))["verdict"].startswith("unclear: 40 counted")
    assert mx.score([])["verdict"].startswith("unclear: 0 counted")


def test_overlapping_windows_of_one_family_are_one_result():
    a = {"family": "f", "placed_at": NOW, "deadline": NOW + 24 * H}
    b = {"family": "f", "placed_at": NOW + 5 * H, "deadline": NOW + 29 * H}
    c = {"family": "f", "placed_at": NOW + 30 * H, "deadline": NOW + 54 * H}
    assert [len(g) for g in mx.groups_of([a, b, c, {**b, "family": "g"}])] == [2, 1, 1]
