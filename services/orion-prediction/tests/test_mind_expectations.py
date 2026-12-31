"""Expecting: the menu, the placed guesses and their settler (app/mind_expectations.py).

The Postgres tests need ORION_SCOUT_TEST_DSN, a disposable database (CI provides one). Each makes its own schema."""
from __future__ import annotations

import os
import random
import re
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from app import mind_expectations as mx
from app.reachable import SETTLE_GRACE
from orion.expecting import menu as menus
from orion.expecting.ids import expectation_id
from orion.expecting.past import read_past
from orion.expecting.score import stated_chance
from orion.schemas.expecting import ExpectationMenuItemV1, MindExpectationResultV1, MindExpectationV1

REPO = Path(__file__).resolve().parents[3]
MIGRATION = REPO / "services/orion-sql-db/manual_migration_mind_expectation_v1.sql"
GRANT = REPO / "scripts/sql/2026-12-25_grant_orion_readonly_mind_expectation.sql"
DSN = os.getenv("ORION_SCOUT_TEST_DSN")
postgres = pytest.mark.skipif(not DSN, reason="isolated ORION_SCOUT_TEST_DSN required")

NOW = datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)
D = timedelta(days=1)

READ_TABLES = """
CREATE TABLE chat_message (id text, session_id text, correlation_id text, role text, timestamp timestamptz);
CREATE TABLE chat_history_log (correlation_id text, speaker text);
CREATE TABLE temporal_self_event (event_id text, source_kind text, occurred_at timestamptz, ingested_at timestamptz, correlation_id text);
CREATE TABLE episode_memory (memory_id uuid, occurred_at timestamptz, created_at timestamptz);
CREATE TABLE episode_memory_referent (memory_id uuid, referent_key text);
CREATE TABLE grammar_acts (act_id text, signal_id text, actor text, verb text, object_ref text, test_before text, opened_at timestamptz,
  horizon_at timestamptz, closed_at timestamptz, outcome_value double precision, outcome_source text, outcome_note text);
CREATE TABLE harness_turn_trace (correlation_id text, run_artifact jsonb);
CREATE TABLE orion_ask (ask_id text, question text);
CREATE TABLE curiosity_finding_bet (run_id text, why text, stated_p double precision, placed_at timestamptz, deadline timestamptz, status text);
CREATE TABLE prediction_turn_self_bet (bet_id text, faculty text, status text, void_reason text);
CREATE TABLE prediction_reachable_forecast (origin timestamptz, p real);
CREATE TABLE vision_scene_inventory (stream_id text, observed_at timestamptz);
CREATE TABLE equilibrium_service_transitions (service text, transitioned_at timestamptz, to_status text, down_since_ts timestamptz);
"""


class Clock:
    def __init__(self):
        self.at = NOW

    def __call__(self):
        return self.at


@contextmanager
def world():
    import psycopg
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    from app.store import PostgresStore

    schema = "mind_expectation_" + uuid4().hex[:10]
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    store = PostgresStore.__new__(PostgresStore)
    store.pool = ConnectionPool(DSN, min_size=1, max_size=3, open=True,
                                kwargs={"row_factory": dict_row, "autocommit": True, "options": f"-c search_path={schema}"})

    def q(sql, *args):
        with store.pool.connection() as conn:
            cur = conn.execute(sql, args or None)
            return cur.fetchall() if cur.description else None

    try:
        with store.pool.connection() as conn:
            conn.execute(READ_TABLES, prepare=False)
            for _ in range(2):  # it can run again
                conn.execute(MIGRATION.read_text(), prepare=False)
        clock = Clock()
        yield mx.MindExpectations(store, clock), clock, q
    finally:
        store.pool.close()
        with psycopg.connect(DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


def item(key="juniper_3h", hours=3, usual=0.5, family=None, kind="clock", **more) -> ExpectationMenuItemV1:
    return ExpectationMenuItemV1(key=key, family=family or ("juniper_message" if key.startswith("juniper") else key), text=f"{key} happens",
                                 usual=usual, usual_n=28, usual_kind=kind, opened_at=NOW, deadline=NOW + hours * H, **more)


def guess(it, run="r1", word="more", claim="c1", with_picture=True, **over) -> MindExpectationV1:
    claims = [claim] if claim and with_picture else []
    return MindExpectationV1(**{**dict(
        expectation_id=expectation_id(run, it.key, with_picture), version_id=f"uv_{run}", run_id=run, with_picture=with_picture,
        claim_ids=claims, root_claim_ids=claims, item=it, word=word, stated=stated_chance(it.usual, word), why="because", placed_at=NOW), **over})


def pair(it, run="r1", word="more", other="as usual", claim="c1") -> list[MindExpectationV1]:
    return [guess(it, run, word, claim), guess(it, run, other, None, with_picture=False)]


def alive(q, until=NOW + 5 * D):
    """The chronicle writes something every hour, so that a quiet window is a real one."""
    q("INSERT INTO temporal_self_event SELECT 'alive:' || t, 'prime_thought', t, t, NULL FROM generate_series(%s, %s, interval '1 hour') t",
      NOW - 40 * D, until)


def watch(q, stream, hours, start=NOW):
    q("INSERT INTO vision_scene_inventory SELECT %s, t FROM generate_series(%s + interval '30 seconds', %s, interval '30 seconds') t",
      stream, start, start + hours * H)


def results(q):
    return {r["item_key"]: r for r in q("SELECT e.item_key, e.stated, r.* FROM mind_expectation e JOIN mind_expectation_result r "
                                        "USING (expectation_id) WHERE e.with_picture")}


# ------------------------------------------------------------------------------------------ without a database

def test_the_tables_the_code_the_schemas_and_the_read_grant_name_the_same_columns():
    sql, grant = MIGRATION.read_text(), GRANT.read_text()
    for table, columns in mx.TABLES.items():
        body = re.search(rf"CREATE TABLE IF NOT EXISTS {table} \((.*?)\n\);", sql, re.S).group(1)
        assert tuple(re.findall(r"^    ([a-z_0-9]+) +(?:text|timestamptz|double|boolean|integer)", body, re.M)) == columns
        named = re.search(rf"GRANT SELECT \(([^)]*)\) ON public\.{table} TO orion_readonly", grant).group(1)
        assert tuple(re.findall(r"\w+", named)) == columns
    item_fields = {"key": "item_key", "text": "item_text"}
    flat = {*MindExpectationV1.model_fields} - {"item"} | {item_fields.get(f, f) for f in ExpectationMenuItemV1.model_fields}
    assert flat | {"reachable_1h_p"} == set(mx.GUESS_COLS) and set(mx.RESULT_COLS) == set(MindExpectationResultV1.model_fields)


def test_a_message_is_waited_for_as_long_as_the_one_hour_forecast_waits():
    assert menus.MESSAGE_WAIT == SETTLE_GRACE


def test_a_state_that_cannot_be_read_leaves_the_concerns_out():
    assert mx.parse_state(None) == mx.parse_state("{") == mx.parse_state("[]") == {}
    assert mx.parse_state('{"concerns": []}') == {"concerns": []}


def test_the_service_image_has_everything_this_imports():
    """The image installs requirements.txt only. A library that only another service has would stop the whole service at start."""
    import subprocess
    import sys

    code = "import sys; sys.modules['sqlalchemy'] = None; sys.modules['asyncpg'] = None; import app.mind_expectations"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO / "services/orion-prediction",
                          env={**os.environ, "PYTHONPATH": f"{REPO}:."})
    assert done.returncode == 0, done.stderr[-600:]


def test_overlapping_windows_of_one_family_are_one_result():
    a = {"family": "f", "opened_at": NOW, "deadline": NOW + 24 * H}
    b = {"family": "f", "opened_at": NOW + 5 * H, "deadline": NOW + 29 * H}
    c = {"family": "f", "opened_at": NOW + 30 * H, "deadline": NOW + 54 * H}
    assert [len(g) for g in mx.groups_of([c, a, b, {**b, "family": "g"}])] == [2, 1, 1]


def rows_of(n, word, other, happened, *, can_cause=False, run="r"):
    out = []
    for i in range(n):
        at = NOW + (i // 4) * D + (i % 4) * 4 * H
        for shown, w in ((True, word(i)), (False, other)):
            out.append({"run_id": f"{run}{i}", "item_key": "juniper_3h", "family": "juniper_message", "with_picture": shown, "word": w,
                        "usual": 0.5, "usual_kind": "quiet", "stated": stated_chance(0.5, w), "orion_can_cause": can_cause, "opened_at": at,
                        "deadline": at + 3 * H, "result": "happened" if happened(i) else "did_not_happen", "weight": 0.0})
    return out


def test_a_picture_that_only_says_more_gets_no_credit_when_the_usual_rate_runs_low():
    drawn = random.Random(7)
    often = [drawn.random() < 0.8 for _ in range(160)]
    low = mx.summarize(rows_of(160, lambda i: "more", "as usual", lambda i: often[i]))
    assert low["usual_rate_by_kind"]["quiet"]["usual_said"] == 0.5 and low["usual_rate_by_kind"]["quiet"]["happened"] > 0.7
    assert low["gain"]["against_usual_rate"]["gain"] > 0.05 and low["gain"]["against_usual_rate"]["p"] < 0.05
    assert low["gain"]["against_always_more"]["gain"] == 0
    knows = mx.summarize(rows_of(160, lambda i: "more" if i % 3 == 0 else "less", "as usual", lambda i: i % 3 == 0))["gain"]
    assert all(knows[f"against_{r}"]["p"] < 0.05 for r in ("no_picture", "usual_rate", "always_more")) and knows["counted"] == 160


def test_the_summary_keeps_apart_what_orion_can_cause_and_shows_a_lopsided_unknown_share():
    got = mx.summarize([{**r, "result": "unknown", "weight": None} for r in rows_of(3, lambda i: "less", "as usual", bool, run="u")]
                       + rows_of(4, lambda i: "more", "as usual", bool, can_cause=True))
    assert (got["placed"], got["open"], got["unknown"]) == (7, 0, 3)
    assert got["unknown_when_less"] == {"settled": 3, "unknown": 3} and got["unknown_when_more"] == {"settled": 4, "unknown": 0}
    assert got["gain"]["counted"] == 0 and got["gain_where_orion_can_cause_it"]["counted"] == 4
    assert mx.summarize([])["gain"]["counted"] == 0


@pytest.mark.parametrize("change, says", [
    ({"expectation_id": "exp_other"}, "id does not come from"),
    ({"stated": 0.9}, "is not 0.900"),
    ({"root_claim_ids": []}, "each claim needs"),
    ({"with_picture": False, "expectation_id": expectation_id("r1", "juniper_3h", False), "claim_ids": ["c1"]}, "names a claim"),
])
def test_a_guess_that_breaks_the_contract_is_refused(change, says):
    with pytest.raises(mx.BadGuess, match=says):
        mx.MindExpectations._check(guess(item(), **change))


def test_a_thing_nobody_can_check_is_refused():
    with pytest.raises(ValueError):
        mx.MindExpectations._check(guess(item("the_weather")))
    with pytest.raises(mx.BadGuess, match="act_id"):
        mx.MindExpectations._check(guess(item("act:promise_kept")))


def test_the_routes_say_503_until_the_tables_are_there():
    from fastapi.testclient import TestClient

    from app import main

    client = TestClient(main.app)  # not entered: the service has not started
    assert client.post("/expectations/menu", json={"at": NOW.isoformat()}).status_code == 503
    assert client.post("/expectations/place", json={"expectations": []}).status_code == 503


def test_the_routes_speak_the_contract(monkeypatch):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from app import main

    class Redis:
        async def get(self, key):
            assert key == "orion:prime:state"
            return '{"concerns": [{"concern_id": "k1", "text": "is the fan loud?"}]}'

    class Fake:
        def menu(self, at, *, picture_words, limit, prime_state):
            assert (at, picture_words, limit, prime_state["concerns"][0]["concern_id"]) == (NOW, "the fan", 8, "k1")
            return [item()]

        def place(self, guesses):
            for g in guesses:
                mx.MindExpectations._check(g)
            return {"stored": len(guesses), "expectation_ids": [g.expectation_id for g in guesses], "refused": {}}

    monkeypatch.setattr(main, "mind_expectations", Fake())
    monkeypatch.setattr(main, "_bus", SimpleNamespace(redis=Redis()))
    client = TestClient(main.app)
    got = client.post("/expectations/menu", json={"at": NOW.isoformat(), "picture_words": "the fan", "limit": 8})
    assert [ExpectationMenuItemV1.model_validate(i) for i in got.json()["items"]] == [item()]
    rows = [g.model_dump(mode="json") for g in pair(item())]
    assert client.post("/expectations/place", json={"expectations": rows}).json()["stored"] == 2
    rows[0]["stated"] = 0.1
    assert client.post("/expectations/place", json={"expectations": rows}).status_code == 422


# ------------------------------------------------------------------------------------------------- Postgres

@postgres
def test_the_menu_is_read_from_what_was_stored_before_now():
    with world() as (m, clock, q):
        alive(q)
        for k in range(1, 31):
            if k % 2:
                q("INSERT INTO chat_message VALUES (%s, 's', NULL, 'user', %s)", f"m{k}", NOW - k * D + H)
            q("INSERT INTO grammar_acts VALUES (%s, 'artifact_produced', 'prime', 'predict', 'prime_concern:old', NULL, %s, %s, %s, %s, 'producer', NULL)",
              f"a{k}", NOW - k * D, NOW - k * D + 12 * H, NOW - k * D + 11 * H, float(k % 2))
        q("INSERT INTO chat_message VALUES ('own', 'orion_journal', NULL, 'user', %s)", NOW - timedelta(minutes=5))
        q("INSERT INTO grammar_acts VALUES ('open', 'artifact_produced', 'prime', 'predict', 'prime_concern:k1', NULL, %s, %s, NULL, NULL, NULL, NULL)",
          NOW - H, NOW + 5 * H)
        q("INSERT INTO curiosity_finding_bet VALUES ('run9', 'the pump slows at night', 0.6, %s, %s, 'placed')", NOW - H, NOW + 9 * H)
        for k in range(2, 28, 5):
            q("WITH e AS (INSERT INTO episode_memory VALUES (gen_random_uuid(), %s, %s) RETURNING memory_id) INSERT INTO episode_memory_referent "
              "SELECT memory_id, n FROM e, unnest(ARRAY['person:zebulon', 'place:garden']) n", NOW - k * D, NOW - k * D)
        state = {"concerns": [{"concern_id": "k1", "text": "is the fan loud?"}]}
        menu = {i.key: i for i in m.menu(NOW, prime_state=state)}
        assert menu["juniper_3h"].usual_kind == "quiet", "a session of Orion's own is not Juniper writing"
        assert "is the fan loud?" in menu["act:artifact_produced"].text and menu["act:artifact_produced"].act_id == "open"
        assert menu["forecast:finding:run9"].usual == 0.6 and "the pump slows" in menu["forecast:finding:run9"].text
        assert {k for k in menu if k.startswith("topic:")} == {"topic:place:garden"}, "Orion does not guess about a named someone"
        assert "act:artifact_produced" not in {i.key for i in m.menu(NOW)}, "no words, no guess about it"
        m.place(pair(menu["juniper_3h"]))
        assert "juniper_3h" not in {i.key for i in m.menu(NOW)}
        clock.at = NOW + 24 * H
        assert "juniper_3h" in {i.key for i in m.menu(clock.at)}


@postgres
def test_she_just_wrote_and_the_stored_row_says_so_with_the_one_hour_forecast_beside_it():
    with world() as (m, clock, q):
        for k in range(1, 29):
            q("INSERT INTO chat_message VALUES (%s, 's', NULL, 'user', %s)", f"m{k}", NOW - k * D)
            if k % 2:
                q("INSERT INTO chat_message VALUES (%s, 's', NULL, 'user', %s)", f"n{k}", NOW - k * D + H)
        q("INSERT INTO chat_message VALUES ('now', 's', NULL, 'user', %s)", NOW - timedelta(minutes=5))
        q("INSERT INTO prediction_reachable_forecast VALUES (%s, 0.25), (%s, 0.75)", NOW - 5 * H, NOW)
        q("INSERT INTO temporal_self_event VALUES ('x', 'prime_thought', %s, %s, NULL)", NOW, NOW)
        it = next(i for i in m.menu(NOW) if i.key == "juniper_3h")
        m.place(pair(it))
        rows = q("SELECT DISTINCT usual_kind, reachable_1h_p FROM mind_expectation")
        assert [(r["usual_kind"], r["reachable_1h_p"]) for r in rows] == [("just_wrote", 0.75)]


@postgres
def test_at_most_three_things_are_placed_each_with_its_comparison_and_never_twice():
    with world() as (m, clock, q):
        things = [item(f"topic:place:room-{i}") for i in range(5)]
        ask = [g for n, i in enumerate(things) for g in pair(i, claim=f"c{n}")]
        ask += pair(item("office_24h"), word="as usual", claim=None) + pair(item("street_24h", hours=-1), claim="c9")
        got = m.place(ask)
        assert got["stored"] == 6 and len(got["expectation_ids"]) == 6 and got["refused"]["over_the_limit"] == 2
        assert got["refused"]["as_usual"] == got["refused"]["too_late"] == 1
        rows = q("SELECT * FROM mind_expectation ORDER BY with_picture")
        assert all(r["claim_ids"] == [] and r["stated"] == pytest.approx(0.5) for r in rows[:3]), "the comparison names no claim"
        assert all(r["root_claim_ids"] and r["stated"] == pytest.approx(2 / 3) and r["why"] == "because" for r in rows[3:])
        again = m.place(ask)
        assert again["stored"] == 0 and sorted(again["expectation_ids"]) == sorted(got["expectation_ids"])
        assert q("SELECT count(*) AS n FROM mind_expectation")[0]["n"] == 6


@postgres
def test_an_open_guess_holds_its_thing_and_its_claim_until_its_deadline():
    with world() as (m, clock, q):
        m.place(pair(item("topic:a"), claim="c1"))
        got = m.place(pair(item("topic:a"), "r2", claim="c2") + pair(item("topic:b"), "r2", claim="c1")
                      + pair(item("topic:c"), "r2", word="as usual", other="less", claim=None))
        assert got["stored"] == 2 and got["refused"] == {"thing_has_an_open_guess": 1, "claim_has_an_open_guess": 1}
        clock.at = NOW + 3 * H
        assert m.place(pair(item("topic:b", hours=6), "r3", claim="c1"))["stored"] == 2
        both = m.place(pair(item("topic:d", hours=6), "r4", claim="c4") + pair(item("topic:e", hours=6), "r4", claim="c4"))
        assert both["stored"] == 2 and both["refused"] == {"claim_has_an_open_guess": 1}, "also inside one run"


@postgres
def test_one_broken_guess_stores_nothing_of_the_request():
    with world() as (m, clock, q):
        with pytest.raises(mx.BadGuess):
            m.place([*pair(item()), guess(item("topic:a"), stated=0.9)])
        assert q("SELECT count(*) AS n FROM mind_expectation")[0]["n"] == 0


@postgres
def test_a_quiet_window_with_the_camera_watching_did_not_happen_and_in_the_dark_it_is_unknown():
    with world() as (m, clock, q):
        alive(q)
        m.place(pair(item("office_24h", hours=24)) + pair(item("street_24h", hours=24), claim="c2"))
        watch(q, "carbon", 24)
        watch(q, "walkway", 2)
        clock.at = NOW + 25 * H
        assert m.settle_due()["counts"] == {"waiting": 4}, "a late row may still come"
        clock.at = NOW + 26 * H
        assert m.settle_due()["counts"] == {"unknown": 2, "waiting": 2}, "a visit to the office is stored hours after it began"
        clock.at = NOW + 30 * H
        assert m.settle_due()["counts"] == {"did_not_happen": 2} and m.settle_due()["due"] == 0
        got = results(q)
        assert got["office_24h"]["weight"] < 0 and got["office_24h"]["surprise_nats"] == pytest.approx(1.0986, abs=1e-3)
        assert got["street_24h"]["unknown_reason"] == "the walkway camera watched 8% of the window"
        assert got["street_24h"]["weight"] is None and got["street_24h"]["surprise_nats"] is None
        assert m.summary["unknown_when_more"] == {"settled": 2, "unknown": 1}


@postgres
def test_a_visit_to_the_office_that_is_stored_when_it_is_over_still_happened():
    """One visit is one event, written after its end: it began inside the window and reached the timeline four hours later."""
    with world() as (m, clock, q):
        alive(q)
        watch(q, "carbon", 24)
        m.place(pair(item("office_24h", hours=24)))
        for hours in (24, 25, 26, 27):
            clock.at = NOW + hours * H
            assert m.settle_due()["counts"] == {"waiting": 2}
        q("INSERT INTO temporal_self_event VALUES ('office_session:1', 'office_session', %s, %s, NULL)", NOW + 23 * H, NOW + 27.5 * H)
        clock.at = NOW + 30 * H
        m.settle_due()
        assert (results(q)["office_24h"]["result"], results(q)["office_24h"]["seen_ref"]) == ("happened", "office_session:1")


@postgres
def test_what_was_seen_settles_it_even_when_the_camera_was_mostly_off():
    with world() as (m, clock, q):
        q("INSERT INTO temporal_self_event VALUES ('street_event:1', 'street_event', %s, %s, NULL)", NOW + H, NOW + 2 * H)
        m.place(pair(item("street_24h", hours=24)))
        clock.at = NOW + 26 * H
        m.settle_due()
        got = results(q)["street_24h"]
        assert (got["result"], got["seen_ref"]) == ("happened", "street_event:1") and got["weight"] == pytest.approx(0.2877, abs=1e-3)


@postgres
def test_nothing_reaching_the_timeline_after_the_window_is_unknown():
    with world() as (m, clock, q):
        alive(q, until=NOW + 24 * H)
        watch(q, "carbon", 24)
        m.place(pair(item("office_24h", hours=24)) + pair(item("step_24h", hours=24, orion_can_cause=True), claim="c2"))
        clock.at = NOW + 31 * H
        m.settle_due()
        assert [r["result"] for r in results(q).values()] == ["unknown", "unknown"]


@postgres
def test_what_happened_before_the_guess_or_after_its_window_does_not_settle_it():
    with world() as (m, clock, q):
        ids = ["00000000-0000-0000-0000-00000000000%d" % n for n in (1, 2, 3)]
        q("INSERT INTO episode_memory VALUES (%s, %s, %s), (%s, %s, %s), (%s, %s, %s)", ids[0], NOW - H, NOW + H,  # stored later, about earlier
          ids[1], NOW + H, NOW + 2 * H, ids[2], NOW + 5 * H, NOW + 6 * H)
        q("INSERT INTO episode_memory_referent VALUES (%s, 'place:old'), (%s, 'place:new'), (%s, 'place:late')", *ids)
        m.place(pair(item("topic:place:old"), claim="c1") + pair(item("topic:place:new"), claim="c2") + pair(item("topic:place:late"), claim="c3"))
        clock.at = NOW + 17 * H
        m.settle_due()
        got = results(q)
        assert {k: r["result"] for k, r in got.items()} == {"topic:place:old": "did_not_happen", "topic:place:new": "happened",
                                                            "topic:place:late": "did_not_happen"}
        assert got["topic:place:new"]["seen_ref"] == f"memory_episode:{ids[1]}"


@postgres
def test_no_memory_of_anything_is_unknown():
    with world() as (m, clock, q):
        m.place(pair(item("topic:place:garden")))
        clock.at = NOW + 17 * H
        m.settle_due()
        assert results(q)["topic:place:garden"]["unknown_reason"].startswith("no memory of anything")


@postgres
def test_juniper_writing_is_named_by_her_turn_and_silence_while_hub_was_down_is_unknown():
    with world() as (m, clock, q):
        q("INSERT INTO chat_message VALUES ('own', 'orion_journal', 'c0', 'user', %s), ('m1', 's', 'corr', 'user', %s)", NOW + H, NOW + 2 * H)
        q("INSERT INTO temporal_self_event VALUES ('chat_turn:x', 'chat_turn', %s, %s, 'corr')", NOW + 2 * H, NOW + 2 * H)
        m.place(pair(item()))
        clock.at = NOW + 8 * H
        m.settle_due()
        assert (results(q)["juniper_3h"]["result"], results(q)["juniper_3h"]["seen_ref"]) == ("happened", "chat_turn:x")
    for down_for, says in ((10 * H, "unknown"), (2 * H, "did_not_happen")):  # Hub went down an hour before the guess
        with world() as (m, clock, q):
            q("INSERT INTO equilibrium_service_transitions VALUES ('hub', %s, 'down', NULL), ('hub', %s, 'ok', %s)", NOW - H, NOW - H + down_for, NOW - H)
            m.place(pair(item()))
            clock.at = NOW + 10 * H
            m.settle_due()
            assert results(q)["juniper_3h"]["result"] == says


@postgres
def test_a_down_that_nobody_closed_does_not_make_every_later_quiet_window_unknown():
    """Equilibrium restarted while Hub was down, so it never wrote that Hub came back."""
    with world() as (m, clock, q):
        q("INSERT INTO equilibrium_service_transitions VALUES ('hub', %s, 'down', NULL)", NOW - 9 * D)
        q("INSERT INTO chat_message VALUES ('m0', 's', NULL, 'user', %s)", NOW - 8 * D)  # she wrote since, so it came back
        m.place(pair(item()))
        clock.at = NOW + 8 * H
        m.settle_due()
        assert results(q)["juniper_3h"]["result"] == "did_not_happen"


@postgres
def test_silence_while_hub_is_still_down_waits_and_is_never_a_no():
    with world() as (m, clock, q):
        q("INSERT INTO equilibrium_service_transitions VALUES ('hub', %s, 'down', NULL)", NOW - H)
        m.place(pair(item()))
        clock.at = NOW + 9 * H
        assert m.settle_due()["counts"] == {"waiting": 2} and results(q) == {}
        q("INSERT INTO equilibrium_service_transitions VALUES ('hub', %s, 'ok', %s)", NOW + 10 * H, NOW - H)
        clock.at = NOW + 11 * H
        m.settle_due()
        assert results(q)["juniper_3h"]["result"] == "unknown"
    with world() as (m, clock, q):
        q("INSERT INTO equilibrium_service_transitions VALUES ('hub', %s, 'down', NULL)", NOW - H)
        m.place(pair(item()))
        clock.at = NOW + 8 * D
        m.settle_due()
        assert "nothing since shows that it came back" in results(q)["juniper_3h"]["unknown_reason"]


@postgres
def test_an_act_is_settled_by_the_ledger_and_a_void_close_is_unknown_not_a_miss():
    with world() as (m, clock, q):
        acts = (("juniper_replied", 1.0, "resolver", None), ("promise_kept", 0.0, "expired", "void:not_due"), ("juniper_answered", None, None, None))
        for signal, value, source, note in acts:
            q("INSERT INTO grammar_acts VALUES (%s, %s, 'x', 'say', NULL, NULL, %s, %s, %s, %s, %s, %s)",
              f"id-{signal}", signal, NOW - H, NOW + H, NOW + H if source else None, value, source, note)
        m.place([g for n, (signal, *_) in enumerate(acts) for g in
                 pair(item(f"act:{signal}", hours=1, act_id=f"id-{signal}", orion_can_cause=signal == "promise_kept", kind="act_kind"), claim=f"c{n}")])
        clock.at = NOW + 4 * H
        assert m.settle_due()["counts"] == {"happened": 2, "unknown": 2, "waiting": 2}
        got = results(q)
        assert (got["act:juniper_replied"]["result"], got["act:juniper_replied"]["seen_ref"]) == ("happened", "act:id-juniper_replied")
        assert got["act:promise_kept"]["result"] == "unknown" and "void:not_due" in got["act:promise_kept"]["unknown_reason"]
        clock.at = NOW + 8 * D
        m.settle_due()
        assert results(q)["act:juniper_answered"]["unknown_reason"] == "nobody closed the act"


@postgres
def test_a_forecast_is_settled_by_its_own_grader():
    with world() as (m, clock, q):
        q("INSERT INTO prediction_turn_self_bet VALUES ('curiosity.finding:run9', 'curiosity.finding', 'happened', NULL)")
        q("INSERT INTO prediction_turn_self_bet VALUES ('curiosity.finding:run8', 'curiosity.finding', 'not_happened', NULL)")
        m.place(pair(item("forecast:finding:run9", kind="forecast")) + pair(item("forecast:finding:run8", kind="forecast"), claim="c2")
                + pair(item("forecast:finding:gone", kind="forecast"), claim="c3"))
        clock.at = NOW + 6 * H
        m.settle_due()
        assert {k: r["result"] for k, r in results(q).items()} == {"forecast:finding:run9": "happened", "forecast:finding:run8": "did_not_happen"}


@postgres
def test_one_thing_that_cannot_be_read_waits_and_does_not_hold_up_the_others():
    with world() as (m, clock, q):
        q("INSERT INTO chat_message VALUES ('m1', 's', NULL, 'user', %s)", NOW + H)
        m.place(pair(item("topic:place:garden"), claim="c1") + pair(item(), claim="c2"))
        q("ALTER TABLE episode_memory RENAME TO episode_memory_away")
        clock.at = NOW + 20 * H
        done = m.settle_due()
        assert done["counts"] == {"happened": 2, "waiting": 2} and "episode_memory" in done["error"]
        clock.at = NOW + 8 * D
        m.settle_due()
        assert "could not be read" in results(q)["topic:place:garden"]["unknown_reason"]


@postgres
def test_a_missing_table_is_named():
    with world() as (m, clock, q):
        m.store.check_schema(mx.TABLES)
        q("DROP TABLE mind_expectation_result")
        with pytest.raises(Exception, match="mind_expectation_result"):
            m.store.check_schema(mx.TABLES)


@postgres
def test_only_a_message_that_may_be_hers_counts_as_juniper():
    with world() as (minds, _clock, q):
        for i, corr in enumerate(["none", "juniper", "unknown", "not answered yet"]):
            q("INSERT INTO chat_message VALUES (%s, 's', %s, 'user', %s)", corr, corr, NOW - (4 - i) * H)
        q("INSERT INTO chat_history_log VALUES ('none', NULL), ('juniper', 'juniper'), ('unknown', 'unknown')")
        assert minds.store.juniper_messages(NOW - D, NOW) == [NOW - 4 * H, NOW - 3 * H, NOW - H]
        with minds.store.pool.connection() as conn:   # the menu's base rate counts the messages that can settle the guess
            past = read_past(lambda sql, params: conn.execute(sql, params).fetchall(), {}, since=NOW - D)
        assert past.messages == [NOW - 4 * H, NOW - 3 * H, NOW - H]
