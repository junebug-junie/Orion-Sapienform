"""GET /temporal-self/hunger (integration design Part B, Prime hunger) and the now's ``include`` pins."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone

import pytest

T = datetime(2026, 11, 16, 6, 0, tzinfo=timezone.utc)


class FakeStore:
    def __init__(self):
        self.calls: list[dict] = []
        self.shown: dict[str, dict] = {}

    async def hunger_inputs(self, **kw):
        self.calls.append(kw)
        surprises = [
            {"event_id": "mystery:b", "source_kind": "not_a_registered_kind", "occurred_at": T, "label": None,
             "verdict": None, "payload_json": {}, "surprise_nats": 9.0},
            *[{"event_id": f"action_outcome:{i}", "source_kind": "action_outcome", "occurred_at": T, "label": None,
               "verdict": None, "payload_json": {"dispatch_kind": "act:make", "surprise_kind": "surprisal"},
               "surprise_nats": 4.6 - 0.01 * i} for i in range(12)],
            {"event_id": "prediction_surprise:a", "source_kind": "prediction_surprise", "occurred_at": T,
             "label": "cabinet forecast crossed", "verdict": None, "payload_json": {}, "surprise_nats": 2.4},
        ]
        msgs = [{"id": f"c{i}", "at": T - timedelta(hours=24 - i), "prompt": f"  hello\n{i}  "} for i in range(3)]
        return surprises, {"not_surprisal": 7, "own_thought": 2}, msgs, "chat_turn:c2"

    async def last_shown(self, organ):
        return None

    async def candidates(self, *, since, as_of, own_kinds, per_kind):
        return [{"event_id": "reading_turn:r", "source_kind": "reading_turn", "occurred_at": T, "label": "read",
                 "verdict": None, "related_refs": [], "payload": {}, "salience": 0.5, "surprise_nats": None}], 1

    async def by_id(self, event_ids, *, own_kinds):
        rows = {"chat_turn:c2": {"event_id": "chat_turn:c2", "source_kind": "chat_turn", "occurred_at": T,
                                 "label": None, "verdict": None, "related_refs": [], "payload": {"speaker": "juniper"},
                                 "salience": None, "surprise_nats": None},
                "prime_thought:own": {"event_id": "prime_thought:own", "source_kind": "prime_thought",
                                      "occurred_at": T, "label": None, "verdict": None, "related_refs": [],
                                      "payload": {}, "salience": None, "surprise_nats": None}}
        return [rows[i] for i in event_ids if i in rows and rows[i]["source_kind"] not in own_kinds]

    async def insert_shown(self, **row):
        self.shown[row["shown_id"]] = row


@pytest.fixture
def routes(monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    from fastapi.testclient import TestClient

    import app.temporal_self_store as store_mod
    from app import main

    monkeypatch.setattr(main, "_checkpointer_cm", object())
    db = FakeStore()
    monkeypatch.setattr(store_mod, "ExperienceStore", lambda _pool: db)
    return main, TestClient(main.app), db


def test_hunger_inputs_are_a_registered_contract_and_read_only(routes):
    from orion.schemas.registry import resolve
    from orion.schemas.temporal_self import TemporalHungerInputsV1

    main, client, db = routes
    r = client.get("/temporal-self/hunger", params={"organ": "prime"})
    assert r.status_code == 200
    body = TemporalHungerInputsV1.model_validate(r.json())
    assert resolve("TemporalHungerInputsV1") is TemporalHungerInputsV1
    # An unregistered kind is never passed on; the organ comes from the registry. The cap (10) is filled two-pass:
    # the forecast kind's one row gets a place although 12 act rows are larger, and the acts fill the rest by s.
    assert len(body.surprises) == 10
    # Patch B removes B0's one-release bridge fields (deploy durable-runs first: a B mind rejects them).
    assert all("source_p90" not in s and "source_n" not in s for s in r.json()["surprises"])
    assert "mystery:b" not in {s.event_id for s in body.surprises}
    assert [(s.event_id, s.organ) for s in body.surprises if s.source_kind == "prediction_surprise"] == [
        ("prediction_surprise:a", "prediction")]
    assert [s.event_id for s in body.surprises if s.source_kind == "action_outcome"] == [
        f"action_outcome:{i}" for i in range(9)]
    assert body.juniper.last_event_id == "chat_turn:c2" and body.juniper.last_chat_id == "c2"
    assert body.juniper.last_prompt == "hello 2" and len(body.juniper.message_times) == 3
    # The reader's own kinds are excluded, the windows are 24 h (surprise) and 30 days (Juniper), and nothing was shown.
    kw = db.calls[0]
    assert "prime_thought" in kw["own_kinds"]
    # B0: one bar, ln 10, and only outcome-surprisal kinds by construction (the rest qualify by payload).
    assert kw["bar"] == pytest.approx(math.log(10)) and set(kw["outcome_kinds"]) == {"prediction_surprise", "expectation_result"}
    assert kw["as_of"] - kw["lo"] == timedelta(hours=24) and kw["as_of"] - kw["juniper_lo"] == timedelta(days=30)
    assert db.shown == {}


def test_every_act_source_reads_surprise_kind_as_null_without_the_column():
    """The SQL half of the degrade (real Postgres: test_prime_hunger_sql_postgres.py). Every query that selects
    surprise_kind names its table, and without the column it selects NULL in the same place."""
    from app.temporal_self_sources import QUERIES, without_surprise_kind

    tagged = {q.kind: q.surprise_kind_from for q in QUERIES if q.surprise_kind_from}
    assert tagged == {"action_outcome": "substrate_action_outcomes", "reading_turn": "grammar_acts",
                      "prime_thought": "grammar_acts", "intention_close": "grammar_acts",
                      "replica_thought": "grammar_acts"}
    for q in QUERIES:
        if q.kind == "expectation_result":  # it only asks if an act told the same surprise, through to_jsonb: no column, no answer, no error
            assert re.findall(r"\S*surprise_kind\S*", q.sql) == ["'surprise_kind'"] and "to_jsonb(a) ->> 'surprise_kind'" in q.sql
            continue
        assert ("surprise_kind" in q.sql) == (q.surprise_kind_from is not None), q.kind
        if q.surprise_kind_from:
            sql = without_surprise_kind(q.sql)
            assert sql.count("NULL::text AS surprise_kind") == q.sql.count("surprise_kind")
            assert "a.surprise_kind" not in sql


def test_project_step_reads_workdir_as_null_when_the_column_is_missing():
    """v3 adds workdir. A step table without that column must not fail the chronicle window."""
    from app.temporal_self_sources import QUERIES, without_optional_column

    q = next(item for item in QUERIES if item.kind == "project_step")
    assert q.optional_column == ("orion_project_step", "workdir")
    assert "s.workdir" in q.sql
    sql = without_optional_column(q.sql, "workdir")
    assert "s.workdir" not in sql
    assert "NULL::text AS workdir" in sql
    assert "s.closed_at" in sql and "s.project_id" in sql


def test_hunger_refuses_an_unknown_organ_and_obeys_the_now_flag(routes, monkeypatch):
    main, client, _ = routes
    assert client.get("/temporal-self/hunger", params={"organ": "nobody"}).status_code == 422
    monkeypatch.setattr(main._settings, "temporal_self_now_enabled", False)
    assert client.get("/temporal-self/hunger", params={"organ": "prime"}).status_code == 404


def test_now_pins_included_rows_first_and_stores_them_as_shown(routes):
    main, client, db = routes
    r = client.get("/temporal-self/now", params={"organ": "prime", "since": "2026-11-16T00:00:00+00:00",
                                                 "include": "chat_turn:c2,prime_thought:own,unknown:z"}).json()
    ids = [i["event_id"] for i in r["items"]]
    assert ids == ["chat_turn:c2", "reading_turn:r"]  # pinned first; own organ and unknown ids dropped
    assert db.shown[r["shown_id"]]["event_ids"] == ids  # so a cite of the pinned row is valid


def test_a_failed_citing_read_keeps_the_hold_and_the_rest_of_the_hunger_read(routes, monkeypatch, caplog):
    """Orion's review of PR #5979, question 2: with the act-consequence switch on, a permission error on the citing
    tables must not take Prime's whole hunger read down."""
    import logging

    import orion.act_consequence as ac

    main, client, db = routes
    monkeypatch.setattr(ac, "ACT_CONSEQUENCE_READERS_LIVE", True)
    plain = db.hunger_inputs

    async def with_an_output_used_act(**kw):
        rows, skipped, msgs, last = await plain(**kw)
        held = {"event_id": "action_outcome:used", "source_kind": "action_outcome", "occurred_at": T, "label": None,
                "verdict": "claim_upheld=true", "surprise_nats": 8.0,
                "payload_json": {"dispatch_kind": "act:make", "signal_id": "output_used", "target_id": "thought.painting"}}
        return [held, *rows], skipped, msgs, last

    async def refused(*, as_of):
        raise PermissionError("permission denied for table act_downstream_use")

    async def cited(*, as_of):
        return [{"actor": "thought.painting", "citing_organ": o, "path": "experience", "n": n}
                for o, n in (("chat", 6), ("metacognition", 5), ("dream", 2))], []

    monkeypatch.setattr(db, "hunger_inputs", with_an_output_used_act)
    caplog.set_level(logging.INFO)

    monkeypatch.setattr(db, "act_citing_and_drops", refused, raising=False)
    r = client.get("/temporal-self/hunger", params={"organ": "prime"})
    assert r.status_code == 200
    ids = [s["event_id"] for s in r.json()["surprises"]]
    assert "action_outcome:used" not in ids and "prediction_surprise:a" in ids
    assert "use_drops" not in r.json()
    assert "temporal_self_hunger_citing_gate_unread" in caplog.text and "permission denied" in caplog.text

    # A failure after the counts were read holds too.
    import orion.grammar.output_used_families as fam

    def bad_file():
        raise ValueError("bad yaml")

    monkeypatch.setattr(db, "act_citing_and_drops", cited)
    with monkeypatch.context() as m:
        m.setattr(fam, "load_output_used_actors", bad_file)
        held = client.get("/temporal-self/hunger", params={"organ": "prime"}).json()
    assert "action_outcome:used" not in [s["event_id"] for s in held["surprises"]]

    ids = [s["event_id"] for s in client.get("/temporal-self/hunger", params={"organ": "prime"}).json()["surprises"]]
    assert "action_outcome:used" in ids
    assert "thought.painting=open(organs=3/3" in caplog.text
    assert "dream.cycle=held(organs=0/3" in caplog.text


def test_hunger_route_emits_typed_use_drops(routes, monkeypatch):
    """A renamed drop key must fail the hunger contract, not become 'no drop needs', and the body feeds compute_needs."""
    from datetime import datetime, timedelta, timezone

    import orion.act_consequence as ac
    from orion.prime import hunger as hg
    from orion.prime.state import PrimeStateV1
    from orion.schemas.temporal_self import TemporalHungerInputsV1

    main, client, db = routes
    monkeypatch.setattr(ac, "ACT_CONSEQUENCE_READERS_LIVE", True)
    closed = datetime.now(timezone.utc) - timedelta(days=1)

    async def cited(*, as_of):
        citing = [{"actor": "thought.painting", "citing_organ": o, "path": "experience", "n": n}
                  for o, n in (("chat", 6), ("metacognition", 5), ("dream", 2))]
        closes = []
        for i in range(40):
            week = closed - timedelta(days=8 if i < 20 else 0)
            used = i < 8 or (20 <= i < 22)
            closes.append({"actor": "thought.painting", "act_id": f"a{i}", "closed_at": week,
                           "outcome_value": 1.0 if used else 0.0, "outcome_note": "used" if used else "unused",
                           "citing_organ": "chat" if used else None})
        return citing, closes

    monkeypatch.setattr(db, "act_citing_and_drops", cited, raising=False)
    raw = client.get("/temporal-self/hunger", params={"organ": "prime"}).json()
    body = TemporalHungerInputsV1.model_validate(raw)
    assert body.use_drops
    assert body.use_drops[0].actor == "thought.painting"
    assert body.use_drops[0].this_week.n >= 1
    assert "chat" in body.use_drops[0].citing
    needs = hg.compute_needs(PrimeStateV1(), body.as_of, raw, readers_live=True)
    assert any(n.ref == "use_drop:thought.painting" and "chat" in n.content for n in needs)
