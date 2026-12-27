"""Each arrow's proof (PROOFS in orion/integration/mind_map.py) through its REAL SQL: per arrow, rows that show the crossing, rows
that do not, rows with a broken payload, and rows from before the evidence was stored. Every other test injects the counts.

Runs only when ``ORION_TEST_PG_URI`` points at a throwaway database. It works in a schema of its own and drops it.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path

import pytest

from orion.integration import mind_map as mm

PG = os.getenv("ORION_TEST_PG_URI", "")
REPO = Path(__file__).resolve().parents[3]

TABLES = {
    "temporal_self_event": "event_id text, source_kind text, source_ref text, correlation_id text, occurred_at timestamptz, payload_json jsonb",
    "temporal_self_arc": "began_at timestamptz, arc_json jsonb",
    "grammar_acts": "act_id text, parent_act_id text, actor text, object_ref text, correlation_id text, opened_at timestamptz",
    "chat_history_log": "correlation_id text",
    "bus_tract": "correlation_id text, segment_started_at timestamptz",
    "attention_salience_trace": "trace_id text, correlation_id text, loop_id text, created_at timestamptz",
    "substrate_attention_schema": "correlation_id text, attended_id text, created_at timestamptz",
    "experience_use": "event_id text, citing_organ text, cited_at timestamptz",
    "mind_expectation": "act_id text, claim_ids text[], placed_at timestamptz",
    "understanding_miss_answer": "answer text, answered_at timestamptz",
    "harness_turn_trace": "correlation_id text",
    "orion_pursuit": "opened_turn_id text, opened_at timestamptz",
    "orion_pursuit_moment": "moment_id text, verdict text, said_by text, self_started boolean, at timestamptz",
    "orion_pursuit_step": "kind text, act_id text, at timestamptz",
    "orion_pursuit_turn": "run_id text, began_at timestamptz",
}


def _sky(kind, days, payload=None, **more):
    return ("temporal_self_event", {"event_id": uuid.uuid4().hex, "source_kind": kind, "occurred_at": days, "payload_json": payload, **more})


def _act(days, **more):
    return ("grammar_acts", {"act_id": uuid.uuid4().hex, "actor": "x", "opened_at": days, **more})


# proof -> (rows, n, total, how many days ago the evidence began or None). A number in a time column is "days ago"; 40 is outside the window.
CASES = {
    "cabinet_heat_in_arousal": ([_sky("arousal_transition", 1, {"reading": {"cabinet_temp_c": 31}}), _sky("arousal_transition", 2, {"reading": "cabinet_temp_c"}),
                                 _sky("arousal_transition", 3, None), _sky("arousal_transition", 40, {"reading": {"cabinet_temp_c": 31}}),
                                 _sky("other", 1, {"reading": {"cabinet_temp_c": 31}})], 1, 3, None),
    "body_state_in_feeling": ([_sky("feeling_transition", 1, {"evidence_refs": ["temporal_self_event:arousal_transition:a"]}),
                               _sky("feeling_transition", 2, {"evidence_refs": ["temporal_self_event:chat_turn:a"]}),
                               _sky("feeling_transition", 3, {"evidence_refs": "temporal_self_event:arousal_transition:a"})], 1, 3, None),
    "need_woke_prime": ([_sky("prime_thought", 1, {"wake_reason": "need:rest"}), _sky("prime_thought", 2, {"wake_reason": "clock", "wake_also": [{"reason": "need:rest"}]}),
                         _sky("prime_thought", 3, {"wake_reason": "clock", "wake_also": "need:rest"}), _sky("prime_thought", 4, {"wake_reason": "clock"}),
                         _sky("prime_thought", 2.5, {}), _sky("prime_thought", 9, {"text": "wake_reason need:rest"}), _sky("prime_thought", 10, None)], 2, 5, 4),
    "act_with_prime_parent": ([_act(3, act_id="p", actor="prime"), _act(3, act_id="q", actor="hub"), _act(1, parent_act_id="p"), _act(1, parent_act_id="q"),
                               _act(1, parent_act_id="gone"), _act(40, parent_act_id="p")], 1, 4, None),
    "outcome_names_act": ([_act(9, act_id="a"), _sky("action_outcome", 4, {"act_id": "a"}), _sky("action_outcome", 1, {"act_id": "a"}), _sky("action_outcome", 2, {"act_id": "gone"}),
                           _sky("action_outcome", 3, None), _sky("action_outcome", 9, {})], 2, 4, 4),
    "reply_is_act": ([("chat_history_log", {"correlation_id": "c"}), _act(1, actor="hub.chat_reply", correlation_id="c"), _act(1, actor="hub.chat_reply", correlation_id="d"),
                      _act(1, actor="hub.chat_reply"), _act(1, actor="other", correlation_id="c")], 1, 3, None),
    "raised_thought_was_picked": ([("attention_salience_trace", {"trace_id": "t1", "correlation_id": "c", "loop_id": "l1", "created_at": 1}),
                                   ("attention_salience_trace", {"trace_id": "t2", "correlation_id": "c", "loop_id": "l2", "created_at": 1}),
                                   ("substrate_attention_schema", {"correlation_id": "c", "attended_id": "l1", "created_at": 1}),
                                   _sky("attention_loop_raised", 1, source_ref="t1"), _sky("attention_loop_raised", 1, source_ref="t2")], 1, 2, None),
    "turn_row_has_path": ([("bus_tract", {"correlation_id": "old", "segment_started_at": 5}), ("bus_tract", {"correlation_id": "c", "segment_started_at": 1}),
                           _sky("chat_turn", 1, correlation_id="c"), _sky("chat_turn", 2, correlation_id="d"), _sky("chat_turn", 3), _sky("chat_turn", 9, correlation_id="e")], 1, 3, 5),
    "arc_names_now_row": ([_sky("chat_turn", 1, event_id="e1"), ("temporal_self_arc", {"began_at": 1, "arc_json": {"evidence_refs": ["gone", "e1"]}}),
                           ("temporal_self_arc", {"began_at": 1, "arc_json": {"evidence_refs": ["gone"]}}), ("temporal_self_arc", {"began_at": 1, "arc_json": {"evidence_refs": {"a": "e1"}}})], 1, 3, None),
    "guess_about_act": ([("mind_expectation", {"act_id": "a", "claim_ids": [], "placed_at": 1}), ("mind_expectation", {"claim_ids": ["c"], "placed_at": 1})], 1, 2, None),
    "claim_became_guess": ([("mind_expectation", {"act_id": "a", "claim_ids": [], "placed_at": 1}), ("mind_expectation", {"act_id": "a", "claim_ids": None, "placed_at": 1}),
                            ("mind_expectation", {"claim_ids": ["c"], "placed_at": 1})], 1, 3, None),
    # Orion may say that the miss was bad luck or that the link was wrong. The claim then stays, so the picture was not corrected.
    "miss_was_answered": ([("understanding_miss_answer", {"answer": a, "answered_at": 1}) for a in ("changed", "dropped", "bad_luck", "wrong_link", "disputed", "not_answered")], 2, 6, None),
    "pursuit_opened_in_stored_turn": ([("harness_turn_trace", {"correlation_id": "t1"}), ("orion_pursuit", {"opened_turn_id": "t1", "opened_at": 1}),
                                       ("orion_pursuit", {"opened_turn_id": "gone", "opened_at": 1}), ("orion_pursuit", {"opened_turn_id": "t1", "opened_at": 40})], 1, 2, None),
    # A turn's end that nobody started by itself is not sent to the now, so it is not counted as missing there.
    "pursuit_moment_reached_now": ([*(("orion_pursuit_moment", {"moment_id": m, "verdict": v, "self_started": s, "at": 1})
                                      for m, v, s in (("m1", "opened", False), ("m2", "paused", False), ("m3", "turn_ended", False), ("m4", "turn_ended", True))),
                                    _sky("pursuit_moment", 1, source_ref="m1"), _sky("pursuit_moment", 1, source_ref="m4"), _sky("other", 1, source_ref="m2")], 2, 3, None),
    # A turn that never got its seat did not begin, so it is not counted as missing an act.
    "pursuit_turn_is_act": ([_act(1, actor="durable.pursuit", object_ref="durable_run:r1"), _act(1, actor="durable.curiosity", object_ref="durable_run:r2"),
                             *(("orion_pursuit_turn", {"run_id": r, "began_at": b}) for r, b in (("r1", 1), ("r2", 1), ("r3", None), ("r1", 40)))], 1, 2, None),
    "pursuit_step_names_act": ([_act(1, act_id="a"), *(("orion_pursuit_step", {"kind": k, "act_id": a, "at": 1}) for k, a in (("try", "a"), ("try", None), ("try", "gone"), ("think", "a"))),
                                ("orion_pursuit_step", {"kind": "try", "act_id": "a", "at": 40})], 1, 3, None),
    "pursuit_stopped_by_prime": ([("orion_pursuit_moment", {"moment_id": m, "verdict": v, "said_by": b, "at": d})
                                  for m, v, b, d in (("m1", "stopped", "prime", 1), ("m2", "stopped", "juniper", 1), ("m3", "finished", "prime", 1), ("m4", "stopped", "prime", 40))], 1, 2, None),
    "place_row_cited_by_organ": ([_sky("presence_transition", 1, event_id="e1"), _sky("chat_turn", 1, event_id="e2"),
                                  *(("experience_use", {"event_id": e, "citing_organ": o, "cited_at": 1}) for e, o in (("e1", "curiosity"), ("e1", "stranger"), ("e2", "curiosity")))], 1, 2, None),
}


def test_every_proof_has_a_case_and_every_column_is_declared_in_the_repo():
    assert set(CASES) == set(mm.PROOFS)
    for table, cols in TABLES.items():
        for col in (c.split()[0] for c in re.split(r",\s*", cols)):
            assert mm.declares_column(REPO, table, col), f"{table}.{col}"


@pytest.fixture()
def db():
    if not PG:
        pytest.skip("ORION_TEST_PG_URI not set (throwaway Postgres only)")
    from sqlalchemy import create_engine, text

    engine, schema = create_engine(PG), "mind_proofs_" + uuid.uuid4().hex[:8]
    with engine.connect() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
        conn.execute(text(f"SET search_path TO {schema}"))
        for table, cols in TABLES.items():
            conn.execute(text(f"CREATE TABLE {table} ({cols})"))
        yield conn
        conn.rollback()  # the schema was never committed
    engine.dispose()


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_proof_counts_what_it_says(db, name):
    from sqlalchemy import text

    rows, n, total, began = CASES[name]
    empty = _run(db, name)
    assert (empty["n"], empty["total"], empty["last"]) == (0, 0, None)
    for table, row in rows:
        types = dict(c.split() for c in re.split(r",\s*", TABLES[table]))
        slot = {"timestamptz": "now() - CAST(:{0} AS float8) * interval '1 day'", "jsonb": "CAST(:{0} AS jsonb)", "text[]": "CAST(:{0} AS text[])"}
        db.execute(text(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join(slot.get(types[k], ':{0}').format(k) for k in row)})"),
                   {k: json.dumps(v) if types[k] == "jsonb" and v is not None else v for k, v in row.items()})
    got = _run(db, name)
    assert (got["n"], got["total"]) == (n, total)
    assert got["last"] is not None
    ago = None if got.get("since") is None else (db.execute(text("SELECT now()")).scalar() - got["since"]).total_seconds() / 86400
    assert ago == (None if began is None else pytest.approx(began, abs=0.01))


def _run(db, name):
    from sqlalchemy import text

    sql = mm.PROOFS[name][2]
    params = {"days": 28, "kinds": ["presence_transition"], "organs": ["curiosity"]}
    return dict(db.execute(text(sql), {k: v for k, v in params.items() if f":{k}" in sql}).mappings().one())
