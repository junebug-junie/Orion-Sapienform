"""Eval: the read-only cite replay (evals/reverie_question_cite_replay.py) re-cites stored rows the way code does now.

Fixture rows shaped like live ones (12-01): a far-memory question whose seed memory has a ``memory_episode`` row and
a dream day naming it, a lost bet whose faculty changed status, a none_reason, and a question with nothing matched.

Run: pytest services/orion-thought/evals -q
"""
from __future__ import annotations

import importlib
from datetime import datetime, timedelta, timezone

AT = datetime(2026, 12, 1, 4, 0, tzinfo=timezone.utc)
MEM = "episode_memory:d7bfe389-d6ed-587f-a8fe-fd6319e8607b"
OLD = "episode_memory:1d59f832-84c7-5558-a6c8-45f27e732fb5"
BET = "self_bet_bin:turn.self.fetches_outside:0.8-0.9"
ORGAN_OF = {"memory_episode": "memory", "dream_day": "dream", "faculty_status_changed": "self_monitor",
            "gpu_wait": "body"}


def replay():
    return importlib.import_module("reverie_question_cite_replay")


def _row(qid, kind, seed_refs, refs, question="a question?", cites=()):
    return {"question_id": qid, "seed_kind": kind, "seed_refs": seed_refs, "refs": refs, "question": question,
            "cites": list(cites)}


def _ev(eid, kind, *, source_ref="", subject_ref="", related=(), mins=10):
    return {"event_id": eid, "source_kind": kind, "occurred_at": AT - timedelta(minutes=mins),
            "source_ref": source_ref, "correlation_id": "", "subject_ref": subject_ref, "related_refs": list(related)}


def test_replay_cites_grounded_rows_only():
    r = replay()
    mem_ep = _ev("memory_episode:d7bfe389-d6ed-587f-a8fe-fd6319e8607b", "memory_episode",
                 source_ref="d7bfe389-d6ed-587f-a8fe-fd6319e8607b")
    dream = _ev("dream_day:2026-11-30", "dream_day", related=[MEM, "durable_run:x"], mins=60)
    fac = _ev("faculty_status_changed:turn.self.fetches_outside:t", "faculty_status_changed",
              subject_ref="faculty:turn.self.fetches_outside")
    other = _ev("gpu_wait:1", "gpu_wait", source_ref="nothing-held-here")
    results = [
        r.replay_row(_row("q1", "far_memory", [MEM, OLD], [MEM]), [mem_ep, dream, other], ORGAN_OF),
        r.replay_row(_row("q2", "lost_bet", [BET], [BET]), [fac], ORGAN_OF),
        r.replay_row(_row("q3", "far_memory", [MEM, OLD], [], question=None), [mem_ep], ORGAN_OF),
        r.replay_row(_row("q4", "far_memory", [MEM, OLD], [OLD]), [mem_ep], ORGAN_OF),
        r.replay_row({**_row("q5", "far_memory", [MEM, OLD], [MEM]), "refused_reason": "machinery_words"},
                     [mem_ep], ORGAN_OF),
    ]
    got = {x.question_id: x.would_cite for x in results}
    # q2: a lost bet's faculty is not held (#4090 review), so its status change is not cited.
    assert got == {"q1": [mem_ep["event_id"], dream["event_id"]], "q2": [], "q3": [], "q4": [], "q5": []}
    s = r.summarize(results)
    print(f"replay fixture cited_before={s['cited_before']} cited_after={s['cited_after']} reads={s['reads']}")
    assert s["cited_after"] == 1 and s["cited_before"] == 0


def _server_held_sql() -> str:
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parents[2] / "orion-durable-runs/app/temporal_self_store.py").read_text()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "NOW_HELD_SQL" for t in node.targets):
            return node.value.value
    raise AssertionError("NOW_HELD_SQL not found in orion-durable-runs temporal_self_store.py")


def _where(sql: str) -> str:
    """The WHERE clause, binds normalized (psycopg %(x)s / ::text[] -> sqlalchemy :x / CAST), whitespace collapsed."""
    import re

    body = sql.split("WHERE", 1)[1].split("ORDER BY", 1)[0]
    body = re.sub(r"%\((\w+)\)s::text\[\]", r"CAST(:\1 AS text[])", body)
    body = re.sub(r"%\((\w+)\)s", r":\1", body)
    return " ".join(body.split())


def test_the_replay_matches_rows_exactly_as_the_server_does():
    """#4090 review: the replay's HELD_SQL is a copy of the server's NOW_HELD_SQL; pin the WHERE clause."""
    assert _where(replay().HELD_SQL) == _where(_server_held_sql())


def test_dropped_rows_are_counted_when_a_held_seat_fills_a_full_read():
    r = replay()
    mem_ep = _ev("memory_episode:new", "memory_episode", related=[MEM])
    shown = [f"x{i}" for i in range(12)]
    row = {**_row("q1", "far_memory", [MEM, OLD], [MEM]), "event_ids": shown,
           "shown_kinds": ["gpu_wait"] * 11 + ["attention_row"]}
    out = r.replay_row(row, [mem_ep], ORGAN_OF)
    assert out.dropped_kinds == ["attention_row"]
    not_full = r.replay_row({**row, "event_ids": shown[:8], "shown_kinds": ["gpu_wait"] * 8}, [mem_ep], ORGAN_OF)
    assert not_full.dropped_kinds == []
    already = r.replay_row({**row, "event_ids": shown[:11] + ["memory_episode:new"]}, [mem_ep], ORGAN_OF)
    assert already.dropped_kinds == []


def test_seed_cite_mark_matches_the_output_used_guard():
    """A code-written reverie cite must never grade an output_used act (orion/grammar/output_used.py)."""
    from orion.grammar.output_used import DUE_OUTPUT_USED_SQL

    mark = importlib.import_module("app.reverie").SEED_CITE_MARK
    assert f"position('{mark}' IN COALESCE(eu.citing_ref, '')) = 0" in str(DUE_OUTPUT_USED_SQL)


def test_live_summary_is_counts_per_seed_kind_never_a_rate():
    r = replay()
    rows = [
        {"seed_kind": "far_memory", "accepted": True, "seed_cites": 1, "model_cites": 0, "none_given": False,
         "refs_named": 2, "seed_refs": 2, "refused_reason": None},
        {"seed_kind": "far_memory", "accepted": True, "seed_cites": 0, "model_cites": 1, "none_given": False,
         "refs_named": 1, "seed_refs": 2, "refused_reason": None},
        {"seed_kind": "far_memory", "accepted": False, "seed_cites": 0, "model_cites": 0, "none_given": False,
         "refs_named": 0, "seed_refs": 2, "refused_reason": "too_long"},
        {"seed_kind": "absence", "accepted": False, "seed_cites": 0, "model_cites": 0, "none_given": True,
         "refs_named": 0, "seed_refs": 1, "refused_reason": None},
    ]
    s = r.live_summary(rows)
    assert s["far_memory"] == {"n": 3, "accepted": 2, "accepted_with_seed_cite": 1, "accepted_with_model_cite": 1,
                               "none_reason": 0, "named_every_seed_ref": 1, "refused:too_long": 1}
    assert s["absence"]["n"] == 1 and s["absence"]["none_reason"] == 1


def test_held_seats_respect_the_caps():
    r = replay()
    from orion.temporal_self.now import held_lookup

    lookup = held_lookup([MEM])
    rows = [_ev(f"memory_episode:{i}", "memory_episode", related=[MEM], mins=i) for i in range(5)]
    seats = r.held_seats(rows, lookup, ORGAN_OF, max_held=3, max_per_organ=2)
    assert [s["event_id"] for s in seats] == ["memory_episode:0", "memory_episode:1"]
