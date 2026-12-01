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
    assert got == {"q1": [mem_ep["event_id"], dream["event_id"]], "q2": [fac["event_id"]], "q3": [], "q4": [],
                   "q5": []}
    s = r.summarize(results)
    print(f"replay fixture cited_before={s['cited_before']} cited_after={s['cited_after']} reads={s['reads']}")
    assert s["cited_after"] == 2 and s["cited_before"] == 0


def test_held_seats_respect_the_caps():
    r = replay()
    from orion.temporal_self.now import held_lookup

    lookup = held_lookup([MEM])
    rows = [_ev(f"memory_episode:{i}", "memory_episode", related=[MEM], mins=i) for i in range(5)]
    seats = r.held_seats(rows, lookup, ORGAN_OF, max_held=3, max_per_organ=2)
    assert [s["event_id"] for s in seats] == ["memory_episode:0", "memory_episode:1"]
