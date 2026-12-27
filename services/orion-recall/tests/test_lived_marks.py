"""Living memory: recall records the order with marks beside today's, and serves today's until told otherwise."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app import lived_memory as lm
from app.lived_marks import near_with
from orion.living_memory import fold
from orion.living_memory.fold import Touched
from orion.memory.lived_memory import LivedRecord

NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)


def rec(rid: str, days: float) -> LivedRecord:
    return LivedRecord(kind="episode_memory", record_id=rid, purpose="fact", text=rid, importance=0.5,
                       occurred_at=NOW - timedelta(days=days))


def reader(touched, *, steer: bool = False) -> lm.LivedMemoryRecall:
    r = lm.LivedMemoryRecall.__new__(lm.LivedMemoryRecall)
    r.cfg = lm.LivedMemoryConfig(search=None, rerank_url="", min_fit=0.004, max_lines=2, timeout_sec=1, marks_steer=steer)
    r._touched = touched
    return r


def run(touched, *, steer: bool = False):
    out = lm.LivedRecall(reranked=[(rec("old", 200), -1.0), (rec("new", 1), -1.0), (rec("mid", 40), -1.0), (rec("unfit", 1), -9.0)])
    chosen = reader(touched, steer=steer)._rank_both(out, now=NOW, in_window=None, refs_of=None, moved=[])
    return [s.rec.record_id for s in chosen], out.debug["why"]


USED = {"episode_memory:old": Touched(last_used_at=NOW - timedelta(hours=1))}


def test_the_two_clocks_are_one_clock():
    assert lm.RECENCY_HALF_LIFE_DAYS == fold.RECENCY_HALF_LIFE_DAYS
    for days in (0, 3, 30, 300):
        r = rec("x", days)
        assert near_with({}, NOW)(r) == pytest.approx(lm.recency(r.occurred_at, NOW), abs=1e-12)


def test_with_no_marks_both_orders_are_todays():
    ids, why = run({})
    assert ids == ["new", "mid"]
    assert why["today"] == why["with_marks"] == ["episode_memory:new", "episode_memory:mid"]


def test_a_used_memory_comes_nearer_in_the_record_but_not_in_the_prompt():
    ids, why = run(USED)
    assert ids == ["new", "mid"] and why["steered"] is False
    assert why["with_marks"] == ["episode_memory:old", "episode_memory:new"]


@pytest.mark.parametrize("filled", [(), ("hand_read_says_go",), ("eight_week_figures_pass",)])
def test_the_switch_is_refused_until_both_pieces_of_evidence_are_on_record(monkeypatch, filled):
    for name in filled:
        monkeypatch.setitem(lm.steering.EVIDENCE, name, "docs/x.md (2027-01-09)")
    ids, why = run(USED, steer=True)
    assert ids == ["new", "mid"] and why["steered"] is False and why["steer_refused"] is True
    assert why["with_marks"][0] == "episode_memory:old"  # still recorded


@pytest.fixture
def evidence(monkeypatch):
    for name in lm.steering.EVIDENCE:
        monkeypatch.setitem(lm.steering.EVIDENCE, name, "docs/x.md (2027-01-09)")


def test_the_switch_puts_the_marked_order_in_the_prompt(evidence):
    ids, why = run(USED, steer=True)
    assert ids == ["old", "new"] and why["steered"] is True


def test_marks_never_lift_a_memory_over_the_fit_bar(evidence):
    ids, why = run({"episode_memory:unfit": Touched(last_used_at=NOW)}, steer=True)
    assert "unfit" not in ids
    assert why["rows"][-1] == {"id": "episode_memory:unfit", "logit": -9.0}


def test_unreadable_marks_are_said_and_change_nothing(evidence):
    ids, why = run(None, steer=True)
    assert ids == ["new", "mid"]
    assert why["marks_read"] is False and why["with_marks"] is None and why["steered"] is False


def test_a_fault_in_the_record_never_costs_the_reply_its_memories(monkeypatch, evidence):
    def broken(*a, **k):
        raise KeyError("x")
    monkeypatch.setattr(lm, "why_ranked", broken)
    out = lm.LivedRecall(reranked=[(rec("old", 200), -1.0), (rec("new", 1), -1.0)])
    chosen = reader(USED, steer=True)._rank_both(out, now=NOW, in_window=None, refs_of=None, moved=[])
    assert [s.rec.record_id for s in chosen] == ["new", "old"] and "why" not in out.debug


def test_the_parts_of_the_score_are_stored_and_add_up():
    _, why = run(USED)
    trace = lm.trace_of({"why": why, "candidate_ids": ["episode_memory:new"]})["why"]
    row = next(r for r in trace["rows"] if r["id"] == "episode_memory:new")
    want = lm.rank([(rec("new", 1), -1.0)], min_fit=0.004, max_lines=1, now=NOW)[0].score
    assert row["logit"] + row["age"] + row["importance"] + row["correction"] + row["window"] == pytest.approx(want, abs=1e-3)
