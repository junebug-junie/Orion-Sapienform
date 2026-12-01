"""Ended rows on present-tense questions (issue #3968).

An episode memory past its stated end date is served labelled "true then, not now: ended <date>".
On a present-tense question it must not take a slot ahead of a current memory about the same
referent. Made-up records only; no DB, bus or model (fakes only).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import pytest

import app.lived_memory as lm
from app.lived_memory import (AS_OF_LABEL, LivedMemoryConfig, LivedMemoryRecall, asks_present, ended_yield, rank,
                              tokenize)
from app.lived_time import parse_time_window
from orion.introspect.semantic_index import SearchConfig
from orion.memory.lived_memory import LivedRecord

NOW = datetime(2026, 11, 25, 19, 0, tzinfo=timezone.utc)
OCT = datetime(2026, 10, 20, 18, 0, tzinfo=timezone.utc)
NOV = datetime(2026, 11, 20, 18, 0, tzinfo=timezone.utc)
ENDED = datetime(2026, 10, 26, 7, 0, tzinfo=timezone.utc)


def _r(rid: str, at: datetime = NOV, ended_at: datetime | None = None, **kw: Any) -> LivedRecord:
    return LivedRecord(kind="episode_memory", record_id=rid, purpose="happened", text=f"memory {rid}",
                       occurred_at=at, importance=0.5, ended_at=ended_at, **kw)


REFS = {"episode_memory:trip": {"ref:biscuit_sitter"}, "episode_memory:home": {"ref:biscuit_sitter"},
        "episode_memory:other": {"ref:garden"}}


def refs_of(doc: str):
    return REFS.get(doc, set())


def _ids(chosen) -> List[str]:
    return [s.rec.record_id for s in chosen]


# --- the rank rule ---------------------------------------------------------------------------

def test_an_ended_row_yields_to_a_current_row_on_the_same_referent():
    cands = [(_r("trip", OCT, ENDED), 1.0), (_r("home"), -1.0)]
    before = rank(cands, min_fit=0.001, max_lines=4, now=NOW)
    assert _ids(before) == ["trip", "home"]  # the bug: the ended row outranks the current one
    after = rank(cands, min_fit=0.001, max_lines=4, now=NOW, present=True, refs_of=refs_of)
    assert _ids(after) == ["home", "trip"]  # both served, the current one first


def test_the_ended_row_loses_the_last_slot_to_the_current_row():
    cands = [(_r("x1"), 3.0), (_r("trip", OCT, ENDED), 1.0), (_r("home"), -1.0)]
    assert _ids(rank(cands, min_fit=0.001, max_lines=2, now=NOW)) == ["x1", "trip"]
    assert _ids(rank(cands, min_fit=0.001, max_lines=2, now=NOW, present=True, refs_of=refs_of)) == ["x1", "home"]


def test_a_past_question_or_no_referent_graph_keeps_the_old_order():
    cands = [(_r("trip", OCT, ENDED), 1.0), (_r("home"), -1.0)]
    assert _ids(rank(cands, min_fit=0.001, max_lines=4, now=NOW, present=False, refs_of=refs_of)) == ["trip", "home"]
    assert _ids(rank(cands, min_fit=0.001, max_lines=4, now=NOW, present=True, refs_of=None)) == ["trip", "home"]


def test_an_ended_row_on_another_referent_keeps_its_place():
    cands = [(_r("trip", OCT, ENDED), 1.0), (_r("other"), -1.0)]
    assert _ids(rank(cands, min_fit=0.001, max_lines=4, now=NOW, present=True, refs_of=refs_of)) == ["trip", "other"]


def test_a_current_row_below_the_bar_does_not_push_the_ended_row_down():
    cands = [(_r("trip", OCT, ENDED), 1.0), (_r("home"), -12.0)]
    assert _ids(rank(cands, min_fit=0.001, max_lines=4, now=NOW, present=True, refs_of=refs_of)) == ["trip"]


def test_a_replay_before_the_end_date_treats_the_row_as_current():
    cands = [(_r("trip", OCT, ENDED), 1.0), (_r("home", OCT), -1.0)]
    then = ENDED - timedelta(days=2)
    assert _ids(rank(cands, min_fit=0.001, max_lines=4, now=then, present=True, refs_of=refs_of)) == ["trip", "home"]


def test_at_the_exact_end_time_the_row_still_counts_as_current():
    # Same boundary as recall's replay rule (ended_at >= as_of keeps a row current).
    cands = [(_r("trip", OCT, ENDED), 1.0), (_r("home", OCT), -1.0)]
    assert _ids(rank(cands, min_fit=0.001, max_lines=4, now=ENDED, present=True, refs_of=refs_of)) == ["trip", "home"]


@pytest.mark.parametrize("message,present", [
    ("Where is Biscuit staying these days", True),
    ("is Biscuit still at the sitter?", True),
    ("Where did Biscuit stay with the sitter?", False),
    ("Where was Biscuit staying?", False),
    ("How was the sitter cottage trip?", False),
    ("do you remember where Biscuit stays", False),
    ("Where is Biscuit staying this week?", False),  # a named time: the window rules decide
])
def test_present_tense_needs_no_time_and_no_past_tense(message, present):
    assert asks_present(message, parse_time_window(message, NOW)) is present


def test_ended_yield_never_moves_current_rows():
    kept = rank([(_r("a"), 2.0), (_r("trip", OCT, ENDED), 1.5), (_r("home"), 0.5), (_r("b"), 0.0)],
                min_fit=0.001, max_lines=10, now=NOW)
    out = ended_yield(kept, now=NOW, refs_of=refs_of)
    assert _ids(out) == ["a", "home", "trip", "b"]
    assert [s.score for s in out if s.rec.record_id != "trip"] == sorted(
        [s.score for s in out if s.rec.record_id != "trip"], reverse=True)


# --- the replay case: one present-tense and one past-tense question through recall() -----------

def _row(rid: str, text: str, at: datetime, **kw: Any) -> Dict[str, Any]:
    return {"record_id": rid, "purpose": "happened", "text": text, "occurred_at": at, "importance": 0.5,
            "is_correction": False, "confirmed": False, "label": None, "created_at": at, **kw}


class Pool:
    """asyncpg-shaped fake: current rows, ended rows (EPISODE_ENDED_SQL), and referent edges."""

    def __init__(self, live, ended, edges) -> None:
        self.live, self.ended, self.edges = live, ended, edges

    async def fetch(self, sql: str, *args: Any) -> List[Dict[str, Any]]:
        if "FROM episode_memory_referent" in sql:
            return [{"memory_id": m, "referent_key": r} for m, r in self.edges]
        if "FROM referent_alias" in sql or "FROM chat_history_log" in sql or "invalid_at AS invalid_at" in sql:
            return []
        if "FROM episode_memory" not in sql:
            return []
        rows = list(self.ended if "AS ended_at" in sql else self.live)
        if args:
            rows = [r for r in rows if r["record_id"] in set(args[0])]
        return rows


def overlap_reranker(query: str, docs: List[str]):
    q = set(tokenize(query))

    async def go():
        return [(-4.0 + 3.0 * len(q & set(tokenize(d)))) for d in docs]

    return go()


@pytest.fixture
def no_dense(monkeypatch):
    async def embed(*_a, **_k):
        return [0.0], "m"

    async def nearest(*_a, **_k):
        return []

    monkeypatch.setattr(lm, "embed", embed)
    monkeypatch.setattr(lm, "nearest", nearest)


# The ended row fits the words better ("staying", "Biscuit", "sitter"), so on raw fit it comes first.
TRIP = _row("trip", "Juniper staying with Biscuit at the sitter cottage until the weekend", OCT, ended_at=ENDED)
HOME = _row("home", "Biscuit is back home from the sitter", NOV)
EDGES = [("trip", "ref:biscuit_sitter"), ("home", "ref:biscuit_sitter")]


def _reader() -> LivedMemoryRecall:
    cfg = LivedMemoryConfig(search=SearchConfig("http://chroma", "http://embed", "orion_lived_memory", 0.0),
                            rerank_url="http://rerank", min_fit=0.5, max_lines=1, timeout_sec=2.0,
                            min_query_tokens=3, rewrite_timeout_sec=0.5, link_top_k=2)
    return LivedMemoryRecall(Pool([HOME], [TRIP], EDGES), cfg, reranker=overlap_reranker, clock=lambda: NOW)


def test_replay_a_present_tense_question_serves_the_current_row(no_dense):
    out = asyncio.run(_reader().recall("Where is Biscuit staying with the sitter these days"))
    assert out.debug["present_tense"] is True
    assert [s.rec.record_id for s in out.chosen] == ["home"]
    assert AS_OF_LABEL not in out.rendered


def test_replay_before_the_end_date_serves_the_row_as_current(no_dense):
    out = asyncio.run(_reader().recall("Where is Biscuit staying with the sitter these days",
                                       as_of=ENDED - timedelta(days=2)))
    assert out.debug["present_tense"] is True
    assert [s.rec.record_id for s in out.chosen] == ["trip"]  # "home" was stored later: hidden
    assert AS_OF_LABEL not in out.rendered


def test_a_row_found_ended_at_recheck_yields_too(no_dense):
    # The snapshot still holds the row as current; the recheck reads it as ended.
    class LatePool(Pool):
        def __init__(self) -> None:
            super().__init__([HOME, {k: v for k, v in TRIP.items() if k != "ended_at"}], [], EDGES)

        async def fetch(self, sql, *args):
            if args and "FROM episode_memory" in sql and "FROM episode_memory_referent" not in sql:
                rows = [TRIP] if "AS ended_at" in sql else [HOME]
                return [r for r in rows if r["record_id"] in set(args[0])]
            return await super().fetch(sql, *args)

    r = _reader()
    r.pool = LatePool()
    r.cfg = LivedMemoryConfig(**{**r.cfg.__dict__, "max_lines": 2})
    out = asyncio.run(r.recall("Where is Biscuit staying with the sitter these days"))
    assert [s.rec.record_id for s in out.chosen] == ["home", "trip"]
    assert out.chosen[1].rec.ended_at == ENDED


def test_replay_a_past_tense_question_still_serves_the_ended_row(no_dense):
    out = asyncio.run(_reader().recall("Where was I staying with Biscuit and the sitter, did I stay at the cottage?"))
    assert out.debug["present_tense"] is False
    assert [s.rec.record_id for s in out.chosen] == ["trip"]
    assert f"{AS_OF_LABEL}: ended" in out.rendered
