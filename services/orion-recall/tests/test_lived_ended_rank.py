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
from app.lived_memory import (AS_OF_LABEL, LivedMemoryConfig, LivedMemoryRecall, asking_part, asks_present,
                              ended_yield, lexical_fallback, rank, tokenize, trace_of)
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
    # A time that reaches today is still the present (Orion review Q4); one that ended before today is not.
    ("Where is Biscuit staying this week?", True),
    ("Where is Biscuit staying today?", True),
    ("Where is Biscuit staying in October?", False),
    # Only the part that asks counts (Orion review Q5): an aside in the past tense does not.
    ("I was thinking - where is Biscuit now?", True),
    ("I was thinking — where is Biscuit now?", True),
    ("I was wondering, is Biscuit still at the sitter?", True),
    ("We were at the park all day. Is Biscuit home?", True),
    ("Where was Biscuit, at the sitter?", False),
    ("I was thinking, did Biscuit stay at the sitter?", False),
    ("Was thinking, where is Biscuit now?", True),
    ("Had a long day, is Biscuit home?", True),
    # Only a time in the asking part counts.
    # The yield reads the same window recall serves (Orion review r2 Q2): a past window anywhere
    # switches it off, so it never runs on a pool the window rules already cut.
    ("Biscuit was at the vet yesterday, how is she now?", False),
    # A message that asks about the past and the present is not present tense (r2 Q3).
    ("Where did Biscuit stay, and where is she now?", False),
    ("Where did Biscuit stay, where is she now?", False),
    ("Where did Biscuit stay? Where is she now?", False),
    ("Where was Biscuit yesterday?", False),
    # A relative clause describes, it does not ask (r3 Q1): only the clause the question word starts counts.
    ("Where is Biscuit, who was at the sitter?", True),
    ("Is Biscuit home, which was empty before?", True),
    ("Where is the toy, that was in the garden?", True),
    ("Where is Biscuit, where she was last month?", True),
    ("Where is Biscuit? (she was at the sitter last month)", True),
    # A later clause that asks again still counts.
    ("Where is Biscuit, where was she last week?", False),
    ("Where is Biscuit, when did she get back?", False),
    ("Was thinking, who is home?", False),  # an aux before a relative-looking word: conservative, off
    ("Where did Biscuit stay, who is with her now?", False),
])
def test_present_tense_reaches_today_and_asks_in_the_present(message, present):
    assert asks_present(message, parse_time_window(message, NOW), NOW) is present


def test_the_asking_part_starts_at_the_question_clause():
    assert asking_part("I was thinking - where is Biscuit now?") == "where is Biscuit now?"
    assert asking_part("Biscuit was out. Where is she?") == "Where is she?"
    assert asking_part("no question here, it was fine") == "no question here, it was fine"
    assert asking_part("Where is Biscuit, who was at the sitter?") == "Where is Biscuit"
    assert asking_part("Where did she stay, where is she now?") == "Where did she stay where is she now?"


def test_ended_yield_never_moves_current_rows():
    kept = rank([(_r("a"), 2.0), (_r("trip", OCT, ENDED), 1.5), (_r("home"), 0.5), (_r("b"), 0.0)],
                min_fit=0.001, max_lines=10, now=NOW)
    moved: List[str] = []
    out = ended_yield(kept, now=NOW, refs_of=refs_of, moved=moved)
    assert _ids(out) == ["a", "home", "trip", "b"]
    assert moved == ["episode_memory:trip"]
    assert [s.score for s in out if s.rec.record_id != "trip"] == sorted(
        [s.score for s in out if s.rec.record_id != "trip"], reverse=True)


def test_ended_yield_reports_nothing_when_it_moves_nothing():
    kept = rank([(_r("home"), 2.0), (_r("trip", OCT, ENDED), 1.0)], min_fit=0.001, max_lines=10, now=NOW)
    moved: List[str] = []
    assert _ids(ended_yield(kept, now=NOW, refs_of=refs_of, moved=moved)) == ["home", "trip"]
    assert moved == []


def test_the_exact_word_fallback_yields_too():
    # Orion review Q9: the degraded path (no reranker) applies the same rule before its cut.
    trip, home = _r("trip", OCT, ENDED), _r("home")
    trip = LivedRecord(**{**trip.__dict__, "text": "Biscuit sitter cottage weekend"})
    home = LivedRecord(**{**home.__dict__, "text": "Biscuit sitter home"})
    lex = {trip.doc_id: 5.0, home.doc_id: 2.0}
    toks = {"biscuit", "sitter", "cottage", "weekend", "home"}
    assert _ids(lexical_fallback([trip, home], lex, toks, set(), max_lines=1)) == ["trip"]
    moved: List[str] = []
    out = lexical_fallback([trip, home], lex, toks, set(), max_lines=1, now=NOW, refs_of=refs_of, moved=moved)
    assert _ids(out) == ["home"] and moved == [trip.doc_id]


def test_the_degraded_path_yields_and_traces_it():
    # Orion review Q9: degraded_now (the reranker ran out of time) applies the same rule.
    r = _reader()
    r.cfg = LivedMemoryConfig(**{**r.cfg.__dict__, "max_lines": 1})
    asyncio.run(r.snapshot(force=True))
    out = asyncio.run(r.degraded_now("Where is Biscuit staying with the sitter cottage these days", reason="timeout"))
    assert [s.rec.record_id for s in out.chosen] == ["home"]
    assert trace_of(out.debug)["ended_yield"] == {"graph": "loaded", "moved": ["episode_memory:trip"]}


def test_a_past_window_outside_the_ask_keeps_the_yield_off(no_dense):
    # Orion review r2 Q2: the yield and the window rules read one window. A past window named in an
    # aside switches the yield off, so it never runs on a pool the window rules already cut.
    out = asyncio.run(_reader().recall("Biscuit stayed with the sitter yesterday, where is she staying now?"))
    assert out.debug["present_tense"] is False
    assert "ended_yield" not in trace_of(out.debug)


# --- what the recall trace keeps (Orion review Q1, Q10) -----------------------------------------

def test_the_trace_keeps_present_tense_and_the_moved_ids(no_dense):
    r = _reader()
    r.cfg = LivedMemoryConfig(**{**r.cfg.__dict__, "max_lines": 2})
    out = asyncio.run(r.recall("Where is Biscuit staying with the sitter these days"))
    tr = trace_of(out.debug)
    assert tr["present_tense"] is True
    assert tr["ended_yield"] == {"graph": "loaded", "moved": ["episode_memory:trip"]}


def test_the_trace_says_when_no_graph_let_the_rule_run(no_dense):
    r = _reader()
    r.cfg = LivedMemoryConfig(**{**r.cfg.__dict__, "link_top_k": 0})  # the graph is never loaded
    out = asyncio.run(r.recall("Where is Biscuit staying with the sitter these days"))
    tr = trace_of(out.debug)
    assert tr["present_tense"] is True
    assert tr["ended_yield"] == {"graph": "missing", "moved": []}
    assert [s.rec.record_id for s in out.chosen] == ["trip"]  # no graph: the old order


def test_a_past_turn_has_no_yield_in_the_trace(no_dense):
    out = asyncio.run(_reader().recall("Where was I staying with Biscuit and the sitter, did I stay at the cottage?"))
    tr = trace_of(out.debug)
    assert tr["present_tense"] is False and "ended_yield" not in tr


def test_know_orders_its_extra_strong_hits_by_the_same_rule(no_dense):
    # Orion review Q8: know()'s "above the bar, past the chat cap" list gets the same yield as its
    # strong hits. trip (ended) fits best, then garden (another referent), then home.
    garden = _row("other", "Biscuit digging in the garden", NOV)
    logits = {TRIP["text"]: 3.0, garden["text"]: 2.0, HOME["text"]: 1.0}

    async def fixed(_q, docs):
        return [logits.get(d, -9.0) for d in docs]

    r = _reader()
    r.pool = Pool([HOME, garden], [TRIP], EDGES + [("other", "ref:garden")])
    r._reranker = fixed
    k = asyncio.run(r.know("Biscuit staying sitter garden", max_hits=2))
    assert [s.rec.record_id for s in k.strong] == ["other", "home"]  # not ["other", "trip"]
    # r3 Q3: know()'s own move is in the trace, the same list recall()'s moves go to. recall()'s
    # own moves are cleared first, so only know()'s pass can put the id there.
    plain_recall = r.recall

    async def recall_without_moves(*a: Any, **kw: Any):
        out = await plain_recall(*a, **kw)
        out.debug["ended_yield"]["moved"].clear()
        return out

    r.recall = recall_without_moves
    k = asyncio.run(r.know("Biscuit staying sitter garden", max_hits=2))
    trip_id = next(rec.doc_id for rec, _l in k.recall.reranked if rec.record_id == "trip")
    assert trace_of(k.recall.debug)["ended_yield"]["moved"] == [trip_id]


# --- the replay case: one present-tense and one past-tense question through recall() -----------

def _row(rid: str, text: str, at: datetime, **kw: Any) -> Dict[str, Any]:
    return {"record_id": rid, "purpose": "happened", "text": text, "occurred_at": at, "importance": 0.5,
            "is_correction": False, "confirmed": False, "label": None, "created_at": at, **kw}


def test_the_fake_pool_markers_match_the_real_sql():
    # Orion review Q11: the fake below picks rows by SQL text. If the real queries change shape,
    # this fails loudly instead of the fake quietly returning nothing.
    from orion.memory.lived_memory import EPISODE_ENDED_SQL, EPISODE_SQL, REFERENT_EDGES_SQL
    assert "AS ended_at" in EPISODE_ENDED_SQL and "AS ended_at" not in EPISODE_SQL
    assert "FROM episode_memory" in EPISODE_SQL and "FROM episode_memory_referent" in REFERENT_EDGES_SQL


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
