"""Lived-memory recall (issue #3533). Made-up records only."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import pytest

import app.lived_memory as lm
from app.lived_memory import (
    BM25,
    LivedMemoryConfig,
    LivedMemoryRecall,
    name_tokens,
    rank,
    render_line,
    tokenize,
)
from orion.introspect.semantic_index import SearchConfig
from orion.memory import lived_memory as store
from orion.memory.lived_memory import LivedRecord

NOW = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)


def _rec(rid: str, text: str, *, kind: str = "episode_memory", days_ago: float = 1.0, importance: float = 0.8,
         correction: bool = False) -> LivedRecord:
    at = NOW - timedelta(days=days_ago)
    return LivedRecord(kind=kind, record_id=rid, purpose="happened" if kind == "episode_memory" else kind,
                       text=text, occurred_at=at, importance=importance, is_correction=correction, created_at=at)


class FakePool:
    """asyncpg-shaped: answers the three serving queries from an in-memory 'live' table."""

    def __init__(self, live: Dict[str, List[Dict[str, Any]]]) -> None:
        self.live = live

    async def fetch(self, sql: str, *args: Any) -> List[Dict[str, Any]]:
        # "episode_ended": rows past their stated end date (EPISODE_ENDED_SQL, read by recall only).
        kind = ("episode_ended" if "AS ended_at" in sql else
                "episode_memory" if "FROM episode_memory" in sql else
                "stance" if "FROM memory_crystallizations" in sql else "person_fact")
        rows = list(self.live.get(kind, []))
        if args:
            ids = set(args[0])
            rows = [r for r in rows if r["record_id"] in ids]
        return rows


def _row(rid: str, text: str, **kw: Any) -> Dict[str, Any]:
    return {"record_id": rid, "purpose": kw.get("purpose", "happened"), "text": text,
            "occurred_at": kw.get("at", NOW - timedelta(days=2)), "importance": kw.get("importance", 0.8),
            "is_correction": kw.get("correction", False), "confirmed": False, "label": kw.get("label"),
            "role": kw.get("role"), "source_ref": kw.get("source_ref"),
            "created_at": kw.get("at", NOW - timedelta(days=2))}


def _cfg(min_fit: float = 0.5, max_lines: int = 4) -> LivedMemoryConfig:
    return LivedMemoryConfig(search=SearchConfig("http://chroma", "http://embed", "orion_lived_memory", 0.0),
                             rerank_url="http://rerank", min_fit=min_fit, max_lines=max_lines, timeout_sec=1.0)


def _overlap_reranker(query: str, docs: List[str]):
    """Fake cross-encoder: logit grows with shared content words."""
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


def test_tokenize_drops_stopwords_and_possessives():
    assert tokenize("Juniper's dog had his RIBBON framed") == ["juniper", "dog", "ribbon", "framed"]


def test_name_tokens_are_capitalized_mid_sentence_or_known_people():
    assert name_tokens("my pup Biscuit had a ribbon. Then we walked") == {"biscuit"}
    assert name_tokens("talked with robin today", ["Robin Vale"]) == {"robin"}


def test_name_tokens_skips_capitalized_contractions_but_keeps_apostrophe_names():
    assert name_tokens("Sure, I'll let you know... what do you see for your pronouns.") == set()
    assert name_tokens("Wait, I'm checking; I've seen it and I'd agree") == set()
    assert name_tokens("Sure, I’ll check, We're ready, Don't stop") == set()
    assert name_tokens("Sure, I'd've checked and Wouldn't've minded") == set()
    assert name_tokens("Wait, Robin's pronouns and O'Connor and A'ja") == {"robin", "oconnor", "aja"}


def test_bm25_weights_names():
    bm = BM25(["the dog went to the vet", "Biscuit went to the vet"])
    plain = bm.scores(["biscuit", "vet"])
    named = bm.scores(["biscuit", "vet"], {"biscuit": 2.5})
    assert named[1] > plain[1] > plain[0]


def test_rank_applies_the_bar_then_orders_by_fit_recency_importance():
    old = _rec("a", "old fit", days_ago=200)
    new = _rec("b", "new fit", days_ago=1)
    weak = _rec("c", "weak")
    out = rank([(old, 2.0), (new, 2.0), (weak, -6.0)], min_fit=0.5, max_lines=4, now=NOW)
    assert [s.rec.record_id for s in out] == ["b", "a"]
    assert rank([(weak, -6.0)], min_fit=0.5, max_lines=4, now=NOW) == []


def test_a_correction_outranks_an_equally_fitting_memory():
    plain = _rec("p", "x", importance=0.8)
    fix = _rec("f", "y", importance=0.8, correction=True)
    assert rank([(plain, 1.0), (fix, 1.0)], min_fit=0.1, max_lines=4, now=NOW)[0].rec.record_id == "f"


def test_non_finite_logits_never_pass_the_bar():
    assert rank([(_rec("n", "t"), float("nan"))], min_fit=0.0, max_lines=4, now=NOW) == []


def test_rank_caps_lines():
    recs = [(_rec(str(i), "t"), 3.0) for i in range(9)]
    assert len(rank(recs, min_fit=0.1, max_lines=4, now=NOW)) == 4


def test_render_line_names_kind_record_id_and_date():
    line = render_line(_rec("8b51", "Robin's dog won a small ribbon.", days_ago=5))
    assert line.startswith("- (episode_memory/happened · episode_memory:8b51 · 2026-11-11) Robin")


def test_person_fact_text_names_who_it_is_about():
    rec = store.record_from_row("person_fact", _row("f1", "she/her", purpose="pronouns", label="Robin Vale"))
    assert rec.text == "Robin Vale, pronouns: she/her"


def test_orions_own_pronoun_fact_is_labelled_as_orions_choice():
    ref = "chat_response:868ed31f-caf6-4706-a757-8e0fa6a3d120"
    rec = store.record_from_row("person_fact", _row(
        "f-self", "they/them", purpose="pronouns", label="Orion", role="self", source_ref=ref))
    assert rec.text == f"Orion (me), pronouns, my own choice (source: {ref}): they/them"
    assert rec.text != "Orion, pronouns: they/them"
    assert rec.record_id == "f-self"
    assert rec.role == "self"


def test_own_claim_matches_the_category_not_the_label():
    from app.lived_memory import own_claim_matches
    own = store.record_from_row("person_fact", _row(
        "f-self", "they/them", purpose="pronouns", label="Orion", role="self",
        source_ref="chat_response:abc"))
    other = store.record_from_row("person_fact", _row(
        "f-other", "she/her", purpose="pronouns", label="Juniper", role="interlocutor"))
    assert own_claim_matches(own, {"pronouns"})
    assert not own_claim_matches(own, {"they", "them", "own", "choice"})
    assert not own_claim_matches(other, {"pronouns"})


def test_reserve_own_claim_replaces_another_persons_fact_not_an_episode():
    from app.lived_memory import reserve_own_claim, Scored
    own = store.record_from_row("person_fact", _row(
        "f-self", "they/them", purpose="pronouns", label="Orion", role="self",
        source_ref="chat_response:abc"))
    others = [
        Scored(rec=store.record_from_row("person_fact", _row(
            f"p{i}", "she/her", purpose="pronouns", label=f"Person{i}", role="friend")),
               fit=0.9, score=1.0)
        for i in range(4)
    ]
    kept = reserve_own_claim(others, own, 0.4, limit=4)
    assert [s.rec.record_id for s in kept] == ["p0", "p1", "p2", "f-self"]
    episodes = [Scored(rec=_rec(f"e{i}", "a memory about pronouns"), fit=0.9, score=1.0) for i in range(4)]
    assert reserve_own_claim(episodes, own, 0.4, limit=4) == episodes
    short = reserve_own_claim(others[:2], own, 0.4, limit=4)
    assert [s.rec.record_id for s in short] == ["p0", "p1", "f-self"]


def test_a_pronoun_search_keeps_orions_fact_when_shorter_rows_fill_the_cap(no_dense):
    others = [
        _row(f"p{i}", "she/her", purpose="pronouns", label=f"Person{i}", role="friend")
        for i in range(12)
    ]
    own = _row("f-self", "they/them", purpose="pronouns", label="Orion", role="self",
               source_ref="chat_response:abc")

    async def fits(_query, docs):
        return [2.0 for _ in docs]

    cfg = replace(_cfg(max_lines=4), link_top_k=0)
    reader = LivedMemoryRecall(FakePool({"person_fact": others + [own]}), cfg, reranker=fits, clock=lambda: NOW)
    got = asyncio.run(reader.know("pronouns"))
    assert "f-self" in [s.rec.record_id for s in got.strong]
    assert got.recall.debug.get("own_claim_reserved") == "person_fact:f-self"
    assert "person_fact:f-self" not in got.recall.debug.get("candidate_ids", [])
    missed = asyncio.run(reader.know("lunch"))
    assert "f-self" not in [s.rec.record_id for s in missed.strong + missed.weak]
    assert "own_claim_reserved" not in missed.recall.debug
    from app.lived_memory import trace_of
    assert trace_of(got.recall.debug)["own_claim_reserved"] == "person_fact:f-self"
    # The cap was full of other people's facts: the trace names the one replaced.
    evicted = got.recall.debug.get("own_claim_evicted")
    assert evicted and evicted.startswith("person_fact:p")
    assert evicted not in [s.rec.doc_id for s in got.recall.chosen]
    assert trace_of(got.recall.debug)["own_claim_evicted"] == evicted


def test_a_reservation_with_room_evicts_nothing(no_dense):
    own = _row("f-self", "they/them", purpose="pronouns", label="Orion", role="self",
               source_ref="chat_response:abc")

    async def fits(_query, docs):
        return [2.0 for _ in docs]

    cfg = replace(_cfg(max_lines=4), link_top_k=0)
    reader = LivedMemoryRecall(FakePool({"person_fact": [own]}), cfg, reranker=fits, clock=lambda: NOW)
    got = asyncio.run(reader.know("pronouns"))
    assert "f-self" in [s.rec.record_id for s in got.recall.chosen]
    assert "own_claim_evicted" not in got.recall.debug


def test_no_self_fact_is_not_read_as_the_category_not_named(no_dense):
    others = [_row(f"p{i}", "she/her", purpose="pronouns", label=f"Person{i}", role="friend") for i in range(3)]

    async def fits(_query, docs):
        return [2.0 for _ in docs]

    cfg = replace(_cfg(max_lines=4), link_top_k=0)
    reader = LivedMemoryRecall(FakePool({"person_fact": others}), cfg, reranker=fits, clock=lambda: NOW)
    got = asyncio.run(reader.know("pronouns"))
    assert got.recall.debug.get("own_claim_blocked") == "no_self_fact"
    from app.lived_memory import trace_of
    assert trace_of(got.recall.debug)["own_claim_blocked"] == "no_self_fact"
    # A query that names no person-fact category says nothing.
    lunch = asyncio.run(reader.know("lunch"))
    assert "own_claim_blocked" not in lunch.recall.debug


def test_matching_own_claim_names_each_reason_it_could_not_run(no_dense):
    _pool, _others, reader = _pronoun_reader()
    assert reader._matching_own_claim("pronouns", lambda _r: True) == "no_lexical_index"
    asyncio.run(reader.know("pronouns"))  # snapshot loaded
    hit = reader._matching_own_claim("pronouns", lambda _r: True)
    assert not isinstance(hit, str) and hit[0].record_id == "f-self"
    assert reader._matching_own_claim("lunch", lambda _r: True) is None  # category not named
    assert reader._matching_own_claim("pronouns", lambda r: r.role != "self") == "self_fact_not_allowed"
    # The category is the purpose; BM25 scores the text. A zero score is its own reason.
    reader._bm25.scores = lambda toks, weights=None: [0.0 for _ in reader._snapshot]
    assert reader._matching_own_claim("pronouns", lambda _r: True) == "self_fact_no_lexical_score"


def test_an_eviction_stays_named_when_the_reserved_row_is_dropped(no_dense):
    pool, others, reader = _pronoun_reader()
    asyncio.run(reader.know("pronouns"))
    pool.live["person_fact"] = others  # Orion's row removed after the snapshot
    got = asyncio.run(reader.know("pronouns"))
    assert got.recall.debug.get("own_claim_blocked") == "recheck_dropped"
    assert got.recall.debug.get("own_claim_evicted", "").startswith("person_fact:p")


def test_a_query_that_names_someone_else_does_not_take_their_slot(no_dense):
    others = [
        _row("p-robin" if i == 0 else f"p{i}", "she/her", purpose="pronouns",
             label="Robin" if i == 0 else f"Person{i}", role="friend")
        for i in range(12)
    ]
    own = _row("f-self", "they/them", purpose="pronouns", label="Orion", role="self",
               source_ref="chat_response:abc")

    async def fits(_query, docs):
        return [2.0 for _ in docs]

    cfg = replace(_cfg(max_lines=4), link_top_k=0)
    reader = LivedMemoryRecall(FakePool({"person_fact": others + [own]}), cfg, reranker=fits, clock=lambda: NOW)
    got = asyncio.run(reader.know("What are Robin's pronouns"))
    assert "person_fact:f-self" not in got.recall.debug.get("candidate_ids", [])
    assert "f-self" not in [s.rec.record_id for s in got.recall.chosen]
    assert got.recall.debug.get("own_claim_blocked") == "other_person"
    assert "own_claim_reserved" not in got.recall.debug


def test_episodes_filling_the_cap_say_why_the_claim_stayed_out(no_dense):
    episodes = [_row(f"e{i}", "pronouns came up at lunch") for i in range(4)]
    own = _row("f-self", "they/them", purpose="pronouns", label="Orion", role="self",
               source_ref="chat_response:abc")

    async def fits(_query, docs):
        return [-8.0 if "Orion (me)" in d else 2.0 for d in docs]

    cfg = replace(_cfg(max_lines=4), link_top_k=0)
    reader = LivedMemoryRecall(
        FakePool({"episode_memory": episodes, "person_fact": [own]}), cfg, reranker=fits, clock=lambda: NOW)
    got = asyncio.run(reader.know("pronouns"))
    assert "f-self" not in [s.rec.record_id for s in got.recall.chosen]
    assert got.recall.debug.get("own_claim_blocked") == "nothing_evictable"
    assert got.recall.debug.get("own_claim_cap") == {"episode_memory": 4}


def _pronoun_reader(max_lines: int = 4):
    others = [
        _row(f"p{i}", "she/her", purpose="pronouns", label=f"Person{i}", role="friend")
        for i in range(12)
    ]
    own = _row("f-self", "they/them", purpose="pronouns", label="Orion", role="self",
               source_ref="chat_response:abc")

    async def fits(_query, docs):
        return [2.0 for _ in docs]

    pool = FakePool({"person_fact": others + [own]})
    cfg = replace(_cfg(max_lines=max_lines), link_top_k=0)
    return pool, others, LivedMemoryRecall(pool, cfg, reranker=fits, clock=lambda: NOW)


@pytest.mark.parametrize("query, cue", [
    ("what are her pronouns", "her"),
    ("what are his pronouns", "his"),
    ("what are my wife's pronouns", "wife's"),
    ("what are her preferred pronouns", "her"),
    ("what are my wife's preferred pronouns", "wife's"),
])
def test_a_relation_query_with_no_name_does_not_take_their_slot(no_dense, query, cue):
    _pool, _others, reader = _pronoun_reader()
    got = asyncio.run(reader.know(query))
    assert "f-self" not in [s.rec.record_id for s in got.recall.chosen]
    assert got.recall.debug.get("own_claim_blocked") == "other_person"
    assert got.recall.debug.get("own_claim_cue") == cue
    assert "own_claim_reserved" not in got.recall.debug


@pytest.mark.parametrize("query", ["what are your pronouns", "what are Orion's pronouns", "what's your pronouns"])
def test_a_query_about_orion_still_reserves(no_dense, query):
    _pool, _others, reader = _pronoun_reader()
    got = asyncio.run(reader.know(query))
    # "Orion" is a name, so that row may rank on its own; either way it is served.
    assert "f-self" in [s.rec.record_id for s in got.recall.chosen]
    assert "own_claim_cue" not in got.recall.debug
    assert got.recall.debug.get("own_claim_blocked") is None


@pytest.mark.parametrize("query", [
    "Sure, I'll let you know... what do you see for your pronouns.",
    "Sure, I'll check later. pronouns",
    "Hey, I'm asking about pronouns",
])
def test_a_capitalized_contraction_does_not_block_pronoun_reservation(no_dense, query):
    """Issue #5496: I'll / I'm after a comma must not be read as another person's name."""
    _pool, _others, reader = _pronoun_reader()
    got = asyncio.run(reader.know(query))
    assert "person_fact:f-self" not in got.recall.debug.get("candidate_ids", [])
    assert "f-self" in [s.rec.record_id for s in got.recall.chosen]
    assert got.recall.debug.get("own_claim_blocked") is None
    assert got.recall.debug.get("own_claim_reserved") == "person_fact:f-self"


def test_a_reserved_row_the_serving_gate_drops_is_not_reported_as_reserved(no_dense):
    pool, others, reader = _pronoun_reader()
    first = asyncio.run(reader.know("pronouns"))
    assert first.recall.debug.get("own_claim_reserved") == "person_fact:f-self"
    pool.live["person_fact"] = others  # removed after the snapshot was read
    got = asyncio.run(reader.know("pronouns"))
    assert "f-self" not in [s.rec.record_id for s in got.recall.chosen]
    assert "own_claim_reserved" not in got.recall.debug
    assert got.recall.debug.get("own_claim_blocked") == "recheck_dropped"
    assert got.recall.debug.get("own_claim_dropped") == "person_fact:f-self"
    from app.lived_memory import trace_of
    tr = trace_of(got.recall.debug)
    assert tr["own_claim_blocked"] == "recheck_dropped" and "own_claim_reserved" not in tr


def test_a_failed_recheck_is_not_reported_as_a_gate_drop(no_dense):
    pool, _others, reader = _pronoun_reader()
    asyncio.run(reader.know("pronouns"))  # snapshot loaded

    async def broken(*_a, **_k):
        raise ValueError("serving gate down")

    pool.fetch = broken
    got = asyncio.run(reader.recall("pronouns", min_query_tokens=1, rewrite=False))
    assert got.chosen == []
    assert "own_claim_reserved" not in got.debug
    assert got.debug.get("own_claim_blocked") == "not_served"
    assert got.debug.get("own_claim_dropped") == "person_fact:f-self"


def test_settle_own_claim_keeps_a_row_that_reached_the_turn():
    from app.lived_memory import Scored, settle_own_claim
    own = store.record_from_row("person_fact", _row("f-self", "they/them", purpose="pronouns", label="Orion",
                                                    role="self", source_ref="chat_response:abc"))
    debug = {"own_claim_reserved": own.doc_id}
    settle_own_claim(debug, [Scored(rec=own, fit=0.0, score=1.0, lexical=1.0)])
    assert debug == {"own_claim_reserved": own.doc_id}
    settle_own_claim(debug, [])
    assert debug["own_claim_blocked"] == "not_served" and "own_claim_reserved" not in debug
    debug = {"own_claim_reserved": own.doc_id, "recheck_dropped": [own.doc_id]}
    settle_own_claim(debug, [])
    assert debug["own_claim_blocked"] == "recheck_dropped"


def test_serving_sql_excludes_superseded_rejected_and_expired_memories():
    sql = store.EPISODE_SQL
    assert "status = 'active'" in sql and "confirmation_state IS DISTINCT FROM 'rejected'" in sql
    assert "expires_at" in sql and "c.supersedes_memory_id = m.memory_id" in sql
    assert "removed_at IS NULL" in store.PERSON_FACT_SQL
    assert "kind = 'stance' AND c.status = 'active'" in store.STANCE_SQL


def test_recall_finds_by_exact_words_reranks_and_renders(no_dense):
    pool = FakePool({"episode_memory": [
        _row("m1", "Juniper told me Biscuit did a trick and got a ribbon."),
        _row("m2", "The office was loud all evening."),
    ]})
    reader = LivedMemoryRecall(pool, _cfg(min_fit=0.5), reranker=_overlap_reranker, clock=lambda: NOW)
    out = asyncio.run(reader.recall("Biscuit got his ribbon framed today!"))
    assert [s.rec.record_id for s in out.chosen] == ["m1"]
    assert out.rendered.startswith(lm.HEADER) and "episode_memory:m1" in out.rendered
    assert lm.items_for(out.chosen)[0]["id"] == "episode_memory:m1"


def test_short_messages_inject_nothing_at_the_content_word_floor(no_dense):
    pool = FakePool({"episode_memory": [_row("m1", "Juniper told me Biscuit did a trick and got a ribbon.")]})
    reader = LivedMemoryRecall(pool, _cfg(min_fit=0.0), reranker=_overlap_reranker, clock=lambda: NOW)
    reader.cfg = LivedMemoryConfig(**{**reader.cfg.__dict__, "min_query_tokens": 5})
    assert asyncio.run(reader.recall("thanks, appreciate it")).debug["skipped"] == "few_content_words"
    assert asyncio.run(reader.recall("Biscuit finally got his trick ribbon framed today")).lines


def test_small_talk_injects_nothing(no_dense):
    pool = FakePool({"episode_memory": [_row("m1", "Juniper told me Biscuit did a trick and got a ribbon.")]})
    reader = LivedMemoryRecall(pool, _cfg(min_fit=0.5), reranker=_overlap_reranker, clock=lambda: NOW)
    out = asyncio.run(reader.recall("hey, how are you?"))
    assert out.lines == [] and out.rendered == ""


def test_a_dense_hit_for_a_record_no_longer_live_is_never_served(monkeypatch):
    async def embed(*_a, **_k):
        return [0.0], "m"

    async def nearest(*_a, **_k):
        return [("episode_memory:gone", 0.99), ("episode_memory:m1", 0.8)]

    monkeypatch.setattr(lm, "embed", embed)
    monkeypatch.setattr(lm, "nearest", nearest)
    pool = FakePool({"episode_memory": [_row("m1", "Biscuit had a ribbon.")]})
    reader = LivedMemoryRecall(pool, _cfg(min_fit=0.0), reranker=_overlap_reranker, clock=lambda: NOW)
    out = asyncio.run(reader.recall("Biscuit ribbon"))
    assert [s.rec.doc_id for s in out.chosen] == ["episode_memory:m1"]
    assert out.debug["candidates"]["dense_not_live"] == 1


def test_a_record_superseded_after_the_snapshot_is_dropped_at_recheck(no_dense):
    pool = FakePool({"episode_memory": [_row("m1", "Biscuit had a ribbon.")]})
    reader = LivedMemoryRecall(pool, _cfg(min_fit=0.0), reranker=_overlap_reranker, clock=lambda: NOW)
    asyncio.run(reader.snapshot(force=True))
    pool.live["episode_memory"] = []  # a correction landed: the serving query no longer returns it
    out = asyncio.run(reader.recall("Biscuit ribbon"))
    assert out.lines == [] and out.debug["recheck_dropped"] == ["episode_memory:m1"]


def test_as_of_hides_records_stored_after_the_replayed_message(no_dense):
    later = _row("m2", "Biscuit had his ribbon framed.", at=NOW + timedelta(hours=1))
    pool = FakePool({"episode_memory": [_row("m1", "Biscuit had a trick and a ribbon."), later]})
    reader = LivedMemoryRecall(pool, _cfg(min_fit=0.0), reranker=_overlap_reranker, clock=lambda: NOW)
    out = asyncio.run(reader.recall("Biscuit ribbon framed", as_of=NOW))
    assert {r.record_id for r, _ in out.reranked} == {"m1"}


def test_embedder_down_still_serves_exact_word_matches(monkeypatch):
    from orion.introspect.semantic_index import SearchUnavailableError

    async def embed(*_a, **_k):
        raise SearchUnavailableError("embedder unavailable: ConnectError")

    monkeypatch.setattr(lm, "embed", embed)
    pool = FakePool({"episode_memory": [_row("m1", "Biscuit had a trick and a ribbon.")]})
    reader = LivedMemoryRecall(pool, _cfg(min_fit=0.5), reranker=_overlap_reranker, clock=lambda: NOW)
    out = asyncio.run(reader.recall("Biscuit ribbon"))
    assert out.lines and "dense_error" in out.debug


def test_worker_appends_lived_lines_to_the_continuity_digest(monkeypatch, no_dense):
    from app import worker
    from orion.core.contracts.recall import MemoryBundleV1, MemoryBundleStatsV1, RecallQueryV1

    pool = FakePool({"episode_memory": [_row("m1", "Juniper told me Biscuit did a trick and got a ribbon.")]})
    worker.set_lived_memory(LivedMemoryRecall(pool, _cfg(min_fit=0.5), reranker=_overlap_reranker, clock=lambda: NOW))
    try:
        bundle = MemoryBundleV1(rendered="[Recent thread — continuity only]\nUser: hi", items=[],
                                stats=MemoryBundleStatsV1())
        q = RecallQueryV1(fragment="Biscuit got his ribbon framed!", verb="chat_general")

        async def go():
            task = worker._start_lived_recall(q.fragment)
            return await worker._add_lived_memories(bundle, lived_task=task, remaining_s=5.0, corr_id="c1")

        debug, count, hit = asyncio.run(go())
    finally:
        worker.set_lived_memory(None)
    assert count == 1 and not hit
    assert bundle.rendered.startswith("[Recent thread") and lm.HEADER in bundle.rendered
    assert [i.id for i in bundle.items] == ["episode_memory:m1"] and bundle.items[0].source == "lived_memory"
    assert debug["injected"][0]["id"] == "episode_memory:m1" and "text" not in str(debug["injected"])


def test_index_pass_deletes_docs_whose_record_is_no_longer_servable(monkeypatch):
    from orion.introspect.semantic_index import IndexPass

    calls = {}

    async def index_docs(docs, *_a, **_k):
        calls["upserted"] = [d[0] for d in docs]
        return IndexPass(indexed=0, pending=0)

    async def indexed_ids(*_a, **_k):
        return ["episode_memory:m1", "episode_memory:superseded", "person_fact:removed"]

    async def delete_ids(_client, _cfg, ids):
        calls["deleted"] = list(ids)
        return len(ids)

    monkeypatch.setattr(lm, "index_docs", index_docs)
    monkeypatch.setattr(lm, "indexed_ids", indexed_ids)
    monkeypatch.setattr(lm, "delete_ids", delete_ids)
    pool = FakePool({"episode_memory": [_row("m1", "Biscuit had a ribbon.")]})
    out = asyncio.run(lm.run_index_pass(pool, _cfg().search, client=None, bus=None, source=None, batch=5))
    assert calls["deleted"] == ["episode_memory:superseded", "person_fact:removed"] and out.removed == 2
    # An empty live read (likely an outage) deletes nothing.
    calls.clear()
    asyncio.run(lm.run_index_pass(FakePool({}), _cfg().search, client=None, bus=None, source=None, batch=5))
    assert "deleted" not in calls


@pytest.mark.parametrize("name,own", [("orion_lived_memory", True), ("orion_lived_memory_v2", True), ("orion_main_store", False), ("orion_chat", False),
                                      ("orion_lived_memoryx", False), ("", False)])
def test_the_index_never_runs_on_a_collection_that_is_not_its_own(monkeypatch, name, own):
    """It deletes every id it does not know, so in a shared collection it would empty it."""
    asked = []

    async def noted(*_a, **_k):
        asked.append(1)
        return []

    monkeypatch.setattr(lm, "fetch_live_records", noted)
    monkeypatch.setattr(lm, "delete_ids", noted)
    assert lm.owns_collection(name) is own
    if not own:
        with pytest.raises(ValueError, match="not a collection"):
            asyncio.run(lm.run_index_pass(None, SearchConfig("http://chroma", "http://embed", name, 0.0), client=None, bus=None, source=None, batch=5))
        assert asked == []


def test_recall_does_not_start_lived_memory_on_a_shared_collection(monkeypatch, caplog):
    from app import main

    monkeypatch.setattr(main.settings, "RECALL_LIVED_MEMORY_COLLECTION", "orion_main_store")
    assert main._start_lived_memory(None, None, None) is None and "not_its_own_collection" in caplog.text


def test_worker_skips_lived_memory_past_the_deadline():
    from app import worker
    from orion.core.contracts.recall import MemoryBundleV1, MemoryBundleStatsV1, RecallQueryV1

    class Slow:
        async def recall(self, _q, **_kw):
            await asyncio.sleep(5)

    worker.set_lived_memory(Slow())
    try:
        bundle = MemoryBundleV1(rendered="", items=[], stats=MemoryBundleStatsV1())
        async def go():
            task = worker._start_lived_recall("x")
            return await worker._add_lived_memories(bundle, lived_task=task, remaining_s=0.05, corr_id="c")

        debug, count, hit = asyncio.run(go())
    finally:
        worker.set_lived_memory(None)
    assert (count, hit, debug["skipped"]) == (0, True, "timeout") and bundle.rendered == ""


# Live 2026-11-25 (corr 8297d0c3): the memory that answered "when did I travel to <city>?" had an
# end date Juniper stated ("back by Friday"). Once that date passed, recall, its exact-word
# index and its meaning index all dropped the row, so no search could find it.
def _ended_row(rid: str, text: str, **kw: Any) -> Dict[str, Any]:
    row = _row(rid, text, **kw)
    row["ended_at"] = kw.get("ended", NOW - timedelta(days=40))
    return row


def test_ended_sql_serves_past_end_date_rows_but_never_an_expired_follow_up():
    sql = store.EPISODE_ENDED_SQL
    assert "m.expires_at IS NOT NULL AND m.expires_at <= now()" in sql
    assert "m.purpose IS DISTINCT FROM 'follow_up'" in sql
    assert "status = 'active'" in sql and "confirmation_state IS DISTINCT FROM 'rejected'" in sql
    assert "c.supersedes_memory_id = m.memory_id" in sql and "AS ended_at" in sql
    # The current-truth reader is unchanged: pages and other readers still drop expired rows.
    assert "(m.expires_at IS NULL OR m.expires_at > now())" in store.EPISODE_SQL


def test_fetch_live_records_adds_ended_rows_only_when_asked():
    pool = FakePool({"episode_memory": [_row("m1", "Biscuit had a ribbon.")],
                     "episode_ended": [_ended_row("trip", "Juniper is going to Springfield and is back by Friday.")]})
    plain = asyncio.run(store.fetch_live_records(pool))
    assert [r.record_id for r in plain] == ["m1"]
    both = asyncio.run(store.fetch_live_records(pool, include_ended=True))
    assert [r.record_id for r in both] == ["m1", "trip"]
    assert both[1].ended_at is not None and both[0].ended_at is None
    by_id = asyncio.run(store.fetch_live_records(pool, kinds=["episode_memory"],
                                                 ids_by_kind={"episode_memory": ["trip"]}, include_ended=True))
    assert [r.record_id for r in by_id] == ["trip"]


def test_a_memory_past_its_end_date_is_found_served_and_labelled(no_dense):
    pool = FakePool({"episode_memory": [_row("m2", "The office was loud all evening.")],
                     "episode_ended": [_ended_row("trip", "Juniper is going to Springfield and is back by Friday.",
                                                  ended=datetime(2026, 10, 1, 5, 59, tzinfo=timezone.utc))]})
    reader = LivedMemoryRecall(pool, _cfg(min_fit=0.5), reranker=_overlap_reranker, clock=lambda: NOW)
    out = asyncio.run(reader.recall("Springfield traveled trip back Friday"))
    assert [s.rec.record_id for s in out.chosen] == ["trip"]  # survives the serving re-check too
    assert "episode_memory:trip" in out.lines[0] and "true then, not now: ended 2026-09-30" in out.lines[0]
    know = asyncio.run(reader.know("Springfield traveled trip back Friday"))
    assert [s.rec.record_id for s in know.strong] == ["trip"]


def test_index_pass_keeps_a_memory_past_its_end_date(monkeypatch):
    from orion.introspect.semantic_index import IndexPass

    calls = {}

    async def index_docs(docs, *_a, **_k):
        calls["upserted"] = [d[0] for d in docs]
        return IndexPass(indexed=0, pending=0)

    async def indexed_ids(*_a, **_k):
        return ["episode_memory:m1", "episode_memory:trip"]

    async def delete_ids(_client, _cfg, ids):
        calls["deleted"] = list(ids)
        return len(ids)

    monkeypatch.setattr(lm, "index_docs", index_docs)
    monkeypatch.setattr(lm, "indexed_ids", indexed_ids)
    monkeypatch.setattr(lm, "delete_ids", delete_ids)
    pool = FakePool({"episode_memory": [_row("m1", "Biscuit had a ribbon.")],
                     "episode_ended": [_ended_row("trip", "Juniper is headed to Springfield.")]})
    asyncio.run(lm.run_index_pass(pool, _cfg().search, client=None, bus=None, source=None, batch=5))
    assert calls["upserted"] == ["episode_memory:m1", "episode_memory:trip"] and calls["deleted"] == []


def test_a_row_that_ends_inside_the_snapshot_ttl_is_served_with_its_label(no_dense):
    pool = FakePool({"episode_memory": [_row("trip", "Juniper is going to Springfield and is back by Friday.")]})
    reader = LivedMemoryRecall(pool, _cfg(min_fit=0.5), reranker=_overlap_reranker, clock=lambda: NOW)
    asyncio.run(reader.snapshot(force=True))  # still current when the snapshot was read
    pool.live["episode_ended"] = [_ended_row("trip", "Juniper is going to Springfield and is back by Friday.")]
    pool.live["episode_memory"] = []          # its end date passed before the re-check
    out = asyncio.run(reader.recall("Springfield traveled trip back Friday"))
    assert [s.rec.record_id for s in out.chosen] == ["trip"] and "ended" in out.lines[0]
    assert "ended" in lm.items_for(out.chosen)[0]["tags"]


def test_a_replay_before_the_end_date_shows_no_ended_label(no_dense):
    ended = datetime(2026, 10, 1, 5, 59, tzinfo=timezone.utc)
    pool = FakePool({"episode_ended": [_ended_row("trip", "Juniper is going to Springfield and is back by Friday.",
                                                  at=ended - timedelta(days=3), ended=ended)]})
    reader = LivedMemoryRecall(pool, _cfg(min_fit=0.5), reranker=_overlap_reranker, clock=lambda: NOW)
    out = asyncio.run(reader.recall("Springfield traveled trip back Friday", as_of=ended - timedelta(days=1)))
    assert [s.rec.record_id for s in out.chosen] == ["trip"] and "ended" not in out.lines[0]
