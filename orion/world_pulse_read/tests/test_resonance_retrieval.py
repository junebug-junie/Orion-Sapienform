"""Retrieval that stays affordable as reads pile up (issue #4893)."""
import asyncio
import os
import random
import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from orion.introspect.semantic_index import IndexPass, SearchConfig, SearchUnavailableError, doc_hash
from orion.world_pulse_read import resonance_retrieval as rt
from orion.world_pulse_read import resonance_similarity as rs
from orion.world_pulse_read.resonance import PoolDoc

NOW = datetime(2026, 12, 22, 17, tzinfo=timezone.utc)
CFG = SearchConfig("http://chroma", "http://embed", rt.THREAD_COLLECTION, 0.6)


def _vectors(n, seed):
    r = random.Random(seed)
    return [[r.gauss(0.3, 1.0) for _ in range(16)] for _ in range(n)]


def _by_definition(pool, queries, histories, near):
    """The scoring as resonance_similarity spells it out, one vector at a time."""
    mu = rs.mean_vector([v for _, v in pool] + queries + histories)
    q = rs.center(rs.mean_vector([rs.center(v, mu) for v in queries]), [0.0] * len(mu))
    refs = [rs.center(h, mu) for h in histories]
    out = []
    for _, v in [*pool, *near]:
        v = rs.center(v, mu)
        out.append((rs.dot(q, v), rs.rank_score(q, v, rs.hub_from_sims([rs.dot(v, h) for h in refs]))))
    return mu, out


@pytest.mark.parametrize("n_history", [0, 3, 25])
def test_numpy_scores_equal_the_definition(n_history, monkeypatch):
    monkeypatch.setattr(rt, "SCORE_CHUNK", 7)  # the cut must not show
    pool = [(PoolDoc("dream", str(i), "s", "x"), v) for i, v in enumerate(_vectors(40, 1))]
    near = [(PoolDoc("open_thread", str(i), "s", "x"), v) for i, v in enumerate(_vectors(5, 2))]
    queries, histories = _vectors(3, 3), _vectors(n_history, 4)
    scored, mu, hubs = rt.score_pool(pool, queries, histories, near)
    want_mu, want = _by_definition(pool, queries, histories, near)
    assert mu == pytest.approx(want_mu)
    assert [s.centered_cos for s in scored] == pytest.approx([w[0] for w in want])
    assert [s.rank for s in scored] == pytest.approx([w[1] for w in want])
    assert len(hubs) == 45


def test_a_doc_equal_to_the_mean_scores_zero_not_nan():
    same = [(PoolDoc("dream", str(i), "s", "x"), [1.0, 2.0]) for i in range(3)]
    scored, _, _ = rt.score_pool(same, [[1.0, 2.0]], [])
    assert [(s.centered_cos, s.rank) for s in scored] == [(0.0, 0.0)] * 3


def _stored(text, hours_ago=0):
    """The hash the writer holds for a thread of the reading ``_threads`` finished that long ago."""
    return doc_hash(text, {"completed_ts": (NOW - timedelta(hours=hours_ago)).timestamp()}, rt.THREAD_HASH_KEYS)


def _threads(n):
    return [{"seed_id": f"s{i}", "stage2_completed_at": NOW - timedelta(hours=i), "threads": ["first", " ", "second"]}
            for i in range(n)]


class _Index:
    """The index as the writer leaves it: only what was published before."""

    def __init__(self, monkeypatch, stored):
        self.stored, self.batches, self.where = dict(stored), [], None
        monkeypatch.setattr(rt, "index_docs", self.index_docs)
        monkeypatch.setattr(rt, "nearest", self.nearest)
        monkeypatch.setattr(rt, "collection_rows", self.collection_rows)

    async def index_docs(self, docs, cfg, *, batch, hash_keys, **_):
        assert cfg.collection == rt.THREAD_COLLECTION
        stale = [d for d in docs if self.stored.get(d[0]) != doc_hash(d[1], d[2], hash_keys)]
        self.batches.append([d[0] for d in stale[:batch]])
        done = len(stale[:batch])
        return IndexPass(indexed=done, pending=len(stale) - done)

    async def nearest(self, client, cfg, vector, n, *, where):
        self.where = where
        return [("own-thread#open_thread0", 0.99)] + [(ref, 0.5) for ref in self.stored]

    async def collection_rows(self, client, base, name, *, ids):
        return [{"id": i, "doc": "", "meta": {"content_hash": self.stored[i]}, "vec": [1.0]} for i in ids]


def _pool(threads):
    return asyncio.run(rt.open_thread_pool(CFG, None, None, None, threads, [[1.0], [2.0]], now=NOW))


def test_a_thread_is_embedded_once_and_only_eligible_ones_are_offered(monkeypatch):
    index = _Index(monkeypatch, {f"s{i}#open_thread{j}": _stored(t, i) for i in range(3) for j, t in ((0, "first"), (2, "second"))})
    pool, basis = _pool(_threads(3))
    assert index.batches == [[]]  # nothing new, nothing embedded
    assert basis == {"eligible": 6, "not_indexed": 0, "near": 6, "dropped_stale": 0}
    assert {d.ref_id for d, _ in pool} == set(index.stored)  # the read's own thread is not eligible
    assert index.where == {"completed_ts": {"$gte": (NOW - timedelta(days=60)).timestamp()}}


def test_new_threads_are_embedded_newest_first_within_the_budget(monkeypatch):
    monkeypatch.setattr(rt, "THREAD_INDEX_BATCH", 3)
    monkeypatch.setattr(rt, "THREAD_HASH_PAGE", 2)
    index = _Index(monkeypatch, {})
    pool, basis = _pool(_threads(3))
    assert [r for b in index.batches for r in b] == ["s0#open_thread0", "s0#open_thread2", "s1#open_thread0"]
    assert (pool, basis) == ([], {"eligible": 6, "not_indexed": 6, "near": 0, "dropped_stale": 0})  # sent is not stored


def test_a_thread_whose_text_changed_is_dropped_and_counted(monkeypatch, caplog):
    _Index(monkeypatch, {"s0#open_thread0": "old-hash", "s0#open_thread2": _stored("second")})
    pool, basis = _pool(_threads(1))
    assert [d.ref_id for d, _ in pool] == ["s0#open_thread2"]
    assert (basis["near"], basis["dropped_stale"]) == (1, 1) and "dropped_stale" in caplog.text


def test_a_reading_finished_again_later_gets_its_new_time_stored(monkeypatch):
    """An operator reread keeps the seed and moves its time; the search filters on that time."""
    index = _Index(monkeypatch, {"s0#open_thread0": _stored("first", 24 * 61), "s0#open_thread2": _stored("second")})
    pool, basis = _pool(_threads(1))
    assert index.batches == [["s0#open_thread0"]] and basis["not_indexed"] == 1
    assert [d.ref_id for d, _ in pool] == ["s0#open_thread2"]


def test_against_a_real_chroma():
    """Run by hand before a Chroma version bump; CI has no Chroma, so it is skipped there:

    docker run -d --rm --name chroma-check -p 127.0.0.1:8599:8000 chromadb/chroma:<new version>
    RESONANCE_TEST_CHROMA_URL=http://127.0.0.1:8599 python -m pytest -k real_chroma <this file>
    """
    base = os.environ.get("RESONANCE_TEST_CHROMA_URL")
    if not base:
        pytest.skip("no throwaway Chroma")
    import httpx

    cfg = replace(CFG, chroma_url=base, collection=f"resonance_check_{uuid.uuid4().hex}")
    vectors = {"near": [1.0, 0.0, 0.0], "far": [0.0, 1.0, 0.0], "old": [1.0, 0.0, 0.1], "edited": [1.0, 0.1, 0.0]}
    threads = [{"seed_id": s, "threads": [s], "stage2_completed_at": NOW - timedelta(days=61 if s == "old" else 0)}
               for s in vectors]

    async def nothing_new(docs, *_, **__):
        return IndexPass(indexed=0, pending=0)

    async def go():
        async with httpx.AsyncClient(timeout=30) as client:
            async def pool():
                return await rt.open_thread_pool(cfg, client, None, None, threads, [[1.0, 0.0, 0.0]], now=NOW)

            assert (await pool())[0] == []  # no collection yet
            made = await client.post(f"{base}/api/v1/collections", json={"name": cfg.collection, "metadata": {"hnsw:space": "cosine"}})
            made.raise_for_status()
            try:
                assert (await pool())[0] == []  # an empty one
                stored = await client.post(f"{base}/api/v1/collections/{made.json()['id']}/upsert", json={
                    "ids": [f"{s}#open_thread0" for s in vectors], "documents": list(vectors), "embeddings": list(vectors.values()),
                    "metadatas": [{"seed_id": t["seed_id"], "completed_ts": t["stage2_completed_at"].timestamp(),
                                   "content_hash": "older" if t["seed_id"] == "edited" else doc_hash(
                                       t["seed_id"], {"completed_ts": t["stage2_completed_at"].timestamp()}, rt.THREAD_HASH_KEYS)}
                                  for t in threads]})
                stored.raise_for_status()
                return await pool()
            finally:
                await client.delete(f"{base}/api/v1/collections/{cfg.collection}")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rt, "index_docs", nothing_new)
        got, basis = asyncio.run(go())
    assert {d.excerpt: list(map(float, v)) for d, v in got} == {"near": vectors["near"], "far": vectors["far"]}
    assert basis["dropped_stale"] == 1


@pytest.mark.parametrize("answer", ["missing", "empty", "down"])
def test_only_an_unbuilt_thread_index_is_skipped(answer):
    """The real client code against Chroma's own replies: beliefs must not wait for the thread index."""
    import httpx

    def chroma(request):
        path = request.url.path
        if path == "/embedding":
            return httpx.Response(200, json={"doc_id": "x", "embedding": [1.0, 0.0], "embedding_model": "m", "embedding_dim": 2})
        if answer == "missing" and path.endswith(rt.THREAD_COLLECTION):
            return httpx.Response(500, json={"error": f"ValueError('Collection {rt.THREAD_COLLECTION} does not exist.')"})
        if path.endswith("/query"):
            return httpx.Response(500 if answer == "down" else 200, json={"ids": [[]], "distances": [[]]})
        if path.endswith("/get"):
            return httpx.Response(200, json={"ids": [], "metadatas": []})
        return httpx.Response(200, text="0") if path.endswith("/count") else httpx.Response(200, json={"id": "c1", "metadata": {}})

    class Bus:
        async def publish(self, *_):
            pass

    from orion.core.bus.bus_schemas import ServiceRef

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(chroma)) as client:
            return await rt.open_thread_pool(replace(CFG, embed_url="http://embed/embedding"), client, Bus(),
                                             ServiceRef(name="t", version="0", node="n"), _threads(1), [[1.0, 0.0]], now=NOW)

    if answer == "down":
        with pytest.raises(SearchUnavailableError):
            asyncio.run(go())
    else:
        assert asyncio.run(go()) == ([], {"eligible": 2, "not_indexed": 2, "near": 0, "dropped_stale": 0})


def test_no_threads_asks_the_index_for_nothing(monkeypatch):
    monkeypatch.setattr(rt, "nearest", None)
    assert _pool([]) == ([], {"eligible": 0, "not_indexed": 0, "near": 0, "dropped_stale": 0})
