"""Build the production packet using Patch A's centered retrieval and authoritative records.

No similarity reaches the judge. Worldview vectors are derived via the existing semantic
index writer; current record hashes must match before they can be used. Mean and hub
correction are frozen with the brief, so every resumed judgment sees the same evidence.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import httpx
import numpy as np

from orion.introspect.semantic_index import (
    IndexNotBuiltError, SearchConfig, SearchUnavailableError, doc_hash, embed, index_docs, nearest,
)
from orion.schemas.reading import SourceFetchEvidenceV1
from orion.schemas.reading_resonance import ReadingResonanceRunBriefV1
from orion.world_pulse_read.fetch_text import load_retained_texts
from orion.world_pulse_read.resonance import PoolDoc, ReadInput, ScoredDoc, build_packet
from orion.world_pulse_read.resonance_records import Falkor, worldview_pool, atlas_hydrate
from orion.world_pulse_read.resonance_similarity import CENTERED_OFFER_FLOOR, HUB_K

logger = logging.getLogger(__name__)

WORLDVIEW_COLLECTION = "orion_worldview_beliefs"
# Open threads of the last 60 days grew from a few hundred to 17,252 (2026-12-22). Embedding
# them all again for every read would take about 25 minutes at 86 ms each, so each thread is
# embedded once into this index and a read asks only for its nearest ones.
THREAD_COLLECTION = "orion_reading_open_threads"
THREAD_WINDOW_DAYS = 60
THREAD_INDEX_BATCH = 200  # new embeddings per read, newest threads first
THREAD_HASH_PAGE = 2000  # ids per stored-hash lookup
THREAD_NEAREST = 200  # per query text. All of them are scored: raw nearness is not the final order.
# Used both to store a thread and to check it before it is offered. The time is in it because a search
# filters on it, and an operator reread (operator.reread_read) finishes the same reading again later.
THREAD_HASH_KEYS: tuple[str, ...] = ("completed_ts",)
SCORE_CHUNK = 1000  # docs per numpy step, so scoring lets Hub's event loop run in between
COLLECTIONS = {"orion_memory_crystallizations": "crystallization", "orion_curiosity": "curiosity_finding",
               "orion_dreams": "dream", "orion_atlas_concepts": "atlas_concept"}


def obj(raw):
    return json.loads(raw) if isinstance(raw, str) else (raw or {})


def _page(raw: bytes) -> dict:
    body = json.loads(raw)
    if body.get("embeddings"):
        body["embeddings"] = [None if v is None else np.asarray(v, dtype=np.float32) for v in body["embeddings"]]
    return body


async def collection_rows(client, base: str, name: str, *, ids=None):
    resp = await client.get(f"{base.rstrip('/')}/api/v1/collections/{name}")
    resp.raise_for_status()  # unavailable is not an empty collection / no resonance
    coll = resp.json()["id"]
    rows, offset = [], 0
    while True:
        query = {"include": ["documents", "metadatas", "embeddings"], "limit": 500, "offset": offset}
        if ids is not None:
            if not ids:
                return []
            query["ids"] = ids
        resp = await client.post(f"{base.rstrip('/')}/api/v1/collections/{coll}/get", json=query)
        resp.raise_for_status()
        # A page with vectors is ~11 MB of JSON. The thread does not make it free (json holds the
        # interpreter for up to ~0.2 s a page), but the loop runs between pages.
        body = await asyncio.to_thread(_page, resp.content)
        columns = [body[k] for k in ("ids", "documents", "metadatas", "embeddings")]
        if len({len(c) for c in columns}) != 1:
            raise SearchUnavailableError("resonance index columns mismatch")
        rows.extend({"id": i, "doc": d or "", "meta": m or {}, "vec": v} for i, d, m, v in zip(*columns))
        if len(columns[0]) < 500:
            return rows
        offset += 500


async def worldview_index(conn, fk, cfg, client, bus, source):
    docs, _, _ = await asyncio.to_thread(worldview_pool, fk)
    docs = sorted(docs, key=lambda d: (d.ref_kind, d.ref_id))
    by_id = {f"{d.ref_kind}:{d.ref_id}": d for d in docs}
    records = [(i, d.excerpt, {"ref_kind": d.ref_kind, "ref_id": d.ref_id}) for i, d in by_id.items()]
    await index_docs(records, cfg, client=client, bus=bus, source=source, doc_prefix="resonance-worldview", batch=50)
    if not records:
        return []
    rows = await collection_rows(client, cfg.chroma_url, cfg.collection, ids=list(by_id))
    vectors = {r["id"]: r for r in rows}
    # Never silently omit a newly changed belief because the async index writer has not caught up.
    if any(i not in vectors or vectors[i]["meta"].get("content_hash") != doc_hash(text, meta)
           for i, text, meta in records):
        raise SearchUnavailableError("worldview index catching up")
    return [(d, vectors[i]["vec"]) for i, d in by_id.items()]


async def open_thread_pool(cfg, client, bus, source, threads, queries, *, now: datetime):
    """The open threads nearest to this read, with their vectors, and what the index still lacks.

    ``threads`` are the eligible rows (newest first), so the text and the right to be offered
    come from Postgres; the index only says which are near. A thread not indexed yet cannot be
    offered: the count is logged and frozen with the brief. An index that holds nothing yet
    offers no threads, and the read is still compared with everything else.
    """
    docs, records = {}, []
    for t in threads:
        for i, value in enumerate(obj(t["threads"]) or []):
            text = value if isinstance(value, str) else json.dumps(value)
            if text.strip():
                ref = f"{t['seed_id']}#open_thread{i}"
                docs[ref] = PoolDoc("open_thread", ref, "pg:world_pulse_read_seed.stage2_result_json.open_threads", text)
                records.append((ref, text[:2000], {"seed_id": t["seed_id"],
                                                   "completed_ts": t["stage2_completed_at"].timestamp()}))
    if not records:
        return [], {"eligible": 0, "not_indexed": 0, "near": 0, "dropped_stale": 0}
    left, missing = THREAD_INDEX_BATCH, 0
    for start in range(0, len(records), THREAD_HASH_PAGE):
        done = await index_docs(records[start:start + THREAD_HASH_PAGE], cfg, client=client, bus=bus, source=source,
                                doc_prefix="resonance-thread", batch=left, hash_keys=THREAD_HASH_KEYS)
        left -= done.indexed
        # Sent to the index writer is not stored: count what was missing when this read asked.
        missing += done.indexed + done.pending
    basis = {"eligible": len(records), "not_indexed": missing, "near": 0, "dropped_stale": 0}
    if missing:
        logger.info("resonance_open_threads_not_indexed_yet eligible=%d not_indexed=%d sent=%d",
                    len(records), missing, THREAD_INDEX_BATCH - left)
    since = {"completed_ts": {"$gte": (now - timedelta(days=THREAD_WINDOW_DAYS)).timestamp()}}
    hits: set[str] = set()
    try:
        for q in queries:
            hits.update(ref for ref, _ in await nearest(client, cfg, q, THREAD_NEAREST, where=since) if ref in docs)
    except IndexNotBuiltError:
        return [], basis
    want = {ref: doc_hash(text, meta, THREAD_HASH_KEYS) for ref, text, meta in records if ref in hits}
    rows = await collection_rows(client, cfg.chroma_url, cfg.collection, ids=list(want))
    kept = [(docs[r["id"]], r["vec"]) for r in rows if r["meta"].get("content_hash") == want[r["id"]]]
    basis |= {"near": len(kept), "dropped_stale": len(want) - len(kept)}
    if basis["dropped_stale"]:
        logger.warning("resonance_open_threads_dropped_stale near=%d dropped=%d", len(want), basis["dropped_stale"])
    return kept, basis


async def prepare_brief(conn, seed_id: str, *, cfg: SearchConfig, graph_url: str, bus, source,
                        now: datetime, lane="agent", max_tokens=900, substrate_store=None):
    row = await conn.fetchrow("SELECT *, root_request_id::text AS root FROM world_pulse_read_seed "
                              "WHERE seed_id=$1 AND stage2_status='done'", seed_id)
    if row is None:
        raise ValueError("read_not_complete")
    from orion.world_pulse_read.queue import _seed_from_row, request_for_seed
    reading_request = request_for_seed(_seed_from_row(row))
    s2, handoff = obj(row["stage2_result_json"]), obj(row["handoff_json"])
    texts = await load_retained_texts(conn, [SourceFetchEvidenceV1.model_validate(e) for e in handoff.get("read_evidence", [])])
    read = ReadInput(seed_id, row["root"], row["title"] or "", row["url"], str(s2.get("summary") or ""),
                     str(handoff.get("what_i_learned") or ""), [(t.sha256, t.text) for t in texts])
    thread_rows = await conn.fetch("SELECT request_id::text AS request_id, url FROM world_pulse_read_seed "
                                  "WHERE seed_id=$1 OR ($2::text IS NOT NULL AND root_request_id::text=$2)", seed_id, row["root"])
    excluded_evidence = {str(v) for r in thread_rows for v in (r["request_id"], r["url"]) if v}
    fk = Falkor(graph_url)
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            pool = await worldview_index(conn, fk, replace(cfg, collection=WORLDVIEW_COLLECTION), client, bus, source)
            for collection, kind in COLLECTIONS.items():
                for r in await collection_rows(client, cfg.chroma_url, collection):
                    ref = r["meta"].get("crystallization_id") or r["meta"].get("node_id") or r["id"]
                    store = {"crystallization": "pg:memory_crystallizations", "atlas_concept": "falkor:orion_substrate:Concept"}.get(kind, f"chroma:{collection} (primary)")
                    pool.append((PoolDoc(kind, str(ref), store, r["doc"]), r["vec"]))
            wordless = 0
            for t in await conn.fetch("SELECT arc_id, arc_json FROM temporal_self_arc WHERE kind='concern' AND status='open'"):
                arc = obj(t["arc_json"])
                text = str(arc.get("subject_label") or "").strip() or (json.dumps(arc["body"]) if arc.get("body") else "")
                if not text:  # its subject_ref is only an id; every concern is stored like this today (issue #5705)
                    wordless += 1
                else:
                    pool.append((PoolDoc("open_thread", t["arc_id"], "pg:temporal_self_arc", text, floorless=True),
                                 (await embed(client, cfg, text[:2000], doc_prefix="resonance-concern"))[0]))
            query_texts = [read.learned] + [str(c.get("claim") or "") for c in s2.get("candidate_priors", [])]
            query_texts = [t[:2000] for t in query_texts if t.strip()][:6] or [(read.summary or read.title or read.url)[:2000]]
            queries = [(await embed(client, cfg, t, doc_prefix="resonance-query"))[0] for t in query_texts]
            threads = await conn.fetch("SELECT seed_id, stage2_completed_at, "
                "stage2_result_json->'open_threads' AS threads FROM world_pulse_read_seed "
                "WHERE stage2_status='done' AND stage2_completed_at >= $1 AND stage2_completed_at < $2 "
                "AND seed_id <> $3 AND (root_request_id IS NULL OR root_request_id::text IS DISTINCT FROM $4) "
                "ORDER BY stage2_completed_at DESC",
                now - timedelta(days=THREAD_WINDOW_DAYS), row["stage2_completed_at"], seed_id, row["root"])
            near_threads, thread_basis = await open_thread_pool(replace(cfg, collection=THREAD_COLLECTION), client, bus,
                                                                source, threads, queries, now=now)
            thread_basis["concerns_without_words"] = wordless
            if wordless:
                logger.info("resonance_open_concerns_without_words seed=%s count=%d", seed_id, wordless)
            history = await conn.fetch("SELECT handoff_json->>'what_i_learned' AS text FROM world_pulse_read_seed "
                "WHERE stage2_completed_at >= $1 AND stage2_completed_at < $2 AND seed_id <> $3 "
                "ORDER BY stage2_completed_at DESC LIMIT 100", now - timedelta(days=14), row["stage2_completed_at"], seed_id)
            histories = [(await embed(client, cfg, str(r["text"])[:2000], doc_prefix="resonance-history"))[0]
                         for r in history if str(r["text"] or "").strip()]
            scored, mu, hubs = await asyncio.to_thread(score_pool, pool, queries, histories, near_threads)
            hydrated = await hydrate_ranked(conn, fk, scored, excluded_evidence)
            packet = build_packet(read, hydrated, built_at=now)
            if substrate_store is not None:
                from orion.world_pulse_read.assertions import resolve_reading_subjects
                from orion.schemas.world_pulse_read import WorldPulseReadHandoffV1
                handoff_model = WorldPulseReadHandoffV1.model_validate(handoff)
                landed = await asyncio.to_thread(resolve_reading_subjects, substrate_store, handoff_model)
                packet = packet.model_copy(update={"landed_concept_ids": [n.node_id for n in landed][:16]})
            counts = await conn.fetch("SELECT c->>'ref_kind' AS kind,c->>'ref_id' AS id,count(*) AS n "
                "FROM reading_resonance r CROSS JOIN LATERAL jsonb_array_elements(r.request_json->'brief'->'packet'->'candidates') c "
                "WHERE r.created_at >= $1 AND r.seed_id <> $2 GROUP BY 1,2", now - timedelta(days=14), seed_id)
            offered = {(r["kind"], r["id"]): int(r["n"]) for r in counts}
            packet = packet.model_copy(update={"candidates": [c.model_copy(update={"recent_packet_count": offered.get((c.ref_kind, c.ref_id), 0)}) for c in packet.candidates]})
            return ReadingResonanceRunBriefV1(packet=packet, reading_request=reading_request, retained_texts=read.retained_texts,
                llm_route=lane, max_tokens=max_tokens,
                retrieval_basis={"mean": mu, "offer_floor": CENTERED_OFFER_FLOOR, "history_reads": len(histories),
                                 "pool": len(pool), "open_threads": thread_basis,
                                 "hub_scores": {k: hubs[k] for c in packet.candidates
                                                if (k := f"{c.ref_kind}:{c.ref_id}") in hubs}})
    finally:
        await asyncio.to_thread(fk.r.close)


def score_pool(pool, queries, histories, near=()):
    """Score the pool as resonance_similarity defines it, in numpy: ten thousand docs against a
    hundred histories in plain Python would hold Hub's interpreter for minutes.

    ``near`` docs were already picked for being close to this read, so they are scored but left
    out of the corpus mean: they would pull it toward the read and hide what is near it.
    """
    def unit(vectors):
        d = np.asarray(vectors, dtype=np.float64) - mu
        n = np.linalg.norm(d, axis=1, keepdims=True)
        return np.divide(d, n, out=d, where=n > 0)

    def chunks(items):
        return (items[i:i + SCORE_CHUNK] for i in range(0, len(items), SCORE_CHUNK))

    basis = [v for _, v in pool] + list(queries) + list(histories)
    mu = sum(np.asarray(c, dtype=np.float64).sum(axis=0) for c in chunks(basis)) / len(basis)
    q = unit(queries).mean(axis=0)
    norm = float(np.linalg.norm(q))
    q = q / norm if norm > 0 else q
    refs, k = (unit(histories), min(HUB_K, len(histories))) if histories else (None, 0)
    docs, scored = [*pool, *near], []
    for part in chunks(docs):
        vectors = unit([v for _, v in part])
        hub = np.zeros(len(part))
        if refs is not None:
            sims = vectors @ refs.T
            hub = np.partition(sims, sims.shape[1] - k, axis=1)[:, -k:].mean(axis=1)
        scored += [(d, float(c), float(h)) for (d, _), c, h in zip(part, vectors @ q, hub)]
    hubs = {f"{d.ref_kind}:{d.ref_id}": h for d, _, h in scored}
    return [ScoredDoc(d, c, c - h / 2.0) for d, c, h in scored], mu.tolist(), hubs


async def hydrate_ranked(conn, fk, scored, excluded_evidence):
    """Fill the eligible per-kind budget after dropping stale/self/thread index hits."""
    hydrated = []
    for kind in sorted({s.doc.ref_kind for s in scored}):
        kept = 0
        for s in sorted([x for x in scored if x.doc.ref_kind == kind], key=lambda x: (-x.rank, x.doc.ref_id)):
            if s.centered_cos < CENTERED_OFFER_FLOOR and not s.doc.floorless:
                continue
            d = s.doc
            if kind == "crystallization":
                r = await conn.fetchrow("SELECT kind, summary, subject, status FROM memory_crystallizations "
                                       "WHERE crystallization_id::text=$1", d.ref_id)
                if r is None or r["status"] in ("rejected", "retired"):
                    continue
                d = replace(d, excerpt=f"[{r['kind']}] {r['summary'] or r['subject'] or ''}")
            elif kind == "atlas_concept":
                h = await asyncio.to_thread(atlas_hydrate, fk, d.ref_id)
                if h is None or excluded_evidence.intersection(h[1]):
                    continue
                d = h[0]
            hydrated.append(ScoredDoc(d, s.centered_cos, s.rank))
            kept += 1
            if kept >= 12:
                break
    return hydrated
