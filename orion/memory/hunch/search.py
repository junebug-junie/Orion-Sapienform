"""The two baselines: Orion's present recall search, and plain embedding search.

Recall's own functions and constants are imported from services/orion-recall, not copied, so a change
to recall changes this baseline too. Left out, because raw messages have none of it: link-following
over referents, known names, time windows, and the short-message gate. The quality bar is off (0), which can only
help the baseline.
"""
from __future__ import annotations

import importlib
import sys
import types
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[3]
_ALIAS = "orion_recall_app"


def load_recall() -> Any:
    """``services/orion-recall/app/lived_memory.py`` without running the service's own app/__init__."""
    if _ALIAS not in sys.modules:
        pkg = types.ModuleType(_ALIAS)
        pkg.__path__ = [str(REPO / "services" / "orion-recall" / "app")]
        sys.modules[_ALIAS] = pkg
    return importlib.import_module(f"{_ALIAS}.lived_memory")


def recall_queries(message: str, reply: str) -> list[str]:
    """The rewrite model's reply as searches. When it says NONE to a question about the past, live recall
    builds one search itself, so this does too."""
    lm = load_recall()
    rw = importlib.import_module(f"{_ALIAS}.lived_rewrite")
    queries = rw.parse_queries(reply)
    if not queries and lm.asks_about_past(message):
        queries = lm.fallback_queries(message)
    return queries


def cosine_rank(ids: Sequence[str], doc_vecs: np.ndarray, query_vec: np.ndarray) -> list[tuple[str, float]]:
    """Unit vectors in, (id, cosine) out, best first; ties go to the smaller id."""
    sims = np.asarray(doc_vecs, dtype=np.float32) @ np.asarray(query_vec, dtype=np.float32)
    return sorted(((i, float(s)) for i, s in zip(ids, sims, strict=True)), key=lambda x: (-x[1], x[0]))


def recall_rank(docs: Sequence[dict[str, Any]], probe: dict[str, Any], doc_vecs: np.ndarray,
                embed: Callable[[str], np.ndarray], rerank: Callable[[str, list[str]], list[float]],
                rewrites: Sequence[str], k: int) -> list[tuple[str, float]]:
    """Recall's candidates (meaning and exact words, message and rewrites), rerank, and final order."""
    lm = load_recall()
    from orion.memory.lived_memory import KIND_EPISODE, LivedRecord

    ids = [d["id"] for d in docs]
    text = {d["id"]: d["text"] for d in docs}
    bm25 = lm.BM25([d["text"] for d in docs])

    def lexical(query: str, top: int) -> list[tuple[str, float]]:
        scores = bm25.scores(lm.tokenize(query), {t: lm.NAME_WEIGHT for t in lm.name_tokens(query)})
        return sorted(((i, s) for i, s in zip(ids, scores, strict=True) if s > 0), key=lambda x: -x[1])[:top]

    message = probe["text"][: lm.QUERY_MAX_CHARS]
    dense = [cosine_rank(ids, doc_vecs, embed(message))[: lm.DENSE_TOP_K]]
    words = [lexical(message, lm.LEXICAL_TOP_K)]
    for query in rewrites:
        dense.append(cosine_rank(ids, doc_vecs, embed(query))[: lm.REWRITE_DENSE_TOP_K])
        words.append(lexical(query, lm.REWRITE_LEXICAL_TOP_K))
    fused = lm.rrf(dense + words)
    best: dict[str, float] = {}
    exact: dict[str, float] = {}
    for found, lists in ((best, dense), (exact, words)):
        for did, value in (pair for lst in lists for pair in lst):
            found[did] = max(found.get(did, 0.0), value)
    own = {d for d, _ in dense[0]} | {d for d, _ in words[0]}
    base = sorted(own, key=lambda d: (-best.get(d, 0.0), -exact.get(d, 0.0)))[: lm.MAX_RERANK]
    extra = sorted((d for d in fused if d not in set(base)), key=lambda d: (-fused[d], d))
    pool = (base + extra)[: lm.MAX_RERANK_STEP2]
    if not pool:
        return []
    logits = rerank(lm.rerank_query(message, rewrites), [text[d][: lm.RERANK_DOC_CHARS] for d in pool])
    when = {d["id"]: datetime.fromisoformat(d["at"]) for d in docs}
    records = [LivedRecord(kind=KIND_EPISODE, record_id=d, purpose="message", text=text[d], occurred_at=when[d],
                           importance=0.5) for d in pool]
    ranked = lm.rank(list(zip(records, logits, strict=True)), min_fit=0.0, max_lines=k,
                     now=datetime.fromisoformat(probe["at"]))
    return [(s.rec.record_id, s.score) for s in ranked]
