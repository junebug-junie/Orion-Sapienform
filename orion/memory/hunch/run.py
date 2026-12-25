"""Runs every arm over one set of messages. Big models come in as loaders, so only one is on the card at a time."""
from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from orion.memory.hunch import port
from orion.memory.hunch.days import visible
from orion.memory.hunch.search import cosine_rank, recall_rank

KEEP = 10


@dataclass
class Loaders:
    """Each call returns a fresh model; ``run_arms`` drops it before asking for the next."""

    qwen: Callable[[], Any]
    bge: Callable[[], Any]
    rerank: Callable[[], Any]
    memory: Callable[[], Any]
    decoder: Callable[[], Any]


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_arms(docs: Sequence[dict[str, Any]], probes: Sequence[dict[str, Any]], rewrites: Mapping[str, list[str]],
             load: Loaders, note: Callable[[str], None] = lambda _m: None) -> list[dict[str, Any]]:
    """One row per probe: ``{probe, kind, cluster, arms: {arm: [ids]}, top: {arm: score}}``. Ids and numbers
    only; the sentences the 8B model writes are embedded and thrown away."""
    docs, probes = list(docs), [p for p in probes if visible(list(docs), p)]
    seen = {p["id"]: visible(docs, p) for p in probes}
    place = {d["id"]: i for i, d in enumerate(docs)}
    texts, asks = [d["text"] for d in docs], [p["text"] for p in probes]
    out = {p["id"]: {"probe": p["id"], "kind": p["kind"], "cluster": p["cluster"], "arms": {}, "top": {}}
           for p in probes}

    def keep(arm: str, probe: dict[str, Any], ranked: list[tuple[str, float]]) -> None:
        out[probe["id"]]["arms"][arm] = [d for d, _ in ranked[:KEEP]]
        out[probe["id"]]["top"][arm] = float(ranked[0][1]) if ranked else None

    def part(probe: dict[str, Any], vecs: np.ndarray) -> tuple[list[str], np.ndarray]:
        ids = [d["id"] for d in seen[probe["id"]]]
        return ids, vecs[[place[i] for i in ids]]

    note("embedding with Qwen3-Embedding")
    qwen = load.qwen()
    qwen_docs, qwen_asks = qwen.many(texts), qwen.many(asks)
    del qwen
    _free()
    for p, vec in zip(probes, qwen_asks, strict=True):
        ids, vecs = part(p, qwen_docs)
        keep("embed_qwen", p, cosine_rank(ids, vecs, vec))

    note("present recall search and plain bge search")
    bge, rerank = load.bge(), load.rerank()
    bge_docs = bge.many(texts)
    for p in probes:
        ids, vecs = part(p, bge_docs)
        keep("embed_bge", p, cosine_rank(ids, vecs, bge.one(p["text"])))
        keep("recall", p, recall_rank(seen[p["id"]], p, vecs, bge.one, rerank, rewrites.get(p["id"], []), KEEP))
    del bge, rerank
    _free()

    note("memory: look")
    memory = load.memory()
    tokens = []
    for p, vec in zip(probes, qwen_asks, strict=True):
        ids, vecs = part(p, qwen_docs)
        share, slots = port.look(memory, torch.from_numpy(vecs), torch.from_numpy(vec))
        keep("look", p, sorted(zip(ids, share.cpu().tolist(), strict=True), key=lambda x: (-x[1], x[0])))
        tokens.append(slots.cpu())
    del memory
    _free()

    note("memory: say, and the same question with no memory")
    decoder = load.decoder()
    said = [decoder.say(p["text"], slots) for p, slots in zip(probes, tokens, strict=True)]
    blind = [decoder.say(p["text"], None) for p in probes]
    del decoder
    _free()

    note("matching what it said to real messages")
    qwen = load.qwen()
    for arm, lines in (("say", said), ("say_blind", blind)):
        # An empty answer proposes nothing. It must not be embedded: "" would still have a nearest message.
        full = [i for i, line in enumerate(lines) if line.strip()]
        vecs = qwen.many([lines[i] for i in full]) if full else []
        ranked = {i: v for i, v in zip(full, vecs, strict=True)}
        for i, p in enumerate(probes):
            ids, dv = part(p, qwen_docs)
            keep(arm, p, cosine_rank(ids, dv, ranked[i]) if i in ranked else [])
    del qwen
    _free()
    return [out[p["id"]] for p in probes]
