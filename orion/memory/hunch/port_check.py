"""Is our float16 port the same machine the authors published? Run on their own public test data.

Two questions. Do our embeddings match the ones they ship? Does their memory still help the 8B model pick
the right answer? If either is no, a loss in the trial could be our bug, so the trial is void.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from orion.memory.hunch.score import ALPHA, cluster_test

EMBED_ROWS = 64
ANSWER_ROWS = 160
MIN_MEDIAN_COSINE = 0.99
SAY_TOKENS = 256        # what the authors allow on this test


def read_pv4(root: Path) -> tuple[list[dict[str, Any]], np.ndarray, dict[int, np.ndarray]]:
    """(rows, question vectors, document vectors by collection) from the published pv4 test split."""
    import pyarrow.parquet as pq
    from safetensors.numpy import load_file

    rows = pq.read_table(next((root / "data" / "pv4").glob("test-*.parquet"))).to_pylist()
    folder = root / "embeddings" / "qwen3-embedding-4b" / "pv4" / "test"
    index = load_file(folder / "index.safetensors")
    questions = load_file(folder / "questions.safetensors")["embeddings"]
    if len(rows) != len(questions):
        raise ValueError("pv4 rows and question vectors do not line up")
    docs = {}
    for cid, shard, start, length in zip(*(index[k].tolist() for k in ("collection_ids", "shard", "start", "length")),
                                         strict=True):
        docs[cid] = load_file(folder / f"documents-{shard:05d}.safetensors")["embeddings"][start:start + length]
    return rows, questions, docs


def spread(rows: list[dict[str, Any]], n: int) -> list[int]:
    """n row numbers spaced evenly over the split, so many users are covered."""
    return sorted({int(i) for i in np.linspace(0, len(rows) - 1, min(n, len(rows)))})


def check(rows: list[dict[str, Any]], questions: np.ndarray, docs: dict[int, np.ndarray], *,
          load_qwen: Callable[[], Any], look: Callable[[np.ndarray, np.ndarray], Any],
          load_decoder: Callable[[], Any], system: str, free: Callable[[], None] = lambda: None) -> dict[str, Any]:
    some = spread(rows, EMBED_ROWS)
    qwen = load_qwen()
    ours = qwen.many([str(rows[i]["question"]).strip() for i in some])
    theirs = questions[some].astype(np.float32)
    theirs /= np.linalg.norm(theirs, axis=1, keepdims=True)
    cosines = (ours * theirs).sum(1)
    del qwen
    free()

    picked = spread(rows, ANSWER_ROWS)
    decoder = load_decoder()
    said: dict[str, list[str]] = {"memory": [], "none": []}
    for i in picked:
        _, tokens = look(docs[rows[i]["collection_id"]], questions[i])
        for name, slots in (("memory", tokens), ("none", None)):
            said[name].append(decoder.say(rows[i]["question"], slots, system=system, suffix="",
                                          max_new_tokens=SAY_TOKENS))
    del decoder
    free()

    qwen = load_qwen()
    right: dict[str, list[float]] = {}
    for name, lines in said.items():
        vecs = qwen.many([line or " " for line in lines])
        right[name] = []
        for i, vec in zip(picked, vecs, strict=True):
            choices = [c for c in rows[i]["choices"] if c.strip()]
            best = choices[int(np.argmax(qwen.many(choices) @ vec))]
            right[name].append(float(best.strip() == rows[i]["answer"].strip()))
    del qwen
    free()
    test = cluster_test(np.subtract(right["memory"], right["none"]), [str(rows[i]["collection_id"]) for i in picked])
    report = {"embedding_cosine_median": float(np.median(cosines)), "embedding_cosine_min": float(cosines.min()),
              "right_with_memory": float(np.mean(right["memory"])), "right_without": float(np.mean(right["none"])),
              "test": test, "rows": len(picked)}
    report["ok"] = report["embedding_cosine_median"] >= MIN_MEDIAN_COSINE and test["effect"] > 0 and test["p"] < ALPHA
    return report
