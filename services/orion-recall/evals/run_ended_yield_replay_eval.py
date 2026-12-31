"""Replay real turns through the ended-row yield (issue #3968): how many turns it changes.

Reads the last N days of ``recall_telemetry`` (turns with a lived trace), rebuilds each turn's rerank
pool from the persisted candidate ids and searches, scores it with the live reranker, and ranks it
with and without ``ended_yield``. Prints counts only, never memory text or message words.

Read-only: one Postgres session with ``default_transaction_read_only`` and reranker calls. Only turns
whose pool holds an ended row and a current row on the same non-hub referent are reranked (the
rule cannot change any other turn), so the reranker load stays small.

Limits: the pool is today's snapshot (a candidate corrected or deleted since is missing and is
counted), the window bonus uses the occurred-at test only (no as-of rows), and ranking runs on
the persisted searches, not a new rewrite. ``replay_order_equals_live_injected`` compares the
pre-re-check order with the ids live served after its re-check and window rules, so a few
mismatches are expected even when nothing is wrong.

    .venv/bin/python services/orion-recall/evals/run_ended_yield_replay_eval.py \
        --dsn postgresql://USER:PASS@127.0.0.1:55432/conjourney --rerank-url http://127.0.0.1:8320/rerank
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[3])]

import asyncpg  # noqa: E402
import httpx  # noqa: E402

from app import lived_memory as lm  # noqa: E402
from app.lived_links import load_graph  # noqa: E402
from app.lived_time import parse_time_window  # noqa: E402
from orion.memory.lived_memory import fetch_live_records  # noqa: E402

TELEMETRY_SQL = """
SELECT created_at, query, lived_trace FROM recall_telemetry
WHERE created_at > now() - make_interval(days => $1) AND lived_trace IS NOT NULL
ORDER BY created_at
"""


async def replay(dsn: str, rerank_url: str, days: int, min_fit: float, max_lines: int, tz: str) -> dict:
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2,
                                     server_settings={"default_transaction_read_only": "on"})
    try:
        by_doc = {r.doc_id: r for r in await fetch_live_records(pool, include_ended=True)}
        graph = await load_graph(pool)
        rows = await pool.fetch(TELEMETRY_SQL, int(days))
    finally:
        await pool.close()

    def refs(d: str):
        return graph.refs_of.get(d, ())

    c: collections.Counter = collections.Counter()
    async with httpx.AsyncClient(timeout=60) as client:
        for row in rows:
            tr = row["lived_trace"]
            tr = json.loads(tr) if isinstance(tr, str) else (tr or {})
            c["traces"] += 1
            cands = tr.get("candidate_ids") or []
            if not cands:
                continue
            c["searched"] += 1
            now = row["created_at"]
            msg = " ".join(str(row["query"] or "").split())[: lm.QUERY_MAX_CHARS]
            window = parse_time_window(msg, now, tz)
            present = lm.asks_present(msg, window, now, tz)
            c["present_tense"] += present
            got = [by_doc[d] for d in cands if d in by_doc]
            c["candidates_gone_since"] += len(cands) - len(got)
            ended = [r for r in got if r.ended_at is not None and r.ended_at < now]
            if not ended:
                continue
            c["pool_has_ended_row"] += 1
            cur = [r for r in got if not (r.ended_at is not None and r.ended_at < now) and r.invalid_at is None]
            pairs = [(e, x) for e in ended for x in cur if set(refs(e.doc_id)) & set(refs(x.doc_id))]
            if not pairs:
                continue
            c["pool_has_ended_row_and_rival"] += 1
            rq = lm.rerank_query(msg, [str(q) for q in tr.get("queries") or []])
            docs = [r.text[: lm.RERANK_DOC_CHARS] for r in got]
            logits: list[float] = []
            for s in range(0, len(docs), lm.RERANK_CHUNK):
                resp = await client.post(rerank_url, json={"query": rq, "documents": docs[s: s + lm.RERANK_CHUNK]})
                resp.raise_for_status()
                logits += [float(x) for x in resp.json()["scores"]]
            reranked = list(zip(got, logits))
            fits = {r.doc_id: lm.sigmoid(x) >= min_fit for r, x in reranked}
            both = any(fits[e.doc_id] and fits[x.doc_id] for e, x in pairs)
            c["both_clear_bar"] += both
            c["both_clear_bar_present_tense"] += both and present
            in_window = (lambda r: window.contains(r.occurred_at)) if window is not None else None
            kw = dict(min_fit=min_fit, max_lines=max_lines, now=now, in_window=in_window)
            off = [s.rec.doc_id for s in lm.rank(reranked, **kw)]
            on = [s.rec.doc_id for s in lm.rank(reranked, present=present, refs_of=refs, **kw)]
            c["replay_order_equals_live_injected"] += off == (tr.get("injected_ids") or [])
            c["rule_changes_order"] += on != off
            c["rule_changes_selected_ids"] += set(on) != set(off)
    return dict(c)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dsn", required=True)
    ap.add_argument("--rerank-url", default="http://127.0.0.1:8320/rerank")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--min-fit", type=float, default=0.004)
    ap.add_argument("--max-lines", type=int, default=4)
    ap.add_argument("--tz", default="America/Denver")
    a = ap.parse_args()
    print(json.dumps(asyncio.run(replay(a.dsn, a.rerank_url, a.days, a.min_fit, a.max_lines, a.tz)), indent=1))


if __name__ == "__main__":
    main()
