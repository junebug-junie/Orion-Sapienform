#!/usr/bin/env python3
"""Lived relevance eval (spec 2026-12-02-lived-answers-gist-and-relevance-design.md, check 13).

Two parts. Every output is a count or a score. No message text is printed or saved.

1. Pick accuracy (`--part pick`, needs vector-host and read-only Postgres). The center is built
   exactly as cortex-exec builds it: the newest 600 Hub messages, mean of their bge vectors. The
   candidates are the live pinned questions plus each one's current gist, when there is one. The
   probe messages are the committed fixtures (evals/fixtures/lived_relevance_probes.json), written
   for this eval, never real messages. Pass:
     - themed related messages: right answer is top-1 and at or above the threshold on >= 17 of 21
     - related messages that avoid every content word of their question: same, on >= 9 of 14
     - unrelated messages: fire on <= 1 of 20, median best score <= 0.12
2. Live fire rate (`--part fire`, same inputs). Share of Juniper's Hub messages whose best
   centered score is at or above the threshold. Three numbers:
     - in-sample, all 600 and the newest 300: the scored messages also built the center, exactly
       as the live band check computes it.
     - out-of-sample, forward: a center built from the OLDER 300 only, scoring the NEWER 300. This
       is what a live turn sees: the center was built before the message arrived.
     - out-of-sample, backward: a center from the newer 300 scoring the older 300.
   Only about 620 of her Hub messages exist at all (since 2026-07-24), so there is no disjoint
   second window of 600; the halves are the disjoint test (Orion's review of PR #4348, Q2).
   Pass: the in-sample 600 AND the forward out-of-sample rate both in 1 to 15 percent. Either one
   outside the band blocks the deploy.
The third part of check 13, the check-hop hit rate, is Hub's eval:
services/orion-hub/evals/run_lived_gist_check_eval.py (it moved there, next to the producer, after
Orion's review of PR #4320).

Usage (from the repo root):
  python3 services/orion-cortex-exec/evals/run_lived_relevance_eval.py --part pick --part fire
  python3 services/orion-cortex-exec/evals/run_lived_relevance_eval.py --fixtures-only   # no network

Exit 0 when every part that ran passed, 1 when one failed, 2 when a part could not run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SERVICE = HERE.parent
REPO = SERVICE.parent.parent
for p in (str(REPO), str(SERVICE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.lived_relevance import (  # noqa: E402
    CENTER_N,
    LIVED_RELEVANCE_MIN_SCORE,
    LivedRelevance,
    candidates_from_ctx,
    http_embedder,
)
from orion.world_pulse_read.resonance_similarity import center, dot, mean_vector  # noqa: E402

FIXTURES = HERE / "fixtures" / "lived_relevance_probes.json"
DEFAULT_DB = os.environ.get("LIVED_EVAL_DATABASE_URL", "postgresql://postgres:postgres@localhost:55432/conjourney")
DEFAULT_EMBED = os.environ.get("LIVED_EVAL_EMBED_URL", "http://localhost:8320/embedding")
FIRE_WINDOW = 300
STOP = set("a an and are am be do does for have here how i in is it me more my not of on or the this to "
           "what when where which who whom why with would you your".split())


def load_fixtures() -> dict[str, Any]:
    return json.loads(FIXTURES.read_text(encoding="utf-8"))


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP and len(w) > 2}


def check_fixtures(fx: dict[str, Any], questions: dict[str, str]) -> list[str]:
    """Shape errors in the fixture file. The "avoiding" probes must share no content word with
    their question; that is what makes them a test of meaning rather than shared words."""
    errors = []
    if sum(len(v) for v in fx["related_themed"].values()) != 21:
        errors.append("related_themed must hold 21 messages")
    if sum(len(v) for v in fx["related_avoiding"].values()) != 14:
        errors.append("related_avoiding must hold 14 messages")
    if len(fx["unrelated"]) != 20:
        errors.append("unrelated must hold 20 messages")
    for qid, probes in fx["related_avoiding"].items():
        q = content_words(questions.get(qid, ""))
        for probe in probes:
            shared = q & content_words(probe)
            if shared:
                errors.append(f"{qid}: an avoiding probe shares {sorted(shared)} with its question")
    return errors


def pinned_questions() -> dict[str, str]:
    from orion.curiosity.self_question_pool import load_seed_questions, rendered_lived_question_ids

    seed = {q.question_id: q for q in load_seed_questions()}
    return {qid: seed[qid].text for qid in rendered_lived_question_ids()}


def live_gists(database_url: str, questions: dict[str, str]) -> dict[str, str]:
    """Current gist text per question, by the reader's pairing rule. Read-only."""
    from sqlalchemy import create_engine, text

    from orion.curiosity.self_inquiry import GIST_STATE_CURRENT, current_gist, lived_gist_concept_id

    out: dict[str, str] = {}
    engine = create_engine(database_url)
    with engine.connect() as conn:
        for qid in questions:
            answer = conn.execute(text(
                "SELECT entry_id FROM self_concept_history WHERE concept_id = :c ORDER BY created_at DESC LIMIT 1"
            ), {"c": f"self:lived:{qid}"}).first()
            rows = conn.execute(text(
                "SELECT entry_id, content, evidence_refs FROM self_concept_history WHERE concept_id = :c "
                "ORDER BY created_at DESC LIMIT 1"
            ), {"c": lived_gist_concept_id(qid)}).mappings().all()
            state, row = current_gist(answer[0] if answer else "", [dict(r) for r in rows])
            if state == GIST_STATE_CURRENT and row:
                out[qid] = str(row["content"] or "")
    engine.dispose()
    return out


def sql_loader(database_url: str):
    async def load() -> list[str]:
        from sqlalchemy import create_engine, text

        from app.lived_relevance import CENTER_SQL

        def _read() -> list[str]:
            engine = create_engine(database_url)
            try:
                with engine.connect() as conn:
                    return [str(r[0]) for r in conn.execute(text(CENTER_SQL), {"n": CENTER_N}).all() if r[0]]
            finally:
                engine.dispose()

        return await asyncio.to_thread(_read)

    return load


async def build(embed_url: str, database_url: str, questions: dict[str, str], gists: dict[str, str]):
    embed = http_embedder(embed_url)
    rel = LivedRelevance(embed=embed, load_messages=sql_loader(database_url), model="BAAI/bge-large-en-v1.5")
    answers = [{"question_id": qid, "question_text": text, "gist": gists.get(qid, ""),
                "gist_state": "current" if qid in gists else "missing", "content": "x"}
               for qid, text in questions.items()]
    cands = candidates_from_ctx({"orion_lived_answers": answers})
    for c in cands:
        rel._cand[c["_hash"]] = await embed(c["_candidate"], 15.0)
    state = await rel._build(previous=None)
    if state is None:
        raise RuntimeError("center build failed")
    return rel, cands, state, embed


async def score_probes(rel, cands, mean, embed, probes: list[str]) -> list[tuple[str, float]]:
    out = []
    for text in probes:
        vec = await embed(text, 15.0)
        best, score = rel.best(vec, cands, mean)
        out.append((best["question_id"], score))
    return out


async def part_pick_and_fire(args, fx, questions, parts) -> dict[str, Any]:
    gists = live_gists(args.database_url, questions)
    rel, cands, state, embed = await build(args.embed_url, args.database_url, questions, gists)
    report: dict[str, Any] = {"center_n": state.n, "gists_live": len(gists), "candidates": len(cands),
                              "threshold": LIVED_RELEVANCE_MIN_SCORE}
    t = LIVED_RELEVANCE_MIN_SCORE
    if "pick" in parts:
        res = {}
        for name, need in (("related_themed", 17), ("related_avoiding", 9)):
            hits, scores = 0, []
            for qid, probes in fx[name].items():
                for best, score in await score_probes(rel, cands, state.mean, embed, probes):
                    scores.append(score if best == qid else None)
                    hits += int(best == qid and score >= t)
            right = [s for s in scores if s is not None]
            res[name] = {"hits": hits, "of": len(scores), "need": need, "pass": hits >= need,
                         "top1_right": len(right),
                         "right_score_p50": round(statistics.median(right), 3) if right else None}
        un = await score_probes(rel, cands, state.mean, embed, fx["unrelated"])
        fired = sum(1 for _q, s in un if s >= t)
        med = statistics.median(s for _q, s in un)
        res["unrelated"] = {"fired": fired, "of": len(un), "median": round(med, 3),
                            "pass": fired <= 1 and med <= 0.12}
        report["pick"] = res
    if "fire" in parts:
        report["fire"] = fire_rates(rel._build_vecs, [rel._cand[c["_hash"]] for c in cands], state.mean, t)
    return report


def rate(vecs, cand_vecs, mean, threshold: float) -> float:
    """Share of ``vecs`` whose best centered score against ``cand_vecs`` is >= ``threshold``."""
    cvecs = [center(c, mean) for c in cand_vecs]
    fired = sum(1 for v in vecs if max(dot(center(v, mean), c) for c in cvecs) >= threshold)
    return fired / max(1, len(vecs))


def in_band(r: float) -> bool:
    return 0.01 <= r <= 0.15


def fire_rates(vecs_newest_first, cand_vecs, mean_all, threshold: float) -> dict[str, Any]:
    """In-sample and out-of-sample fire rates (see the module docstring, part 2)."""
    newer, older = vecs_newest_first[:FIRE_WINDOW], vecs_newest_first[FIRE_WINDOW:]
    r600 = rate(vecs_newest_first, cand_vecs, mean_all, threshold)
    out: dict[str, Any] = {
        "in_sample_all": round(r600, 4), "in_sample_newest_300": round(rate(newer, cand_vecs, mean_all, threshold), 4),
        "n_newer": len(newer), "n_older": len(older),
    }
    forward = backward = None
    if newer and older:
        forward = rate(newer, cand_vecs, mean_vector(older), threshold)
        backward = rate(older, cand_vecs, mean_vector(newer), threshold)
        out.update(oos_forward_older_center_newer_msgs=round(forward, 4),
                   oos_backward_newer_center_older_msgs=round(backward, 4))
    out["band_check_would_be_on"] = in_band(r600)
    out["pass"] = in_band(r600) and forward is not None and in_band(forward)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", action="append", choices=("pick", "fire"))
    ap.add_argument("--fixtures-only", action="store_true", help="check the fixture file and exit")
    ap.add_argument("--database-url", default=DEFAULT_DB)
    ap.add_argument("--embed-url", default=DEFAULT_EMBED)
    args = ap.parse_args(argv)
    fx = load_fixtures()
    questions = pinned_questions()
    errors = check_fixtures(fx, questions)
    if errors:
        print(json.dumps({"fixture_errors": errors}, indent=2))
        return 2
    if args.fixtures_only:
        print(json.dumps({"fixtures": "ok", "questions": len(questions)}))
        return 0
    parts = args.part or ["pick", "fire"]
    report: dict[str, Any] = {}
    code = 0
    if {"pick", "fire"} & set(parts):
        try:
            report.update(asyncio.run(part_pick_and_fire(args, fx, questions, parts)))
        except Exception as exc:  # noqa: BLE001
            report["pick_fire_error"] = f"{type(exc).__name__}: {exc}"
            code = 2
    print(json.dumps(report, indent=2))
    if code:
        return code
    passes = [v["pass"] for v in (report.get("pick") or {}).values()]
    passes += [report["fire"]["pass"]] if "fire" in report else []
    return 0 if all(passes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
