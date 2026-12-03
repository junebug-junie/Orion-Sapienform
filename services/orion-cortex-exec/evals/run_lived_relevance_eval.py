#!/usr/bin/env python3
"""Lived relevance eval (spec 2026-12-02-lived-answers-gist-and-relevance-design.md, check 13).

Three parts. Every output is a count or a score. No message text is printed or saved.

1. Pick accuracy (`--part pick`, needs vector-host and read-only Postgres). The center is built
   exactly as cortex-exec builds it: the newest 600 Hub messages, mean of their bge vectors. The
   candidates are the live pinned questions plus each one's current gist, when there is one. The
   probe messages are the committed fixtures (evals/fixtures/lived_relevance_probes.json), written
   for this eval, never real messages. Pass:
     - themed related messages: right answer is top-1 and at or above the threshold on >= 17 of 21
     - related messages that avoid every content word of their question: same, on >= 9 of 14
     - unrelated messages: fire on <= 1 of 20, median best score <= 0.12
2. Live fire rate (`--part fire`, same inputs). Share of Juniper's newest 300 Hub messages whose best
   centered score is at or above the threshold, and the same over all 600 (the number the
   cortex-exec band check computes). Pass: 1 to 15 percent.
3. Check hop (`--part check`, needs Hub with the gist flag on). Ten answer/gist pairs where the gist
   drops a negation, a hedge or a condition, and ten faithful pairs. Each goes through Hub's
   `POST /curiosity/api/self-inquiry/gist-check-eval`: the live check prompt, lane and parser.
   Reported: how often Orion said "yes" (the gist changed the meaning) on each set. Pass: >= 7 of
   10 caught, <= 2 of 10 false alarms. Below that the meaning check is weak and is not a guard.

Usage (from the repo root):
  python3 services/orion-cortex-exec/evals/run_lived_relevance_eval.py --part pick --part fire
  python3 services/orion-cortex-exec/evals/run_lived_relevance_eval.py --part check --hub-url http://localhost:8080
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
import urllib.error
import urllib.request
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
from orion.world_pulse_read.resonance_similarity import center, dot  # noqa: E402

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
    pairs = fx["check_pairs"]
    if len(pairs["meaning_dropped"]) != 10 or len(pairs["faithful"]) != 10:
        errors.append("check_pairs needs 10 meaning_dropped and 10 faithful")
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
        newest = rel._build_vecs[:FIRE_WINDOW]
        cvecs = [center(rel._cand[c["_hash"]], state.mean) for c in cands]

        def rate(vecs):
            return sum(1 for v in vecs if max(dot(center(v, state.mean), c) for c in cvecs) >= t) / max(1, len(vecs))

        r300, r600 = rate(newest), rate(rel._build_vecs)
        report["fire"] = {"newest_300": round(r300, 4), "all_600": round(r600, 4),
                          "pass": 0.01 <= r300 <= 0.15, "band_check_would_be_on": 0.01 <= r600 <= 0.15}
    return report


def post_json(url: str, body: dict, timeout: float = 600.0) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read() or b"{}")
        except ValueError:
            return exc.code, {}


def part_check(args, fx, post=post_json) -> dict[str, Any]:
    url = args.hub_url.rstrip("/") + "/curiosity/api/self-inquiry/gist-check-eval"
    out: dict[str, Any] = {}
    for name in ("meaning_dropped", "faithful"):
        yes = no = other = 0
        outcomes: dict[str, int] = {}
        for pair in fx["check_pairs"][name]:
            status, body = post(url, {"answer": pair["answer"], "gist": pair["gist"]})
            if status != 200:
                return {"error": f"hub answered {status} {body.get('reason') or body.get('outcome') or ''}".strip()}
            verdict = body.get("verdict")
            yes += verdict == "yes"
            no += verdict == "no"
            other += verdict not in ("yes", "no")
            outcomes[str(body.get("outcome"))] = outcomes.get(str(body.get("outcome")), 0) + 1
        out[name] = {"said_yes": yes, "said_no": no, "unparsed_or_failed": other, "of": 10, "outcomes": outcomes}
    out["pass"] = out["meaning_dropped"]["said_yes"] >= 7 and out["faithful"]["said_yes"] <= 2
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", action="append", choices=("pick", "fire", "check"))
    ap.add_argument("--fixtures-only", action="store_true", help="check the fixture file and exit")
    ap.add_argument("--database-url", default=DEFAULT_DB)
    ap.add_argument("--embed-url", default=DEFAULT_EMBED)
    ap.add_argument("--hub-url", default=os.environ.get("HUB_URL", "http://localhost:8080"))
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
    if "check" in parts:
        report["check"] = part_check(args, fx)
        if "error" in report["check"]:
            code = 2
    print(json.dumps(report, indent=2))
    if code:
        return code
    passes = [v["pass"] for v in (report.get("pick") or {}).values()]
    passes += [report["fire"]["pass"]] if "fire" in report else []
    passes += [report["check"]["pass"]] if "check" in report else []
    return 0 if all(passes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
