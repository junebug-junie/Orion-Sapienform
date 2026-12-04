#!/usr/bin/env python3
"""Replay eval: did the lived block change what Orion said? (spec check 14). DRY RUN ONLY.

What the dry run does, read-only, and prints as numbers only:

1. Takes Juniper's Hub turns of the last ``--days`` (default 30, the spec's window) that have a stored motor prompt
   (`chat_history_log` source hub_orion joined to the `motor_boot` row of `cockpit_turn_sighting`).
2. Scores each message with the relevance pick, built exactly as eval 13 builds it (center of the
   newest 600 messages; candidates = pinned question + live gist). Keeps the 20 highest at or above
   the threshold and the 20 newest below it.
3. Renders three arms per turn from the stored motor prompt:
     A  no lived block: the stored prompt minus today's seven "- In my own words (lived / ...)" lines
     B  gists only:     A plus the gist block where patch 2 renders it (after the self-definition and
                        Orion's origin page, before the authored identity bullets)
     C  gists + full:   B plus the picked full answer (`lived_gist_lines`, the live renderer)
4. Builds and validates one `CortexClientRequest` per arm (3 x 40), and sends none.

Generation is not built here (ticketed). When it runs, each reply comes from a cortex chat verb
with the arm prompt as the system message. That is a PROXY for the live motor path: the cortex
verb adds its own template, while a live turn goes through fcc_motor. The analysis half
(`centered_similarity`, `sign_test_p`, `summarize`) is here and unit-tested so the generation patch
only adds the bus call.

Usage (repo root): python3 services/orion-cortex-exec/evals/run_lived_block_replay_eval.py --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
SERVICE = HERE.parent
REPO = SERVICE.parent.parent
for p in (str(REPO), str(SERVICE), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

TURNS_SQL = """
SELECT c.correlation_id, c.prompt AS message, s.raw->>'prompt' AS motor_prompt, c.created_at
FROM chat_history_log c
JOIN cockpit_turn_sighting s ON s.correlation_id = c.correlation_id AND s.stage = 'motor_boot'
WHERE c.source = 'hub_orion' AND c.prompt IS NOT NULL AND length(c.prompt) BETWEEN 10 AND 3000
  AND c.created_at > now() - make_interval(days => :days) AND s.raw->>'prompt' IS NOT NULL
ORDER BY c.created_at DESC
"""
OLD_LIVED_PREFIX = "- In my own words (lived / "
N_PER_SET = 20
REPLY_VERB = "chat_quick"


def strip_old_lived_lines(prompt: str) -> tuple[str, int]:
    lines = prompt.split("\n")
    kept = [ln for ln in lines if not ln.startswith(OLD_LIVED_PREFIX)]
    return "\n".join(kept), len(lines) - len(kept)


def insert_lived_block(prompt: str, block: Sequence[str]) -> tuple[str, bool]:
    """Insert ``block`` inside WHO YOU ARE before the first authored identity bullet, which is where
    patch 2's `_who_you_are_lines` puts it. Falls back to just before RELATIONSHIP. Returns
    (prompt, anchor_found)."""
    if not block:
        return prompt, True
    lines = prompt.split("\n")
    try:
        start = lines.index("WHO YOU ARE")
    except ValueError:
        return prompt, False
    end = next((i for i in range(start + 1, len(lines)) if lines[i].isupper() and lines[i].strip()), len(lines))
    at = next((i for i in range(start + 1, end)
               if lines[i].startswith("- ") and not lines[i].startswith("- In my own words")), end)
    return "\n".join(lines[:at] + list(block) + lines[at:]), True


def centered_similarity(a: Sequence[float], b: Sequence[float], mean: Sequence[float]) -> float:
    from orion.world_pulse_read.resonance_similarity import center, dot

    return dot(center(a, mean), center(b, mean))


def sign_test_p(diffs: Sequence[float]) -> float:
    """One-sided exact sign test: P(at least k positives of n non-zero diffs | p = 0.5)."""
    nz = [d for d in diffs if d != 0]
    n = len(nz)
    if n == 0:
        return 1.0
    k = sum(1 for d in nz if d > 0)
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def summarize(picked_use_diffs: Sequence[float], drift: Sequence[float], seed_drift: Sequence[float]) -> dict:
    """The numbers the generation run reports (spec check 14)."""
    med = statistics.median(picked_use_diffs) if picked_use_diffs else 0.0
    p = sign_test_p(picked_use_diffs)
    return {
        "use_median_diff": round(med, 4), "use_sign_test_p": round(p, 4),
        "use_pass": med > 0 and p < 0.05,
        "drift_gists_vs_none_p50": round(statistics.median(drift), 4) if drift else None,
        "drift_seed_vs_seed_p50": round(statistics.median(seed_drift), 4) if seed_drift else None,
    }


def build_request(arm_prompt: str, message: str, *, corr: str):
    """The cortex request the generation run will send for one arm (validated, not sent)."""
    from orion.core.bus.bus_schemas import LLMMessage
    from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective

    return CortexClientRequest(
        mode="brain", verb_name=REPLY_VERB, recall=RecallDirective(enabled=False),
        context=CortexClientContext(
            messages=[LLMMessage(role="system", content=arm_prompt), LLMMessage(role="user", content=message)],
            raw_user_text=message, user_message=message, session_id=f"lived-replay-eval:{corr}",
        ),
    )


MARGIN_STEPS = (0.02, 0.05, 0.10)


def margin_report(fired: Sequence[dict]) -> dict[str, Any]:
    """For the turns at or above the threshold: each one's score, winner and runner-up gap, and how
    many would survive a minimum-margin rule (Orion's review of PR #4348, Q5). Numbers and
    question ids only."""
    margins = [x["margin"] for x in fired if x.get("margin") is not None]
    return {
        "turns": [{"best": x["best"], "score": round(x["score"], 4),
                   "margin": round(x["margin"], 4) if x.get("margin") is not None else None}
                  for x in sorted(fired, key=lambda x: -x["score"])],
        "margin_p50": round(statistics.median(margins), 4) if margins else None,
        "survive_min_margin": {str(m): sum(1 for v in margins if v >= m) for m in MARGIN_STEPS},
    }


def _pct(values: list[int]) -> dict:
    return {"p50": int(statistics.median(values)), "max": max(values)} if values else {}


async def dry_run(args) -> dict[str, Any]:
    from sqlalchemy import create_engine, text

    from orion.curiosity.self_question_pool import rendered_lived_question_ids
    from orion.substrate.relational.adapters.self_definition_ctx import lived_gist_lines
    from orion.text_fit import fit_to_budget
    from app.lived_relevance import FULL_TEXT_CAP, LIVED_RELEVANCE_MIN_SCORE
    import run_lived_relevance_eval as ev

    questions = ev.pinned_questions()
    gists = ev.live_gists(args.database_url, questions)
    rel, cands, state, embed = await ev.build(args.embed_url, args.database_url, questions, gists)
    engine = create_engine(args.database_url)
    with engine.connect() as conn:
        turns = [dict(r) for r in conn.execute(text(TURNS_SQL), {"days": args.days}).mappings().all()]
        answers = {}
        for qid in rendered_lived_question_ids():
            row = conn.execute(text(
                "SELECT content, created_at FROM self_concept_history WHERE concept_id = :c "
                "ORDER BY created_at DESC LIMIT 1"), {"c": f"self:lived:{qid}"}).first()
            if row:
                answers[qid] = {"text": str(row[0] or ""), "written_at": row[1].isoformat() if row[1] else None}
    engine.dispose()
    t = LIVED_RELEVANCE_MIN_SCORE
    for turn in turns:
        vec = await embed(turn["message"][:3000], 15.0)
        ranked = rel.ranked(vec, cands, state.mean)
        turn["best"], turn["score"] = ranked[0][0]["question_id"], ranked[0][1]
        turn["margin"] = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else None
    above = sorted((x for x in turns if x["score"] >= t), key=lambda x: -x["score"])[:N_PER_SET]
    below = [x for x in turns if x["score"] < t][:N_PER_SET]
    gist_items = [{"question_id": q, "gist": g} for q, g in gists.items()]
    sizes: dict[str, list[int]] = {"A_none": [], "B_gists": [], "C_gists_full": []}
    stripped, anchors, built, full_added = [], 0, 0, 0
    for turn in above + below:
        a, n_old = strip_old_lived_lines(turn["motor_prompt"])
        stripped.append(n_old)
        b, ok_b = insert_lived_block(a, lived_gist_lines(gist_items))
        full = None
        if turn in above and turn["best"] in answers:
            ans = answers[turn["best"]]
            full = {"question_id": turn["best"], "text": fit_to_budget(ans["text"].strip(), FULL_TEXT_CAP),
                    "written_at": ans["written_at"]}
        c, ok_c = insert_lived_block(a, lived_gist_lines(gist_items, full))
        anchors += int(ok_b and ok_c)
        full_added += int(len(c) > len(b))
        for name, prompt in (("A_none", a), ("B_gists", b), ("C_gists_full", c)):
            sizes[name].append(len(prompt))
            build_request(prompt, turn["message"], corr=f"{turn['correlation_id']}:{name}")
            built += 1
    return {
        "dry_run": True, "threshold": t, "center_n": state.n, "gists_live": len(gists),
        "days": args.days, "juniper_turns_with_motor_prompt": len(turns),
        "at_or_above_threshold": sum(1 for x in turns if x["score"] >= t),
        "picked_set": len(above), "below_set": len(below), "full_answer_inserted": full_added,
        "picked_margins": margin_report([x for x in turns if x["score"] >= t]),
        "min_possible_sign_test_p": round(sign_test_p([1.0] * len(above)), 4),
        "old_lived_lines_stripped_per_turn": _pct(stripped),
        "who_you_are_anchor_found": f"{anchors}/{len(above) + len(below)}",
        "prompt_chars_per_arm": {k: _pct(v) for k, v in sizes.items()},
        "requests_built_and_validated": built, "requests_sent": 0, "reply_verb": REPLY_VERB,
        "note": ("arm B equals arm A until gists exist (run after the backfill)" if not gists else ""),
    }


def main(argv: list[str] | None = None) -> int:
    import run_lived_relevance_eval as ev

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", required=True,
                    help="required: generation is not built yet (see the PR report's ticket)")
    ap.add_argument("--days", type=int, default=30, help="look-back window for Juniper turns (spec: 30)")
    ap.add_argument("--database-url", default=ev.DEFAULT_DB)
    ap.add_argument("--embed-url", default=ev.DEFAULT_EMBED)
    args = ap.parse_args(argv)
    print(json.dumps(asyncio.run(dry_run(args)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
