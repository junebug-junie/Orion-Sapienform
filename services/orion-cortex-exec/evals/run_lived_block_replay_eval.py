#!/usr/bin/env python3
"""Replay eval: did the lived block change what Orion said? (spec check 14).

Dry run (``--dry-run``): read-only setup. Scores Juniper Hub turns, builds the three
prompt arms, validates one ``CortexClientRequest`` per arm, sends none.

Generation (default): for each picked turn and arm, sends that request over
``orion:cortex:request`` (verb ``chat_quick``, recall off), embeds the replies, and
reports via ``summarize()`` (median use diff, sign test p, drift vs two no-block
samples, reply lengths). Numbers only — no Juniper message text.

This is a PROXY for the live motor path: ``chat_quick`` replaces the first system
message with its own template, so the arm motor prompt rides as a second system
message. Live turns go through ``fcc_motor``. The result JSON says so.

Arms:
  A  no lived block (stored motor prompt minus old lived lines)
  B  gists only
  C  gists + picked full answer (above-threshold turns only; below uses B==gists)

For below-threshold turns, arm A is also sampled a second time (A2) so
``drift_seed_vs_seed_p50`` has a normal-variation yardstick. Sampling seed is not
forwarded through cortex ``chat_quick`` → gateway today; A2 is a second independent
call at the same defaults.

Usage (repo root):
  python3 services/orion-cortex-exec/evals/run_lived_block_replay_eval.py --dry-run
  ORION_BUS_URL=redis://<bus-host>:6379/0 \\
    python3 services/orion-cortex-exec/evals/run_lived_block_replay_eval.py --days 180
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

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
CORTEX_REQUEST_CHANNEL = "orion:cortex:request"
CORTEX_RESULT_PREFIX = "orion:cortex:result"
DEFAULT_RPC_TIMEOUT_SEC = 180.0
HOLDER = "lived-block-replay-eval"
# First system slot is overwritten by executor._build_hop_messages (rendered
# chat_quick.j2); arm prompt must be second so it still reaches the model.
_TEMPLATE_PLACEHOLDER = "lived-replay-eval:chat_quick-template-slot"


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


def build_request(arm_prompt: str, message: str, *, corr: str, seed: int | None = None):
    """The cortex request the generation run sends for one arm.

    ``_build_hop_messages`` replaces the first system message with the rendered
    ``chat_quick.j2`` template, so the arm motor prompt is the second system
    message (still on the model input).
    """
    from orion.core.bus.bus_schemas import LLMMessage
    from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective

    options: dict[str, Any] = {}
    if seed is not None:
        options["seed"] = int(seed)
    return CortexClientRequest(
        mode="brain", verb_name=REPLY_VERB, recall=RecallDirective(enabled=False),
        options=options,
        context=CortexClientContext(
            messages=[
                LLMMessage(role="system", content=_TEMPLATE_PLACEHOLDER),
                LLMMessage(role="system", content=arm_prompt),
                LLMMessage(role="user", content=message),
            ],
            raw_user_text=message, user_message=message, session_id=f"lived-replay-eval:{corr}",
            metadata={"eval": HOLDER, "arm_corr": corr},
        ),
    )


def extract_reply_text(payload: Any) -> str:
    """Model text from a CortexClientResult-shaped payload. Numbers path only."""
    if not isinstance(payload, dict):
        return ""
    if payload.get("ok") is False:
        return ""
    for field in ("final_text", "text", "content"):
        val = payload.get(field)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for step in reversed(payload.get("steps") or []):
        result = (step or {}).get("result") or {}
        if not isinstance(result, dict):
            continue
        for block in result.values():
            content = (block or {}).get("content") if isinstance(block, dict) else None
            if isinstance(content, str) and content.strip():
                return content.strip()
    return ""


async def send_cortex_request(
    bus: Any,
    req: Any,
    *,
    timeout_sec: float = DEFAULT_RPC_TIMEOUT_SEC,
    request_channel: str = CORTEX_REQUEST_CHANNEL,
    result_prefix: str = CORTEX_RESULT_PREFIX,
) -> str:
    """Publish one ``CortexClientRequest`` and return the reply text (or "")."""
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    corr = uuid4()
    reply = f"{result_prefix}:{corr}"
    env = BaseEnvelope(
        kind="cortex.orch.request",
        source=ServiceRef(name=HOLDER, version="0.1.0", node="eval"),
        correlation_id=corr,
        reply_to=reply,
        payload=req.model_dump(mode="json"),
    )
    msg = await bus.rpc_request(request_channel, env, reply_channel=reply, timeout_sec=timeout_sec)
    decoded = bus.codec.decode(msg.get("data"))
    if not decoded.ok:
        raise RuntimeError(f"cortex RPC decode failed: {decoded.error}")
    payload = decoded.envelope.payload
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump(mode="json")
    return extract_reply_text(payload)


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


def _reply_len_report(lengths: dict[str, list[int]]) -> dict[str, Any]:
    return {k: _pct(v) for k, v in lengths.items()}


async def _load_arms(args) -> dict[str, Any]:
    """Shared dry-run / generation setup. Returns turns, arms, center mean, embedder, meta."""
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

    prepared: list[dict[str, Any]] = []
    stripped, anchors, full_added = [], 0, 0
    for turn in above + below:
        picked = turn in above
        a, n_old = strip_old_lived_lines(turn["motor_prompt"])
        stripped.append(n_old)
        b, ok_b = insert_lived_block(a, lived_gist_lines(gist_items))
        full = None
        if picked and turn["best"] in answers:
            ans = answers[turn["best"]]
            full = {"question_id": turn["best"], "text": fit_to_budget(ans["text"].strip(), FULL_TEXT_CAP),
                    "written_at": ans["written_at"]}
        c, ok_c = insert_lived_block(a, lived_gist_lines(gist_items, full))
        anchors += int(ok_b and ok_c)
        full_added += int(len(c) > len(b))
        prepared.append({
            "correlation_id": turn["correlation_id"],
            "message": turn["message"],
            "picked": picked,
            "best": turn["best"],
            "score": turn["score"],
            "margin": turn["margin"],
            "full_text": (full or {}).get("text") if full else None,
            "arms": {"A_none": a, "B_gists": b, "C_gists_full": c},
        })
    meta = {
        "threshold": t, "center_n": state.n, "gists_live": len(gists),
        "days": args.days, "juniper_turns_with_motor_prompt": len(turns),
        "at_or_above_threshold": sum(1 for x in turns if x["score"] >= t),
        "picked_set": len(above), "below_set": len(below), "full_answer_inserted": full_added,
        "picked_margins": margin_report([x for x in turns if x["score"] >= t]),
        "min_possible_sign_test_p": round(sign_test_p([1.0] * len(above)), 4),
        "old_lived_lines_stripped_per_turn": _pct(stripped),
        "who_you_are_anchor_found": f"{anchors}/{len(above) + len(below)}",
        "note": ("arm B equals arm A until gists exist (run after the backfill)" if not gists else ""),
    }
    return {
        "prepared": prepared, "mean": state.mean, "embed": embed, "meta": meta,
        "above": above, "below": below, "answers": answers,
    }


async def dry_run(args) -> dict[str, Any]:
    data = await _load_arms(args)
    sizes: dict[str, list[int]] = {"A_none": [], "B_gists": [], "C_gists_full": []}
    built = 0
    for turn in data["prepared"]:
        for name, prompt in turn["arms"].items():
            sizes[name].append(len(prompt))
            build_request(prompt, turn["message"], corr=f"{turn['correlation_id']}:{name}")
            built += 1
    return {
        "dry_run": True, **data["meta"],
        "prompt_chars_per_arm": {k: _pct(v) for k, v in sizes.items()},
        "requests_built_and_validated": built, "requests_sent": 0, "reply_verb": REPLY_VERB,
    }


async def generate(args) -> dict[str, Any]:
    """Send each arm, embed replies, report check-14 numbers. No message text in the result."""
    from orion.core.bus.async_service import OrionBusAsync

    bus_url = (args.bus_url or os.environ.get("ORION_BUS_URL") or "").strip()
    if not bus_url:
        raise SystemExit(
            "ORION_BUS_URL is not set (or pass --bus-url). Generation sends over the real bus "
            "(redis://<tailscale-node-ip>:6379/0)."
        )

    data = await _load_arms(args)
    # Spec pass needs p < 0.05; with n picked turns the floor is 1/2^n.
    if data["meta"]["min_possible_sign_test_p"] >= 0.05:
        raise SystemExit(
            f"picked_set={data['meta']['picked_set']} over --days {args.days} cannot reach "
            f"sign-test p < 0.05 (floor={data['meta']['min_possible_sign_test_p']}). "
            "Use --days 180 (issue #4341), or --dry-run."
        )
    embed = data["embed"]
    mean = data["mean"]
    bus = OrionBusAsync(url=bus_url)
    await bus.connect()

    use_diffs: list[float] = []
    drift: list[float] = []
    seed_drift: list[float] = []
    reply_lens: dict[str, list[int]] = {"A_none": [], "B_gists": [], "C_gists_full": [], "A2_none": []}
    sent = 0
    empty = 0
    errors = 0

    n_turns = len(data["prepared"])
    try:
        for ti, turn in enumerate(data["prepared"], start=1):
            replies: dict[str, str] = {}
            arm_plan = [("A_none", turn["arms"]["A_none"], None),
                        ("B_gists", turn["arms"]["B_gists"], None),
                        ("C_gists_full", turn["arms"]["C_gists_full"], None)]
            if not turn["picked"]:
                arm_plan.append(("A2_none", turn["arms"]["A_none"], 2))  # second sample; seed may not reach gateway
            print(
                f"[lived-replay] turn {ti}/{n_turns} picked={turn['picked']} "
                f"best={turn['best']} arms={len(arm_plan)}",
                file=sys.stderr, flush=True,
            )
            for name, prompt, seed in arm_plan:
                corr = f"{turn['correlation_id']}:{name}"
                req = build_request(prompt, turn["message"], corr=corr, seed=seed)
                try:
                    text = await send_cortex_request(bus, req, timeout_sec=args.timeout_sec)
                except Exception as exc:  # noqa: BLE001 — count and continue; numbers still report
                    errors += 1
                    text = ""
                    print(f"[lived-replay] send_error arm={name} err={type(exc).__name__}",
                          file=sys.stderr, flush=True)
                sent += 1
                if not text:
                    empty += 1
                replies[name] = text
                reply_lens[name].append(len(text))
                print(f"[lived-replay] arm={name} reply_chars={len(text)} sent={sent}",
                      file=sys.stderr, flush=True)

            async def _vec(text: str):
                if not text:
                    return None
                return await embed(text[:3000], 15.0)

            if turn["picked"] and turn.get("full_text"):
                va = await _vec(replies.get("A_none", ""))
                vc = await _vec(replies.get("C_gists_full", ""))
                vf = await _vec(turn["full_text"])
                if va is not None and vc is not None and vf is not None:
                    use_diffs.append(
                        centered_similarity(vc, vf, mean) - centered_similarity(va, vf, mean)
                    )

            if not turn["picked"]:
                va = await _vec(replies.get("A_none", ""))
                vb = await _vec(replies.get("B_gists", ""))
                va2 = await _vec(replies.get("A2_none", ""))
                if va is not None and vb is not None:
                    drift.append(centered_similarity(vb, va, mean))
                if va is not None and va2 is not None:
                    seed_drift.append(centered_similarity(va, va2, mean))
    finally:
        await bus.close()

    report = summarize(use_diffs, drift, seed_drift)
    return {
        "dry_run": False, **data["meta"], **report,
        "use_diffs_n": len(use_diffs), "drift_n": len(drift), "seed_drift_n": len(seed_drift),
        "reply_chars_per_arm": _reply_len_report(reply_lens),
        "requests_sent": sent, "replies_empty": empty, "send_errors": errors,
        "reply_verb": REPLY_VERB,
        "proxy": (
            "cortex verb chat_quick adds its own template (first system message); "
            "the arm motor prompt is the second system message. Live turns go through fcc_motor. "
            "A2 is a second independent no-block sample (seed is not forwarded through chat_quick "
            "to the gateway today)."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    import run_lived_relevance_eval as ev

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true",
                    help="setup only: build and validate requests, send none")
    ap.add_argument("--days", type=int, default=None,
                    help="look-back window for Juniper turns (default: 30 dry-run, 180 generation)")
    ap.add_argument("--database-url", default=ev.DEFAULT_DB)
    ap.add_argument("--embed-url", default=ev.DEFAULT_EMBED)
    ap.add_argument("--bus-url", default=os.environ.get("ORION_BUS_URL", ""),
                    help="Redis bus URL (default ORION_BUS_URL)")
    ap.add_argument("--timeout-sec", type=float, default=DEFAULT_RPC_TIMEOUT_SEC,
                    help="per-arm cortex RPC timeout")
    args = ap.parse_args(argv)
    if args.days is None:
        args.days = 30 if args.dry_run else 180
    if args.dry_run:
        out = asyncio.run(dry_run(args))
    else:
        out = asyncio.run(generate(args))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
