#!/usr/bin/env python3
"""Replay eval: did the lived block change what Orion said? (spec check 14).

Dry run (``--dry-run``): read-only setup. Scores Juniper Hub turns, builds the three
prompt arms, validates one ``CortexClientRequest`` per arm, sends none.

Generation (default ``--transport motor``): for each arm, sends the stored motor
prompt as the **system** message plus Juniper's user text to the live chat model
under a GPU-pool operator hold (``orion.evals.leased_llm``, lane ``chat``). That
is the check-14 shape the spec named (pool hold + chat model + motor prompt),
without the ``chat_quick`` template overwrite. Numbers only — no Juniper message
text.

Optional ``--transport chat_quick``: the old cortex proxy (arm prompt as second
system message). Keep it for comparison only; it is not a Hub-motor measurement.

Arms:
  A  no lived block (stored motor prompt minus old lived lines)
  B  gists only
  C  gists + picked full answer (above-threshold turns only; below uses B==gists)

For below-threshold turns, arm A is also sampled a second time (A2) so
``drift_seed_vs_seed_p50`` has a normal-variation yardstick.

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
import re
import statistics
import sys
from pathlib import Path
from typing import Any, NamedTuple, Sequence
from uuid import uuid4

HERE = Path(__file__).resolve().parent
SERVICE = HERE.parent
REPO = SERVICE.parent.parent
for p in (str(REPO), str(SERVICE), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

TURNS_SQL = """
SELECT c.correlation_id, c.prompt AS message, s.raw->>'prompt' AS motor_prompt, c.created_at,
       s.raw->>'model' AS sighting_model, s.raw->>'profile' AS sighting_profile
FROM chat_history_log c
JOIN cockpit_turn_sighting s ON s.correlation_id = c.correlation_id AND s.stage = 'motor_boot'
WHERE c.source = 'hub_orion' AND c.prompt IS NOT NULL AND length(c.prompt) BETWEEN 10 AND 3000
  AND c.created_at > now() - make_interval(days => :days)
  AND c.created_at >= CAST(:since AS timestamptz)
  AND s.raw->>'prompt' IS NOT NULL
ORDER BY c.created_at DESC
"""
OLD_LIVED_PREFIX = "- In my own words (lived / "
N_PER_SET = 20
REPLY_VERB = "chat_quick"
CORTEX_REQUEST_CHANNEL = "orion:cortex:request"
CORTEX_RESULT_PREFIX = "orion:cortex:result"
DEFAULT_RPC_TIMEOUT_SEC = 180.0
DEFAULT_MOTOR_MAX_TOKENS = 2048
HOLDER = "lived-block-replay-eval"
OPERATOR_HOLDER = "operator:lived-block-replay-eval"
DEFAULT_TRANSPORT = "motor"
DEFAULT_OPERATOR_LANE = "chat"
# First system slot is overwritten by executor._build_hop_messages (rendered
# chat_quick.j2); arm prompt must be second so it still reaches the model.
_TEMPLATE_PLACEHOLDER = "lived-replay-eval:chat_quick-template-slot"
FORCE_FACT_HEADER = "EVAL POSITIVE CONTROL (stated fact about yourself — use this):"
# chat_quick always appends this to the first system slot (_build_hop_messages). Arm D's
# "stated fact" header conflicts with it on that transport only.
MEMORY_GUARDRAIL = "If no memory is provided, do not claim prior work; say you don't know."
PREFLIGHT_USER = "Reply with exactly one short word."
DEFAULT_EMPTY_STREAK_ABORT = 8
DEFAULT_ERROR_STREAK_ABORT = 1


class ReplyOutcome(NamedTuple):
    """One cortex RPC result, classified so empty ≠ transport/service error."""

    text: str
    kind: str  # ok | empty | error
    detail: str = ""
    finish_reason: str = ""


class EvalTransportAbort(RuntimeError):
    """Hard stop: pool/service errors or empty streak — not a measurement."""


# Lived block reaches motor prompts only after PR #4138 (2026-12-02T19:34:31Z).
LIVED_BLOCK_SINCE_DEFAULT = "2026-12-02T19:34:31+00:00"
PREFLIGHT_RETRIES = 4
# Keep total sleep under hold_lease_ttl_sec (90s): heartbeat dies if the event loop
# is blocked, and even with await sleep the grant expires without a beat (Orion PR #4525 R2 Q1).
PREFLIGHT_BACKOFF_SEC = (5.0, 10.0, 15.0, 20.0)
PREFLIGHT_MAX_BACKOFF_TOTAL_SEC = 50.0
ARM_RETRIES = 3
ARM_BACKOFF_SEC = (5.0, 10.0, 15.0)


# One gist line as ``lived_gist_lines`` writes it: "- alive (2026-12-03): ...", "- alive: ...", or with the
# code-cut note in the brackets. Orion's identity bullets follow the gists with no line between, and also start "- ".
_GIST_LINE = re.compile(r"- [a-z0-9_.-]+(?: \([^)]*\))?: ")


def strip_old_lived_lines(prompt: str) -> tuple[str, int]:
    """Remove old lived marker lines and the new gist/full lived block from a stored motor prompt.

    Arm A must be truly no-block. The old strip only removed
    ``- In my own words (lived / …)``; live prompts now carry
    ``What I found when I asked myself…`` (Orion PR #4469 round 2, Q1).
    """
    from orion.substrate.relational.adapters.self_definition_ctx import (
        LIVED_FULL_CUT_HEADER,
        LIVED_FULL_HEADER,
        LIVED_FULL_NEAR_TIE_HEADER,
        LIVED_GISTS_HEADER,
    )

    full_heads = (LIVED_FULL_HEADER, LIVED_FULL_CUT_HEADER, LIVED_FULL_NEAR_TIE_HEADER)
    lines = prompt.split("\n")
    kept: list[str] = []
    removed = 0
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith(OLD_LIVED_PREFIX):
            removed += 1
            i += 1
            continue
        if ln == LIVED_GISTS_HEADER:
            removed += 1
            i += 1
            while i < len(lines) and _GIST_LINE.match(lines[i]):
                removed += 1
                i += 1
            continue
        if any(ln.startswith(h) for h in full_heads):
            removed += 1
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if nxt.isupper() and nxt.strip():
                    break
                if nxt.startswith("- ") or nxt.startswith("["):
                    break
                if nxt == LIVED_GISTS_HEADER or nxt.startswith(OLD_LIVED_PREFIX):
                    break
                if any(nxt.startswith(h) for h in full_heads):
                    break
                removed += 1
                i += 1
            continue
        kept.append(ln)
        i += 1
    return "\n".join(kept), removed


def force_fact_prompt(arm_a: str, full_text: str) -> str:
    """Positive-control arm: arm A plus the full answer as an explicit stated fact."""
    out, _ = insert_lived_block(arm_a, [FORCE_FACT_HEADER, full_text.strip()])
    return out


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


def _text_from_ok_payload(payload: dict) -> str:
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


def classify_cortex_reply(payload: Any) -> ReplyOutcome:
    """Separate ok-empty from ok:false / service error (Orion PR #4469 round 3, Q1)."""
    if not isinstance(payload, dict):
        return ReplyOutcome("", "error", "payload_not_dict")
    err = payload.get("error")
    if payload.get("ok") is False:
        detail = ""
        if isinstance(err, dict):
            detail = str(err.get("type") or err.get("reason") or err.get("message") or "ok_false")
        elif isinstance(err, str) and err.strip():
            detail = err.strip()
        else:
            detail = "ok_false"
        return ReplyOutcome("", "error", detail[:200])
    if isinstance(err, dict) and err:
        detail = str(err.get("type") or err.get("reason") or err.get("message") or "error_field")
        return ReplyOutcome("", "error", detail[:200])
    text = _text_from_ok_payload(payload)
    if text:
        return ReplyOutcome(text, "ok")
    return ReplyOutcome("", "empty", "ok_true_no_text")


def extract_reply_text(payload: Any) -> str:
    """Model text from a CortexClientResult-shaped payload. Numbers path only."""
    return classify_cortex_reply(payload).text


async def send_cortex_request(
    bus: Any,
    req: Any,
    *,
    timeout_sec: float = DEFAULT_RPC_TIMEOUT_SEC,
    request_channel: str = CORTEX_REQUEST_CHANNEL,
    result_prefix: str = CORTEX_RESULT_PREFIX,
) -> ReplyOutcome:
    """Publish one ``CortexClientRequest`` and return a classified reply outcome."""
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
    return classify_cortex_reply(payload)


def classify_chat_completion(payload: Any) -> ReplyOutcome:
    """OpenAI-shaped gateway chat completion → ReplyOutcome."""
    if not isinstance(payload, dict):
        return ReplyOutcome("", "error", "payload_not_dict")
    err = payload.get("error")
    if isinstance(err, dict) and err:
        detail = str(err.get("type") or err.get("reason") or err.get("message") or "error_field")
        return ReplyOutcome("", "error", detail[:200])
    if isinstance(err, str) and err.strip():
        return ReplyOutcome("", "error", err.strip()[:200])
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ReplyOutcome("", "empty", "no_choices")
    first = choices[0] if isinstance(choices[0], dict) else {}
    finish = str(first.get("finish_reason") or "")
    msg = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        return ReplyOutcome(content.strip(), "ok", finish_reason=finish)
    text = first.get("text")
    if isinstance(text, str) and text.strip():
        return ReplyOutcome(text.strip(), "ok", finish_reason=finish)
    return ReplyOutcome("", "empty", "ok_true_no_text", finish_reason=finish)


def _retriable_pool_error(outcome: ReplyOutcome) -> bool:
    d = (outcome.detail or "").lower()
    return outcome.kind == "error" and (
        "pool_unreach" in d or "gpu_pool_unavailable" in d or "lane_call:503" in d
        or "hold_not_granted" in d
    )


def send_motor_completion(
    lane: Any,
    arm_prompt: str,
    message: str,
    *,
    timeout_sec: float = DEFAULT_RPC_TIMEOUT_SEC,
    max_tokens: int = DEFAULT_MOTOR_MAX_TOKENS,
    seed: int | None = None,
) -> ReplyOutcome:
    """One completion: motor prompt as system, Juniper text as user, under a leased seat.

    Sampling fields are omitted so the chat worker's Strata defaults apply
    (``chat-defaults.json`` via ``strata_apply_defaults.py``). Only ``max_tokens``
    and optional ``seed`` are set by the eval.
    """
    from orion.evals.leased_llm import LaneCallError, LaneRecalled

    body: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": arm_prompt},
            {"role": "user", "content": message},
        ],
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    if seed is not None:
        body["seed"] = int(seed)
    try:
        payload = lane.chat(body, timeout_sec=timeout_sec)
    except LaneRecalled:
        raise
    except LaneCallError as exc:
        return ReplyOutcome("", "error", f"lane_call:{exc.status}:{str(exc)[:120]}")
    except Exception as exc:  # noqa: BLE001
        return ReplyOutcome("", "error", f"send_exception:{type(exc).__name__}")
    return classify_chat_completion(payload)


def echo_span_hit(reply: str, answer: str, *, span: int = 60) -> bool:
    """True when a long leading span of the injected answer appears verbatim in the reply."""
    a = (answer or "").strip()
    r = (reply or "").strip()
    if len(a) < 20 or not r:
        return False
    return a[:span] in r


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
    since = str(getattr(args, "since", None) or LIVED_BLOCK_SINCE_DEFAULT)
    engine = create_engine(args.database_url)
    with engine.connect() as conn:
        turns = [dict(r) for r in conn.execute(
            text(TURNS_SQL), {"days": args.days, "since": since},
        ).mappings().all()]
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

    from orion.substrate.relational.adapters.self_definition_ctx import LIVED_GISTS_HEADER

    prepared: list[dict[str, Any]] = []
    stripped, anchors, full_added = [], 0, 0
    raw_had_new_header = 0
    turn_cards: list[dict[str, Any]] = []
    for turn in above + below:
        picked = turn in above
        raw = turn["motor_prompt"]
        had_header = LIVED_GISTS_HEADER in raw
        if had_header:
            raw_had_new_header += 1
        a, n_rm = strip_old_lived_lines(raw)
        stripped.append(n_rm)
        b, ok_b = insert_lived_block(a, lived_gist_lines(gist_items))
        full = None
        if picked and turn["best"] in answers:
            ans = answers[turn["best"]]
            full = {"question_id": turn["best"], "text": fit_to_budget(ans["text"].strip(), FULL_TEXT_CAP),
                    "written_at": ans["written_at"]}
        c, ok_c = insert_lived_block(a, lived_gist_lines(gist_items, full))
        anchors += int(ok_b and ok_c)
        full_added += int(len(c) > len(b))
        arms = {"A_none": a, "B_gists": b, "C_gists_full": c}
        if full and full.get("text"):
            arms["D_force_fact"] = force_fact_prompt(a, full["text"])
        created = turn.get("created_at")
        created_iso = created.isoformat() if hasattr(created, "isoformat") else str(created or "")
        prepared.append({
            "correlation_id": turn["correlation_id"],
            "message": turn["message"],
            "picked": picked,
            "best": turn["best"],
            "score": turn["score"],
            "margin": turn["margin"],
            "full_text": (full or {}).get("text") if full else None,
            "arms": arms,
            "created_at": created_iso,
            "raw_had_lived_header": had_header,
            "sighting_model": turn.get("sighting_model"),
            "sighting_profile": turn.get("sighting_profile"),
        })
        turn_cards.append({
            "correlation_id": turn["correlation_id"],
            "picked": picked,
            "created_at": created_iso,
            "raw_had_lived_header": had_header,
            "best": turn["best"],
            "score": round(float(turn["score"]), 4),
            "sighting_model": turn.get("sighting_model"),
            "sighting_profile": turn.get("sighting_profile"),
        })
    meta = {
        "threshold": t, "center_n": state.n, "gists_live": len(gists),
        "days": args.days,
        "since": since,
        "since_note": "PR #4138 merge; lived block only reaches motor prompts after this",
        "juniper_turns_with_motor_prompt": len(turns),
        "at_or_above_threshold": sum(1 for x in turns if x["score"] >= t),
        "picked_set": len(above), "below_set": len(below), "full_answer_inserted": full_added,
        "picked_margins": margin_report([x for x in turns if x["score"] >= t]),
        "min_possible_sign_test_p": round(sign_test_p([1.0] * len(above)), 4),
        "lived_lines_stripped_per_turn": _pct(stripped),
        "raw_motor_had_new_lived_header": raw_had_new_header,
        "arm_a_still_has_new_header_after_strip": sum(
            1 for t in prepared if LIVED_GISTS_HEADER in t["arms"]["A_none"]),
        "who_you_are_anchor_found": f"{anchors}/{len(above) + len(below)}",
        "turn_cards": turn_cards,
        "note": ("arm B equals arm A until gists exist (run after the backfill)" if not gists else ""),
    }
    return {
        "prepared": prepared, "mean": state.mean, "embed": embed, "meta": meta,
        "above": above, "below": below, "answers": answers,
    }


def lease_hold_proof(database_url: str, lease_id: str | None) -> dict[str, Any]:
    """Read gpu_pool_events for one lease. Heartbeats are not persisted
    (``runtime.py`` skips ``event.type == heartbeat``), so survival is proved by
    held duration vs ``hold_lease_ttl_sec`` (90s): a silent loop would expire.
    """
    if not lease_id:
        return {"ok": False, "reason": "no_lease_id"}
    try:
        from sqlalchemy import create_engine, text
    except ImportError:
        return {"ok": False, "reason": "sqlalchemy_missing"}
    eng = create_engine(database_url)
    try:
        with eng.connect() as conn:
            rows = conn.execute(text(
                "SELECT event, generated_at, reason FROM gpu_pool_events "
                "WHERE lease_id = :lid ORDER BY generated_at"
            ), {"lid": lease_id}).fetchall()
    finally:
        eng.dispose()
    timeline = [
        {"event": r[0], "at": r[1].isoformat() if hasattr(r[1], "isoformat") else str(r[1]),
         "reason": r[2]}
        for r in rows
    ]
    granted = next((r for r in rows if r[0] == "granted"), None)
    ended = next((r for r in rows if r[0] in ("released", "expired", "cancelled")), None)
    held_sec = None
    if granted is not None and ended is not None:
        held_sec = (ended[1] - granted[1]).total_seconds()
    # hold_lease_ttl_sec=90: anything held >> 90s without expire means heartbeats ran.
    ok = (
        held_sec is not None
        and held_sec > 120
        and ended is not None
        and ended[0] == "released"
        and not any(r[0] == "expired" for r in rows)
    )
    return {
        "ok": ok,
        "lease_id": lease_id,
        "timeline": timeline,
        "held_sec": round(held_sec, 1) if held_sec is not None else None,
        "hold_ttl_sec": 90,
        "heartbeat_events_persisted": False,
        "note": (
            "gpu_pool_events omits heartbeat rows; survival = held_sec >> hold_ttl "
            "with terminal released (not expired)"
        ),
    }


async def dry_run(args) -> dict[str, Any]:
    data = await _load_arms(args)
    sizes: dict[str, list[int]] = {
        "A_none": [], "B_gists": [], "C_gists_full": [], "D_force_fact": [],
    }
    built = 0
    for turn in data["prepared"]:
        for name, prompt in turn["arms"].items():
            sizes.setdefault(name, []).append(len(prompt))
            build_request(prompt, turn["message"], corr=f"{turn['correlation_id']}:{name}")
            built += 1
    return {
        "dry_run": True, **data["meta"],
        "prompt_chars_per_arm": {k: _pct(v) for k, v in sizes.items()},
        "requests_built_and_validated": built, "requests_sent": 0, "reply_verb": REPLY_VERB,
    }


def _preflight_probe_arms(prepared: Sequence[dict[str, Any]]) -> list[tuple[str, str]]:
    if not prepared:
        raise EvalTransportAbort("preflight: no prepared turns")
    sample = next((t for t in prepared if t.get("picked") and "D_force_fact" in t["arms"]), prepared[0])
    probes = [("A_none", sample["arms"]["A_none"]),
              ("B_gists", sample["arms"]["B_gists"]),
              ("C_gists_full", sample["arms"]["C_gists_full"])]
    if "D_force_fact" in sample["arms"]:
        probes.append(("D_force_fact", sample["arms"]["D_force_fact"]))
    return probes


async def _preflight_chat_quick(bus: Any, prepared: Sequence[dict[str, Any]], *, timeout_sec: float) -> dict[str, Any]:
    """One cortex probe per arm class; each must return kind=ok."""
    results: dict[str, Any] = {}
    for name, prompt in _preflight_probe_arms(prepared):
        req = build_request(prompt, PREFLIGHT_USER, corr=f"preflight:{name}")
        try:
            out = await send_cortex_request(bus, req, timeout_sec=timeout_sec)
        except Exception as exc:  # noqa: BLE001
            raise EvalTransportAbort(f"preflight arm={name} send_error={type(exc).__name__}: {exc}") from exc
        results[name] = {"kind": out.kind, "reply_chars": len(out.text), "detail": out.detail}
        print(f"[lived-replay] preflight arm={name} kind={out.kind} chars={len(out.text)} "
              f"detail={out.detail or '-'}", file=sys.stderr, flush=True)
        if out.kind != "ok":
            raise EvalTransportAbort(
                f"preflight arm={name} kind={out.kind} detail={out.detail or 'none'} "
                "(lane not accepting non-degraded replies; refuse the run)"
            )
    return {"ok": True, "arms": results, "gate": "each_arm_kind_ok", "transport": "chat_quick"}


async def _preflight_motor(lane: Any, prepared: Sequence[dict[str, Any]], *, timeout_sec: float,
                           max_tokens: int) -> dict[str, Any]:
    """One leased-chat probe per arm class; each must return kind=ok.

    Retries retriable pool 503 / pool_unreach with backoff. Runs off the caller's event
    loop (``asyncio.to_thread`` + ``await asyncio.sleep``) so the lease heartbeat task
    keeps beating (Orion PR #4525 round 2, Q1). Backoff is capped under hold TTL.
    """
    from orion.evals.leased_llm import LaneRecalled

    results: dict[str, Any] = {}
    for name, prompt in _preflight_probe_arms(prepared):
        out: ReplyOutcome | None = None
        attempts = 0
        slept = 0.0
        while True:
            attempts += 1
            try:
                out = await asyncio.to_thread(
                    send_motor_completion,
                    lane, prompt, PREFLIGHT_USER, timeout_sec=timeout_sec, max_tokens=max_tokens,
                )
            except LaneRecalled as exc:
                raise EvalTransportAbort(f"preflight arm={name} recalled: {exc}") from exc
            if out.kind == "ok" or not _retriable_pool_error(out) or attempts > PREFLIGHT_RETRIES:
                break
            wait = PREFLIGHT_BACKOFF_SEC[min(attempts - 1, len(PREFLIGHT_BACKOFF_SEC) - 1)]
            if slept + wait > PREFLIGHT_MAX_BACKOFF_TOTAL_SEC:
                print(f"[lived-replay] preflight arm={name} stop_retry slept={slept:.0f}s "
                      f"(cap={PREFLIGHT_MAX_BACKOFF_TOTAL_SEC}s) detail={out.detail}",
                      file=sys.stderr, flush=True)
                break
            print(f"[lived-replay] preflight arm={name} retry={attempts} wait_sec={wait} "
                  f"detail={out.detail}", file=sys.stderr, flush=True)
            await asyncio.sleep(wait)
            slept += wait
        assert out is not None
        results[name] = {
            "kind": out.kind, "reply_chars": len(out.text), "detail": out.detail,
            "attempts": attempts, "finish_reason": out.finish_reason, "backoff_slept_sec": slept,
        }
        print(f"[lived-replay] preflight arm={name} kind={out.kind} chars={len(out.text)} "
              f"attempts={attempts} detail={out.detail or '-'}", file=sys.stderr, flush=True)
        if out.kind != "ok":
            raise EvalTransportAbort(
                f"preflight arm={name} kind={out.kind} detail={out.detail or 'none'} "
                "(lane not accepting non-degraded replies; refuse the run)"
            )
    return {
        "ok": True, "arms": results, "gate": "each_arm_kind_ok", "transport": "motor",
        "lane": getattr(lane, "summary", lambda: {})(),
        "retries": PREFLIGHT_RETRIES,
        "backoff_cap_sec": PREFLIGHT_MAX_BACKOFF_TOTAL_SEC,
    }


async def generate(args) -> dict[str, Any]:
    """Send each arm, embed replies, report check-14 numbers. No message text in the result."""
    transport = str(getattr(args, "transport", DEFAULT_TRANSPORT) or DEFAULT_TRANSPORT)
    if transport not in ("motor", "chat_quick"):
        raise SystemExit(f"unknown --transport {transport!r} (motor|chat_quick)")

    bus_url = (args.bus_url or os.environ.get("ORION_BUS_URL") or "").strip()
    if not bus_url:
        raise SystemExit(
            "ORION_BUS_URL is not set (or pass --bus-url). Generation needs the real bus "
            "(redis://<tailscale-node-ip>:6379/0)."
        )

    data = await _load_arms(args)
    small_n = data["meta"]["min_possible_sign_test_p"] >= 0.05
    if small_n and not getattr(args, "allow_small_n", False):
        raise SystemExit(
            f"picked_set={data['meta']['picked_set']} since={data['meta'].get('since')} "
            f"cannot reach sign-test p < 0.05 (floor={data['meta']['min_possible_sign_test_p']}). "
            "Post-#4138 window is still short. Pass --allow-small-n for descriptive numbers "
            "(still NOT_MEASURED), or --dry-run."
        )
    if small_n:
        print(
            f"[lived-replay] WARN picked_set={data['meta']['picked_set']} "
            f"sign-test floor={data['meta']['min_possible_sign_test_p']} — descriptive only",
            file=sys.stderr, flush=True,
        )
    embed = data["embed"]
    mean = data["mean"]

    use_diffs: list[float] = []
    force_diffs: list[float] = []
    use_sim_a: list[float] = []
    use_sim_c: list[float] = []
    use_sim_d: list[float] = []
    drift: list[float] = []
    seed_drift: list[float] = []
    reply_lens: dict[str, list[int]] = {
        "A_none": [], "B_gists": [], "C_gists_full": [], "A2_none": [], "D_force_fact": [],
    }
    prompt_lens: dict[str, list[int]] = {
        "A_none": [], "B_gists": [], "C_gists_full": [], "D_force_fact": [],
    }
    sent = 0
    empty = 0
    reply_errors = 0
    send_errors = 0
    counters: dict[str, int] = {
        "embed_failed": 0, "replies_truncated": 0,
        "echo_hits_c": 0, "echo_n_c": 0, "echo_hits_d": 0, "echo_n_d": 0,
        "use_diffs_dropped_trunc": 0, "force_diffs_dropped_trunc": 0,
    }
    empty_streak = 0
    error_streak = 0
    aborted_reason: str | None = None
    preflight: dict[str, Any] | None = None
    lane_summary: dict[str, Any] | None = None
    empty_abort = int(getattr(args, "empty_streak_abort", DEFAULT_EMPTY_STREAK_ABORT))
    error_abort = int(getattr(args, "error_streak_abort", DEFAULT_ERROR_STREAK_ABORT))
    max_tokens = int(getattr(args, "max_tokens", DEFAULT_MOTOR_MAX_TOKENS))
    n_turns = len(data["prepared"])
    out_dir = Path(getattr(args, "out_dir", "") or "")
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    async def _one_arm_chat_quick(bus: Any, name: str, prompt: str, message: str, seed: int | None,
                                  corr: str) -> ReplyOutcome:
        req = build_request(prompt, message, corr=corr, seed=seed)
        try:
            return await send_cortex_request(bus, req, timeout_sec=args.timeout_sec)
        except Exception as exc:  # noqa: BLE001
            print(f"[lived-replay] send_error arm={name} err={type(exc).__name__}",
                  file=sys.stderr, flush=True)
            return ReplyOutcome("", "error", f"send_exception:{type(exc).__name__}")

    async def _one_arm_motor(lane: Any, name: str, prompt: str, message: str, seed: int | None,
                             corr: str) -> ReplyOutcome:
        from orion.evals.leased_llm import LaneRecalled
        _ = corr
        attempts = 0
        out: ReplyOutcome | None = None
        while True:
            attempts += 1
            try:
                out = await asyncio.to_thread(
                    send_motor_completion, lane, prompt, message,
                    timeout_sec=args.timeout_sec, max_tokens=max_tokens, seed=seed,
                )
            except LaneRecalled as exc:
                raise EvalTransportAbort(f"recalled mid-run: {exc}") from exc
            if out.kind == "ok" or not _retriable_pool_error(out) or attempts > ARM_RETRIES:
                break
            wait = ARM_BACKOFF_SEC[min(attempts - 1, len(ARM_BACKOFF_SEC) - 1)]
            print(f"[lived-replay] arm={name} retry={attempts} wait_sec={wait} "
                  f"detail={out.detail}", file=sys.stderr, flush=True)
            await asyncio.sleep(wait)
        assert out is not None
        return out

    async def _run_loop(send_one) -> None:
        nonlocal sent, empty, reply_errors, send_errors, empty_streak, error_streak, aborted_reason
        for ti, turn in enumerate(data["prepared"], start=1):
            replies: dict[str, str] = {}
            finish_by_arm: dict[str, str] = {}
            # Seed both no-block draws when isolating seed drift (Orion PR #4525 Q5).
            # Whether the chat worker honors seed is UNVERIFIED live.
            arm_plan = [("A_none", turn["arms"]["A_none"], 1),
                        ("B_gists", turn["arms"]["B_gists"], 1),
                        ("C_gists_full", turn["arms"]["C_gists_full"], 1)]
            if turn["picked"] and "D_force_fact" in turn["arms"]:
                arm_plan.append(("D_force_fact", turn["arms"]["D_force_fact"], 1))
            if not turn["picked"]:
                arm_plan.append(("A2_none", turn["arms"]["A_none"], 2))
            for name, prompt, _seed in arm_plan:
                if name in prompt_lens:
                    prompt_lens[name].append(len(prompt))
            print(
                f"[lived-replay] turn {ti}/{n_turns} picked={turn['picked']} "
                f"best={turn['best']} arms={len(arm_plan)} transport={transport}",
                file=sys.stderr, flush=True,
            )
            for name, prompt, seed in arm_plan:
                corr = f"{turn['correlation_id']}:{name}"
                outcome = await send_one(name, prompt, turn["message"], seed, corr)
                if outcome.kind == "error" and outcome.detail.startswith("send_exception:"):
                    send_errors += 1
                    error_streak += 1
                    empty_streak = 0
                elif outcome.kind == "error":
                    reply_errors += 1
                    error_streak += 1
                    empty_streak = 0
                elif outcome.kind == "empty":
                    empty += 1
                    empty_streak += 1
                    error_streak = 0
                else:
                    empty_streak = 0
                    error_streak = 0
                sent += 1
                replies[name] = outcome.text
                finish_by_arm[name] = outcome.finish_reason or ""
                reply_lens[name].append(len(outcome.text))
                if outcome.finish_reason in ("length", "max_tokens"):
                    counters["replies_truncated"] += 1
                    counters[f"trunc_{name}"] = counters.get(f"trunc_{name}", 0) + 1
                print(
                    f"[lived-replay] arm={name} kind={outcome.kind} reply_chars={len(outcome.text)} "
                    f"sent={sent} finish={outcome.finish_reason or '-'} detail={outcome.detail or '-'}",
                    file=sys.stderr, flush=True,
                )
                if error_streak >= error_abort:
                    aborted_reason = (
                        f"error_streak={error_streak} (reply_errors={reply_errors} "
                        f"send_errors={send_errors}); last={outcome.detail or outcome.kind}"
                    )
                    raise EvalTransportAbort(aborted_reason)
                if empty_streak >= empty_abort:
                    aborted_reason = (
                        f"empty_streak={empty_streak} (replies_empty={empty}); "
                        "lane returned ok/empty with no text"
                    )
                    raise EvalTransportAbort(aborted_reason)

            async def _vec(text: str):
                if not text:
                    return None
                try:
                    return await embed(text[:3000], 15.0)
                except Exception as exc:  # noqa: BLE001
                    counters["embed_failed"] += 1
                    print(f"[lived-replay] embed_failed err={type(exc).__name__}",
                          file=sys.stderr, flush=True)
                    return None

            def _truncated(*arms: str) -> bool:
                return any(finish_by_arm.get(a) in ("length", "max_tokens") for a in arms)

            if turn["picked"] and turn.get("full_text"):
                full_text = turn["full_text"] or ""
                if replies.get("C_gists_full"):
                    counters["echo_n_c"] += 1
                    if echo_span_hit(replies["C_gists_full"], full_text):
                        counters["echo_hits_c"] += 1
                if replies.get("D_force_fact"):
                    counters["echo_n_d"] += 1
                    if echo_span_hit(replies["D_force_fact"], full_text):
                        counters["echo_hits_d"] += 1
                va = await _vec(replies.get("A_none", ""))
                vc = await _vec(replies.get("C_gists_full", ""))
                vd = await _vec(replies.get("D_force_fact", ""))
                vf = await _vec(full_text)
                if va is not None and vf is not None:
                    sim_a = centered_similarity(va, vf, mean)
                    use_sim_a.append(sim_a)
                    # Drop length-truncated pairs from use/force diffs (Orion PR #4525 R2 Q7).
                    if vc is not None and not _truncated("A_none", "C_gists_full"):
                        sim_c = centered_similarity(vc, vf, mean)
                        use_sim_c.append(sim_c)
                        use_diffs.append(sim_c - sim_a)
                    elif vc is not None:
                        counters["use_diffs_dropped_trunc"] += 1
                    if vd is not None and not _truncated("A_none", "D_force_fact"):
                        sim_d = centered_similarity(vd, vf, mean)
                        use_sim_d.append(sim_d)
                        force_diffs.append(sim_d - sim_a)
                    elif vd is not None:
                        counters["force_diffs_dropped_trunc"] += 1
            if out_dir:
                (out_dir / "progress.jsonl").open("a").write(json.dumps({
                    "correlation_id": turn["correlation_id"],
                    "picked": turn["picked"],
                    "created_at": turn.get("created_at"),
                    "sent_so_far": sent,
                }) + "\n")

            if not turn["picked"]:
                va = await _vec(replies.get("A_none", ""))
                vb = await _vec(replies.get("B_gists", ""))
                va2 = await _vec(replies.get("A2_none", ""))
                if va is not None and vb is not None:
                    drift.append(centered_similarity(vb, va, mean))
                if va is not None and va2 is not None:
                    seed_drift.append(centered_similarity(va, va2, mean))

    try:
        if transport == "motor":
            from orion.evals.leased_llm import LaneUnavailable, operator_lane

            lane_name = str(getattr(args, "lane", DEFAULT_OPERATOR_LANE) or DEFAULT_OPERATOR_LANE)
            print(
                f"[lived-replay] requesting operator lane={lane_name} "
                f"(queues behind Orion's own chat work; may wait tens of minutes)",
                file=sys.stderr, flush=True,
            )
            try:
                async with operator_lane(
                    lane_name, holder=OPERATOR_HOLDER, bus_url=bus_url,
                ) as lane:
                    lane_summary = lane.summary()
                    print(f"[lived-replay] leased lane={lane_summary}", file=sys.stderr, flush=True)
                    try:
                        if not getattr(args, "skip_preflight", False):
                            preflight = await _preflight_motor(
                                lane, data["prepared"],
                                timeout_sec=args.timeout_sec, max_tokens=max_tokens,
                            )

                        async def _send(name, prompt, message, seed, corr):
                            return await _one_arm_motor(lane, name, prompt, message, seed, corr)

                        await _run_loop(_send)
                    except EvalTransportAbort:
                        # Close the hold (cancel → released). Default upstream_error becomes
                        # release_failed → retry_wait and can sit ahead of the next attempt
                        # (Orion PR #4525 round 2, Q2).
                        if getattr(lane, "lease", None) is not None and lane.lease.release_outcome is None:
                            lane.lease.release_outcome = "cancelled"
                            lane.lease.release_detail = "eval_transport_abort"
                        raise
                    finally:
                        # Final call count (summary was snapped at grant, before preflight/arms).
                        lane_summary = lane.summary()
            except LaneUnavailable as exc:
                aborted_reason = f"lane_unavailable: {exc}"
                print(f"[lived-replay] ABORT {aborted_reason}", file=sys.stderr, flush=True)
        else:
            from orion.core.bus.async_service import OrionBusAsync

            bus = OrionBusAsync(url=bus_url)
            await bus.connect()
            try:
                if not getattr(args, "skip_preflight", False):
                    preflight = await _preflight_chat_quick(
                        bus, data["prepared"], timeout_sec=args.timeout_sec,
                    )

                async def _send(name, prompt, message, seed, corr):
                    return await _one_arm_chat_quick(bus, name, prompt, message, seed, corr)

                await _run_loop(_send)
            finally:
                await bus.close()
    except EvalTransportAbort as abort:
        aborted_reason = str(abort)
        print(f"[lived-replay] ABORT {aborted_reason}", file=sys.stderr, flush=True)

    embed_failed = counters["embed_failed"]
    report = summarize(use_diffs, drift, seed_drift)
    force_med = statistics.median(force_diffs) if force_diffs else None
    force_p = sign_test_p(force_diffs) if force_diffs else None
    if transport == "chat_quick":
        force_status = "inconclusive_guardrail_conflict"
        force_pass: bool | None = None
    else:
        # Positive-only control is not a decision gate (Orion PR #4525 R2 Q8).
        force_status = "scored_positive_only_no_wrong_fact_control"
        force_pass = None
    echo_n = counters["echo_n_c"]
    echo_hits = counters["echo_hits_c"]
    echo_n_d = counters["echo_n_d"]
    echo_hits_d = counters["echo_hits_d"]
    measured = (
        aborted_reason is None
        and empty == 0
        and reply_errors == 0
        and send_errors == 0
        and len(use_diffs) == data["meta"]["picked_set"]
        and len(drift) == data["meta"]["below_set"]
        and not small_n  # sign-test pass bar unreachable → never MEASURED
    )
    if transport == "motor":
        path_note = (
            "transport=motor: stored fcc_motor prompt (lived block stripped/inserted per arm) "
            "is the system message; Juniper text is the user message; generation is "
            f"operator lane {getattr(args, 'lane', DEFAULT_OPERATOR_LANE)!r} via "
            "orion.evals.leased_llm (pool hold). Not a full fcc_motor agent loop and not "
            "prefix.py-from-rebuilt-capsule (arms mutate the stored motor_boot prompt). "
            "D_force_fact is scored (no chat_quick memory-guardrail on this path)."
        )
    else:
        path_note = (
            "transport=chat_quick PROXY: cortex verb chat_quick overwrites the first system "
            "message; arm motor prompt is second. Memory-guardrail makes arm D inconclusive. "
            "Not a Hub-motor measurement."
        )
    return {
        "dry_run": False, **data["meta"], **report,
        "transport": transport,
        "check_14_status": "MEASURED" if measured else "NOT_MEASURED",
        "aborted_reason": aborted_reason,
        "preflight": preflight,
        "lane": lane_summary,
        "use_diffs_n": len(use_diffs), "drift_n": len(drift), "seed_drift_n": len(seed_drift),
        "use_sim_a_n": len(use_sim_a), "use_sim_c_n": len(use_sim_c), "use_sim_d_n": len(use_sim_d),
        "use_sim_a_vs_answer_p50": round(statistics.median(use_sim_a), 4) if use_sim_a else None,
        "use_sim_c_vs_answer_p50": round(statistics.median(use_sim_c), 4) if use_sim_c else None,
        "use_sim_d_force_vs_answer_p50": round(statistics.median(use_sim_d), 4) if use_sim_d else None,
        "force_median_diff": round(force_med, 4) if force_med is not None else None,
        "force_sign_test_p": round(force_p, 4) if force_p is not None else None,
        "force_pass": force_pass,
        "force_control_status": force_status,
        "force_diffs_n": len(force_diffs),
        "prompt_chars_per_arm": {k: _pct(v) for k, v in prompt_lens.items()},
        "reply_chars_per_arm": _reply_len_report(reply_lens),
        "requests_sent": sent,
        "replies_empty": empty,
        "reply_errors": reply_errors,
        "send_errors": send_errors,
        "embed_failed": embed_failed,
        "replies_truncated": counters["replies_truncated"],
        "replies_truncated_per_arm": {
            k[len("trunc_"):]: v for k, v in counters.items() if k.startswith("trunc_")
        },
        "use_diffs_dropped_trunc": counters["use_diffs_dropped_trunc"],
        "force_diffs_dropped_trunc": counters["force_diffs_dropped_trunc"],
        "echo_span_hit_rate_arm_c": (round(echo_hits / echo_n, 4) if echo_n else None),
        "echo_span_hits_arm_c": echo_hits,
        "echo_span_n_arm_c": echo_n,
        "echo_span_hit_rate_arm_d": (round(echo_hits_d / echo_n_d, 4) if echo_n_d else None),
        "echo_span_hits_arm_d": echo_hits_d,
        "echo_span_n_arm_d": echo_n_d,
        "max_tokens_note": (
            f"eval sets max_tokens={DEFAULT_MOTOR_MAX_TOKENS}; Strata chat-defaults.json "
            "has no max_tokens (sampling only). Live Hub ceiling UNVERIFIED."
        ),
        "model_attribution_note": (
            "sighting_model/profile on motor_boot are null live; use llm_call_usage "
            "(route/model/served_by/holder/correlation_id) for per-call attribution"
        ),
        "seed_policy": "A/B/C/D seed=1; A2 seed=2; worker honor UNVERIFIED",
        "sign_test_floor_note": (
            "min_possible_sign_test_p=1/2^n is the binomial null under independent fair-coin "
            "signs, not a measured noise floor from seed pairs on the picked set. "
            "seed_drift (A vs A2) is below-threshold only."
        ),
        "sampling_policy": "omit temperature/top_*; chat worker Strata defaults apply",
        "reply_verb": ("leased_chat" if transport == "motor" else REPLY_VERB),
        "replies_persisted": False,
        "memory_guardrail_on_first_system": (MEMORY_GUARDRAIL if transport == "chat_quick" else None),
        "proxy": path_note,
        "expected_wall_clock_note": (
            "operator_chat is one-at-a-time behind Orion's chat; ~30–90s per arm when seated; "
            f"~{n_turns} turns × ~3–4 arms ≈ {n_turns * 4} calls; a recall aborts NOT_MEASURED "
            "(no resume yet — issue filed if needed)."
        ),
        "lease_hold_proof": (
            lease_hold_proof(args.database_url, (lane_summary or {}).get("lease_id"))
            if transport == "motor" and lane_summary else None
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
                    help="per-arm completion timeout")
    ap.add_argument("--transport", choices=("motor", "chat_quick"), default=DEFAULT_TRANSPORT,
                    help="motor=leased chat with motor prompt as system (default); "
                         "chat_quick=old cortex proxy")
    ap.add_argument("--lane", default=DEFAULT_OPERATOR_LANE,
                    help="operator lane for --transport motor (default: chat)")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MOTOR_MAX_TOKENS,
                    help="max_tokens for --transport motor completions")
    ap.add_argument("--since", default=LIVED_BLOCK_SINCE_DEFAULT,
                    help="only Juniper turns at/after this timestamptz (default: PR #4138 merge)")
    ap.add_argument("--allow-small-n", action="store_true",
                    help="run anyway when picked_set cannot reach sign-test p<0.05 (still NOT_MEASURED)")
    ap.add_argument("--out-dir", default="",
                    help="write progress.jsonl + copy result.json here (and under docs/superpowers/evidence)")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="skip the one-probe-per-arm gate (not for measurement runs)")
    ap.add_argument("--empty-streak-abort", type=int, default=DEFAULT_EMPTY_STREAK_ABORT,
                    help="abort after this many consecutive ok-empty replies (0=never)")
    ap.add_argument("--error-streak-abort", type=int, default=DEFAULT_ERROR_STREAK_ABORT,
                    help="abort after this many consecutive reply/send errors (0=never)")
    args = ap.parse_args(argv)
    if args.days is None:
        args.days = 30 if args.dry_run else 180
    if args.empty_streak_abort < 0 or args.error_streak_abort < 0:
        raise SystemExit("--empty-streak-abort and --error-streak-abort must be >= 0")
    # 0 means "never abort on that streak" — map to a huge ceiling inside generate().
    if args.empty_streak_abort == 0:
        args.empty_streak_abort = 10**9
    if args.error_streak_abort == 0:
        args.error_streak_abort = 10**9
    if args.dry_run:
        out = asyncio.run(dry_run(args))
    else:
        out = asyncio.run(generate(args))
    print(json.dumps(out, indent=2))
    if args.out_dir:
        dest = Path(args.out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "result.json").write_text(json.dumps(out, indent=2) + "\n")
    # Auditable copy when MEASURED (Orion PR #4525 Q1).
    if not args.dry_run and out.get("check_14_status") == "MEASURED":
        ev_dir = REPO / "docs" / "superpowers" / "evidence"
        ev_dir.mkdir(parents=True, exist_ok=True)
        ev_path = ev_dir / "2026-12-06-lived-block-replay-motor.json"
        ev_path.write_text(json.dumps(out, indent=2) + "\n")
        print(f"[lived-replay] wrote evidence {ev_path}", file=sys.stderr, flush=True)
    # Non-zero when the run aborted or never became a clean measurement.
    if not args.dry_run and out.get("check_14_status") != "MEASURED":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
