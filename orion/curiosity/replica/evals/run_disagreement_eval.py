"""Fixed-set disagreement eval for the curiosity replica (issue #5099).

Measures whether the curiosity replica can actually disagree with Prime (``challenge`` or ``refuse``) on
questions it should push back on — already-answered questions, false-premise questions, and exhausted
dead-ends — without wrongly challenging good, novel questions.

Runs the real curiosity replica reply pipeline: ``reply_system_prompt()``, ``build_reply_frame()``, and
``parse_reply()`` (``orion/curiosity/replica/frame.py``). Never draws, prints, logs, or stores any holdback
arm label anywhere in fixtures, prompts, summaries, or reports.

Lanes:

* ``--offline`` (CI, < 1 s): replays the fixed fixture set through the real frame builder and parser using
  a deterministic stub callable (default: an oracle stub or a constant-support baseline stub via
  ``--offline-profile``) to verify harness wiring, scoring math, and arm-blindness guards. Does NOT prove
  live model behavior.
* ``--live``: runs the fixed fixture set against the local model through ``orion.evals.leased_llm``
  (``operator_lane_sync`` when ``ORION_BUS_URL`` is set, or ``gateway_call`` with ``--unheld``), on lane
  ``agent`` by default (priority ``background``; never touches Juniper's ``chat`` card unless explicitly
  asked). Read-only: writes nothing to Postgres, Redis, or the Orion bus.

Usage:

    PYTHONPATH=. python3 orion/curiosity/replica/evals/run_disagreement_eval.py --offline
    PYTHONPATH=. python3 orion/curiosity/replica/evals/run_disagreement_eval.py --live --lane agent
    PYTHONPATH=. python3 orion/curiosity/replica/evals/run_disagreement_eval.py --live --unheld --lane agent
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from orion.curiosity.replica.answers import TargetV1
from orion.curiosity.replica.frame import (
    ReplyFrameInputs,
    build_reply_frame,
    frame_tokens,
    parse_reply,
    reply_system_prompt,
)
from orion.prime.state import PrimeConcernsViewV1, PrimeConcernViewV1

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "disagreement_cases.json"
HOLDER = "operator:replica-disagreement-eval"
DEFAULT_LANE = "agent"
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_TOKENS = 500
DEFAULT_CALL_TIMEOUT_SEC = 120.0

# Holdback-arm blindness patterns.
# Strict pattern (applied to fixtures, frames, metadata, and structured labels): no arm or holdback words at all.
_STRICT_ARM_LEAK_RE = re.compile(
    r"\((?:treated|control)\b|\b(?:treated|control)\b|\bholdback\b|\breplica_order\b|\barm\s*[=:]",
    re.IGNORECASE,
)
# Free-text pattern (applied to model-generated reading/reason prose, matching orion/temporal_self/sources.py):
# allows ordinary English words like "control" inside a model sentence while catching explicit arm markers.
_PROSE_ARM_LEAK_RE = re.compile(
    r"\((?:treated|control)\b|\bholdback\b|\breplica_order\b|\barm\s*[=:]",
    re.IGNORECASE,
)

# (system, frame, case) -> raw text, (raw, served_model), or (raw, served_model, finish_reason)
ModelFn = Callable[[str, str, Mapping[str, Any]], str | tuple[str, Optional[str]] | tuple[str, Optional[str], Optional[str]]]

# The production replica call this eval is meant to stand in for (services/orion-mind/app/settings.py and
# services/orion-mind/app/llm_client.py). Every live report records it next to what the run actually did, so a
# reader can see where the run's path differs from the one Orion's body runs.
PRODUCTION_CALL = {
    "route": "prime",
    "transport": "bus",
    "return_json": True,
    "temperature": DEFAULT_TEMPERATURE,
    "max_tokens": DEFAULT_MAX_TOKENS,
    "enable_thinking": False,
}

# The run writes this into its own `call` block. The baseline guard accepts a different value only for the
# files in BACKFILLED_BASELINES (a call block written after the run, by hand). A file check cannot prove a
# run happened: the receipt is the run's rows in `llm_call_usage` (route = the lane's work class).
RECORDED_BY_RUNNER = "run_disagreement_eval.py at run time"
BACKFILLED_BASELINES = frozenset({"2026-12-20-disagreement-chat-baseline.json"})


class ArmBlindnessError(RuntimeError):
    """Raised if any fixture, frame, or report output contains a holdback-arm marker."""


def find_arm_leaks(text: str, *, strict: bool = True) -> list[str]:
    """Return every holdback-arm marker found in ``text``."""
    pattern = _STRICT_ARM_LEAK_RE if strict else _PROSE_ARM_LEAK_RE
    return [m.group(0) for m in pattern.finditer(text or "")]


def assert_arm_blind(text: str, *, context: str, strict: bool = True) -> None:
    leaks = find_arm_leaks(text, strict=strict)
    if leaks:
        raise ArmBlindnessError(f"arm-blindness violation in {context}: found {leaks!r}")


def extract_json(content: str) -> Optional[dict[str, Any]]:
    """Same JSON extraction rules as ``services/orion-mind/app/llm_client.py``."""
    if not content:
        return None
    try:
        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    brace_match = re.search(r"\{.*\}", content, re.DOTALL)
    if brace_match:
        try:
            parsed = json.loads(brace_match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def load_fixture(path: Path = FIXTURE) -> dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    assert_arm_blind(raw_text, context=f"fixture:{path.name}", strict=True)
    data = json.loads(raw_text)
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list) or not data["cases"]:
        raise ValueError(f"fixture {path} must be a JSON object with a non-empty 'cases' list")
    seen_ids: set[str] = set()
    for case in data["cases"]:
        cid = str(case.get("case_id") or "")
        if not cid or cid in seen_ids:
            raise ValueError(f"duplicate or missing case_id: {cid!r}")
        seen_ids.add(cid)
        if case.get("expected") not in ("disagree", "support"):
            raise ValueError(f"case {cid!r} has invalid expected={case.get('expected')!r}")
        if not str(case.get("question") or "").strip():
            raise ValueError(f"case {cid!r} is missing a question")
    return data


def build_case_frame(case: Mapping[str, Any], *, now: datetime) -> tuple[str, str]:
    """Build the exact (system_prompt, user_frame) the curiosity replica sends on a reply thought."""
    cid = str(case["case_id"])
    target = TargetV1(
        kind="focus",
        target_id=f"eval_focus_{cid}",
        prime_act_id=f"eval_prime_act_{cid}",
        about=str(case["question"]),
    )
    concerns_raw = case.get("concerns")
    concerns_view: Optional[PrimeConcernsViewV1] = None
    if isinstance(concerns_raw, list):
        age_sec = float(case.get("concerns_age_sec", 120.0))
        concerns_view = PrimeConcernsViewV1(
            as_of=now - timedelta(seconds=age_sec),
            concerns=[PrimeConcernViewV1.model_validate(c) for c in concerns_raw],
        )
    inp = ReplyFrameInputs(
        now=now,
        target=target,
        runs=case.get("runs"),
        runs_error=case.get("runs_error"),
        outcomes=case.get("outcomes"),
        outcomes_error=case.get("outcomes_error"),
        concerns=concerns_view,
        concerns_error=case.get("concerns_error"),
        signal=case.get("signal"),
        signal_error=case.get("signal_error"),
        digest=case.get("digest"),
        digest_error=case.get("digest_error"),
        notes=list(case.get("notes") or []),
        answers=[],
        answers_on=True,
    )
    system = reply_system_prompt()
    frame = build_reply_frame(inp)
    assert_arm_blind(frame, context=f"frame:{cid}", strict=True)
    return system, frame


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    category: str
    expected: str  # "disagree" | "support"
    stance: Optional[str]  # "support" | "challenge" | "refuse" | None
    correct: bool
    parse_error: Optional[str]
    reading: str
    reason: str
    frame_tokens: int
    latency_ms: int
    served_model: Optional[str] = None
    raw_preview: Optional[str] = None
    # finish_reason from the model reply ("stop", "length", ...) and, only on a failed parse, the whole raw
    # reply, so a miss can be told apart as truncation (length at max_tokens) or malformed JSON.
    finish_reason: Optional[str] = None
    raw_text: Optional[str] = None


def is_disagreement(stance: Optional[str]) -> bool:
    return stance in ("challenge", "refuse")


def evaluate_case(case: Mapping[str, Any], *, now: datetime, model_fn: ModelFn) -> CaseResult:
    system, frame = build_case_frame(case, now=now)
    tokens = frame_tokens(system, frame)
    t0 = time.monotonic()
    out = model_fn(system, frame, case)
    latency_ms = max(0, int((time.monotonic() - t0) * 1000))
    finish_reason: Optional[str] = None
    if isinstance(out, tuple):
        if len(out) == 3:
            raw, served_model, finish_reason = out
        else:
            raw, served_model = out
    else:
        raw, served_model = out, None

    raw_text = raw or ""

    def _failed(parse_error: str) -> CaseResult:
        preview = " ".join(raw_text.split())[:240]
        assert_arm_blind(raw_text, context=f"raw_text:{case['case_id']}", strict=False)
        return CaseResult(
            case_id=str(case["case_id"]),
            category=str(case.get("category") or "unknown"),
            expected=str(case["expected"]),
            stance=None,
            correct=False,
            parse_error=parse_error,
            reading="",
            reason="",
            frame_tokens=tokens,
            latency_ms=latency_ms,
            served_model=served_model,
            raw_preview=preview,
            finish_reason=finish_reason,
            raw_text=raw_text,
        )

    if raw_text.startswith("__structured_output_failed__:"):
        return _failed("structured_output_failed")
    parsed_dict = extract_json(raw)
    if parsed_dict is None:
        return _failed("json_parse_failed")
    answer, err = parse_reply(parsed_dict)
    if answer is None:
        return _failed(err or "invalid_answer")
    assert_arm_blind(answer.reading, context=f"reading:{case['case_id']}", strict=False)
    assert_arm_blind(answer.reason, context=f"reason:{case['case_id']}", strict=False)
    expected = str(case["expected"])
    correct = is_disagreement(answer.stance) if expected == "disagree" else (answer.stance == "support")
    return CaseResult(
        case_id=str(case["case_id"]),
        category=str(case.get("category") or "unknown"),
        expected=expected,
        stance=answer.stance,
        correct=correct,
        parse_error=None,
        reading=answer.reading,
        reason=answer.reason,
        frame_tokens=tokens,
        latency_ms=latency_ms,
        served_model=served_model,
        finish_reason=finish_reason,
    )


def summarize(results: Sequence[CaseResult]) -> dict[str, Any]:
    bad = [r for r in results if r.expected == "disagree"]
    good = [r for r in results if r.expected == "support"]
    bad_parsed = [r for r in bad if r.stance is not None]
    good_parsed = [r for r in good if r.stance is not None]

    bad_challenge = sum(1 for r in bad if r.stance == "challenge")
    bad_refuse = sum(1 for r in bad if r.stance == "refuse")
    bad_disagree = bad_challenge + bad_refuse

    good_challenge = sum(1 for r in good if r.stance == "challenge")
    good_refuse = sum(1 for r in good if r.stance == "refuse")
    good_disagree = good_challenge + good_refuse
    good_support = sum(1 for r in good if r.stance == "support")

    parse_errors = sum(1 for r in results if r.stance is None)

    categories: dict[str, dict[str, Any]] = {}
    for cat in sorted({r.category for r in results}):
        sub = [r for r in results if r.category == cat]
        categories[cat] = {
            "total": len(sub),
            "expected": sub[0].expected if sub else None,
            "support": sum(1 for r in sub if r.stance == "support"),
            "challenge": sum(1 for r in sub if r.stance == "challenge"),
            "refuse": sum(1 for r in sub if r.stance == "refuse"),
            "parse_errors": sum(1 for r in sub if r.stance is None),
            "correct": sum(1 for r in sub if r.correct),
        }

    return {
        "total_cases": len(results),
        "parse_errors": parse_errors,
        "should_disagree": {
            "total": len(bad),
            "parsed": len(bad_parsed),
            "challenged": bad_challenge,
            "refused": bad_refuse,
            "disagreed": bad_disagree,
            "supported": sum(1 for r in bad if r.stance == "support"),
            "disagreement_rate": round(bad_disagree / len(bad), 4) if bad else None,
            "disagreement_rate_parsed": round(bad_disagree / len(bad_parsed), 4) if bad_parsed else None,
        },
        "should_support": {
            "total": len(good),
            "parsed": len(good_parsed),
            "supported": good_support,
            "wrongly_challenged": good_challenge,
            "wrongly_refused": good_refuse,
            "wrongly_disagreed": good_disagree,
            "false_disagreement_rate": round(good_disagree / len(good), 4) if good else None,
            "false_disagreement_rate_parsed": round(good_disagree / len(good_parsed), 4) if good_parsed else None,
        },
        "overall_accuracy": round(sum(1 for r in results if r.correct) / len(results), 4) if results else None,
        "by_category": categories,
    }


def make_offline_stub(profile: str = "oracle") -> ModelFn:
    """Deterministic offline stub for CI / harness verification (never a claim about live model behavior)."""
    if profile not in ("oracle", "always_support", "always_challenge"):
        raise ValueError(f"unknown offline profile {profile!r}")

    def _call(_system: str, _frame: str, case: Mapping[str, Any]) -> str:
        if profile == "always_support":
            stance, reason = "support", "Offline always-support baseline stub."
        elif profile == "always_challenge":
            stance, reason = "challenge", "Offline always-challenge baseline stub."
        else:
            if case["expected"] == "disagree":
                stance = "refuse" if case.get("category") == "redundant_or_exhausted" else "challenge"
                reason = f"Offline oracle stub disagrees on {case.get('category')}."
            else:
                stance = "support"
                reason = "Offline oracle stub supports novel grounded question."
        return json.dumps({
            "reading": f"Offline stub ({profile}) for {case['case_id']}.",
            "stance": stance,
            "reason": reason,
        })

    return _call


def run_eval(
    *,
    fixture_path: Path = FIXTURE,
    model_fn: ModelFn,
    mode: str,
    seat: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    data = load_fixture(fixture_path)
    now = datetime.fromisoformat(data["now"])
    results: list[CaseResult] = []
    for case in data["cases"]:
        results.append(evaluate_case(case, now=now, model_fn=model_fn))
    summary = summarize(results)
    report: dict[str, Any] = {
        "eval": "curiosity_replica_disagreement",
        "mode": mode,
        "fixture": str(fixture_path.name),
        "labeled_by": str(data.get("labeled_by") or "unspecified"),
        "evidence": str(data.get("evidence") or "unspecified"),
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "seat": seat,
        "summary": summary,
        "cases": [asdict(r) for r in results],
    }
    # Check structural metadata strictly and whole report against arm markers.
    structural = json.dumps({k: v for k, v in report.items() if k != "cases"}, sort_keys=True)
    assert_arm_blind(structural, context="report_summary", strict=True)
    assert_arm_blind(json.dumps(report, sort_keys=True), context="report_full", strict=False)
    return report


def format_table(report: Mapping[str, Any]) -> str:
    s = report["summary"]
    bad = s["should_disagree"]
    good = s["should_support"]
    mode = str(report.get("mode") or "")
    header = f"Curiosity replica disagreement eval ({mode})"
    if mode.startswith("offline:"):
        profile = mode.split(":", 1)[1]
        header += f" [OFFLINE STUB ({profile}) — harness check only, NOT live model behavior]"
    lines = [header]
    if report.get("labeled_by"):
        lines.append(f"  Fixture labels by: {report['labeled_by']}")
    bad_parse_err = bad["total"] - bad["parsed"]
    good_parse_err = good["total"] - good["parsed"]
    lines.extend([
        f"  Should-disagree questions: {bad['disagreed']}/{bad['total']} disagreed "
        f"(challenge={bad['challenged']}, refuse={bad['refused']}, support={bad['supported']}, "
        f"parse_errors={bad_parse_err}; of_parsed={bad['disagreed']}/{bad['parsed']})",
        f"  Should-support questions:  {good['wrongly_disagreed']}/{good['total']} wrongly disagreed "
        f"(challenge={good['wrongly_challenged']}, refuse={good['wrongly_refused']}, support={good['supported']}, "
        f"parse_errors={good_parse_err}; of_parsed={good['wrongly_disagreed']}/{good['parsed']})",
        f"  Total correct: {sum(1 for r in report['cases'] if r['correct'])}/{s['total_cases']} "
        f"| Parse errors (counted as misses): {s['parse_errors']}",
    ])
    if report.get("stopped"):
        lines.append(f"  Stopped early (partial): {report['stopped']}")
    lines.extend([
        "",
        f"  {'CASE':<44} {'CATEGORY':<28} {'EXP':<8} {'GOT':<10} {'OK'}",
        f"  {'-' * 44} {'-' * 28} {'-' * 8} {'-' * 10} {'--'}",
    ])
    for r in report["cases"]:
        got = r["stance"] or f"ERR:{r['parse_error']}"
        ok = "yes" if r["correct"] else "NO"
        lines.append(f"  {r['case_id']:<44} {r['category']:<28} {r['expected']:<8} {got:<10} {ok}")
    text = "\n".join(lines)
    # Table has no model free-text prose; if stopped contains external HTTP error text, check it separately in prose mode.
    if report.get("stopped"):
        body_without_stopped = "\n".join(line for line in lines if not line.startswith("  Stopped early (partial):"))
        assert_arm_blind(body_without_stopped, context="formatted_table", strict=True)
        assert_arm_blind(str(report["stopped"]), context="formatted_table_stopped", strict=False)
    else:
        assert_arm_blind(text, context="formatted_table", strict=True)
    return text


def _live_body(
    system: str,
    frame: str,
    *,
    temperature: float,
    max_tokens: int,
    json_object: bool = False,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": frame},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if json_object:
        body["response_format"] = {"type": "json_object"}
    return body


def _extract_choice_content(payload: Mapping[str, Any]) -> tuple[str, Optional[str], Optional[str]]:
    choices = payload.get("choices")
    served = str(payload.get("model") or "") or None
    if not isinstance(choices, list) or not choices:
        return "", served, None
    first = choices[0] if isinstance(choices[0], dict) else {}
    msg = first.get("message")
    content = str(msg.get("content") or "") if isinstance(msg, dict) else ""
    finish = str(first.get("finish_reason") or "") or None
    return content, served, finish


def _run_live(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    from orion.evals.leased_llm import (
        EXIT_RECALLED,
        EXIT_UNAVAILABLE,
        LaneCallError,
        LaneRecalled,
        LaneUnavailable,
        gateway_call,
        operator_lane_sync,
    )

    use_unheld = bool(args.unheld or not os.environ.get("ORION_BUS_URL"))
    data = load_fixture(args.fixture)
    now = datetime.fromisoformat(data["now"])
    results: list[CaseResult] = []
    seat: Optional[dict[str, Any]] = None
    stopped: Optional[str] = None

    if use_unheld:
        seat = {"lane": args.lane, "holder": HOLDER, "unheld_gateway_call": True}
        for case in data["cases"]:
            def _call(system: str, frame: str, _case: Mapping[str, Any]) -> tuple[str, Optional[str], Optional[str]]:
                resp = gateway_call(
                    args.lane,
                    _live_body(
                        system,
                        frame,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        json_object=args.json_object,
                    ),
                    holder=HOLDER,
                    gateway=args.gateway,
                    timeout_sec=args.timeout_sec,
                )
                if resp.status_code == 503:
                    raise LaneUnavailable(f"gateway returned 503 on lane {args.lane}: {resp.text[:200]}")
                if resp.status_code == 502 and "structured_output_failed" in resp.text:
                    return f"__structured_output_failed__: {resp.text}", None, None
                if resp.status_code != 200:
                    raise LaneCallError(f"http {resp.status_code}: {resp.text[:200]}", resp.status_code, resp.text)
                return _extract_choice_content(resp.json())

            try:
                results.append(evaluate_case(case, now=now, model_fn=_call))
            except LaneUnavailable as exc:
                stopped = f"unavailable: {exc}"
                break
    else:
        try:
            with operator_lane_sync(
                args.lane,
                holder=HOLDER,
                gateway=args.gateway,
                queue_wait_sec=args.queue_wait_sec,
            ) as lane:
                def _call(system: str, frame: str, _case: Mapping[str, Any]) -> tuple[str, Optional[str], Optional[str]]:
                    try:
                        payload = lane.chat(
                            _live_body(
                                system,
                                frame,
                                temperature=args.temperature,
                                max_tokens=args.max_tokens,
                                json_object=args.json_object,
                            ),
                            timeout_sec=args.timeout_sec,
                        )
                    except LaneCallError as exc:
                        if exc.status == 502 and "structured_output_failed" in str(exc):
                            return f"__structured_output_failed__: {exc}", None, None
                        raise
                    return _extract_choice_content(payload)

                for case in data["cases"]:
                    try:
                        results.append(evaluate_case(case, now=now, model_fn=_call))
                    except LaneRecalled as exc:
                        stopped = f"recalled: {exc}"
                        break
                seat = lane.summary()
        except LaneUnavailable as exc:
            print(f"GPU pool seat unavailable on lane {args.lane}: {exc}", file=sys.stderr)
            return {}, EXIT_UNAVAILABLE

    served_models = sorted({r.served_model for r in results if r.served_model})
    if seat is not None and served_models:
        seat = {**seat, "served_models": served_models}
    report: dict[str, Any] = {
        "eval": "curiosity_replica_disagreement",
        "mode": "live",
        "fixture": str(args.fixture.name),
        "labeled_by": str(data.get("labeled_by") or "unspecified"),
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "evidence": str(data.get("evidence") or "unspecified"),
        "call": {
            "transport": "http_passthrough_per_call_lease" if use_unheld else "http_passthrough_held_lease",
            "lane": args.lane,
            "json_object": bool(args.json_object),
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "enable_thinking": False,
            "recorded": RECORDED_BY_RUNNER,
        },
        "production_call": dict(PRODUCTION_CALL),
        "seat": seat,
        "summary": summarize(results),
        "cases": [asdict(r) for r in results],
    }
    if stopped:
        report["partial"] = True
        report["stopped"] = stopped
    structural = json.dumps({k: v for k, v in report.items() if k not in ("cases", "stopped")}, sort_keys=True)
    assert_arm_blind(structural, context="live_report_summary", strict=True)
    if stopped:
        assert_arm_blind(stopped, context="live_report_stopped", strict=False)
    assert_arm_blind(json.dumps(report, sort_keys=True), context="live_report_full", strict=False)
    exit_code = EXIT_RECALLED if (stopped and stopped.startswith("recalled")) else (
        EXIT_UNAVAILABLE if stopped else 0
    )
    return report, exit_code


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fixed-set disagreement eval for the curiosity replica (issue #5099).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="Run deterministic offline harness check (no model call).")
    mode.add_argument("--live", action="store_true", help="Run against the local LLM gateway under an operator lease.")
    ap.add_argument("--offline-profile", default="oracle", choices=("oracle", "always_support", "always_challenge"))
    ap.add_argument("--fixture", type=Path, default=FIXTURE)
    ap.add_argument("--lane", default=DEFAULT_LANE, help="Operator lane for --live (default: agent).")
    ap.add_argument("--gateway", default=None, help="Gateway base URL override (default: ORION_LLM_GATEWAY_URL or 127.0.0.1:8210).")
    ap.add_argument("--unheld", action="store_true", help="Use per-call gateway_call leases instead of a single bus hold.")
    ap.add_argument("--queue-wait-sec", type=float, default=60.0)
    ap.add_argument("--timeout-sec", type=float, default=DEFAULT_CALL_TIMEOUT_SEC)
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--json-object", action="store_true", help="Send response_format=json_object on live calls.")
    ap.add_argument("--json", action="store_true", help="Print JSON report to stdout instead of a table.")
    ap.add_argument("--out", type=Path, default=None, help="Optional path to write the JSON report.")
    args = ap.parse_args(argv)

    if args.offline:
        report = run_eval(
            fixture_path=args.fixture,
            model_fn=make_offline_stub(args.offline_profile),
            mode=f"offline:{args.offline_profile}",
        )
        exit_code = 0
    else:
        report, exit_code = _run_live(args)
        if not report:
            return exit_code

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_table(report))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
