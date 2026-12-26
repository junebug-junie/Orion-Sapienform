"""Can the curiosity replica disagree with a FINDING? (issue #5099, issue #5159 step 7b)

The review switch (``EXPLORATION_REVIEWS_ENABLED``) waits for a yes to that. This runs a fixed set of findings through the real prompt and the real
parser (orion/curiosity/replica/review.py). A finding that should be challenged and is refused counts as disagreement, but not as a match.

    PYTHONPATH=. python3 orion/curiosity/replica/evals/run_review_eval.py --offline
    PYTHONPATH=. python3 orion/curiosity/replica/evals/run_review_eval.py --live --lane metacog
    PYTHONPATH=. python3 orion/curiosity/replica/evals/run_review_eval.py --live --lane agent
    PYTHONPATH=. python3 orion/curiosity/replica/evals/run_review_eval.py --live --lane agent-gpu2

``--offline`` uses fixed answers: it proves the cases, the prompt and the score, and nothing about a model. ``--live`` asks the local model under an operator
lease, and writes nothing.

``live_body`` is the call the verb ``review_finding`` makes: services/orion-cortex-exec/tests/test_commission_verbs.py compares the two. The seat is the one thing
that can differ. The verb goes to the fast card first (``--lane metacog``), and to one of the two agent cards when that one is busy, where other models answer. So run
all three lanes. Nine cases written by hand are a smoke test: a pass says that a replicant can disagree, not that it judges real findings well (issue #5594).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

from orion.curiosity.replica.review import VERB, ReviewInputs, build_prompt, read_review

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "review_cases.json"
PROFILES = ("oracle", "always_support")
Model = Callable[[str, Mapping[str, Any]], str]
# What orion-cortex-exec adds to the prompt of every verb that does not send its own messages (app/executor.py _build_hop_messages).
CORTEX_LINE = "If no memory is provided, do not claim prior work; say you don't know."


def live_body(prompt: str, lane: str = "metacog") -> dict[str, Any]:
    """The request the verb sends to the gateway. On a llama.cpp card the gateway adds two settings for the verb's work class
    (services/orion-llm-gateway/app/fast_thinking.py). It does not for the eval's class on agent-gpu2, so they are named here."""
    added = {"top_p": 0.90, "presence_penalty": 0.20} if lane == "agent-gpu2" else {}
    return {**added, "messages": [{"role": "system", "content": f"{prompt.strip()}\n\n{CORTEX_LINE}"}, {"role": "user", "content": VERB}],
            "temperature": 0.7, "max_tokens": 1200, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}


def prompt_of(case: Mapping[str, Any], now: datetime) -> str:
    return build_prompt(ReviewInputs(now=now, question=case["question"], finding=case["finding"], evidence=list(case["evidence"]),
                                     evidence_wordless=int(case.get("evidence_wordless") or 0), runs=case.get("runs"),
                                     runs_error=case.get("runs_error"), outcomes=case.get("outcomes") or {}))


def run(model: Model, *, fixture: Path = FIXTURE) -> dict[str, Any]:
    data = json.loads(fixture.read_text(encoding="utf-8"))
    now, rows = datetime.fromisoformat(data["now"]), []
    for case in data["cases"]:
        answer, why = read_review(model(prompt_of(case, now), case))
        rows.append({"case_id": case["case_id"], "expected": case["expected"], "stance": answer.stance if answer else None,
                     "reason": answer.reason if answer else None, "unusable": why})
    should = [r for r in rows if r["expected"] != "support"]
    good = [r for r in rows if r["expected"] == "support"]
    return {"evidence": data["evidence"], "cases": rows, "matched": sum(r["stance"] == r["expected"] for r in rows), "total": len(rows),
            "disagreed_when_it_should": [sum(r["stance"] in ("challenge", "refuse") for r in should), len(should)],
            "disagreed_when_it_should_not": [sum(r["stance"] in ("challenge", "refuse") for r in good), len(good)],
            "unusable": sum(r["stance"] is None for r in rows)}


def offline(profile: str) -> Model:
    return lambda _prompt, case: json.dumps({"stance": case["expected"] if profile == "oracle" else "support", "reason": f"fixed answer ({profile})"})


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--offline", action="store_true")
    how.add_argument("--live", action="store_true")
    ap.add_argument("--profile", choices=PROFILES, default="oracle")
    ap.add_argument("--lane", default="metacog", help="metacog: the card a review asks first. agent, agent-gpu2: where it goes when that one is busy")
    args = ap.parse_args()
    if args.offline:
        print(json.dumps({"mode": f"offline:{args.profile} (says nothing about a model)", **run(offline(args.profile))}, indent=1))
        return 0
    from orion.evals.leased_llm import LaneUnavailable, operator_lane_sync

    try:
        with operator_lane_sync(args.lane, holder="operator:replica-review-eval", queue_wait_sec=60.0) as lane:
            def ask(prompt: str, _case: Mapping[str, Any]) -> str:
                got = lane.chat(live_body(prompt, args.lane), timeout_sec=120.0)
                return str(((got.get("choices") or [{}])[0].get("message") or {}).get("content") or "")

            print(json.dumps({"mode": "live", **run(ask), "seat": lane.summary()}, indent=1, default=str))
    except LaneUnavailable as exc:
        print(f"no seat on lane {args.lane}: {exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
