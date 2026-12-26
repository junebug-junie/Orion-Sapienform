"""Send every request kind of lane_requests.py to the model on hecate now, and read each answer with its caller's own parser.

This answers what no offline test can: does this model give answers Orion's steps can use? Run it once per model. Every
request is made up; none holds a real conversation. It takes one operator seat on agent-deep and calls the gateway only.

    # in a debug lane (scripts/gpu_debug_lane.py open agent-deep ...), or without "run" while the lane is lent
    .venv/bin/python scripts/gpu_debug_lane.py run agent-deep -- .venv/bin/python services/orion-lapilli-host/evals/run_lane_replay.py --out DIR/tinfield.jsonl

Exit: 0 every kind usable every time, 1 some answer was not, 2 no seat, 3 the pool took the seat back (partial file).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent)]

import lane_requests  # noqa: E402

from orion.evals.leased_llm import (  # noqa: E402
    EXIT_RECALLED, EXIT_UNAVAILABLE, LaneCallError, LaneRecalled, LaneUnavailable, operator_lane_sync,
)

HOLDER = "operator:lapilli-lane-replay"


def ask(lane: Any, case: lane_requests.LaneCase) -> dict[str, Any]:
    started = time.monotonic()
    row: dict[str, Any] = {"case": case.name, "route": case.route}
    try:
        reply = lane.post("/v1/chat/completions", case.payload)
    except LaneCallError as exc:
        return {**row, "sec": round(time.monotonic() - started, 1), "problems": [f"call failed: {exc}"]}
    choice = (reply.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = message.get("content") or ""
    problems = case.check(text, reply)
    if choice.get("finish_reason") == "length":
        problems = [*problems, "cut off at max_tokens"]
    thought = len(message.get("reasoning_content") or message.get("reasoning") or "")
    if thought and (case.payload.get("chat_template_kwargs") or {}).get("enable_thinking") is False:
        problems = [*problems, "thought although thinking was off"]
    return {**row, "sec": round(time.monotonic() - started, 1), "finish": choice.get("finish_reason"),
            "tokens": (reply.get("usage") or {}).get("completion_tokens"),
            "thought_chars": thought,
            "problems": problems, "text": text}


def report(rows: list[dict[str, Any]]) -> tuple[str, bool]:
    kinds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        kinds[row["case"]].append(row)
    lines, good = [], sum(not r["problems"] for r in rows)
    for name, got in kinds.items():
        ok = sum(not r["problems"] for r in got)
        why = sorted({p for r in got for p in r["problems"]})
        lines.append(f"{ok}/{len(got)}  {name}  slowest {max(r['sec'] for r in got)} s" + (f"  {why[:3]}" if why else ""))
    return "\n".join([*lines, f"usable: {good} of {len(rows)}"]), good == len(rows)


def main(argv: list[str] | None = None, *, http_transport: Any = None, lane_factory: Any = operator_lane_sync) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True, help="one JSON line per answer; keep it outside the repo")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--only", nargs="*", help="case names")
    args = ap.parse_args(argv)
    skipped: list[str] = []
    cases = [c for c in lane_requests.build_cases(skipped) if not args.only or c.name in args.only]
    for why in skipped:
        print(f"NOT RUN: {why}", file=sys.stderr)
    if not cases:
        ap.error("no such case")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    code = 0
    try:
        with lane_factory("agent-deep", holder=HOLDER, http_transport=http_transport) as lane, args.out.open("w") as out:
            model = lane.lease.grant.profile_name
            print(f"model: {model}", flush=True)
            for _ in range(args.repeat):
                for case in cases:
                    row = {"model": model, **ask(lane, case)}
                    rows.append(row)
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
    except LaneUnavailable as exc:
        print(f"no seat: {exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except LaneRecalled as exc:
        print(f"stopped early: {exc}", file=sys.stderr)
        code = EXIT_RECALLED
    text, clean = report(rows)
    print(text)
    return code or (0 if clean and not skipped else 1)


if __name__ == "__main__":
    sys.exit(main())
