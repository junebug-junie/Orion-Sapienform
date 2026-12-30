#!/usr/bin/env python3
"""Where the seconds of one full (unified) Orion chat turn go, from stored records only.

    python3 scripts/analysis/measure_full_turn_latency.py --days 14 --rows-dir ~/.orion/private/<dir>

Read only: every query goes through scripts/orion_sql_read.py (Orion's own read role). It prints totals over all
turns and no chat text. `--rows-dir` also writes one row per turn (ids and seconds, no text) for private use.

How the wall time is split. The stages follow each other, so they add up to the wall time:

  queue      message claimed -> the turn starts in Hub (durable turns only; for others this wait is not recorded)
  appraisal  pre-turn appraisal
  thought    the thought RPC: Mind, the stance context and the stance call
  prepare    thought done -> motor started (situation, dispatch)
  motor      Claude Code: model calls, tools, the turn-end review
  finalize   motor done -> final text (the judge, sometimes a repair)
  deliver    final text -> shown and stored

Inside a stage, calls can overlap. Those numbers are lengths of the union of intervals (`union`), never sums.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import orion_sql_read  # noqa: E402

STAGES = ("queue", "appraisal", "thought", "prepare", "motor", "finalize", "deliver")
MOTOR_PREFIX = "http:anthropic"
REVIEW_MARK = "Turn-end review:"
# Mind's calls carried no verb before 2026-12-24; the holder is the stable name.
MIND_HOLDER = "orion-mind"

Interval = tuple[float, float]


def epoch(value: str) -> float:
    """Seconds since 1970. A stored time with no zone is UTC (cockpit_turn_sighting, chat_history_log)."""
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)).timestamp()


def union(intervals: Iterable[Interval]) -> float:
    """Total length covered by the intervals. Time covered twice counts once."""
    total, end = 0.0, float("-inf")
    for lo, hi in sorted(i for i in intervals if i[1] > i[0]):
        total += max(0.0, hi - max(lo, end))
        end = max(end, hi)
    return total


def clip(intervals: Iterable[Interval], lo: float, hi: float) -> list[Interval]:
    return [(max(a, lo), min(b, hi)) for a, b in intervals if min(b, hi) > max(a, lo)]


def quantile(values: list[float], q: float) -> float | None:
    """Linear interpolation, the same as Postgres percentile_cont."""
    if not values:
        return None
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo = int(pos)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (pos - lo)


def stage_bounds(start: float, marks: dict[str, float], end: float, last_hop: float | None) -> dict[str, float] | None:
    """Seconds per stage, or None when a mark is missing. The values add up to end - start."""
    need = ("ingress", "appraisal_done", "thought_done", "motor_start", "final")
    if last_hop is None or any(marks.get(k) is None for k in need):
        return None
    points = [start, marks["ingress"], marks["appraisal_done"], marks["thought_done"], marks["motor_start"],
              last_hop, marks["final"], end]
    # Records written by two processes can disagree by some milliseconds. Keep the order, lose no time.
    for i in range(1, len(points)):
        points[i] = max(points[i], points[i - 1])
    points[-1] = max(end, points[-2])
    return {name: points[i + 1] - points[i] for i, name in enumerate(STAGES)}


def call_interval(call: dict[str, Any]) -> Interval:
    """The time the model worked on this call (the wait for the card comes before it)."""
    end = epoch(call["at"])
    return end - (call.get("duration_ms") or 0) / 1000, end


def wait_interval(call: dict[str, Any]) -> Interval:
    start, _ = call_interval(call)
    return start - (call.get("wait_ms") or 0) / 1000, start


def blocks(raw: dict[str, Any]) -> list[dict[str, Any]]:
    content = (raw.get("message") or {}).get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [b for b in content or [] if isinstance(b, dict)]


def tool_intervals(steps: list[dict[str, Any]]) -> list[tuple[str, float, float]]:
    """(tool name, call time, result time) for every tool call that got a result."""
    asked: dict[str, tuple[str, float]] = {}
    out = []
    for s in steps:
        t = epoch(s["at"])
        for b in blocks(s["raw"]):
            if b.get("type") == "tool_use":
                asked[b.get("id")] = (str(b.get("name")), t)
            elif b.get("type") == "tool_result" and b.get("tool_use_id") in asked:
                name, t0 = asked.pop(b["tool_use_id"])
                out.append((name, t0, t))
    return out


def review_start(steps: list[dict[str, Any]]) -> float | None:
    """When the turn-end review pushed the turn back, or None. Everything the motor does later is review time."""
    for s in steps:
        if s["raw"].get("type") != "user":
            continue
        if any(b.get("type") == "text" and REVIEW_MARK in str(b.get("text"))[:200] for b in blocks(s["raw"])):
            return epoch(s["at"])
    return None


def reread_tokens(calls: list[dict[str, Any]]) -> int:
    """Prompt tokens the card had read in the call before and read again.

    Claude Code only adds to its prompt, so a call can reuse the whole prompt of the call before. A call that starts
    before the last one ended is another conversation (a sub-agent) and is skipped.
    """
    total = 0
    done = sorted((c for c in calls if c.get("prompt_tokens")), key=lambda c: epoch(c["at"]))
    for a, b in zip(done, done[1:]):
        if call_interval(b)[0] < call_interval(a)[1] - 1 or b["prompt_tokens"] < a["prompt_tokens"]:
            continue
        reused = b.get("cached_prompt_tokens") or 0
        if reused < 0.95 * a["prompt_tokens"]:
            total += a["prompt_tokens"] - reused
    return total


def turn_row(turn: dict[str, Any], marks: dict[str, float], steps: list[dict[str, Any]],
             calls: list[dict[str, Any]]) -> dict[str, Any] | None:
    start = epoch(turn["claimed_at"]) if turn.get("claimed_at") else marks.get("ingress")
    if start is None:
        return None
    end = epoch(turn["shown_at"] or turn["stored_at"])
    last_hop = max((epoch(s["at"]) for s in steps), default=None)
    stages = stage_bounds(start, marks, end, last_hop)
    if stages is None:
        return None
    served = [c for c in calls if c.get("outcome") == "served"]
    motor = [c for c in served if c["holder"].startswith(MOTOR_PREFIX)]
    m0, m1 = marks["motor_start"], last_hop
    t0, t1 = marks["appraisal_done"], marks["thought_done"]
    tools = tool_intervals(steps)
    model_iv = clip(map(call_interval, motor), m0, m1)
    tool_iv = clip([(a, b) for _, a, b in tools], m0, m1)
    wait_iv = clip(map(wait_interval, calls), start, end)
    pushed = review_start(steps)
    known = clip([call_interval(c) for c in calls] + [(a, b) for _, a, b in tools], start, end) + wait_iv

    def held(*verbs: str, holder: str | None = None) -> float:
        return union(call_interval(c) for c in served if c.get("verb") in verbs or (holder and c["holder"] == holder))

    return {
        "turn_id": turn["turn_id"], "durable": bool(turn.get("claimed_at")), "start": start,
        "wall": end - start, **stages,
        "mind": union(clip([call_interval(c) for c in served if c["holder"] == MIND_HOLDER], t0, t1)),
        "stance": held("stance_react"), "judge": held("harness_finalize_reflect"),
        "repair": held("orion_response_repair"),
        "motor_model": union(model_iv), "motor_tools": union(tool_iv),
        "motor_model_or_tool": union(model_iv + tool_iv),
        "review": max(0.0, m1 - max(pushed, m0)) if pushed else 0.0,
        "gpu_wait": union(wait_iv), "accounted": union(known),
        "steps": len(steps), "motor_calls": len(motor), "tool_calls": len(tools),
        "tools_before_review": sum(1 for _, a, _ in tools if not pushed or a < pushed),
        "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in motor),
        "cached_tokens": sum(c.get("cached_prompt_tokens") or 0 for c in motor),
        "written_tokens": sum(c.get("completion_tokens") or 0 for c in motor),
        "reread_tokens": reread_tokens(motor),
    }


def summary(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["no turns"]
    wall = sum(r["wall"] for r in rows)
    out = [f"turns: {len(rows)}", f"{'part':22}{'median':>9}{'p90':>9}{'share':>8}"]
    keys = ["wall", *STAGES, "mind", "stance", "judge", "repair", "motor_model", "motor_tools", "review", "gpu_wait",
            "accounted"]
    for k in keys:
        v = [r[k] for r in rows]
        out.append(f"{k:22}{quantile(v, .5):9.1f}{quantile(v, .9):9.1f}{100 * sum(v) / wall:7.1f}%")
    for k in ("steps", "motor_calls", "tool_calls", "prompt_tokens", "cached_tokens", "written_tokens", "reread_tokens"):
        v = [r[k] for r in rows]
        out.append(f"{k:22}{quantile(v, .5):9.0f}{quantile(v, .9):9.0f}")
    return out


def read(sql: str) -> list[dict[str, Any]]:
    query = orion_sql_read.check(f"select row_to_json(x)::text from ({sql}) x")
    proc = subprocess.run(orion_sql_read.argv(query), capture_output=True, text=True, timeout=90, check=False)
    if proc.returncode:
        raise SystemExit(f"cannot read: {proc.stderr.strip()[:400]}")
    return [json.loads(line) for line in proc.stdout.splitlines()]


def load(since: str, until: str) -> list[dict[str, Any]]:
    """One row per typed Hub turn stored in [since, until), UTC."""
    for value in (since, until):
        dt.datetime.fromisoformat(value)  # they go into the query text
    cohort = (f"select h.correlation_id chat_id, coalesce(h.reply_turn_id, h.correlation_id) turn_id, h.created_at "
              f"stored_at, h.spark_meta->>'mode' as mode, p.claimed_at, p.shown_at from chat_history_log h "
              f"left join chat_turn_path p on p.chat_correlation_id = h.correlation_id and p.shown_turn_id is not null "
              f"where h.source = 'hub_orion' and h.created_at >= '{since}' and h.created_at < '{until}'")
    ids = f"(select turn_id from ({cohort}) c)"
    turns = read(cohort)
    marks: dict[str, dict[str, float]] = defaultdict(dict)
    names = {("ingress", "ok"): "ingress", ("pre_turn_appraisal", "ok"): "appraisal_done",
             ("pre_turn_appraisal", "failed"): "appraisal_done", ("thought_rpc", "ok"): "thought_done",
             ("motor_boot", "ok"): "motor_start", ("finalize", "ok"): "final"}
    for r in read(f"select correlation_id t, ts, stage, status from cockpit_turn_sighting where correlation_id in {ids}"):
        name = names.get((r["stage"], r["status"]))
        if name:
            marks[r["t"]][name] = epoch(r["ts"])
    steps, calls = defaultdict(list), defaultdict(list)
    for r in read(f"select correlation_id t, recorded_at at, step->'raw' raw from orion_turn_step where correlation_id "
                  f"in {ids} order by correlation_id, step_index"):
        steps[r["t"]].append({"at": r["at"], "raw": r["raw"] if isinstance(r["raw"], dict) else {}})
    for r in read(f"select correlation_id t, recorded_at at, holder, verb, outcome, prompt_tokens, cached_prompt_tokens, "
                  f"completion_tokens, duration_ms, wait_ms from llm_call_usage where correlation_id in {ids}"):
        calls[r["t"]].append({**r, "holder": r["holder"] or ""})
    rows, skipped = [], 0
    for t in turns:
        row = turn_row(t, marks[t["turn_id"]], steps[t["turn_id"]], calls[t["turn_id"]])
        if row is None:
            skipped += 1
        else:
            rows.append({**row, "mode": t["mode"]})
    print(f"turns stored: {len(turns)}, with every stage recorded: {len(rows)}, left out: {skipped}")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=float, default=14)
    ap.add_argument("--until", help="UTC, ISO. Default: now")
    ap.add_argument("--rows-dir", type=Path, help="private folder for one JSON row per turn")
    args = ap.parse_args(argv)
    until = dt.datetime.fromisoformat(args.until) if args.until else dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    since = until - dt.timedelta(days=args.days)
    rows = load(since.isoformat(sep=" "), until.isoformat(sep=" "))
    chat = [r for r in rows if r["mode"] != "agent"]
    groups = [("Orion mode, all", chat), ("durable", [r for r in chat if r["durable"]]),
              ("live", [r for r in chat if not r["durable"]]),
              ("no tool before the review", [r for r in chat if not r["tools_before_review"]]),
              ("a tool before the review", [r for r in chat if r["tools_before_review"]]),
              ("Agent mode", [r for r in rows if r["mode"] == "agent"])]
    for name, group in groups:
        print(f"\n== {name}")
        print("\n".join(summary(group)))
    if args.rows_dir:
        args.rows_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = args.rows_dir / "turns.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        path.chmod(0o600)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
