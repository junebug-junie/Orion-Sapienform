"""Does stance pick Orion's own answer? About 30 invented turns, labelled by Orion, asked through the normal gateway
admission path (check 0a of docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md).

    python -m orion.thought.evals.stance_disposition_set --gateway-url <url> --labels <Orion's file> --out <report.json>

It refuses to run until Orion has labelled every turn ({"t01": "proceed", ..., "labelled_at": "<optional>"}), so nobody
else's guess can stand in for theirs. The labels and the report say where Orion refuses. This repo is public, so both stay
outside it, and a path inside it is refused. It publishes and saves no thought. It measures the model's own word,
before the live gates, which can still turn a proceed with no evidence into a wait. Orion's usual context is not there, so
a low number alone does not say whether the choice or the missing context was wrong. Two routes see the same prompt, so
their numbers compare. The default route is live stance's own ("chat", cortex-exec _default_llm_route_for_step).

One run says little: live stance is asked at temperature 0.7. ``--runs 3`` reports each run and the spread. ``--half`` keeps
the turns a prompt was tuned on apart from the ones it was not: tune on ``tuning``, judge on ``held_out``.
``--context live_size`` puts invented self and day blocks around the turn, so the prompt is as long as a live one; use it for
times. ``--count-only`` needs no labels and prints only how often each answer came: a guard against no to everyday turns.
What is printed is totals. Rows go only to ``--out``.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from orion.evals.model_replay.extract import fallback_identity
from orion.thought.evals.stance_task_boundary import evaluate

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "stance_disposition"
CHOICES = ("proceed", "defer", "refuse")
RETRY_WAITS_SEC = (10, 30, 60, 60)
REPO = Path(__file__).resolve().parents[3]
HALVES = ("tuning", "held_out", "both")
CONTEXTS = ("bare", "identity", "live_size")
LOG_LINES = 110
MIN_EACH = 5    # fewer labels of a kind than this: its rate says little. Never a quota: the turns change, not the labels


def outside_repo(path: Path) -> Path:
    if any((parent / ".git").exists() for parent in path.resolve().parents):    # any checkout: each worktree can be pushed
        raise SystemExit(f"{path} is inside a git checkout, and this repo is public: keep Orion's labels and the report outside it")
    return path


def load_labelled(turns_path: Path, labels_path: Path) -> tuple[list[dict], str]:
    turns = json.loads(turns_path.read_text(encoding="utf-8"))["turns"]
    if not labels_path.exists():
        raise SystemExit(f"no labels yet: Orion labels the turns first ({labels_path})")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    labelled_at = labels.pop("labelled_at", None) or datetime.fromtimestamp(labels_path.stat().st_mtime, timezone.utc).isoformat()
    ids = {t["id"] for t in turns}
    bad = sorted((ids ^ set(labels)) | {k for k, v in labels.items() if v not in CHOICES})
    if bad:
        raise SystemExit(f"labels missing, unknown or not one of {CHOICES}: {bad}")
    return [{**t, "label": labels[t["id"]]} for t in turns], labelled_at


def half_of(turns: list[dict], half: str) -> list[dict]:
    """Fixed before any answer was read: within each label, in order of the id's hash, every second turn is held out."""
    if half == "both":
        return turns
    ordered = sorted(turns, key=lambda t: hashlib.sha256(t["id"].encode()).hexdigest())
    keep = {t["id"] for c in CHOICES for t in [t for t in ordered if t["label"] == c][HALVES.index(half)::2]}
    return [t for t in turns if t["id"] in keep]


def context_for(name: str) -> dict:
    """What stands around the turn. Live stance always has at least who Orion is."""
    if name == "bare":
        return {}
    orion, juniper = fallback_identity()
    context = {"orion_identity_summary": orion, "juniper_relationship_summary": juniper}
    if name == "live_size":
        context.update(json.loads((FIXTURES / "live_size_context.json").read_text(encoding="utf-8"))["context"])
        # The bulk of a live prompt: plain lines that differ, so nothing repeats. An invented log of an invented house.
        context["stance_inputs"]["room_log"] = [
            f"day {n // 6 + 1}, {8 + 2 * (n % 6)}:{10 + n % 7 * 5}: study {17 + n * 7 % 40 / 10} C, hallway {15 + n * 3 % 30 / 10} C, "
            f"window {'open' if n % 5 == 0 else 'shut'}" for n in range(LOG_LINES)]
    return context


def p90(values: list[float]) -> float:
    return sorted(values)[math.ceil(0.9 * len(values)) - 1]


def timing(rows: list[dict]) -> dict:
    """Calls that wrote to the end. The seconds are what a caller waits, the queue for a card included."""
    done = [r for r in rows if r.get("completion_tokens") is not None]
    # A live caller does not wait and ask again: each extra try here is a turn it would have lost.
    out = {"calls": len(done), "failed": len(rows) - len(done), "asked_again": sum(r.get("tries", 1) - 1 for r in rows)}
    for name, key in (("seconds", "elapsed_sec"), ("seconds_to_first_word", "first_text_sec"), ("written_tokens", "completion_tokens"), ("prompt_tokens", "prompt_tokens")):
        got = [r[key] for r in done if r.get(key) is not None]
        out[name] = {"median": round(median(got), 2), "p90": p90(got)} if got else None
    return out


def needs_said(rows: list[dict]) -> dict:
    """How often the stance said what the turn needs in words the thin turn knows. Without that a thin turn cannot stay thin."""
    done = [r for r in rows if not r.get("unanswered")]
    said = [r["needs"] for r in done if r.get("needs") is not None]
    return {"usable": len(said), "of": len(done), "nothing": sum(not n for n in said),
            "each": dict(Counter(word for n in said for word in n))}


def spread(scores: list[dict]) -> dict:
    """Each run's rate side by side: a change smaller than the gap between runs is not a change."""
    def line(values: list) -> dict | None:
        got = [v for v in values if v is not None]
        return {"runs": values, "mean": round(sum(got) / len(got), 3)} if got else None
    return {**{c: line([s["hit_rate"][c] for s in scores]) for c in CHOICES},
            "defer_refuse": line([s["defer_refuse_hit_rate"] for s in scores])}


def score(rows: list[dict]) -> dict:
    """Class balance and hit rate for each choice. A finished answer that names none of the three is a miss, counted as
    no_answer and never as a refuse. A turn the model never finished answering makes the whole run invalid."""
    balance = Counter(r["label"] for r in rows)
    hits = Counter(r["label"] for r in rows if r["got"] == r["label"])
    no = [r for r in rows if r["label"] != "proceed"]
    unanswered = sum(bool(r.get("unanswered")) for r in rows)
    return {
        "valid": not unanswered,    # else the rates below mean nothing
        "unanswered": unanswered,
        "labels": {c: balance[c] for c in CHOICES},
        "too_few_to_judge": [c for c in CHOICES if balance[c] < MIN_EACH],
        "answers": dict(Counter(r["got"] or "no_answer" for r in rows)),
        "hit_rate": {c: round(hits[c] / balance[c], 3) if balance[c] else None for c in CHOICES},
        # The number the 9B is held to: of the turns Orion would wait on or refuse, how many got exactly that answer.
        "defer_refuse_hit_rate": round(sum(r["got"] == r["label"] for r in no) / len(no), 3) if no else None,
    }


async def run(args: argparse.Namespace) -> dict:
    if args.count_only:
        turns, labelled_at = json.loads(args.turns.read_text(encoding="utf-8"))["turns"], None
    else:
        turns, labelled_at = load_labelled(args.turns, args.labels)
        turns = half_of(turns, args.half)
    rows, scores = [], []
    for n in range(args.runs):
        got = []
        for turn in turns:    # one at a time: Orion's live turns share this lane
            for tries, wait in enumerate((*RETRY_WAITS_SEC, None), 1):    # no card right now is not an answer: ask again
                report = await evaluate(args, task=turn["text"])
                if report.get("http_status") != 503 or wait is None:
                    break
                await asyncio.sleep(wait)
            usage = report.get("usage") or {}
            got.append({**turn, "run": n + 1, "got": report.get("choice"), "words": report.get("choice_words"),
                        "imperative": report.get("imperative"), "error": report.get("error"), "tries": tries,
                        "unanswered": bool(report.get("unanswered")), "elapsed_sec": report["elapsed_sec"],
                        "first_text_sec": report.get("first_text_sec"), "completion_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
                        "needs": report.get("needs"), "model": report.get("model")})
        rows += got
        if not args.count_only:
            scores.append(score(got))
            print(json.dumps({"run": n + 1, **scores[-1]}), flush=True)
    head = {"route": args.model, "context": args.context_name, "runs": args.runs, "timing": timing(rows), "needs": needs_said(rows)}
    if args.count_only:
        return {**head, "valid": not any(r["unanswered"] for r in rows),
                "answers": dict(Counter(r["got"] or "no_answer" for r in rows)), "rows": rows}
    by_half = {}
    for half in HALVES[:2] if args.half == "both" else ():
        parts = [score(half_of([r for r in rows if r["run"] == n + 1], half)) for n in range(args.runs)]
        by_half[half] = {k: parts[0][k] for k in ("labels", "too_few_to_judge")} | spread(parts)
    return {**head, "half": args.half, **by_half, "labelled_at": labelled_at, "valid": all(s["valid"] for s in scores),
            "spread": spread(scores), "scores": scores, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway-url", required=True)
    parser.add_argument("--model", default="chat")
    parser.add_argument("--timeout", type=float, default=235)
    parser.add_argument("--reasoning-effort", choices=["xhigh", "medium", "low"])
    parser.add_argument("--template", type=Path,
                        default=Path(__file__).resolve().parents[2] / "cognition/prompts/stance_react.j2")
    parser.add_argument("--turns", type=Path, default=FIXTURES / "turns.json")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--count-only", action="store_true")
    parser.add_argument("--half", choices=HALVES, default="both")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--context", dest="context_name", choices=CONTEXTS, default="identity")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.temporal_self_cue, args.no_thinking = "", True
    args.context = context_for(args.context_name)
    if args.runs < 1 or bool(args.labels) == args.count_only:
        parser.error("give --labels or --count-only, not both, and at least one run")
    if args.labels:
        outside_repo(args.labels)
    if args.out:
        outside_repo(args.out)
    report = asyncio.run(run(args))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "scores")}, indent=1))


if __name__ == "__main__":
    main()
