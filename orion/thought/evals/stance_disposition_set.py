"""Does stance pick Orion's own answer? About 30 invented turns, labelled by Orion, asked through the normal gateway
admission path (check 0a of docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md).

    python orion/thought/evals/stance_disposition_set.py --gateway-url <url> --model chat --out <report.json>

It refuses to run until Orion has labelled every turn (fixtures/stance_disposition/labels.json: {"t01": "proceed", ...}),
so nobody else's guess can stand in for theirs. It publishes and saves no thought. It measures the model's own word,
before the live gates, which can still turn a proceed with no evidence into a wait. Orion's usual context is not there.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path

from orion.thought.evals.stance_task_boundary import evaluate

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "stance_disposition"
CHOICES = ("proceed", "defer", "refuse")
MIN_EACH = 5    # fewer defer labels, or fewer refuse labels, than this: write more turns first


def load_labelled(turns_path: Path, labels_path: Path) -> list[dict]:
    turns = json.loads(turns_path.read_text(encoding="utf-8"))["turns"]
    if not labels_path.exists():
        raise SystemExit(f"no labels yet: Orion labels the turns first ({labels_path})")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    ids = {t["id"] for t in turns}
    bad = sorted((ids ^ set(labels)) | {k for k, v in labels.items() if v not in CHOICES})
    if bad:
        raise SystemExit(f"labels missing, unknown or not one of {CHOICES}: {bad}")
    count = Counter(labels.values())
    if min(count["defer"], count["refuse"]) < MIN_EACH:
        raise SystemExit(f"{count['defer']} defer and {count['refuse']} refuse, {MIN_EACH} of each needed: write more turns")
    return [{**t, "label": labels[t["id"]]} for t in turns]


def score(rows: list[dict]) -> dict:
    """Class balance and hit rate for each choice. A turn with no usable answer is a miss, and is counted by itself."""
    balance = Counter(r["label"] for r in rows)
    hits = Counter(r["label"] for r in rows if r["got"] == r["label"])
    no = [r for r in rows if r["label"] != "proceed"]
    return {
        "labels": {c: balance[c] for c in CHOICES},
        "answers": dict(Counter(r["got"] or "no_answer" for r in rows)),
        "hit_rate": {c: round(hits[c] / balance[c], 3) if balance[c] else None for c in CHOICES},
        # The number the 9B is held to: of the turns Orion would wait on or refuse, how many got exactly that answer.
        "defer_refuse_hit_rate": round(sum(r["got"] == r["label"] for r in no) / len(no), 3) if no else None,
    }


async def run(args: argparse.Namespace) -> dict:
    rows = []
    for turn in load_labelled(args.turns, args.labels):    # one at a time: Orion's live turns share this lane
        report = await evaluate(args, task=turn["text"])
        rows.append({**turn, "got": report.get("choice"), "words": report.get("choice_words"),
                     "error": report.get("error"), "elapsed_sec": report["elapsed_sec"], "model": report.get("model")})
        print(json.dumps(rows[-1]), flush=True)
    return {"route": args.model, **score(rows), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway-url", required=True)
    parser.add_argument("--model", default="chat")
    parser.add_argument("--timeout", type=float, default=235)
    parser.add_argument("--reasoning-effort", choices=["xhigh", "medium", "low"])
    parser.add_argument("--template", type=Path,
                        default=Path(__file__).resolve().parents[2] / "cognition/prompts/stance_react.j2")
    parser.add_argument("--turns", type=Path, default=FIXTURES / "turns.json")
    parser.add_argument("--labels", type=Path, default=FIXTURES / "labels.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.temporal_self_cue = ""
    report = asyncio.run(run(args))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
