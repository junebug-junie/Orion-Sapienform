"""Can a local model tell which offered memories a finished reply used? (opt-in, live, read-only)

Every answered chat turn with Juniper in the window that was offered a stored memory gets one reading
(``orion/living_memory/reading.py``), with the decoys mixed in blind. The number that decides is the gap between how often
an offered memory is named and how often a decoy is: the same model, the same reply, memories on the same subject.

The report holds private words and stays local (``--out``, outside the repo). It writes nothing to the database. Each call
goes through the GPU pool as operator work, behind all of Orion's own (``orion/evals/leased_llm.py``).

    ORION_BUS_URL=... PGURL=... python -m orion.living_memory.evals.run_memory_use_trial --days 28 --lane agent --out <dir>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from orion.living_memory.reading import PROMPT_VERSION, ReadingReplyError, body, build_prompt, make_sheet, read_answer
from orion.living_memory.sql import TEXTS_SQL, TURNS_SQL, flat

PASS_MIN_GAP = 0.05  # an offered memory must be named at least this much more often than a decoy (lower bound)


def interval(rows: Sequence[dict[str, Any]], *, draws: int = 2000, seed: int = 7) -> Optional[tuple[float, float]]:
    """95% interval of (offered named rate - decoy named rate), resampling whole turns."""
    rows = [r for r in rows if r["decoys"]]
    if not rows:
        return None
    rng = random.Random(seed)
    gaps = sorted(_gap([rng.choice(rows) for _ in rows]) for _ in range(draws))
    return gaps[math.floor(0.025 * draws)], gaps[math.ceil(0.975 * draws) - 1]


def _gap(rows: Sequence[dict[str, Any]]) -> float:
    return (sum(len(r["used"]) for r in rows) / max(1, sum(len(r["offered"]) for r in rows))
            - sum(len(r["decoys_claimed"]) for r in rows) / max(1, sum(len(r["decoys"]) for r in rows)))


def summarize(rows: Sequence[dict[str, Any]], failed: int = 0) -> dict[str, Any]:
    offered, decoys = sum(len(r["offered"]) for r in rows), sum(len(r["decoys"]) for r in rows)
    used = [u for r in rows for u in r["used"]]
    claimed = sum(len(r["decoys_claimed"]) for r in rows)
    ci = interval(rows)
    return {
        "prompt_version": PROMPT_VERSION, "turns_read": len(rows), "turns_failed": failed,
        "offered": offered, "used": len(used), "used_rate": len(used) / offered if offered else None,
        "decoys": decoys, "decoys_claimed": claimed, "decoy_rate": claimed / decoys if decoys else None,
        "gap_95": ci, "passes": bool(ci and ci[0] >= PASS_MIN_GAP),
        "turns_with_a_use": sum(bool(r["used"]) for r in rows), "different_memories_used": len({u["ref"] for u in used}),
        "used_older_than_7d": sum((u["age_days"] or 0) > 7 for u in used),
        "offered_older_than_7d": sum((a or 0) > 7 for r in rows for a in r["offered_age_days"]),
        "quote_not_in_reply": sum(r["quote_not_in_reply"] for r in rows), "unknown_label": sum(r["unknown_label"] for r in rows),
    }


def rows_so_far(out: Path) -> list[dict[str, Any]]:
    """What an earlier run in ``out`` read before the pool took its seat back. Same prompt version only."""
    kept, report = out / "rows.json", out / "report.json"
    if not kept.exists():
        return []
    if report.exists() and json.loads(report.read_text()).get("prompt_version") != PROMPT_VERSION:
        raise SystemExit(f"{out} holds readings of another prompt version; use a new --out")
    return json.loads(kept.read_text())


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=28)
    ap.add_argument("--limit", type=int, default=0, help="newest N turns (0: all)")
    ap.add_argument("--lane", default="agent")
    ap.add_argument("--queue-wait-sec", type=float, default=1200)
    ap.add_argument("--out", required=True, help="a folder; one that holds a stopped run is continued")
    ap.add_argument("--dry", action="store_true", help="build the sheets, call no model")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import psycopg
    from psycopg.rows import dict_row

    now = datetime.now(timezone.utc)
    with psycopg.connect(os.environ["PGURL"], row_factory=dict_row, options="-c default_transaction_read_only=on") as conn:
        turns = conn.execute(TURNS_SQL, {"since": now - timedelta(days=args.days), "until": now, "skip": [], "limit": 10000}).fetchall()
        turns = turns[-args.limit:] if args.limit else turns
        refs = sorted({r for t in turns for r in flat(t["injected"]) + flat(t["candidates"])})
        words = {r["ref"]: r for r in conn.execute(TEXTS_SQL, {"refs": refs}).fetchall()}
    texts = {k: v["text"] for k, v in words.items()}

    def age(ref: str, at: datetime) -> Optional[float]:
        when = words.get(ref, {}).get("occurred_at")
        return round((at - when).total_seconds() / 86400, 2) if when else None

    rows = rows_so_far(out)
    done = {r["correlation_id"] for r in rows}
    jobs = []
    for t in turns:
        if t["correlation_id"] in done:
            continue
        sheet = make_sheet(t["correlation_id"], flat(t["injected"]), flat(t["candidates"]), texts, seen=flat(t["seen"]))
        if sheet.items:
            jobs.append((t, sheet, build_prompt(sheet, message=t["prompt"], reply=t["response"], earlier=t["earlier"])))
    print(f"turns={len(turns)} read_before={len(rows)} sheets={len(jobs)} without_decoys={sum(not j[1].decoys for j in jobs)} prompt_chars_max={max((len(j[2]) for j in jobs), default=0)}")
    if args.dry:
        return 0

    from orion.evals.leased_llm import EXIT_RECALLED, LaneCallError, LaneRecalled, operator_lane_sync

    failed, stopped = 0, None
    try:
        with operator_lane_sync(args.lane, holder="operator:memory-use-trial", queue_wait_sec=args.queue_wait_sec) as lane:
            for t, sheet, prompt in jobs:
                started = time.monotonic()
                try:
                    reply = lane.chat(body(prompt), timeout_sec=180)
                    uses = read_answer(reply["choices"][0]["message"].get("content") or "", sheet, t["response"])
                except (LaneCallError, ReadingReplyError) as exc:
                    failed += 1
                    print(f"failed corr={t['correlation_id']} {type(exc).__name__}: {str(exc)[:160]}")
                    continue
                rows.append({
                    "correlation_id": t["correlation_id"], "at": t["replied_at"].isoformat(), "model": reply.get("model"),
                    "offered": sheet.offered, "offered_age_days": [age(r, t["replied_at"]) for r in sheet.offered],
                    "decoys": sheet.decoys, "decoys_claimed": uses.decoys_claimed,
                    "used": [{"ref": r, "quote": q, "text": texts[r], "age_days": age(r, t["replied_at"])} for r, q in uses.used],
                    "decoy_texts": [texts[r] for r in uses.decoys_claimed],
                    "quote_not_in_reply": uses.quote_not_in_reply, "unknown_label": uses.unknown_label,
                    "sec": round(time.monotonic() - started, 2)})
                (out / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    except LaneRecalled as exc:
        stopped = str(exc)
    report = {**summarize(rows, failed), "stopped": stopped}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return EXIT_RECALLED if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
