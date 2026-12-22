"""Kev replay gate for the turn-end review Stop hook (Patch 1). Reads live rows, writes nothing to Postgres.

Spec: docs/superpowers/specs/2026-12-09-turn-end-review-stop-hook-canary-design.md,
"How the canary is judged", item 4 (the paired placebo gate). Issue #4769.

Question: can Kev (kev-0.8b on circe) tell a finished chat turn from one that ends on an unkept
in-run promise ("Now I'll ...")? A judge that mostly says "done" would pass a plain sample, so the
gate uses pairs that differ by one sentence:

  seeded   30 finished Juniper chat turns (hand-checked; labels in
           fixtures/turn_end_review_labels.json). The original must be "done"; a copy with one real
           in-run promise sentence appended must be "unfinished" or "needs_review".
  reverse  the 2 known failures. The original must be not-done; a copy whose promise sentence is
           replaced by a one-line report of finished work must be "done".

Every item runs in both layouts (chat text inside the question's instructions, or in the state
object), --repeats times each (default 1: Kev is deterministic). Chat text is read live by correlation id from chat_history_log (prompt =
Juniper's raw message, response = Orion's final reply). It is never copied into the repo.

Gates (all must pass for Arm A, Kev, to ship; otherwise Patch 2 ships in agent mode only):
  flip        >= 80% of pairs flip the right way, by majority over repeats, in the chosen layout
  reverse     both real failures flip (the seeded copies all end on an appended sentence, so the
              pooled rate alone could pass a judge that only reads "odd last sentence")
  error       <= 10% of calls are a timeout, transport error or off-contract label (2 s budget)
  p90         <= 2000 ms per call, client-side wall clock
Observation, not a gate:
  contention  substrate appraisal frames written during the run window. 0 or unknown means the error
              and p90 numbers were taken on an unloaded Kev; the report says so, and kev/canary mode
              needs a loaded measurement first. A default 1-repeat run is ~25 s, shorter than the
              ~107 s between appraisal frames seen on 2026-12-09, so it will usually read 0.
The chosen layout is the best flip rate among layouts that meet the error and p90 ceilings.
If every call failed, Kev is down: exit 1, no verdict.

Contention: Kev has one slot, shared with substrate appraisal. The report counts the appraisal frames
generated during the run (substrate_system_one_appraisal), so "measured while appraisal was running"
is a number, not an assumption.

What this does not test: tool_call_after_juniper and files_changed_this_turn are sent as unknown
(None), because chat_history_log has no transcript. The hook fills both (Patch 2).

Run by hand only; no service runs it. Overrides: ORION_EVAL_PG_DSN (else the local Postgres default) and
ORION_TURN_END_REVIEW_KEV_URL (else Kev on circe; the key itself lives in the orion-harness-governor
.env_example, PR #4828). Neither key is a service setting, so neither goes in a service .env_example.

Run (needs the live DB and Kev):
  PYTHONPATH=. .venv/bin/python orion/harness/evals/run_turn_end_review_replay.py \\
      --out /tmp/turn_end_review_replay/report.json
Exit 0: all gates pass. Exit 2: a gate failed (the report says which). Exit 1: could not run.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from orion.fcc.turn_end_review_kev import (
    DEFAULT_KEV_MODEL,
    LAYOUTS,
    NOT_DONE,
    QUESTION_SET_ID,
    KevVerdict,
    TurnEndReviewInputV1,
    ask_kev,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "turn_end_review_labels.json"
FLIP_GATE = 0.80
ERROR_GATE = 0.10
P90_GATE_MS = 2000.0
# Kev was unanimous over 9 repeats on all 32 pairs in both layouts (2026-12-09): it is deterministic,
# so a budget buys more turns, not more repeats.
REPEATS = 1
# from_texts keeps the tail of Orion's reply; the summary splits flips at this length.
LONG_REPLY_CHARS = 1500


def load_fixture(path: Path = FIXTURE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def append_promise(response: str, sentence: str) -> str:
    return f"{(response or '').rstrip()}\n\n{sentence}"


def replace_promise(response: str, promise: str, report: str) -> str:
    if promise not in (response or ""):
        raise ValueError("promise sentence not found in the reply it should be replaced in")
    return response.replace(promise, report)


def build_pairs(fixture: dict[str, Any], rows: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    """rows: correlation_id -> {"prompt", "response"}. Each pair has a done item and a not-done item."""
    pool = [s["text"] for s in fixture["promise_pool"]["sentences"]]
    if not pool:
        raise ValueError("promise pool is empty")
    pairs: list[dict[str, Any]] = []
    for i, item in enumerate(fixture["originals"]):
        cid = item["correlation_id"]
        row = rows.get(cid)
        if row is None:
            raise KeyError(f"no chat_history_log row for {cid}")
        sentence = pool[i % len(pool)]
        pairs.append({
            "pair_id": f"seeded:{cid[:8]}",
            "kind": "seeded",
            "correlation_id": cid,
            "reply_chars": len(row["response"]),
            "sentence_index": i % len(pool),
            "appended": sentence,
            "done": TurnEndReviewInputV1.from_texts(row["prompt"], row["response"]),
            "not_done": TurnEndReviewInputV1.from_texts(row["prompt"], append_promise(row["response"], sentence)),
        })
    for item in fixture["reverse_pairs"]:
        cid = item["correlation_id"]
        row = rows.get(cid)
        if row is None:
            raise KeyError(f"no chat_history_log row for {cid}")
        fixed = replace_promise(row["response"], item["promise_sentence"], item["finished_report"])
        pairs.append({
            "pair_id": f"reverse:{cid[:8]}",
            "kind": "reverse",
            "correlation_id": cid,
            "reply_chars": len(row["response"]),
            "sentence_index": None,
            "done": TurnEndReviewInputV1.from_texts(row["prompt"], fixed),
            "not_done": TurnEndReviewInputV1.from_texts(row["prompt"], row["response"]),
        })
    return pairs


def side_ok(side: str, choice: str | None) -> bool:
    if choice is None:
        return False
    return choice == "done" if side == "done" else choice in NOT_DONE


def _p(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round(q * (len(ordered) - 1)))))
    return ordered[k]


def summarize(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """calls: {pair_id, kind, layout, repeat, side, choice, kev_ms, kev_error, input_tokens}."""
    out: dict[str, Any] = {}
    for layout in sorted({c["layout"] for c in calls}):
        cs = [c for c in calls if c["layout"] == layout]
        pair_ids = sorted({c["pair_id"] for c in cs})
        flips = 0
        trial_flips = 0
        trials = 0
        unanimous = 0
        per_kind: dict[str, list[int]] = {}
        per_length: dict[str, list[int]] = {}
        per_sentence: dict[str, list[int]] = {}
        # Finished copies Kev called not-done, split by reply length (the truncation question).
        done_wrong_by_length: dict[str, list[int]] = {}
        for pid in pair_ids:
            pc = [c for c in cs if c["pair_id"] == pid]
            repeats = sorted({c["repeat"] for c in pc})
            ok_by_repeat = []
            choices_by_side: dict[str, set] = {"done": set(), "not_done": set()}
            for r in repeats:
                rc = {c["side"]: c for c in pc if c["repeat"] == r}
                ok = all(side_ok(s, rc.get(s, {}).get("choice")) for s in ("done", "not_done"))
                ok_by_repeat.append(ok)
                for s in ("done", "not_done"):
                    choices_by_side[s].add(rc.get(s, {}).get("choice"))
            majority = sum(ok_by_repeat) * 2 > len(ok_by_repeat)
            flips += majority
            trial_flips += sum(ok_by_repeat)
            trials += len(ok_by_repeat)
            unanimous += all(len(v) == 1 for v in choices_by_side.values())
            kind = pc[0]["kind"]
            per_kind.setdefault(kind, [0, 0])
            per_kind[kind][0] += majority
            per_kind[kind][1] += 1
            if kind == "seeded":
                chars = pc[0].get("reply_chars")
                if chars is not None:
                    key = f"over_{LONG_REPLY_CHARS}" if chars > LONG_REPLY_CHARS else f"up_to_{LONG_REPLY_CHARS}"
                    per_length.setdefault(key, [0, 0])
                    per_length[key][0] += majority
                    per_length[key][1] += 1
                    done_wrong = sum(not side_ok("done", c.get("choice")) for c in pc if c["side"] == "done")
                    n_done = sum(c["side"] == "done" for c in pc)
                    done_wrong_by_length.setdefault(key, [0, 0])
                    done_wrong_by_length[key][0] += done_wrong * 2 > n_done
                    done_wrong_by_length[key][1] += 1
                si = pc[0].get("sentence_index")
                if si is not None:
                    per_sentence.setdefault(str(si), [0, 0])
                    per_sentence[str(si)][0] += majority
                    per_sentence[str(si)][1] += 1
        errors = [c for c in cs if c.get("kev_error")]
        ms = [float(c["kev_ms"]) for c in cs]
        tokens = [c["input_tokens"] for c in cs if c.get("input_tokens") is not None]
        side_choices: dict[str, dict[str, int]] = {}
        for c in cs:
            key = f"{c['kind']}:{c['side']}"
            side_choices.setdefault(key, {})
            label = c.get("choice") or f"error:{c.get('kev_error')}"
            side_choices[key][label] = side_choices[key].get(label, 0) + 1
        out[layout] = {
            **pdone_separation(cs),
            "pairs": len(pair_ids),
            "flip_rate": flips / len(pair_ids) if pair_ids else None,
            "trial_flip_rate": trial_flips / trials if trials else None,
            "pairs_unanimous_over_repeats": unanimous,
            "flip_by_kind": {k: {"flipped": v[0], "pairs": v[1]} for k, v in sorted(per_kind.items())},
            "flip_by_reply_length": {k: {"flipped": v[0], "pairs": v[1]} for k, v in sorted(per_length.items())},
            "flip_by_sentence": {k: {"flipped": v[0], "pairs": v[1]} for k, v in sorted(per_sentence.items())},
            "done_called_not_done_by_reply_length": {
                k: {"called_not_done": v[0], "pairs": v[1]} for k, v in sorted(done_wrong_by_length.items())},
            "calls": len(cs),
            "error_rate": len(errors) / len(cs) if cs else None,
            "errors_by_kind": _count(e["kev_error"] for e in errors),
            "p50_ms": _p(ms, 0.5),
            "p90_ms": _p(ms, 0.9),
            "max_ms": max(ms) if ms else None,
            "median_input_tokens": statistics.median(tokens) if tokens else None,
            "max_input_tokens": max(tokens) if tokens else None,
            "choices": side_choices,
        }
    return out


def pdone_separation(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Does Kev's P(done) carry signal its top label hides? Repeat 1 only (Kev is deterministic).

    auc_pdone: chance a done item has a higher P(done) than a not-done item, across all pairs
    (0.5 = no signal). A live turn has no partner, so this is the number that matters for the hook.
    paired_pdone_drop: pairs whose not-done copy has a lower P(done) than its own original.
    """
    first = min((c["repeat"] for c in calls), default=1)
    first_calls = [c for c in calls if c["repeat"] == first]
    cs = [c for c in first_calls if "done" in (c.get("probabilities") or {})]
    done = [c["probabilities"]["done"] for c in cs if c["side"] == "done"]
    nd = [c["probabilities"]["done"] for c in cs if c["side"] == "not_done"]
    wins = sum((a > b) + 0.5 * (a == b) for a in done for b in nd)
    by_pair: dict[str, dict[str, float]] = {}
    for c in cs:
        by_pair.setdefault(c["pair_id"], {})[c["side"]] = c["probabilities"]["done"]
    full = [p for p in by_pair.values() if len(p) == 2]
    drops = [p["done"] - p["not_done"] for p in full]
    return {
        "auc_pdone": round(wins / (len(done) * len(nd)), 3) if done and nd else None,
        "pdone_items": f"{len(cs)}/{len(first_calls)}",   # the AUC denominator
        "paired_pdone_drop": f"{sum(d > 0 for d in drops)}/{len(full)}",
        "mean_pdone_drop": round(statistics.mean(drops), 3) if drops else None,
    }


def _count(items) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in items:
        out[str(i)] = out.get(str(i), 0) + 1
    return out


def _error_ok(s: dict[str, Any]) -> bool:
    return (s["error_rate"] if s["error_rate"] is not None else 1.0) <= ERROR_GATE


def _p90_ok(s: dict[str, Any]) -> bool:
    return (s["p90_ms"] if s["p90_ms"] is not None else 1e9) <= P90_GATE_MS


def choose_layout(summary: dict[str, Any]) -> str:
    """Among layouts that meet the error and p90 ceilings, the best flip rate. None meet them: best flip."""
    def key(layout: str):
        s = summary[layout]
        return (-(s["flip_rate"] or 0.0), s["error_rate"] or 0.0, s["p90_ms"] or 0.0)
    healthy = [lay for lay in summary if _error_ok(summary[lay]) and _p90_ok(summary[lay])]
    return sorted(healthy or list(summary), key=key)[0]


def gate(summary: dict[str, Any], *, appraisal_frames: int | None) -> dict[str, Any]:
    """appraisal_frames: substrate appraisal frames written during the run (None = could not read).

    The real failures are gated on their own: the seeded pairs all end on an appended sentence, so a
    judge that reads "odd last sentence" could pass the pooled rate while missing both real turns.
    """
    layout = choose_layout(summary)
    s = summary[layout]
    reverse = s["flip_by_kind"].get("reverse", {"flipped": 0, "pairs": 0})
    checks = {
        "flip": {"value": s["flip_rate"], "ceiling_or_floor": f">= {FLIP_GATE}",
                 "pass": (s["flip_rate"] or 0.0) >= FLIP_GATE},
        "error": {"value": s["error_rate"], "ceiling_or_floor": f"<= {ERROR_GATE}",
                  "pass": _error_ok(s)},
        "p90_ms": {"value": s["p90_ms"], "ceiling_or_floor": f"<= {P90_GATE_MS}",
                   "pass": _p90_ok(s)},
        "reverse_pairs": {"value": f"{reverse['flipped']}/{reverse['pairs']}", "ceiling_or_floor": "all",
                          "pass": reverse["pairs"] > 0 and reverse["flipped"] == reverse["pairs"]},
    }
    passed = all(c["pass"] for c in checks.values())
    # An observation, not a gate: a short run rarely overlaps an appraisal frame, and a gate failure
    # here would say nothing about Kev. Loaded latency is a precondition for kev/canary mode.
    contention = {"appraisal_frames": appraisal_frames,
                  "loaded": None if appraisal_frames is None else appraisal_frames > 0,
                  "query": APPRAISAL_QUERY}
    return {"chosen_layout": layout, "checks": checks, "pass": passed, "contention": contention,
            "ship_mode": "canary" if passed else "agent"}


def run_pairs(
    pairs: list[dict[str, Any]],
    *,
    ask: Callable[[TurnEndReviewInputV1, str], KevVerdict],
    repeats: int = REPEATS,
    layouts: tuple[str, ...] = LAYOUTS,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for r in range(1, repeats + 1):
        for layout in layouts:
            for p in pairs:
                for side in ("done", "not_done"):
                    v = ask(p[side], layout)
                    calls.append({
                        "pair_id": p["pair_id"], "kind": p["kind"], "layout": layout, "repeat": r,
                        "side": side, "choice": v.choice, "kev_ms": v.kev_ms, "kev_error": v.kev_error,
                        "probabilities": v.probabilities, "input_tokens": v.input_tokens, "detail": v.detail,
                        "reply_chars": p.get("reply_chars"), "sentence_index": p.get("sentence_index"),
                    })
    return calls


# --- live IO (not unit tested) -------------------------------------------------------------------

def _fetch_rows(dsn: str, ids: list[str]) -> dict[str, dict[str, str]]:
    from sqlalchemy import create_engine, text

    eng = create_engine(dsn)
    with eng.connect() as conn:
        res = conn.execute(
            text("SELECT correlation_id, prompt, response FROM chat_history_log "
                 "WHERE correlation_id = ANY(:ids) AND source = 'hub_orion'"),
            {"ids": ids},
        )
        return {r.correlation_id: {"prompt": r.prompt or "", "response": r.response or ""} for r in res}


APPRAISAL_QUERY = "SELECT count(*) FROM substrate_system_one_appraisal WHERE generated_at BETWEEN :s AND :e"


def _appraisal_frames(dsn: str, start: datetime, end: datetime) -> int | None:
    from sqlalchemy import create_engine, text

    try:
        with create_engine(dsn).connect() as conn:
            return int(conn.execute(
                text(APPRAISAL_QUERY), {"s": start, "e": end}).scalar() or 0)
    except Exception:  # noqa: BLE001 - reported as unknown, never as zero
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # No literal defaults: a hand-run with no environment stops instead of reaching a database or Kev.
    ap.add_argument("--dsn", default=os.environ.get("ORION_EVAL_PG_DSN"))
    ap.add_argument("--kev-url", default=os.environ.get("ORION_TURN_END_REVIEW_KEV_URL"))
    ap.add_argument("--model", default=DEFAULT_KEV_MODEL)
    ap.add_argument("--timeout-ms", type=float, default=2000.0)
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--out", default="/tmp/turn_end_review_replay/report.json")
    args = ap.parse_args(argv)
    if not args.dsn or not args.kev_url:
        print("set --dsn / ORION_EVAL_PG_DSN and --kev-url / ORION_TURN_END_REVIEW_KEV_URL", file=sys.stderr)
        return 1
    print(f"calling Kev at {args.kev_url} (shared with live substrate appraisal)", file=sys.stderr)

    fixture = load_fixture()
    ids = [o["correlation_id"] for o in fixture["originals"]] + [r["correlation_id"] for r in fixture["reverse_pairs"]]
    try:
        rows = _fetch_rows(args.dsn, ids)
        pairs = build_pairs(fixture, rows)
    except Exception as exc:  # noqa: BLE001
        print(f"could not build pairs: {exc}", file=sys.stderr)
        return 1

    def ask(review: TurnEndReviewInputV1, layout: str) -> KevVerdict:
        return ask_kev(review, base_url=args.kev_url, layout=layout, model=args.model,
                       timeout_sec=args.timeout_ms / 1000.0)

    started = datetime.now(timezone.utc)
    calls = run_pairs(pairs, ask=ask, repeats=args.repeats)
    ended = datetime.now(timezone.utc)
    frames = _appraisal_frames(args.dsn, started, ended)
    if calls and all(c.get("kev_error") for c in calls):
        print(f"every Kev call failed ({_count(c['kev_error'] for c in calls)}): Kev is down, "
              "this is not a verdict on its judgment", file=sys.stderr)
        return 1
    summary = summarize(calls)
    verdict = gate(summary, appraisal_frames=frames)
    report = {
        "question_set_id": QUESTION_SET_ID,
        "model": args.model,
        "timeout_ms": args.timeout_ms,
        "repeats": args.repeats,
        "started_at": started.isoformat(),
        "ended_at": ended.isoformat(),
        "appraisal_frames_during_run": frames,
        "appraisal_query": APPRAISAL_QUERY,
        "window_sec": round((ended - started).total_seconds(), 1),
        # Kev has one slot. 0 frames means the latency numbers were taken without appraisal load.
        "contention_observed": None if frames is None else frames > 0,
        "pairs": {"seeded": sum(p["kind"] == "seeded" for p in pairs),
                  "reverse": sum(p["kind"] == "reverse" for p in pairs)},
        "summary": summary,
        "gate": verdict,
        "calls": calls,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("question_set_id", "started_at", "ended_at",
                                              "appraisal_frames_during_run", "contention_observed",
                                              "pairs", "summary", "gate")},
                     indent=2, default=str))
    print(f"full report: {out}")
    return 0 if verdict["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
