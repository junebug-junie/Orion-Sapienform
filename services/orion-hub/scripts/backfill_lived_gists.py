#!/usr/bin/env python3
"""One-time backfill: Orion writes a gist for each pinned lived answer that has none.

Spec: docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md, section 2c.
Approved by Juniper on 2026-12-02 (#4301, question 1). Run it only after the producer patch is
merged and Hub is deployed.

The gist and check hops must run inside Hub's own event loop (the harness worker lives there), so
this script drives Hub's route ``POST /curiosity/api/self-inquiry/backfill-gist`` one question at a
time. Hub runs the same `_write_gist` (gist hop, `accept_gist_text`, check hop) as a live run and
publishes the row. This script writes no row and no text of its own.

  python3 services/orion-hub/scripts/backfill_lived_gists.py --dry-run     # plan only
  python3 services/orion-hub/scripts/backfill_lived_gists.py               # write

Backfill protocol (docs/agent-contract/backfill-protocol.md). Files under --out-dir
(default /tmp/backfill-lived-gists/): snapshot.json (the dry-run plan before any write: every
question's answer entry id and gist state), progress.log, report.md, before_after.csv. At most 7
rows, append-only (no existing row changes), so the snapshot is the plan, not a copy of rows.

Exit codes: 0 done with no errors, 1 done with errors (see report.md), 2 Hub unreachable or a bad
reply while planning (nothing written), 3 HUB_CURIOSITY_SELF_GIST_ENABLED is off (nothing
generated, nothing written, no files). A question that comes back ``busy`` (a live curiosity turn
held the loop) counts as an error; rerun the script later, it skips what is already written.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

REPO = Path(__file__).resolve().parents[3]
if (REPO / "orion").is_dir():
    sys.path.insert(0, str(REPO))

ROUTE = "/curiosity/api/self-inquiry/backfill-gist"
# Two short writing turns per question; a slow lane can take minutes.
CALL_TIMEOUT_SEC = 900.0


class GistDisabled(Exception):
    pass


def _default_hub_url() -> str:
    return os.environ.get("HUB_URL") or f"http://127.0.0.1:{os.environ.get('HUB_PORT') or 8080}"


def post_json(url: str, body: dict[str, Any], *, timeout: float = CALL_TIMEOUT_SEC) -> tuple[int, dict]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read().decode("utf-8") or "{}")
        except ValueError:
            return exc.code, {}


def pinned_question_ids() -> list[str]:
    """The rendered pinned lived set (the voice question is left out), in seed order."""
    from orion.curiosity.self_question_pool import rendered_lived_question_ids

    return list(rendered_lived_question_ids())


def _call(post: Callable, url: str, qid: str, day: str, dry_run: bool) -> dict:
    status, payload = post(url, {"question_id": qid, "day": day, "dry_run": dry_run})
    if status == 409 or payload.get("outcome") == "gist_disabled":
        raise GistDisabled()
    if status != 200:
        return {"question_id": qid, "outcome": f"http_{status}", **{k: v for k, v in payload.items() if k != "ok"}}
    return {k: v for k, v in payload.items() if k != "ok"}


# Between two real writes the run lock is free for this long, so a live self-inquiry or unasked
# turn that wanted the lock gets its slot. Each write holds the lock for at most two hops
# (SELF_FIT_TOTAL_SEC, 900 s), and only one question at a time.
PAUSE_SEC = 120.0


def run(
    *,
    hub_url: str,
    day: str,
    dry_run: bool,
    out_dir: Path,
    questions: Optional[list[str]] = None,
    post: Callable = post_json,
    clock: Callable[[], float] = time.monotonic,
    pause_sec: float = PAUSE_SEC,
    sleep: Optional[Callable[[float], None]] = None,
) -> int:
    url = hub_url.rstrip("/") + ROUTE
    qids = list(questions) if questions else pinned_question_ids()
    # The plan first (dry run, reads only). It is also the snapshot, and it is where a disabled flag
    # stops the job before any file or row is written.
    try:
        plan = [_call(post, url, qid, day, True) for qid in qids]
    except GistDisabled:
        print("gist_disabled: HUB_CURIOSITY_SELF_GIST_ENABLED is off; nothing generated or written", file=sys.stderr)
        return 3
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"hub_unreachable: {exc}", file=sys.stderr)
        return 2
    bad = [p for p in plan if str(p.get("outcome", "")).startswith("http_") or p.get("outcome") == "store_unavailable"]
    if bad:
        print(f"bad_reply while planning: {bad[0]}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "snapshot.json").write_text(json.dumps({"day": day, "plan": plan}, indent=2))
    progress = (out_dir / "progress.log").open("a")

    def log(line: str) -> None:
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        progress.write(f"{stamp} {line}\n")
        progress.flush()
        print(line)

    todo = [p for p in plan if p.get("outcome") == "would_write"]
    log(f"backfill-lived-gists start mode={'dry-run' if dry_run else 'write'} questions={len(qids)} to_write={len(todo)} day={day}")
    results: list[dict] = []
    errors = 0
    started = clock()
    wrote_one = False
    for i, step in enumerate(plan, start=1):
        if dry_run or step.get("outcome") != "would_write":
            result = step
        else:
            if wrote_one and pause_sec > 0:
                (sleep or time.sleep)(pause_sec)
            wrote_one = True
            try:
                result = _call(post, url, step["question_id"], day, False)
            except GistDisabled:
                log("anomaly gist_disabled mid-run; stopping")
                errors += 1
                break
            except (urllib.error.URLError, OSError, ValueError) as exc:
                result = {**step, "outcome": f"error:{type(exc).__name__}"}
        if str(result.get("outcome", "")).startswith(
            ("error", "http_", "publish_failed", "store_unavailable", "failed", "no_time", "busy")
        ):
            errors += 1
        results.append(result)
        elapsed = clock() - started
        rate = i / elapsed if elapsed > 0 else 0.0
        eta = (len(plan) - i) / rate if rate > 0 else 0.0
        anomaly = result.get("outcome") if result.get("outcome") in ("refused", "publish_failed") else "-"
        log(
            f"backfill-lived-gists {result.get('question_id')} outcome={result.get('outcome')} "
            f"check={result.get('check', '-')} chars={result.get('chars', '-')} "
            f"pct={100 * i // max(1, len(plan))} eta_s={eta:.0f} done={i}/{len(plan)} "
            f"rate_per_min={rate * 60:.2f} errors={errors} anomaly={anomaly}"
        )
    progress.close()
    _write_report(out_dir, day=day, dry_run=dry_run, plan=plan, results=results, errors=errors)
    return 1 if errors else 0


def _write_report(out_dir: Path, *, day: str, dry_run: bool, plan: list[dict], results: list[dict], errors: int) -> None:
    by_q = {r.get("question_id"): r for r in results}
    with (out_dir / "before_after.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["question_id", "answer_entry_id", "gist_state_before", "outcome", "check", "chars", "gist_entry_id"])
        for p in plan:
            r = by_q.get(p.get("question_id"), p)
            w.writerow([
                p.get("question_id"), p.get("answer_entry_id", ""), p.get("state_before", ""),
                r.get("outcome", ""), r.get("check", ""), r.get("chars", ""),
                r.get("entry_id", "") if r.get("outcome") == "stored" else "",
            ])
    stored = sum(1 for r in results if r.get("outcome") == "stored")
    refused = [r.get("question_id") for r in results if r.get("outcome") == "refused"]
    verdict = "DRY RUN" if dry_run else ("OK" if errors == 0 else "ERRORS")
    lines = [
        f"# Lived gist backfill {day}", "",
        f"Verdict: {verdict}. Mode: {'dry-run' if dry_run else 'write'}.",
        f"Measurable outcome: {stored} gist rows written by Orion; {len(refused)} refused by the checks; "
        f"{errors} errors.", "",
        "| question | answer entry | state before | outcome | check | chars |",
        "|---|---|---|---|---|---|",
    ]
    for p in plan:
        r = by_q.get(p.get("question_id"), p)
        lines.append(
            f"| {p.get('question_id')} | {p.get('answer_entry_id', '')} | {p.get('state_before', '')} | "
            f"{r.get('outcome', '')} | {r.get('check', '')} | {r.get('chars', '')} |"
        )
    lines += [
        "",
        "Gist text is not copied here: read it from self_concept_history "
        "(`left(concept_id, 16) = 'self:lived_gist:'`).",
        f"Another pass needed: {'yes, for ' + ', '.join(refused) if refused else 'no'} "
        "(a refused gist is retried by the one-per-run catch-up; rerunning this script is also safe).",
        f"Files: {out_dir}/snapshot.json, progress.log, report.md, before_after.csv.",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hub-url", default=_default_hub_url())
    parser.add_argument("--day", default=datetime.now(timezone.utc).date().isoformat(),
                        help="Date in the entry id self-lived-gist:backfill-<day>:<qid> (UTC today)")
    parser.add_argument("--dry-run", action="store_true", help="Plan only: generates nothing, writes no row")
    parser.add_argument("--out-dir", default="/tmp/backfill-lived-gists")
    parser.add_argument("--question", action="append", default=None, help="Limit to these question ids")
    parser.add_argument("--pause-sec", type=float, default=PAUSE_SEC,
                        help="Seconds between two writes, so live curiosity turns get the run lock")
    args = parser.parse_args(argv)
    return run(hub_url=args.hub_url, day=args.day, dry_run=args.dry_run,
               out_dir=Path(args.out_dir), questions=args.question, pause_sec=args.pause_sec)


if __name__ == "__main__":
    raise SystemExit(main())
