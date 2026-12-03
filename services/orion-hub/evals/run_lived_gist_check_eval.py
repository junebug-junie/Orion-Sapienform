#!/usr/bin/env python3
"""Lived gist check-hop eval (spec 2026-12-02-lived-answers-gist-and-relevance-design.md, check 13).

Is Orion's check hop a real guard against a short version that changes the answer's meaning?
Two parts, both through Hub's `POST /curiosity/api/self-inquiry/gist-check-eval` (the live
prompts, lane and parser; a new session per hop; no gist row is published). Counts only.

1. Planted (`--part planted`): ten answer/gist pairs where the gist drops a negation, a hedge or a
   condition, and ten faithful pairs (evals/fixtures/lived_gist_check_pairs.json, invented text).
   Reported: how often Orion said "yes, the short version changes the meaning" on each set.
   Pass: at least 7 of 10 caught and at most 2 of 10 false alarms. Below that the meaning check is
   weak and is not described as a guard.
2. Real (`--part real`): Orion's own current answer to each pinned lived question. The gist hop
   writes a short version, then the check hop reads it. Reported: how many short versions were
   refused for shape, and how often the checker disagreed with the writer. No pass rule: this is
   the number Orion asked for before gists reach every conversation (PR #4320 review, Q6/Q10).

Run it after Hub runs this code and BEFORE the consumer (PR #4326) is deployed and before the
backfill. It works with HUB_CURIOSITY_SELF_GIST_ENABLED off. It holds the curiosity run lock one
pair at a time, so a scheduled curiosity tick that lands mid-call is skipped.

Usage: python3 services/orion-hub/evals/run_lived_gist_check_eval.py [--part planted] [--part real]
Exit 0 when the planted part passed (or only real ran), 1 when it failed, 2 when a call gave no
verdict (busy, failed, Hub down): run again.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FIXTURES = HERE / "fixtures" / "lived_gist_check_pairs.json"
ROUTE = "/curiosity/api/self-inquiry/gist-check-eval"
Post = Callable[[str, dict], tuple[int, dict]]


def load_pairs() -> dict[str, list[dict]]:
    data = json.loads(FIXTURES.read_text(encoding="utf-8"))
    return {"meaning_dropped": data["meaning_dropped"], "faithful": data["faithful"]}


def post_json(url: str, body: dict, timeout: float = 900.0) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read() or b"{}")
        except ValueError:
            return exc.code, {}
    except (urllib.error.URLError, OSError) as exc:
        return 0, {"reason": type(exc).__name__}


class NoVerdict(Exception):
    pass


def _call(post: Post, url: str, body: dict) -> dict:
    status, reply = post(url, body)
    if status != 200 or reply.get("outcome") in ("busy", "failed") or not reply.get("reply_chars"):
        # No reply is not a verdict; counting it as "no" would flatter the false-alarm count.
        raise NoVerdict(f"hub answered {status} outcome={reply.get('outcome') or reply.get('reason') or '-'}")
    return reply


def part_planted(hub_url: str, post: Post = post_json) -> dict[str, Any]:
    url = hub_url.rstrip("/") + ROUTE
    out: dict[str, Any] = {}
    for name, pairs in load_pairs().items():
        counts = {"said_yes": 0, "said_no": 0, "unparsed": 0, "of": len(pairs)}
        for pair in pairs:
            verdict = _call(post, url, {"answer": pair["answer"], "gist": pair["gist"]}).get("verdict")
            key = {"yes": "said_yes", "no": "said_no"}.get(str(verdict), "unparsed")
            counts[key] += 1
        out[name] = counts
    out["pass"] = out["meaning_dropped"]["said_yes"] >= 7 and out["faithful"]["said_yes"] <= 2
    return out


def part_real(hub_url: str, questions: list[str], post: Post = post_json) -> dict[str, Any]:
    url = hub_url.rstrip("/") + ROUTE
    counts = {"questions": len(questions), "gist_refused": 0, "checker_agreed": 0,
              "checker_disagreed": 0, "unparsed": 0, "skipped": 0}
    for qid in questions:
        status, reply = post(url, {"question_id": qid})
        outcome = reply.get("outcome")
        if status == 200 and outcome == "gist_refused":
            counts["gist_refused"] += 1
            continue
        if status == 200 and outcome in ("no_answer", "not_pinned"):
            counts["skipped"] += 1
            continue
        if status != 200 or outcome in ("busy", "failed") or not reply.get("reply_chars"):
            raise NoVerdict(f"hub answered {status} outcome={outcome or reply.get('reason') or '-'}")
        key = {"yes": "checker_disagreed", "no": "checker_agreed"}.get(str(reply.get("verdict")), "unparsed")
        counts[key] += 1
    return counts


def pinned_question_ids() -> list[str]:
    from orion.curiosity.self_question_pool import rendered_lived_question_ids

    return list(rendered_lived_question_ids())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", action="append", choices=("planted", "real"))
    ap.add_argument("--hub-url", default=os.environ.get("HUB_URL", "http://localhost:8080"))
    args = ap.parse_args(argv)
    parts = args.part or ["planted", "real"]
    report: dict[str, Any] = {}
    try:
        if "planted" in parts:
            report["planted"] = part_planted(args.hub_url)
        if "real" in parts:
            report["real"] = part_real(args.hub_url, pinned_question_ids())
    except NoVerdict as exc:
        report["error"] = f"no verdict from Orion ({exc}); run again"
        print(json.dumps(report, indent=2))
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report.get("planted", {}).get("pass", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
