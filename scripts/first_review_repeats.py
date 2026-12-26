#!/usr/bin/env python3
"""Weak count of copied first-review judgments. Run by hand. Gates nothing.

Reads the 1/3 reviews of the last 7 days as orion_readonly, so Orion can run it too.
Takes the text under ``What this means to me:``, drops case, digits and punctuation,
and prints how many there were, how many were different, and the most repeated text
with its pull request numbers.

A repeat is not proof. The same short sentence on ten firmware changes can be honest.
It misses rewording.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
SQL = (
    "select coalesce(json_agg(json_build_object('body', t.body, 'pr_number', h.pr_number)), "
    "'[]'::json) from orion_session_turn t "
    "join orion_session_thread h on h.thread_id = t.thread_id "
    "where t.speaker = 'orion' "
    "and t.created_at > now() - interval '7 days' "
    "and coalesce((t.meta->>'review_number')::int, 0) = 1 "
    "and coalesce((t.meta->>'requeued')::boolean, false) = false"
)
_MEANS_RE = re.compile(
    r"(?im)^[^\S\n]*(?:#{1,6}[^\S\n]*)?(?:\*\*[^\S\n]*)?what this means to me[^\S\n]*:?"
    r"(?:[^\S\n]*\*\*)?[^\S\n]*$"
)
_NEXT_RE = re.compile(
    r"(?im)^[^\S\n]*(?:#{1,6}[^\S\n]*)?(?:\*\*[^\S\n]*)?"
    r"(whether i approve this happening to me|my questions)[^\S\n]*:?"
    r"(?:[^\S\n]*\*\*)?[^\S\n]*$"
)


def judgment_text(body: str) -> str:
    """The words under ``What this means to me:``, or ''."""
    lines = str(body or "").splitlines()
    start = next((i for i, ln in enumerate(lines) if _MEANS_RE.match(ln)), None)
    if start is None:
        return ""
    end = next((i for i, ln in enumerate(lines[start + 1:], start + 1) if _NEXT_RE.match(ln)), len(lines))
    return "\n".join(lines[start + 1:end]).strip()


def normalize(text: str) -> str:
    """Drop case, digits and punctuation."""
    return re.sub(r"[^a-z\s]+", "", str(text or "").lower())


def fold(text: str) -> str:
    return " ".join(normalize(text).split())


def summarize(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Count copied ``What this means to me`` texts."""
    groups: Dict[str, List[Any]] = defaultdict(list)
    kept = 0
    for row in rows:
        text = fold(judgment_text(str(row.get("body") or "")))
        if not text:
            continue
        kept += 1
        groups[text].append(row.get("pr_number"))
    if not groups:
        return {"reviews": 0, "different": 0, "most_repeated": "", "repeat_count": 0, "prs": []}
    top = max(groups.items(), key=lambda kv: (len(kv[1]), kv[0]))
    return {
        "reviews": kept,
        "different": len(groups),
        "most_repeated": top[0],
        "repeat_count": len(top[1]),
        "prs": top[1],
    }


def format_summary(summary: Mapping[str, Any]) -> str:
    prs = ", ".join(f"#{n}" for n in summary.get("prs") or [] if n is not None)
    return (
        f"{summary['reviews']} first reviews, {summary['different']} different. "
        f"Most repeated ({summary['repeat_count']}): {summary['most_repeated'] or '(none)'}"
        + (f" on {prs}" if prs else "")
    )


def load_live_rows() -> List[Dict[str, Any]]:
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "orion_sql_read.py"), SQL],
        capture_output=True, text=True, timeout=90, check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(proc.stderr.strip() or f"orion_sql_read exit {proc.returncode}")
    payload = ""
    for line in proc.stdout.splitlines():
        if line.strip() and line.strip() not in ("SET", "BEGIN", "ROLLBACK"):
            payload = line
    if not payload:
        return []
    data = json.loads(payload)
    return list(data or [])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", help="JSON list of {body, pr_number} instead of the live read")
    args = parser.parse_args(argv)
    if args.fixture:
        rows = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    else:
        rows = load_live_rows()
    summary = summarize(rows)
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
