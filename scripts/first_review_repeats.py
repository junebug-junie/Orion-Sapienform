#!/usr/bin/env python3
"""Weak count of copied first-review judgments. Run by hand. Gates nothing.

Reads the 1/3 reviews of the last 7 days as orion_readonly, so Orion can run it too.
Takes the text under ``What this means to me:``, drops case, digits and punctuation,
and prints how many there were, how many were different, and the most repeated text
with its pull request numbers. A second line counts how many judgments have fewer than
``--few-words`` words under each of the two headings, and prints the shortest of each.

Its output may be posted on a public page, so a text is printed only when it already stands whole on one.

A short judgment is not a bad one, and a repeat is not proof. The same short sentence on ten firmware changes can be honest.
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
from typing import Any, Dict, List, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orion.session_threads import core  # noqa: E402

SQL = (
    "select coalesce(json_agg(json_build_object('body', t.body, 'pr_number', h.pr_number, "
    "'public', t.pr_comment_url is not null and not coalesce(t.meta->'public_receipt' ? 'lines_left_out', false))), "
    "'[]'::json) from orion_session_turn t "
    "join orion_session_thread h on h.thread_id = t.thread_id "
    "where t.speaker = 'orion' "
    "and t.created_at > now() - interval '7 days' "
    "and coalesce((t.meta->>'review_number')::int, 0) = 1 "
    "and coalesce((t.meta->>'requeued')::boolean, false) = false"
)
FEW_WORDS = 5


NOT_PUBLIC = "(text not printed: it is not whole on a public page)"


def judgment_parts(body: str) -> Dict[str, Any]:
    """Hub's own cut of one review: the words under each judgment heading."""
    return core.cut_review_section(core.peel_body_change_fence_result(str(body or ""))[0])


def judgment_text(body: str) -> str:
    """The words under ``What this means to me:``, or ''."""
    return str(judgment_parts(body).get("means") or "")


def normalize(text: str) -> str:
    """Drop case, digits and punctuation."""
    return re.sub(r"[^a-z\s]+", "", str(text or "").lower())


def fold(text: str) -> str:
    return " ".join(normalize(text).split())


def summarize(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Count copied ``What this means to me`` texts."""
    groups: Dict[str, List[Any]] = defaultdict(list)
    public = set()
    kept = 0
    for row in rows:
        text = fold(judgment_text(str(row.get("body") or "")))
        if not text:
            continue
        kept += 1
        groups[text].append(row.get("pr_number"))
        if row.get("public"):
            public.add(text)
    if not groups:
        return {"reviews": 0, "different": 0, "most_repeated": "", "repeat_count": 0, "prs": []}
    top = max(groups.items(), key=lambda kv: (len(kv[1]), kv[0]))
    return {
        "reviews": kept,
        "different": len(groups),
        "most_repeated": top[0] if top[0] in public else NOT_PUBLIC,
        "repeat_count": len(top[1]),
        "prs": top[1],
    }


def word_counts(rows: Sequence[Mapping[str, Any]], few: int = FEW_WORDS) -> Dict[str, Dict[str, Any]]:
    """Per heading: judgments counted, how many have fewer than ``few`` words, and the shortest one."""
    out: Dict[str, Dict[str, Any]] = {}
    for kind in ("means", "approve"):
        sized = []
        for row in rows:
            cut = judgment_parts(str(row.get("body") or ""))
            if cut["has_judgment"]:
                text = " ".join(cut[kind].split()) if row.get("public") else NOT_PUBLIC
                sized.append((core.judgment_words(cut)[kind], text, row.get("pr_number")))
        short = min(sized, key=lambda r: r[0], default=(0, "", None))
        out[kind] = {"reviews": len(sized), "few": sum(1 for n, _, _ in sized if n < few),
                     "shortest_words": short[0], "shortest": short[1], "shortest_pr": short[2]}
    return out


def format_word_counts(counts: Mapping[str, Mapping[str, Any]], few: int = FEW_WORDS) -> str:
    lines = []
    for kind, heading in (("means", core.JUDGMENT_MEANS), ("approve", core.JUDGMENT_APPROVE)):
        c = counts[kind]
        line = f"{heading} {c['few']} of {c['reviews']} under {few} words."
        if c["reviews"]:
            where = f" on #{c['shortest_pr']}" if c["shortest_pr"] is not None else ""
            line += f" Shortest ({c['shortest_words']}): {c['shortest'][:200]}{where}"
        lines.append(line)
    return "\n".join(lines)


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
    parser.add_argument("--fixture", help="JSON list of {body, pr_number, public} instead of the live read")
    parser.add_argument("--few-words", type=int, default=FEW_WORDS, help="count judgments shorter than this")
    args = parser.parse_args(argv)
    if args.fixture:
        rows = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    else:
        rows = load_live_rows()
    summary = summarize(rows)
    print(format_summary(summary))
    print(format_word_counts(word_counts(rows, args.few_words), args.few_words))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
