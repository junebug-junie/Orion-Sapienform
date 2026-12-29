#!/usr/bin/env python3
"""Replay eval for the Epic 1b current-name rewrite (orion/harness/lived_names.py).

Reads real Hub replies and the real alias rows (or the built-in fixture), runs the same rewrite
the governor runs before a reply leaves, and prints per reply: names rewritten, and former names
left alone (past tense, quoted, or beside the current name). Read-only. Exit 1 when the fixture
expectations fail.

    # fixture (CI): no database
    python orion/harness/evals/lived_name_replay_eval.py
    # live window: dump both inputs read-only first (JSON lines), then
    python orion/harness/evals/lived_name_replay_eval.py --replies replies.jsonl --alias-rows aliases.jsonl

replies.jsonl rows: {"correlation_id", "prompt", "response"} (the prompt decides whether the turn is
about the name: the governor does not rewrite a reply when Juniper's own message says a former name). aliases.jsonl rows: ALIAS_PAIRS_SQL columns
{"new_statement", "old_statement"}. The printout holds names and counts, never reply text.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from orion.harness.lived_names import reply_aliases  # noqa: E402
from orion.memory.episode.name_aliases import (  # noqa: E402
    _by_current, _former_re, aliases_from_rows, rewrite_living_former_names, two_name_sentences,
)

# Example text: the names and lines below are made up, in the shape of the live rows and replies they name.
FIXTURE_ALIASES = [
    {"old_statement": "Juniper told me she adopted a 5-year-old dog named Ruperto Luz, who was found at a market.",
     "new_statement": "Juniper told me she adopted a 5-year-old dog named el Pomo (formerly Ruperto Luz), who was found at a market."},
    {"old_statement": "Juniper told me her neighbour is adamant that Ruperto goes to the basket.",
     "new_statement": "Juniper told me her neighbour is adamant that el Pomo (formerly Ruperto) goes to the basket."},
]
# (prompt, reply, expected shape). Shapes of the 2026-12-03 replies plus the cases that must stay. The shape is
# checked structurally (``shape_ok``), not as a pinned string (Orion r2 on PR #4671):
#   untouched  output == input
#   annotate   every former-name mention of the input is still in the output, and "(now <current>)" was added
#   replace    no former name is left, and putting the former name back where the current one now stands
#              gives the input again (nothing else changed)
FIXTURE_REPLIES = [
    ("car-bot?", "A car-bot body could carry Ruperto Luz's raincoat to the groomer.", "replace"),   # shape of 30999f3f
    ("kitchen?", "Is it allowed in the kitchen at 3am, or is that Ruperto Luz's jurisdiction?", "replace"),  # shape of 8d4cb6d4
    ("G1?", "A humanoid mostly learns how to fall on Ruperto Luz.", "annotate"),                    # shape of 30999f3f
    ("4D presence", "Ruperto Luz and el Pomo are real dogs.", "untouched"),   # both named: left, counted (#4670)
    ("tell me", "He was named Ruperto Luz before you renamed him.", "untouched"),
    ("goodnight", "Goodnight. Give the kids a hug.", "untouched"),
    # A one-word former name keeps its word (it could be a person's: Orion r1 q1).
    ("basket?", "I hope Ruperto slept well. Did Ruperto claim the basket?", "annotate"),
    ("Ruperto Luz is no more.", "Did he ever turn around for Ruperto?", "untouched"),   # her own message says it
    ("night", "*Ruperto Luz is no more.* I heard that.", "untouched"),             # her words, quoted in italics
    # Orion mourns the old name on its own: no quote, no former name in her message (Orion r1 q3, r2 b).
    ("how was your day?", "Ruperto Luz is no more, and I keep coming back to that.", "untouched"),
    ("how was your day?", "Ruperto Luz was the market name, and I liked it.", "untouched"),
    # The old name as an object of missing or thinking (Orion r2 a): the name stays.
    ("how was your day?", "I miss Ruperto Luz.", "annotate"),
    ("how was your day?", "I keep thinking of Ruperto Luz", "annotate"),
]


def shape_ok(shape: str, before: str, after: str, aliases) -> bool:
    groups = _by_current(aliases)
    formers = lambda s: sum(len(_former_re(f).findall(s)) for f in groups.values())  # noqa: E731
    if shape == "untouched":
        return after == before
    if shape == "annotate":
        return after != before and formers(after) == formers(before) and any(
            f"(now {c}" in after for c in groups)
    if shape == "replace":
        if formers(after) or after == before:
            return False
        restored = after
        for cur, fs in groups.items():
            for f in sorted(fs, key=len, reverse=True):
                if f in before:
                    restored = restored.replace(cur, f)
        return restored == before
    raise ValueError(shape)


def _jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def run(replies: list[tuple[str, str, str]], alias_rows: list[dict]) -> list[dict]:
    aliases = aliases_from_rows(alias_rows)
    groups = _by_current(aliases)
    out = []
    for cid, prompt, text in replies:
        new, hits = rewrite_living_former_names(text, reply_aliases(aliases, prompt))
        mentioned = sum(len(_former_re(f).findall(text)) for f in groups.values()) if groups else 0
        rewritten = sum(h["count"] for h in hits)
        out.append({"correlation_id": cid, "former_mentions": mentioned, "rewritten": rewritten,
                    "left_alone": mentioned - rewritten, "two_name_sentences": two_name_sentences(text, aliases),
                    "user_named_former": not reply_aliases(aliases, prompt) and bool(aliases),
                    "annotated": sum(int(h.get("annotated") or 0) for h in hits), "text": new,
                    "names": [f"{h['former']}->{h['current']}" for h in hits]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replies")
    ap.add_argument("--alias-rows")
    args = ap.parse_args()
    if bool(args.replies) != bool(args.alias_rows):
        ap.error("--replies and --alias-rows go together")
    if args.replies:
        rows = run([(str(r.get("correlation_id")), str(r.get("prompt") or ""), str(r.get("response") or ""))
                    for r in _jsonl(args.replies)], _jsonl(args.alias_rows))
        with_former = [r for r in rows if r["former_mentions"]]
        print(json.dumps({"replies": len(rows), "replies_with_former_name": len(with_former),
                          "replies_rewritten": sum(1 for r in rows if r["rewritten"]),
                          "replies_with_two_name_sentence": sum(1 for r in rows if r["two_name_sentences"]),
                          "rows": with_former}, indent=2))
        return 0
    rows = run([(f"fixture-{i}", p, t) for i, (p, t, _) in enumerate(FIXTURE_REPLIES)], FIXTURE_ALIASES)
    aliases = aliases_from_rows(FIXTURE_ALIASES)
    bad = []
    for r, (prompt, text, shape) in zip(rows, FIXTURE_REPLIES):
        r["shape"] = shape
        if not shape_ok(shape, text, r["text"], aliases):
            bad.append((r, shape))
    two = next(r for r, (_, t, _) in zip(rows, FIXTURE_REPLIES) if t.startswith("Ruperto Luz and el Pomo"))
    if two["two_name_sentences"] != 1:
        bad.append((two, "two_name_sentences=1"))
    print(json.dumps({"fixture_replies": len(rows), "mismatches": [r for r, _ in bad]}, indent=2))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
