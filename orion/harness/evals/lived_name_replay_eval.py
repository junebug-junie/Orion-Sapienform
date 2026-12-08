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

FIXTURE_ALIASES = [
    {"old_statement": "Juniper told me she adopted a 3-year-old dog named Arturo Sol, who was rescued.",
     "new_statement": "Juniper told me she adopted a 3-year-old dog named el Coco (formerly Arturo Sol), who was rescued."},
    {"old_statement": "Juniper told me her wife is adamant that Arturo goes to the crate.",
     "new_statement": "Juniper told me her wife is adamant that el Coco (formerly Arturo) goes to the crate."},
]
# (prompt, reply, expected rewrite count, expected text or None). Shapes of the 2026-12-03 slips plus the
# cases that must stay.
FIXTURE_REPLIES = [
    ("car-bot?", "A car-bot body could carry Arturo Sol's prescription to the vet.", 1,
     "A car-bot body could carry el Coco's prescription to the vet."),
    ("4D presence", "Arturo Sol and el Coco are real dogs.", 0, None),        # both named: left, counted
    ("tell me", "He was named Arturo Sol before you renamed him.", 0, None),
    ("goodnight", "Goodnight. Give the kids a hug.", 0, None),
    # A one-word former name keeps its word (it could be a person's: Orion r1 q1).
    ("crate?", "I hope Arturo slept well. Did Arturo claim the crate?", 2,
     "I hope Arturo (now el Coco) slept well. Did Arturo (now el Coco) claim the crate?"),
    ("Arturo Sol is no more.", "Did he ever turn around for Arturo?", 0, None),   # her own message says it
    ("night", "*Arturo Sol is no more.* I heard that.", 0, None),             # her words, quoted in italics
    # Orion mourns the old name on its own, with no quote and no former name in her message (Orion r1 q3):
    # "el Coco is no more" would say a living dog died, so the subject keeps its words.
    ("how was your day?", "Arturo Sol is no more, and I keep coming back to that.", 1,
     "Arturo Sol (now el Coco) is no more, and I keep coming back to that."),
]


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
    rows = run([(f"fixture-{i}", p, t) for i, (p, t, _, _) in enumerate(FIXTURE_REPLIES)], FIXTURE_ALIASES)
    bad = [(r, want) for r, (_, t, want, text) in zip(rows, FIXTURE_REPLIES)
           if r["rewritten"] != want or r["text"] != (text if text is not None else t)]
    if rows[1]["two_name_sentences"] != 1:
        bad.append((rows[1], "two_name_sentences=1"))
    print(json.dumps({"fixture_replies": len(rows), "mismatches": [r for r, _ in bad]}, indent=2))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
