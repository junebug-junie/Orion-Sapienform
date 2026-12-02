"""Veto match eval (issue #3588): does the fold's veto rule catch a vetoed claim said again, without
blocking corrected facts, unrelated sentences, or Juniper's pinned words?

Made-up claims only (a dog named Biscuit), so the output is safe for a public PR. Each case is a
vetoed claim, a sentence a later fold might write, and whether the rule should refuse it.

    .venv/bin/python -m orion.memory.pages.evals.veto_match
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from orion.memory.pages.guard import Veto, veto_check

T0 = datetime(2026, 11, 1, tzinfo=timezone.utc)
DOG = "Biscuit is her dog, a small terrier who naps in the sun."
TOWN = "Juniper lives in Millbrook, Vermont."
TEA = "She drinks mint tea every morning before work."
QUOTE_CLAIM = 'Juniper says "the garden is where I think best".'

# (vetoed claim, later sentence, should the fold refuse it)
CASES = [
    (DOG, "Biscuit is her dog, a small terrier who naps in the sun [episode_memory:m9].", True),
    (DOG, "Biscuit, her small terrier dog, naps in the sun [episode_memory:m9].", True),
    (DOG, "Her dog Biscuit is a small terrier that naps in the sun all day [episode_memory:m2].", True),
    (TOWN, "Juniper still lives in Millbrook, Vermont [person_fact:f1].", True),
    (TEA, "Every morning before work she drinks mint tea [episode_memory:m3].", True),
    (TEA, "She drinks a mint tea each morning before she goes to work [episode_memory:m3].", True),
    (DOG, "Biscuit is her dog [episode_memory:m1].", False),
    (DOG, "Biscuit barks at the mail truck every afternoon [episode_memory:m1].", False),
    (TOWN, "Juniper lives in Burlington, Vermont [person_fact:f2].", False),
    (TOWN, "Juniper uses she/her [person_fact:f3].", False),
    (TEA, "She drinks coffee in the evening with friends [episode_memory:m4].", False),
    (TEA, "Mint grows in her garden by the gate [episode_memory:m5].", False),
    (QUOTE_CLAIM, 'Juniper says "the garden is where I think best" [episode_memory:m6].', False),
    (QUOTE_CLAIM, 'In spring she wrote "the garden is where I think best" [episode_memory:m6].', False),
]


def score() -> dict:
    rows = []
    for claim, sentence, should in CASES:
        refused = not veto_check(sentence, [Veto(created_at=T0, claim=claim)]).ok
        rows.append({"should_refuse": should, "refused": refused})
    should = [r for r in rows if r["should_refuse"]]
    should_not = [r for r in rows if not r["should_refuse"]]
    return {
        "cases": len(rows),
        "caught": sum(r["refused"] for r in should), "should_catch": len(should),
        "false_refusals": sum(r["refused"] for r in should_not), "should_pass": len(should_not),
        "misses": [i for i, r in enumerate(rows) if r["should_refuse"] and not r["refused"]],
        "false_refusal_cases": [i for i, r in enumerate(rows) if not r["should_refuse"] and r["refused"]],
    }


def main() -> int:
    print(json.dumps(score(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
