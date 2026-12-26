"""scripts/first_review_repeats.py: the weak copy count for first-review judgments."""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("first_review_repeats", REPO / "scripts" / "first_review_repeats.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _row(text, pr):
    return {"body": f"What this means to me:\n{text}\n\nWhether I approve this happening to me:\nYes.\n",
            "pr_number": pr}


def test_twenty_copied_sentences_print_one_different_text_repeated_twenty_times():
    rows = [_row("This is a tooling change.", n) for n in range(20)]
    got = mod.summarize(rows)
    assert got["reviews"] == 20 and got["different"] == 1 and got["repeat_count"] == 20


def test_twenty_different_sentences_print_twenty_repeated_once():
    rows = [_row(f"This change number {n} is distinct.", n) for n in range(20)]
    got = mod.summarize(rows)
    # Digits are dropped, so these 20 collapse. Use letters.
    rows = [_row(f"This change {chr(97 + n)} is distinct.", n) for n in range(20)]
    got = mod.summarize(rows)
    assert got["reviews"] == 20 and got["different"] == 20 and got["repeat_count"] == 1
