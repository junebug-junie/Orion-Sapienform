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


def test_word_counts_show_a_hollow_judgment_under_both_headings():
    hollow = {"body": "What this means to me:\nNothing.\n\nWhether I approve this happening to me:\nok\n\n"
                      "My questions:\nNO QUESTIONS\n", "pr_number": 7, "public": True}
    full = {"body": "What this means to me: It changes how my own reviews reach the public page.\n"
                    "Whether I approve this happening to me: Yes, I want this to happen to me.\n"
                    "NO QUESTIONS\n", "pr_number": 8, "public": True}
    counts = mod.word_counts([hollow, full])
    assert counts["means"] == {"reviews": 2, "few": 1, "shortest_words": 1, "shortest": "Nothing.", "shortest_pr": 7}
    assert counts["approve"] == {"reviews": 2, "few": 1, "shortest_words": 1, "shortest": "ok", "shortest_pr": 7}
    text = mod.format_word_counts(counts)
    assert "1 of 2 under 5 words" in text and "Shortest (1): ok on #7" in text


def test_no_judgments_at_all_prints_zero_and_does_not_fail():
    assert "0 of 0 under 5 words." in mod.format_word_counts(mod.word_counts([]))


def test_a_judgment_that_is_not_public_is_counted_but_never_printed():
    row = _row("A private thing.", 9)
    got = mod.summarize([row])
    assert got["reviews"] == 1 and "private thing" not in mod.format_summary(got)
    text = mod.format_word_counts(mod.word_counts([row]))
    assert "1 of 1 under 5 words" in text and "private thing" not in text and "Yes" not in text
    assert "a private thing" in mod.format_summary(mod.summarize([{**row, "public": True}]))


def test_a_review_with_only_the_first_heading_still_counts_as_a_copy():
    rows = [{"body": "What this means to me:\nA tooling change.\nMy questions:\n1. x?", "pr_number": n} for n in (1, 2)]
    assert mod.summarize(rows)["repeat_count"] == 2
