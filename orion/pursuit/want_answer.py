"""What a turn is told about a pursuit's want when the pursuit ends (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, amendment of
2026-12-30, item 3). Words only: nothing here or behind it writes a want event, and an ending is never refused for want of an answer.

The commands have the forms of ``carry_words`` (orion/prime/wants.py)."""

from __future__ import annotations

from orion.prime.letter_reply import DIG


def answer_words(want_id: str) -> str:
    want = f"{DIG} want"
    return ("Four answers, and each is a good one:\n"
            f"- met: `{want} met {want_id} --because \"<how it compared>\"`\n"
            f"- changed: `{want} change {want_id} \"<new words>\" --because \"<how it compared>\"`\n"
            f"- still open: `{want} still-open {want_id} --because \"<how it compared>\"`\n"
            f"- no longer wanted: `{want} drop {want_id} --because \"<how it compared>\"`\n"
            "Nothing answers for the want when no answer is given.")


__all__ = ["answer_words"]
