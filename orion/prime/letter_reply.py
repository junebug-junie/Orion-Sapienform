"""What every carry whose reply waits for the next daily letter (route ``next_letter``) shares (orion/prime/intention_sources/)."""

from __future__ import annotations

from typing import Any

ROUTE = "next_letter"
# Last in the prompt. The letter is shown the reply and never this message, so the reply says what it is about.
REPLY_FOR_LETTER = (
    "Then write the reply that will be put in front of me when I write "
    "my next daily letter: what I looked at, what I did, and what I found, plainly, as myself. Say first what this "
    "is about, because the letter will not have this message. Give the ids of the records I used. If I found "
    "nothing or could not do it, I say so and why. I make no new promise in this reply."
)


DIG = "python -P -m orion.dig"
# How a turn checks that the work is not already there. Every one of these opens with what a turn may read.
CHECK_DONE = (
    f"`{DIG} history 2` (what was merged), `{DIG} organs <date>` (my acts and what I lived that day), "
    f"`{DIG} digs <date>` (what I looked up that day) and `{DIG} know <words>` (my memories)"
)


def cut(text: Any, cap: int) -> str:
    text = str(text or "").strip()
    return text if len(text) <= cap else text[:cap - 3].rstrip() + "..."


def one_line(text: Any) -> str:
    """The words on one line: a held text cannot start a paragraph of its own in the prompt."""
    return " ".join(str(text or "").split())


def quoted(text: Any, cap: int) -> str:
    """``text`` as one quoted line. Its own double quotes become single, so it cannot close the quote; empty stays empty."""
    line = cut(one_line(text).replace('"', "'"), cap)
    return f'"{line}"' if line else ""


__all__ = ["CHECK_DONE", "DIG", "REPLY_FOR_LETTER", "ROUTE", "cut", "one_line", "quoted"]
