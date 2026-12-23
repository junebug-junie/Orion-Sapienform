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


def cut(text: Any, cap: int) -> str:
    text = str(text or "").strip()
    return text if len(text) <= cap else text[:cap - 3].rstrip() + "..."


__all__ = ["REPLY_FOR_LETTER", "ROUTE", "cut"]
