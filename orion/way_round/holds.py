"""Readers of the now that "The way round" (Join 6) does not reach yet. Literal sets: scripts/post_self_now_gate_changes.py reads
them from the source, because cron's python has none of the packages.

curiosity  while the "Who am I now?" trial (issue #5679) runs. The script says to lift it when the trial closes.
play       its now goes into the game-comment prompt, and a guest can be the one playing: people's names stay out of it."""
from __future__ import annotations

WORDS_HELD_FROM: frozenset[str] = frozenset({"curiosity", "play"})
ABOUT_HELD_FROM: frozenset[str] = frozenset({"curiosity", "play"})

__all__ = ["ABOUT_HELD_FROM", "WORDS_HELD_FROM"]
