"""The stretch Prime has not read yet, as a thought sees it: WHAT HAPPENED, IN ORDER. Pure.

Design: docs/superpowers/specs/2026-12-11-prime-wake-nod-design.md, patch 1. The read is orion-durable-runs
GET /temporal-self/catch-up (orion/temporal_self/catchup.py, ``TemporalCatchupV1``). Code writes every line here.

Two shown lists reach a thought: the now's (a glance, WHAT YOUR ORGANS LIVED) and this one. Each is its own stored read,
and a cite is posted only against the read that held it (``split_cites``). Reading the stretch is never a reason to
think: nothing here touches ``pending_changes``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Sequence

from orion.schemas.temporal_self import CatchupGapV1, TemporalCatchupV1

SECTION_HEADER = ("WHAT HAPPENED, IN ORDER (what you have not read yet, oldest first, with the time between; cite the ones "
                  "you use):")

STRETCH_PROMPT = """

WHAT HAPPENED, IN ORDER is the stretch you have not read yet: each finished thing once, in the order it was lived,
with the gaps between. Read it as one stretch, not as a list of tasks: noting that something is done is enough. A gap
says only that no finished episode was recorded then, and what your senses counted meanwhile; it does not mean
nothing happened. "arrived late" means it was lived then and stored after something later. "revised" means you may have
read it before and its record changed. An [experience:<id>] there is cited in the same top-level "refs" key, at most 3
cites in all."""

_SENSING_WORDS = {"vision_percept": "camera", "hub_browse": "Hub browsing", "gpu_wait": "GPU wait",
                  "action_outcome": "act outcome", "attention_row": "attention", "feeling_transition": "feeling change"}


def episode_ids(page: Optional[TemporalCatchupV1]) -> list[str]:
    return [e.episode_id for e in page.episodes] if page is not None else []


def _span(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds}s"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    if hours < 48:
        return f"{hours}h" + (f" {minutes} min" if minutes else "")
    return f"{hours // 24} days"


def gap_line(g: CatchupGapV1) -> str:
    parts = [f"{_span(g.seconds)} with no " + ("unread episode" if g.already_read else "episode")]
    if g.already_read:
        parts.append(f"{g.already_read} you already read")
    for kind, n in sorted(g.sensing.items(), key=lambda kv: (-kv[1], kv[0])):
        parts.append(f"{n} {_SENSING_WORDS.get(kind, kind.replace('_', ' '))} row{'' if n == 1 else 's'}")
    return "  ... " + ", ".join(parts)


def _clock(at: datetime) -> str:
    return f"{at.astimezone(timezone.utc):%b %d %H:%M:%S}Z"


def stretch_lines(page: Optional[TemporalCatchupV1], error: Optional[str]) -> list[str]:
    if page is None:
        return [f"(the stretch was not read: {error or 'no answer'}. This does not mean nothing happened.)"]
    if not page.episodes:
        return ["(nothing unread)"]
    # A gap is written before the episode it ends at; the trailing one has no episode after it.
    before = {g.to_at: g for g in page.gaps}
    lines: list[str] = []
    for e in page.episodes:
        gap = before.pop(e.at, None)
        if gap is not None:
            lines.append(gap_line(gap))
        text = " ".join(e.text.split()) or e.source_kind.replace("_", " ")
        if e.revised and not text.startswith("revised:"):
            text = f"revised: {text}"
        lines.append(f"- {_clock(e.at)} [experience:{e.episode_id}] {text}" + (" (arrived late)" if e.late else ""))
    lines.extend(gap_line(g) for g in sorted(before.values(), key=lambda g: g.to_at))
    if page.remaining:
        lines.append(f"({page.remaining} more unread episode{'' if page.remaining == 1 else 's'} waiting; your next "
                     "thoughts read on from here)")
    return lines


def split_cites(cites: Sequence[str], now_ids: Optional[Sequence[str]],
                stretch_ids: Sequence[str]) -> tuple[list[str], list[str]]:
    """(cites for the now's shown read, cites for the stretch's). Each goes to the read that held it; one both held
    goes to the now, once. One neither held goes nowhere."""
    in_now, in_stretch = set(now_ids or ()), set(stretch_ids)
    return ([c for c in cites if c in in_now], [c for c in cites if c not in in_now and c in in_stretch])


SHOWN_NOTE_MAX = 1050  # with the note's own 500 characters, inside PrimeLoop.note_cap


def shown_note(ids: Sequence[str]) -> str:
    """What the thought was shown, on its act's close note: the proof of reading, not the model's own sentence. Whole ids
    only: ones that do not fit are counted, never cut. The read itself is closed by its shown_id, not from this note."""
    for n in range(len(ids), 0, -1):
        left = len(ids) - n
        note = "shown_episodes: " + ", ".join(ids[:n]) + (f", and {left} more" if left else "")
        if len(note) <= SHOWN_NOTE_MAX:
            return note
    return f"shown_episodes: {len(ids)}, ids too long to list" if ids else ""


__all__ = ["SECTION_HEADER", "STRETCH_PROMPT", "episode_ids", "gap_line", "shown_note", "split_cites", "stretch_lines"]
