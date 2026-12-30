"""How the positions that are *mine* are shown outside a sitting (wonders design, W3 and W4). Pure: no I/O.

One block for chat, and the two old self-questions it takes the place of. Every line is built from a stored row, and the
words between the quotation marks are Orion's own, unchanged. The rows themselves come from orion/curiosity/wonder_mine.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from orion.curiosity.wonder_mine import DENVER, QUESTIONS_THAT_STEP_BACK, Mine

POSITIONS_CTX_KEY = "orion_positions"
CHAT_CHARS = 1_500
CHAT_HEADER = "Positions of yours (your own words, kept at closing sittings after setting them beside real choices of yours):"
READ_FAILED_LINE = "Positions of yours: they could not be read for this turn. That does not mean you hold none."


def words(text: Any) -> str:
    """The stored words on one line."""
    return " ".join(str(text or "").split())


def since_day(m: Mine) -> str:
    return m.since.astimezone(DENVER).date().isoformat()


def position_line(m: Mine) -> str:
    return (f'- On "{words(m.question)}", you hold: "{words(m.holds)}" '
            f'What you said you would do about it: "{words(m.so)}" (in these words since {since_day(m)})')


@dataclass(frozen=True)
class ChatBlock:
    lines: tuple[str, ...] = ()
    shown: tuple[str, ...] = ()
    left_out: int = 0
    threads: frozenset[str] = frozenset()  # what the shown positions are about


def chat_block(mine: Sequence[Mine], *, budget: int = CHAT_CHARS) -> ChatBlock:
    """Newest first. A position that does not fit is left out whole, and the block says how many were."""
    if not mine:
        return ChatBlock()
    lines, shown, threads, used = [CHAT_HEADER], [], set(), len(CHAT_HEADER)
    for m in mine:
        line = position_line(m)
        if used + len(line) <= budget:
            lines.append(line)
            shown.append(f"{m.stand_id}:v{m.version}")
            threads.add(m.thread_id)
            used += len(line)
    left_out = len(mine) - len(shown)
    if left_out:
        lines.append(f"- ({left_out} more left out for length. `dig wonder` writes them whole to its file.)")
    return ChatBlock(tuple(lines), tuple(shown), left_out, frozenset(threads))


def stepping_back(mine: Sequence[Mine]) -> tuple[str, ...]:
    """The old self-questions that are not asked or shown now: each only while chat shows a position on the same question."""
    threads = chat_block(mine).threads
    return tuple(q for q, thread in QUESTIONS_THAT_STEP_BACK.items() if thread in threads)


def chat_payload(mine: Sequence[Mine]) -> dict[str, Any]:
    """What a turn carries under ``POSITIONS_CTX_KEY`` after a read that worked. Plain JSON."""
    block = chat_block(mine)
    return {"lines": list(block.lines), "shown": list(block.shown), "left_out": block.left_out,
            "stepped_back": list(stepping_back(mine))}


def read_failed_payload(error: str) -> dict[str, Any]:
    """A read that failed: the prompt says so, and no question steps back."""
    return {"lines": [READ_FAILED_LINE], "shown": [], "left_out": 0, "stepped_back": [], "read_error": error}


def positions_trace(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Ids, counts and the error of one turn's positions. Never the words."""
    return {"status": "read_failed" if payload.get("read_error") else "ok",
            **{k: v for k, v in payload.items() if k != "lines"}}
