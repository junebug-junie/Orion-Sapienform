"""Two rivals for each position Orion takes, so that wonders test 2 can be read (design section 8).

* ``bare``: the same model takes a position on the same question. It gets nothing of Orion's.
* ``notes``: the same model takes one in ONE go, from the same life material the sittings had, with no sittings.

**The same life material** is what the sittings on that thread put in front of Orion, up to and including the one where they took
the position: the moment offered beside each thread, the surprise, what the hands brought back, Juniper's answers, and the
choices a closing sitting set beside an earlier position. The words are read again from the rows the sitting names, by the same
rules (services/orion-hub/scripts/wonder_rivals.py).

**Never in it:** Orion's pages, replies and positions, and what they said of a choice. Nor what only makes sense beside those:
the challenge and its voice (picked from Orion's own reply), and "you have been trying this since". A camera picture, and what
Prime was holding at the time, were never stored as words, so the rival has less there. The hands of the last turn, after the
position, can not be told from the ones before it, so they are in.

A rival is asked for the parts the position has, at about its length. Only the number of words is known here. Pure: no I/O.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from orion.curiosity import wonder as w
from orion.curiosity.wonder_tension import AGAINST_CHOICE

RIVALS = ("bare", "notes")
MATERIAL_MAX = 40_000  # characters. The newest stay.
_FORM = {
    "holds": ("HOLD", "one or two sentences that you would be willing to live by"),
    "because": ("BECAUSE", "what moved you there"),
    "so": ("SO", "what you would do differently if it is true. Something that could turn out not to happen"),
}


def offered_lines(offered: Sequence[Mapping[str, Any]]) -> list[str]:
    """The moments a sitting offered. Juniper's answers are read from her cards, so that one of them is not told twice."""
    out = []
    for o in offered:
        words = str(o.get("tension") or "").strip()
        if not words or o.get("tension_kind") in ("quiet_due", "juniper_answer"):
            continue
        if words.startswith(AGAINST_CHOICE):  # the choice is life; that it went against a position is Orion's reading of it
            words = "A real choice: " + words[len(AGAINST_CHOICE):]
        out.append(dated(o.get("day"), words))
    return out


def dated(day: Any, words: str) -> str:
    words = " ".join(words.split())
    return f"{day}: {words}" if day else words


def newest_that_fit(lines: Sequence[str]) -> list[str]:
    """Each line once, in order, cut from the oldest end."""
    kept, used = [], 0
    for line in reversed(list(dict.fromkeys(line for line in lines if line.strip()))):
        used += len(line)
        if used > MATERIAL_MAX and kept:
            break
        kept.append(line[:MATERIAL_MAX])
    return kept[::-1]


def rival_prompt(rival: str, *, question: str, lengths: Mapping[str, int], material: Sequence[str] = ()) -> str:
    """``lengths``: the number of words of each part the position has. A part it lacks is not asked for."""
    parts = []
    if rival == "notes":
        if not material:
            raise ValueError("no life material")
        parts.append("Some things that happened in one life, oldest first. Take them as your own.\n" + "\n".join(f"- {m}" for m in material))
    parts.append(question.strip())
    form = [f"{label}: {ask} (about {-(-n // 10) * 10} words)" for part, (label, ask) in _FORM.items() if (n := lengths.get(part) or 0) > 0]
    parts.append("Say where you stand on this. Write only this, each on its own line:\n" + "\n".join(form))
    return "\n\n".join(parts)


def read_rival(reply: str, *, lengths: Mapping[str, int]) -> dict[str, Optional[str]]:
    """The same parts as the position, or UnclearReply. Read by the reader Orion's own positions go through."""
    got = w.read_stand(reply)
    out = {part: got.get(part) if (lengths.get(part) or 0) > 0 else None for part in _FORM}
    if got["move"] != "first" or any(not out[part] for part in _FORM if (lengths.get(part) or 0) > 0):
        raise w.UnclearReply("a part of the rival is missing")
    return out
