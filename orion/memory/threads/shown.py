"""One thread as recall gives it: its newest telling, its dates, what is owed, and any doubt. No I/O.

While a telling is vivid it is the story, and later the gist. That is the only thing the vivid number decides. Nothing here says how
often a thread came back: easy to remember is not more true. The doubt and the dates are never cut to make room.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping, Optional, Sequence
from uuid import UUID

from orion.memory.threads.checks import Cuts, cut_pairs
from orion.memory.threads.fold import ThreadState, fold
from orion.memory.threads.keeper import TZ
from orion.memory.threads.retell import current, cuts_of, fixes_by_thread, is_vivid, title_of
from orion.schemas.chat_thread import TALK_KINDS, ChatThreadV1, ThreadMoveV1, ThreadTellingV1

HEADER = "[Subjects you followed with Juniper before -- your own telling of each. That one comes to mind easily does not make it more true]"
MAX_CHARS = 900
LEAST_BODY = 60


@dataclass(frozen=True)
class Known:
    """A thread that recall may give back."""

    state: ThreadState
    title: str
    telling: Optional[ThreadTellingV1]      # None: put right since it was told, so the telling no longer holds
    words: str                              # what a search reads
    cuts: Cuts = Cuts()

    @property
    def turn_ids(self) -> frozenset[str]:
        return frozenset(m.turn_id for m in self.state.moves if m.turn_id)

    @property
    def in_doubt(self) -> bool:
        return bool(_doubt(self))

    @property
    def ref(self) -> str:
        return f"chat_thread:{self.state.thread_id}" + (f":v{self.telling.version}" if self.telling else "")


def _left(state: ThreadState, cuts: Cuts) -> list[ThreadMoveV1]:
    """Also somebody's exact words are left out when they say why, after a cause was cut here. The dig still prints them."""
    return [m for m in state.moves if m.kind in TALK_KINDS and m.quote and not cuts.says_why(m.quote)]


def known(threads: Sequence[ChatThreadV1], moves: Sequence[ThreadMoveV1], tellings: Mapping[UUID, Sequence[ThreadTellingV1]], now: datetime) -> list[Known]:
    """Every thread that was told once and that Orion did not let go."""
    cuts, by_id, out = cut_pairs(moves), {m.move_id: m for m in moves}, []
    fixes = fixes_by_thread(moves, by_id)
    for state in fold(moves, now, threads).values():
        got = current(state, tellings, moves, cuts=cuts, by_id=by_id, fixes=fixes)
        if state.standing == "not_kept" or not (got.telling or got.revised):
            continue
        mine = cuts_of(state, cuts)
        if got.telling:
            words = " ".join([got.telling.title, got.telling.gist, *(s.text for s in got.telling.story)])
        else:
            words = " ".join([title_of(state, cuts), *(str(m.quote) for m in _left(state, mine))])
        out.append(Known(state, got.telling.title if got.telling else title_of(state, cuts), got.telling, words, mine))
    return out


def _date(at: datetime) -> str:
    return at.astimezone(TZ).strftime("%-d %b %Y")


def _short(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: max(1, limit - 5)].rsplit(" ", 1)[0].rstrip() + " [...]"


def _doubt(one: Known) -> str:
    why = []
    if one.state.in_doubt:
        by_id = {m.move_id: m for m in one.state.moves}
        hers = any((d := by_id.get(i)) is not None and d.made_by != "night" and d.side == "juniper" for i, _ in one.state.doubts)
        why.append("Juniper doubted this, and you have not looked again" if hers else "a part may not belong here")
    if one.telling is None:
        why.append("you put something right since, and it is not told again yet")
    elif any(s.basis == "orion_reading" for s in one.telling.story):
        why.append("a part is only your own reading")
    if one.state.stood and not one.state.in_doubt and any(m.kind == "doubts" and m.made_by != "night" and m.side == "juniper" for m in one.state.moves):
        why.append("Juniper doubted this, and you stood by it")
    return f"In doubt: {'; '.join(why)}." if why else ""


def _owed(state: ThreadState, cuts: Cuts, most: int = 2) -> str:
    name = {"juniper": "Juniper owes", "orion": "You owe", "other": "Waiting for"}
    said = [f'{name[o.by]}: "{_short(o.quote, 70)}"' if not cuts.in_words(o.quote) else f"{name[o.by]} an answer, asked in words that may say a cause you cut (recollect open shows them)"
            for o in state.owed if o.quote and not o.about_a_telling]
    return f"Still open: {'; '.join(said[:most])}{f' and {len(said) - most} more' if len(said) > most else ''}." if said else ""


def card(one: Known, now: datetime, limit: int = MAX_CHARS) -> tuple[str, str]:
    """The text and which one it is: story, gist or left (what is left after a fix)."""
    s = one.state
    dates = _date(s.opened_at) if _date(s.opened_at) == _date(s.last_touched) else f"{_date(s.opened_at)} to {_date(s.last_touched)}"
    settled = ", settled" if s.standing == "settled" else ""
    head = f'- "{_short(one.title, 60)}" ({dates}{settled}).'
    head = " ".join(x for x in (head, _doubt(one)) if x)      # before the memory itself, so no reader that clips the text can lose it
    for most in (2, 1):      # a second open question gives way before the words of the memory do
        tail = _owed(s, one.cuts, most)
        room = limit - len(head) - len(tail) - 2
        if room >= LEAST_BODY:
            break
    if one.telling is None:
        body, form = "What is left: " + "; ".join(f'{str(m.side).capitalize()}: "{_short(str(m.quote), 110)}"' for m in _left(s, one.cuts)[-3:]), "left"
    else:
        story = " ".join(x.text + (" (your reading)" if x.basis == "orion_reading" else "") for x in one.telling.story)
        body, form = (story, "story") if is_vivid(s, now) and len(story) <= room else (one.telling.gist, "gist")
    return " ".join(x for x in (head, _short(body, room), tail) if x), form


def cards(found: Sequence[Known], now: datetime, most: int = MAX_CHARS) -> list[tuple[Known, str, str]]:
    """The cards that fit in ``most`` with the header, in the order found. What does not fit is left out whole."""
    out, room = [], most - len(HEADER)
    for n, one in enumerate(found):
        limit = room // (len(found) - n) - 1      # an even share. What a short one leaves goes to the next
        text, form = card(one, now, limit)
        if len(text) <= limit:
            out.append((one, text, form))
            room -= len(text) + 1
    return out


__all__ = ["HEADER", "Known", "MAX_CHARS", "card", "cards", "known"]
