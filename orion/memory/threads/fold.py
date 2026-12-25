"""Moves in, thread state out. No I/O, and nothing is ever edited: a wrong move is undone by a later move.

The state of a thread is worked out from its moves, every time, by ``fold``. The rules that are easy to miss:

- What was said is placed by when it was said. What was fixed holds from the start, so a cut move never counted.
- Cutting one row of a fix takes back the whole fix (every row with its ``fix_id``).
- Being doubted, and Orion standing by it, are counted, and never count as the thread coming back.
- A note about a telling (``source_ref`` starts with ``telling:``) is owed, but it does not touch or reopen a thread.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Iterable, Literal, Optional, Sequence
from uuid import UUID, uuid5

from orion.schemas.chat_thread import FIX_KINDS, ChatThreadV1, ThreadMoveV1

_NS = UUID("6f0b7a52-0f0d-4b3e-9a35-5a0f3f1c7e21")
REST_AFTER = timedelta(days=3)
TELLING_REF = "telling:"
RETURNS = ("opens", "adds", "asks", "answers", "proposes", "decides", "happens")
_SIDE_ORDER = {"juniper": 0, "orion": 1, None: 2}

Standing = Literal["open", "resting", "settled", "not_kept"]


def move_id_for(turn_id: Optional[str], side: Optional[str], kind: str, quote: Optional[str], thread_id: Optional[UUID], *,
                fix_id: Optional[UUID] = None, responds_to: Optional[UUID] = None, other_move: Optional[UUID] = None,
                other_thread: Optional[UUID] = None) -> UUID:
    """The same move twice has the same id, so a rerun adds nothing. A fix or a doubt has no words of its own, so two of
    them resting on one message would look alike: their id also says what they are about, and which command made them."""
    parts: list[Optional[str]] = [turn_id, side, kind, quote, str(thread_id) if thread_id else None]
    if fix_id is not None or kind in FIX_KINDS or kind == "doubts":
        parts += [str(x) if x else None for x in (fix_id, responds_to, other_move, other_thread)]
    return uuid5(_NS, json.dumps(parts, ensure_ascii=False))


@dataclass(frozen=True)
class Owed:
    move_id: UUID
    kind: str                  # asks | proposes | stands (Orion has not told Juniper yet)
    by: str
    quote: Optional[str]
    since: datetime
    asked_again: int = 0
    about_a_telling: bool = False


@dataclass(frozen=True)
class ThreadState:
    thread_id: UUID
    title: str
    standing: Standing
    owed: tuple[Owed, ...]
    in_doubt: bool
    opened_at: datetime
    last_touched: datetime
    came_back: int
    doubted: int
    stood: int
    moves: tuple[ThreadMoveV1, ...]              # what still counts, in the order it was said
    joined: tuple[UUID, ...] = ()                # threads that are now part of this one
    cut_causes: tuple[frozenset[UUID], ...] = ()


@dataclass
class _Building:
    opened_at: datetime
    last_touched: datetime
    owed: dict[UUID, Owed] = field(default_factory=dict)
    doubts: dict[UUID, Optional[UUID]] = field(default_factory=dict)    # the doubt -> the move it is about
    her_doubts: set[UUID] = field(default_factory=set)
    closed_in: Optional[str] = None      # the turn that closed it. Later parts of that message do not reopen it
    closed: bool = False
    not_kept: bool = False
    came_back: int = 0
    came_back_in: Optional[str] = None
    doubted: int = 0
    stood: int = 0
    cut_causes: list[frozenset[UUID]] = field(default_factory=list)

    def settled(self) -> bool:
        return self.closed and all(o.about_a_telling or o.kind == "stands" for o in self.owed.values())


def in_order(moves: Iterable[ThreadMoveV1]) -> list[ThreadMoveV1]:
    """By when it was said, then Juniper's half before Orion's, then the order it was saved in. Each move once."""
    once = {m.move_id: m for m in sorted(moves, key=lambda m: (m.seq is None, m.seq or 0), reverse=True)}
    return sorted(once.values(), key=lambda m: (m.said_at, _SIDE_ORDER[m.side], m.seq or 0, m.created_at, str(m.move_id)))


def counting(moves: Iterable[ThreadMoveV1]) -> list[ThreadMoveV1]:
    """The moves that no cut has taken out. A cut that was itself cut takes nothing out."""
    ordered = in_order(moves)
    by_id = {m.move_id: m for m in ordered}
    cuts_on: dict[UUID, list[ThreadMoveV1]] = {}
    for m in ordered:
        target = by_id.get(m.responds_to) if m.kind == "cut" else None
        if target is not None:
            for x in [x for x in ordered if target.fix_id and x.fix_id == target.fix_id] or [target]:
                cuts_on.setdefault(x.move_id, []).append(m)
    known: dict[UUID, bool] = {}

    def counts(m: ThreadMoveV1, seen: frozenset[UUID]) -> bool:
        if m.move_id in seen:      # a circle of cuts takes nothing out
            return False
        if m.move_id not in known:
            known[m.move_id] = not any(counts(c, seen | {m.move_id}) for c in cuts_on.get(m.move_id, []))
        return known[m.move_id]

    return [m for m in ordered if counts(m, frozenset())]


def fold(moves: Sequence[ThreadMoveV1], now: datetime, threads: Iterable[ChatThreadV1] = ()) -> dict[UUID, ThreadState]:
    """Every thread that still has something in it, as it stands at ``now``. A joined thread is under the older one's id."""
    counted = counting(moves)
    by_id, counts = {m.move_id: m for m in moves}, {m.move_id for m in counted}
    # A doubt about a move that was cut is over, also when the cut said it belongs to no thread.
    live = [m for m in counted if m.thread_id is not None and not (m.kind == "doubts" and m.responds_to in by_id and m.responds_to not in counts)]
    # Two threads that Orion took apart stay apart. Only Orion can join them again.
    apart = {frozenset((x.thread_id, x.other_thread)) for m in counted if m.kind == "cut" and m.made_by == "orion"
             and (x := by_id.get(m.responds_to)) is not None and x.kind == "join"}
    titles = {t.thread_id: t.title for t in threads}
    placed = {m.move_id: m.thread_id for m in live}
    for m in live:
        if m.kind == "split" and m.responds_to in placed:
            placed[m.responds_to] = m.other_thread
    opened: dict[UUID, datetime] = {}
    for m in live:
        if m.kind in RETURNS:
            opened.setdefault(placed[m.move_id], m.said_at)

    parent: dict[UUID, UUID] = {}

    def home(t: UUID) -> UUID:
        while t in parent:
            t = parent[t]
        return t

    for m in live:
        if m.kind == "join" and (m.made_by == "orion" or frozenset((m.thread_id, m.other_thread)) not in apart):
            a, b = home(m.thread_id), home(m.other_thread)
            if a != b and a in opened and b in opened:
                old, new = sorted((a, b), key=lambda t: (opened[t], str(t)))
                parent[new] = old

    grouped: dict[UUID, list[ThreadMoveV1]] = {}
    for m in live:
        grouped.setdefault(home(placed[m.move_id]), []).append(m)
    return {t: _state(t, titles.get(t, ""), ms, now, tuple(sorted((x for x in parent if home(x) == t), key=str)))
            for t, ms in grouped.items() if t in opened}


def _state(thread_id: UUID, title: str, moves: list[ThreadMoveV1], now: datetime, joined: tuple[UUID, ...]) -> ThreadState:
    first = next(m for m in moves if m.kind in RETURNS)
    b = _Building(opened_at=first.said_at, last_touched=first.said_at)
    for m in moves:
        _apply(b, m)
    standing: Standing = ("not_kept" if b.not_kept else "settled" if b.settled()
                          else "resting" if now - b.last_touched >= REST_AFTER else "open")
    return ThreadState(thread_id=thread_id, title=title or (first.quote or "")[:80], standing=standing, owed=tuple(b.owed.values()),
                       in_doubt=bool(b.doubts), opened_at=b.opened_at, last_touched=b.last_touched, came_back=b.came_back,
                       doubted=b.doubted, stood=b.stood, moves=tuple(m for m in moves if m.kind != "cut"), joined=joined,
                       cut_causes=tuple(b.cut_causes))


def _apply(b: _Building, m: ThreadMoveV1) -> None:
    about_a_telling = str(m.source_ref or "").startswith(TELLING_REF)
    said = m.source_ref is None
    if (m.kind in RETURNS and said) or m.kind == "again":
        same_turn = m.turn_id is not None and m.turn_id in (b.closed_in, b.came_back_in)
        if not same_turn and (b.settled() or m.said_at - b.last_touched >= REST_AFTER):
            b.came_back += 1
            b.came_back_in = m.turn_id
            b.closed = False
        b.last_touched = max(b.last_touched, m.said_at)

    if m.kind in ("asks", "proposes"):
        earlier = b.owed.get(m.responds_to) if m.responds_to else None
        if earlier is not None and earlier.by == m.owed_by:      # the same question again is one debt, not two
            b.owed[earlier.move_id] = replace(earlier, asked_again=earlier.asked_again + 1)
        else:
            b.owed[m.move_id] = Owed(m.move_id, m.kind, str(m.owed_by), m.quote, m.said_at, about_a_telling=about_a_telling)
    elif m.kind in ("answers", "decides"):
        b.owed.pop(m.responds_to, None)
    elif m.kind == "happens" and m.closes:
        b.closed, b.closed_in = True, m.turn_id
    elif m.kind == "doubts":
        b.doubts[m.move_id] = m.responds_to
        b.doubted += 1
        if m.side == "juniper" and m.responds_to is None:      # she said it. With a target, it is the night doubting where a move belongs
            b.her_doubts.add(m.move_id)
    elif m.kind == "stands":
        b.stood += 1
        answered = [d for d, about in b.doubts.items() if m.responds_to is None or about == m.responds_to]
        for d in answered:
            del b.doubts[d]
        if b.her_doubts & set(answered):
            b.owed[m.move_id] = Owed(m.move_id, "stands", "orion", None, m.said_at)
    elif m.kind == "cut_cause":
        b.cut_causes.append(frozenset((m.responds_to, m.other_move)))
    elif m.kind == "settle":
        b.closed, b.closed_in = True, m.turn_id
        b.owed.clear()
    elif m.kind == "reopen":
        b.closed = b.not_kept = False
        b.last_touched = max(b.last_touched, m.said_at)
    elif m.kind == "let_go":
        b.not_kept = True
    elif m.kind == "changed":
        for o in [o for o in b.owed.values() if o.about_a_telling]:
            del b.owed[o.move_id]
    if m.made_by == "orion" and m.kind in ("cut", "cut_cause", "join", "split", "settle", "reopen", "let_go"):
        b.doubts.clear()
