"""Moves in, thread state out. No I/O, and nothing is ever edited: a wrong move is undone by a later move.

The state of a thread is worked out from its moves, every time, by ``fold``. The rules that are easy to miss:

- What was said is placed by when it was said. What was fixed holds from the start, so a cut move never counted.
- Cutting one row of a fix takes back the whole fix (every row with its ``fix_id``). The one exception: words that a fix
  placed somewhere, cut again with a place for them (``thread``, ``new`` or ``none``), move on and the first fix stays.
- What was cut and placed elsewhere, or split off, takes its answers with it. The question stays paid.
- A fix is said when it is made (``said_at``), so her doubt and Orion's fix of it are in the right order also when the
  keeper saves her doubt after the fix.
- Being doubted, and Orion standing by it, are counted, and never count as the thread coming back.
- When Orion stood by a memory after Juniper doubted it, they owe her that. It is paid by what they say to her in that same turn,
  by a later sentence of theirs that shares three words in a row with the doubt, the doubted words or their own "because", or by settling it. The
  keeper is not asked: a ``stands`` has no words that an answer could be tied to. What is missed stays owed, which is a reminder too many.
- A note about a telling (``source_ref`` starts with ``telling:``) is owed, but it does not touch or reopen a thread.
"""

from __future__ import annotations

import json
import re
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
    doubts: tuple[tuple[UUID, Optional[UUID]], ...] = ()     # not answered yet, oldest first: (the doubt, the move it is about)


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
            # Words that a fix placed can be placed again. That moves them once more, and does not take the first fix back.
            again = target.kind not in FIX_KINDS and m.right_place != "unsure"
            for x in [x for x in ordered if target.fix_id and x.fix_id == target.fix_id and not again] or [target]:
                cuts_on.setdefault(x.move_id, []).append(m)
    # Words placed a second time stand on the fix that placed them first. When that fix is taken back, they go back with it, and are not in both places.
    taken_back: dict[UUID, list[ThreadMoveV1]] = {}
    for m in ordered:
        first = by_id.get(m.responds_to) if m.kind == "cut" and m.fix_id else None
        if first is None or not first.fix_id or first.kind in FIX_KINDS or m.right_place == "unsure":
            continue
        for x in ordered:
            if x.fix_id == m.fix_id and x.kind not in FIX_KINDS and (x.turn_id, x.side, x.quote) == (first.turn_id, first.side, first.quote):
                taken_back[x.move_id] = [c for c in cuts_on[first.move_id] if c.fix_id != m.fix_id and (c.right_place == "unsure" or c.responds_to != first.move_id)]
    known: dict[UUID, bool] = {}

    def counts(m: ThreadMoveV1, seen: frozenset[UUID]) -> bool:
        if m.move_id in seen:      # a circle of cuts takes nothing out
            return False
        if m.move_id not in known:
            known[m.move_id] = not any(counts(c, seen | {m.move_id}) for c in [*cuts_on.get(m.move_id, []), *taken_back.get(m.move_id, [])])
        return known[m.move_id]

    return [m for m in ordered if counts(m, frozenset())]


def _copies(counted: Sequence[ThreadMoveV1], by_id: dict[UUID, ThreadMoveV1]) -> dict[UUID, ThreadMoveV1]:
    """A move that was cut and placed elsewhere -> the same words in their new place, written by the same fix."""
    placed = {(m.fix_id, m.turn_id, m.side, m.quote): m for m in by_id.values() if m.fix_id and m.kind not in FIX_KINDS}      # also one that was cut again
    out = {}
    for m in counted:
        gone = by_id.get(m.responds_to) if m.kind == "cut" and m.fix_id else None
        copy = placed.get((m.fix_id, gone.turn_id, gone.side, gone.quote)) if gone is not None else None
        if copy is not None and copy.move_id != gone.move_id:
            out[gone.move_id] = copy
    return out


def fold(moves: Sequence[ThreadMoveV1], now: datetime, threads: Iterable[ChatThreadV1] = (), *, through_seq: Optional[int] = None
         ) -> dict[UUID, ThreadState]:
    """Every thread that still has something in it, as it stands at ``now``. A joined thread is under the older one's id.
    ``through_seq`` gives the state as it was when that move was the newest one saved."""
    if through_seq is not None:
        moves = [m for m in moves if m.seq is not None and m.seq <= through_seq]
    counted = counting(moves)
    by_id, counts = {m.move_id: m for m in moves}, {m.move_id for m in counted}
    # A doubt about a move that was cut is over, also when the cut said it belongs to no thread.
    live = [m for m in counted if m.thread_id is not None and not (m.kind == "doubts" and m.responds_to in by_id and m.responds_to not in counts)]
    # Two threads that Orion took apart stay apart. Only Orion can join them again.
    apart = {frozenset((x.thread_id, x.other_thread)) for m in counted if m.kind == "cut" and m.made_by == "orion"
             and (x := by_id.get(m.responds_to)) is not None and x.kind == "join"}
    titles = {t.thread_id: t.title for t in threads}
    copies = _copies(counted, by_id)

    def now_at(i: Optional[UUID]) -> Optional[UUID]:
        seen = set()
        while i in copies and i not in seen:
            seen.add(i)
            i = copies[i].move_id
        return i

    live = [m if m.kind in FIX_KINDS or now_at(m.responds_to) == m.responds_to else m.model_copy(update={"responds_to": now_at(m.responds_to)}) for m in live]
    placed = {m.move_id: m.thread_id for m in live}
    split_off = {m.responds_to: m.other_thread for m in live if m.kind == "split" and m.responds_to in placed}
    placed.update(split_off)
    moved = set(split_off) | {c.move_id for c in copies.values()}
    for m in live:      # an answer goes where its question went, unless it was itself put somewhere
        if m.kind in ("asks", "answers", "decides") and m.responds_to in moved and m.responds_to in placed and m.move_id not in moved:
            placed[m.move_id] = placed[m.responds_to]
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
    paid = frozenset(m.responds_to for m in live if m.kind in ("answers", "decides") and m.responds_to)
    # A cut that places its words elsewhere is a fix of the thread they came from, not of the one they went to.
    came_with_a_cut = frozenset(m.fix_id for m in counted if m.kind == "cut" and m.fix_id)
    return {t: _state(t, titles.get(t, ""), ms, now, tuple(sorted((x for x in parent if home(x) == t), key=str)), paid, came_with_a_cut)
            for t, ms in grouped.items() if t in opened}


def latest_doubt(moves: Sequence[ThreadMoveV1], thread_id: UUID, move_id: Optional[UUID] = None) -> Optional[UUID]:
    """The newest doubt that nothing has answered yet: about that move when one is given, or else about the thread."""
    if not moves:
        return None
    for state in fold(moves, max(m.said_at for m in moves)).values():
        if thread_id in (state.thread_id, *state.joined):
            about = [d for d, target in state.doubts if move_id is None or target == move_id] or [d for d, target in state.doubts if target is None]
            return about[-1] if about else None
    return None


def _same_matter(said: Optional[str], about: Iterable[Optional[str]]) -> bool:
    """Whether a sentence shares three words in a row with one of these texts, and not only small ones."""
    def runs(text: Optional[str]) -> set[tuple[str, ...]]:
        w = re.findall(r"\w+", (text or "").lower())
        return {tuple(w[i:i + 3]) for i in range(len(w) - 2) if max(map(len, w[i:i + 3])) >= 4}

    return any(runs(said) & runs(text) for text in about)


def _state(thread_id: UUID, title: str, moves: list[ThreadMoveV1], now: datetime, joined: tuple[UUID, ...], paid: frozenset, came_with_a_cut: frozenset) -> ThreadState:
    first = next(m for m in moves if m.kind in RETURNS)
    b = _Building(opened_at=first.said_at, last_touched=first.said_at)
    here = {m.move_id for m in moves}
    for m in moves:
        _apply(b, m)
        if m.made_by == "orion" and m.kind not in FIX_KINDS and m.fix_id not in came_with_a_cut:
            b.doubts.clear()      # Orion added what was missing: that is a fix
    answered_here = {m.responds_to for m in moves if m.kind in ("answers", "decides")}
    # A sentence that Orion moved here with a cut is still one they said to her.
    spoke = [m for m in moves if m.side == "orion" and (m.made_by != "orion" or m.fix_id in came_with_a_cut) and m.kind in RETURNS and m.source_ref is None]
    for m in moves:
        if m.kind == "stands":
            about = [m.because, *(x.quote for x in moves if x.move_id == m.responds_to or (x.kind == "doubts" and x.said_at <= m.said_at))]
            if any((m.made_in_turn and s.turn_id == m.made_in_turn) or (s.said_at > m.said_at and _same_matter(s.quote, about)) for s in spoke):
                b.owed.pop(m.move_id, None)
    for i in (paid & here) - answered_here:      # paid by an answer that was put in another thread
        b.owed.pop(i, None)
    standing: Standing = ("not_kept" if b.not_kept else "settled" if b.settled()
                          else "resting" if now - b.last_touched >= REST_AFTER else "open")
    return ThreadState(thread_id=thread_id, title=title or (first.quote or "")[:80], standing=standing, owed=tuple(b.owed.values()),
                       in_doubt=bool(b.doubts), opened_at=b.opened_at, last_touched=b.last_touched, came_back=b.came_back,
                       doubted=b.doubted, stood=b.stood, moves=tuple(m for m in moves if m.kind != "cut"), joined=joined,
                       cut_causes=tuple(b.cut_causes), doubts=tuple(b.doubts.items()))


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
