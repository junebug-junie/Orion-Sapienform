"""Which threads to tell again, how long one stays vivid, and which telling still holds. No I/O.

The number of vivid days picks the story or the gist, and nothing else may read it: no search, no order, no score. Being
offered to Orion and not used is not a move, so it can not count as coming back.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Iterable, Mapping, Optional, Sequence
from uuid import UUID

from orion.memory.threads.checks import CutPair, Cuts, cut_cause_in, cut_pairs, cuts_for
from orion.memory.threads.fold import RETURNS, TELLING_REF, ThreadState, counting
from orion.memory.threads.night import MAX_TOLD, WhyNow
from orion.schemas.chat_thread import TALK_KINDS, ThreadMoveV1, ThreadTellingV1

FIXES_A_TELLING = ("cut", "cut_cause", "join", "split")
VIVID_DAYS = 7
VIVID_DAYS_MOST = 365


# --- vivid -------------------------------------------------------------------------------------


def vivid_days(came_back: int) -> int:
    return min(VIVID_DAYS_MOST, VIVID_DAYS * 2 ** min(max(0, came_back), 10))


def is_vivid(state: ThreadState, now: datetime) -> bool:
    """Whether recall gives the story. Afterwards it gives the gist, and the story is still there for the dig."""
    return now - state.last_touched < timedelta(days=vivid_days(state.came_back))


# --- which telling still holds -----------------------------------------------------------------


def family(state: ThreadState) -> frozenset[UUID]:
    return frozenset((state.thread_id, *state.joined))


def tellings_of(state: ThreadState, tellings: Mapping[UUID, Sequence[ThreadTellingV1]]) -> list[ThreadTellingV1]:
    """Oldest first, with those of the threads that are now part of this one."""
    return sorted((t for i in family(state) for t in tellings.get(i, ())), key=lambda t: (t.created_at, t.version))


def is_fix(m: ThreadMoveV1, by_id: Mapping[UUID, ThreadMoveV1]) -> bool:
    """Something Orion did that makes an older telling wrong: taken out, taken apart, put together, or put in. Taking back one of these
    is one too. Taking back a ``changed``, an ``again`` or a ``stands`` changes nothing that is told."""
    changes = (*FIXES_A_TELLING, *TALK_KINDS)
    target = by_id.get(m.responds_to) if m.kind == "cut" and m.responds_to else None
    return m.made_by == "orion" and m.kind in changes and (target is None or target.kind in changes)


def threads_of(m: ThreadMoveV1, by_id: Mapping[UUID, ThreadMoveV1]) -> set[UUID]:
    """Every thread this move changes. Taking back a join changes both of its threads."""
    target = by_id.get(m.responds_to) if m.responds_to and m.kind == "cut" else None
    return {i for x in (m, target) if x is not None for i in (x.thread_id, x.other_thread) if i is not None}


def fixes_by_thread(moves: Iterable[ThreadMoveV1], by_id: Mapping[UUID, ThreadMoveV1]) -> dict[UUID, list[ThreadMoveV1]]:
    out: dict[UUID, list[ThreadMoveV1]] = {}
    for m in moves:
        if is_fix(m, by_id):
            for i in threads_of(m, by_id):
                out.setdefault(i, []).append(m)
    return out


def cuts_of(state: ThreadState, cuts: Iterable[CutPair], more_turns: Iterable[str] = ()) -> Cuts:
    return cuts_for(cuts, family(state), {*(m.turn_id for m in state.moves if m.turn_id), *more_turns})


def title_of(state: ThreadState, cuts: Sequence[CutPair]) -> str:
    """The keeper's title, unless it says a cause that Orion has cut since. A title is never edited, so whoever shows one asks here."""
    mine = cuts_of(state, cuts)
    first = next((" ".join(str(m.quote).split()[:6]) for m in state.moves if m.kind in TALK_KINDS and m.quote), "")
    for title in (state.title, first):
        if title and not mine.in_words(title):
            return title
    return f"A subject of {state.opened_at:%Y-%m-%d}"


def with_titles(states: Mapping[UUID, ThreadState], moves: Iterable[ThreadMoveV1]) -> dict[UUID, ThreadState]:
    """The same threads, under titles that may be shown. A model that sorts must not read a cut cause either: it could write it down again."""
    cuts = cut_pairs(moves)
    return {i: replace(s, title=title_of(s, cuts)) for i, s in states.items()} if cuts else dict(states)


def says_a_cut_cause(t: ThreadTellingV1, state: ThreadState, cuts: Iterable[CutPair], by_id: Mapping[UUID, ThreadMoveV1]) -> bool:
    return cut_cause_in(t.story, t.title, t.gist, cuts_of(state, cuts, (r.id for s in t.story for r in s.messages)), by_id) is not None


@dataclass(frozen=True)
class Current:
    telling: Optional[ThreadTellingV1]     # the newest one, when it still holds
    revised: bool = False                  # there is a newest one, and Orion has put something right since
    told: int = 0


def current(state: ThreadState, tellings: Mapping[UUID, Sequence[ThreadTellingV1]], moves: Sequence[ThreadMoveV1], *, cuts: Optional[Sequence[CutPair]] = None,
            by_id: Optional[Mapping[UUID, ThreadMoveV1]] = None, fixes: Optional[Mapping[UUID, Sequence[ThreadMoveV1]]] = None) -> Current:
    """The telling to show. After a fix there is none until the night, and then the moves that are left are shown."""
    told = tellings_of(state, tellings)
    if not told:
        return Current(None)
    newest, by_id = told[-1], by_id if by_id is not None else {m.move_id: m for m in moves}
    fixes = fixes if fixes is not None else fixes_by_thread(moves, by_id)
    fixed = any(m.created_at > newest.created_at for i in family(state) for m in fixes.get(i, ()))
    # A fix can be saved after a telling that was made without it, whatever the two clocks say. So the words are looked at too.
    again = says_a_cut_cause(newest, state, cut_pairs(moves) if cuts is None else cuts, by_id)
    return Current(None, revised=True, told=len(told)) if fixed or again else Current(newest, told=len(told))


# --- what to tell ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Due:
    thread_id: UUID
    why_now: WhyNow
    since: datetime          # when the first thing it has not been told with was said or done


def due(states: Mapping[UUID, ThreadState], moves: Sequence[ThreadMoveV1], tellings: Mapping[UUID, Sequence[ThreadTellingV1]], day_start: datetime, day_end: datetime, *,
        refused_before: Iterable[UUID] = ()) -> list[Due]:
    """The threads something happened to after they were last told, in the order to tell them.

    What was left over goes first, then the ones that came back, the oldest first. A thread that was refused last time goes
    last: a few that can never be told must not keep the others waiting for ever. A telling that no longer holds makes its thread
    due too, whatever took it away: the cut may be in another thread, or was taken back.
    """
    by_id, refused = {m.move_id: m for m in moves}, set(refused_before)
    pairs, fixed = cut_pairs(moves), fixes_by_thread(moves, by_id)
    cuts = [m for m in counting(moves) if m.kind == "cut"]      # a state does not list what took something out of it
    out: list[tuple[tuple, Due]] = []
    for s in states.values():
        if s.standing == "not_kept":
            continue
        told, mine = tellings_of(s, tellings), family(s)
        last = told[-1].created_at if told else None
        news = [m for m in [*s.moves, *(c for c in cuts if threads_of(c, by_id) & mine)] if last is None or m.created_at > last]
        fixes = [m for m in news if is_fix(m, by_id)]
        asked = [m for m in news if m.kind == "again"]
        said = [m for m in news if m.kind in RETURNS and m.source_ref is None and m.said_at < day_end]
        holds = not told or current(s, tellings, moves, cuts=pairs, by_id=by_id, fixes=fixed).telling is not None
        if holds and not (fixes or asked or said):
            continue
        since = min([m.said_at for m in said] + [m.created_at for m in fixes + asked], default=last)
        why: WhyNow = "first" if not told else "corrected" if fixes or not holds else "orion_asked" if asked else "came_back"
        out.append(((s.thread_id in refused, since >= day_start, s.came_back == 0, since, str(s.thread_id)), Due(s.thread_id, why, since)))
    return [d for _, d in sorted(out, key=lambda x: x[0])]


# --- what changed ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Changed:
    """What Orion wrote about how the memory changed. Nothing else may fill it in."""

    text: Optional[str]                  # the newest one
    at: Optional[datetime]
    more: int = 0
    not_written: bool = False            # it was told again since, and Orion has not said what changed


def what_changed(state: ThreadState) -> Changed:
    written = [m for m in state.moves if m.kind == "changed" and m.made_by == "orion" and m.because]
    newest = max(written, key=lambda m: (m.created_at, str(m.move_id)), default=None)
    return Changed(newest.because if newest else None, newest.created_at if newest else None, max(0, len(written) - 1),
                   any(o.about_a_telling for o in state.owed))


__all__ = ["Changed", "Current", "Due", "MAX_TOLD", "TELLING_REF", "VIVID_DAYS", "VIVID_DAYS_MOST", "current", "cuts_of", "due", "family", "fixes_by_thread", "is_fix", "is_vivid", "says_a_cut_cause",
           "tellings_of", "threads_of", "title_of", "vivid_days", "what_changed", "with_titles"]
