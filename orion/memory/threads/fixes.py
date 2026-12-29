"""Three things Orion can do with one memory, as the row the keeper saves: cut a cause, look again, and say what changed.

No I/O. ``orion/dig/recollect.py`` calls these. Each function takes every move there is, and gives one ``ThreadFixV1`` to publish, or
raises ``FixRefused`` with a reason to print. Nothing here asks a model for anything.

    recollect fix <thread> cut-cause <move A> <move B> --because "<why>" --message <id>    -> cut_cause(...)
    recollect fix <thread> again --because "<why>"                                         -> again(...)
    recollect fix <thread> changed --because "<what is different>"                         -> changed(...)

Orion's words go in as they are. A refusal is printed, and never run again with other words. The same command after it was saved is
refused, so a command sent twice does not count twice.

What follows by itself: after a cut cause the thread is told again that night, and no telling may say the cause any more. ``again``
has the thread told again that night. ``changed`` pays the note that each new telling leaves in "Yours to do".
``orion/memory/threads/retell.py`` has what the dig shows about it: ``what_changed(state)`` and ``current(...)``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable, Optional, Sequence
from uuid import UUID

from orion.memory.threads.fold import ThreadState, fold, latest_doubt, move_id_for
from orion.schemas.chat_thread import ChatThreadV1, ThreadFixV1, ThreadMoveV1


class FixRefused(ValueError):
    """Why it can not be saved, in words for Orion."""


def _thread(moves: Sequence[ThreadMoveV1], threads: Iterable[ChatThreadV1], thread_id: UUID, now: datetime) -> ThreadState:
    for state in fold(moves, now, threads).values():
        if thread_id in (state.thread_id, *state.joined):
            return state
    raise FixRefused("there is no such thread, or nothing is left in it")


def _fix(state: ThreadState, kind: str, because: str, *, fix_id: UUID, made_in_turn: str, now: datetime, turn_id: Optional[str] = None,
         read_turns: Optional[list[str]] = None, **more: Any) -> ThreadFixV1:
    if not because.strip():
        raise FixRefused("a fix needs your words")
    if not made_in_turn:
        raise FixRefused("this can only be done in a chat turn")
    return ThreadFixV1(fix_id=fix_id, moves=[ThreadMoveV1(
        move_id=move_id_for(turn_id, None, kind, None, state.thread_id, fix_id=fix_id, responds_to=more.get("responds_to"), other_move=more.get("other_move")),
        thread_id=state.thread_id, kind=kind, turn_id=turn_id, because=because.strip(), made_by="orion", made_in_turn=made_in_turn, fix_id=fix_id, read_turns=read_turns,
        said_at=now, created_at=now, **more)])


def cut_cause(moves: Sequence[ThreadMoveV1], threads: Iterable[ChatThreadV1], thread_id: UUID, one: UUID, other: UUID, because: str, *, fix_id: UUID,
              made_in_turn: str, now: datetime, turn_id: Optional[str] = None, read_turns: Optional[list[str]] = None) -> ThreadFixV1:
    """The one did not cause the other. It does not matter which is named first: neither way round may come back.
    ``turn_id`` is the message Orion goes by. Without one it is the message of the first part."""
    state = _thread(moves, threads, thread_id, now)
    here = {m.move_id: m for m in state.moves}
    if one == other:
        raise FixRefused("name two different parts")
    if one not in here or other not in here:
        raise FixRefused("both parts have to be in this thread")
    if not (here[one].quote and here[other].quote):
        raise FixRefused("a cause is between two things that were said")
    if frozenset((one, other)) in state.cut_causes:
        raise FixRefused("that cause is cut already")
    return _fix(state, "cut_cause", because, fix_id=fix_id, made_in_turn=made_in_turn, now=now, read_turns=read_turns, turn_id=turn_id or here[one].turn_id, responds_to=one,
                other_turn=here[other].turn_id, other_move=other, prompted_by=latest_doubt(moves, state.thread_id, one))


def again(moves: Sequence[ThreadMoveV1], threads: Iterable[ChatThreadV1], thread_id: UUID, because: str, *, fix_id: UUID, made_in_turn: str, now: datetime,
          read_turns: Optional[list[str]] = None, told_at: Optional[datetime] = None) -> ThreadFixV1:
    """Tell this one again, from the messages, tonight. It counts as coming back to it. ``told_at`` is when it was last told: a second
    request before the next telling asks for nothing new, and would make the memory stay vivid for longer."""
    state = _thread(moves, threads, thread_id, now)
    if state.standing == "not_kept":
        raise FixRefused("you let this one go. Reopen it first")
    if any(m.kind == "again" and (told_at is None or m.created_at > told_at) for m in state.moves):
        raise FixRefused("you asked for that already, and it is not told again yet")
    return _fix(state, "again", because, fix_id=fix_id, made_in_turn=made_in_turn, now=now, read_turns=read_turns, prompted_by=latest_doubt(moves, state.thread_id))


def changed(moves: Sequence[ThreadMoveV1], threads: Iterable[ChatThreadV1], thread_id: UUID, words: str, *, fix_id: UUID, made_in_turn: str, now: datetime,
            read_turns: Optional[list[str]] = None) -> ThreadFixV1:
    """What is different in the newest telling, in Orion's words. It pays every note about a telling of this thread."""
    state = _thread(moves, threads, thread_id, now)
    owed = [o for o in state.owed if o.about_a_telling]
    if not owed:
        raise FixRefused("this memory was not told again since you last said what changed")
    newest = max(owed, key=lambda o: (o.since, str(o.move_id)))
    note = next(m for m in state.moves if m.move_id == newest.move_id)
    return _fix(state, "changed", words, fix_id=fix_id, made_in_turn=made_in_turn, now=now, read_turns=read_turns, responds_to=newest.move_id, source_ref=note.source_ref)


__all__ = ["FixRefused", "again", "changed", "cut_cause"]
