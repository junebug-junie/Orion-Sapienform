"""The short block of open threads that Orion sees with each of Juniper's turns. Pure: rows in, text out.

It says three things: how well the keeping works, what is owed, and what is in doubt. The first line always says how it works,
because a keeper that died must not look like a quiet day. The reads and the clock are in ``orion/hub/chat_threads.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

from orion.memory.threads.checks import CutPair, Cuts
from orion.memory.threads.fold import Owed, ThreadState
from orion.memory.threads.keeper import by_need
from orion.memory.threads.retell import cuts_of, title_of
from orion.memory.threads.source import OTHER_SESSIONS, TZ, is_juniper_chat, local_day

BLOCK_THREADS = 6
BLOCK_CHARS = 1200
LINE_CHARS = 330           # at most. A long first or last line leaves less, and then all lines are shorter, so that three threads always fit
TITLE_CHARS = 70
QUOTE_CHARS = 90
# How much of a title and a quote a line shows, and whether it counts how often it came back: the first that fits.
SIZES = ((TITLE_CHARS, QUOTE_CHARS, True), (TITLE_CHARS, QUOTE_CHARS, False), (50, 50, False), (30, 25, False))
READ_BACK = timedelta(hours=72)            # as far as the keeper's catch-up goes
REAL_TRIES = 3                             # after these a turn stays failed, and the first line counts it
STILL_WAITING = timedelta(minutes=30)      # a call the pool refused this recently is waiting for a cool machine, not lost
BLOCK_HEAD = "THREADS WITH JUNIPER"

Health = Literal["ok", "quiet", "behind", "waiting", "unread"]


@dataclass(frozen=True)
class Kept:
    """How far the keeper has come, counted from the saved chat and not from the keeper's own rows. So a keeper that was
    never woken reads as behind."""

    last_kept: Optional[datetime] = None       # when the newest message that was read was said
    not_read: int = 0
    waiting: int = 0                           # of those, refused by the GPU pool a moment ago
    failed_today: int = 0
    never_read: int = 0                        # found lost in the last 72 hours: they waited 72 hours and nobody read them


@dataclass(frozen=True)
class ThreadsBlock:
    text: str
    thread_ids: tuple[str, ...]
    health: Health


def kept_from_rows(rows: Iterable[Mapping[str, Any]], now: datetime) -> Kept:
    """One row for each saved message of the last 72 hours, with its newest keep row or none (``HEALTH_SQL``)."""
    last, not_read, waiting, failed = None, 0, 0, 0
    for r in rows:
        # A durable message with no saved row has no source to judge by. The keeper reads it unless its session is not one of Juniper's.
        hers = not str(r["session_id"] or "").startswith(OTHER_SESSIONS) if r.get("durable_only") else is_juniper_chat(r)
        if not hers or not (r["has_prompt"] or r["has_reply"]):
            continue
        outcome, said_at = r["outcome"], r["said_at"]
        done = outcome in ("kept", "nothing")
        lost = outcome == "failed" and (r["attempts"] or 0) >= REAL_TRIES
        if done:
            last = max(last, said_at) if last else said_at
        elif outcome == "missed":
            pass      # lost, and older than these rows go: ``never_read`` counts it
        elif lost:
            failed += local_day(said_at) == local_day(now)
        else:
            not_read += 1
            waiting += outcome == "waiting" and r["asked_at"] is not None and now - r["asked_at"] <= STILL_WAITING
    return Kept(last, not_read, waiting, failed)


def _at(at: datetime, now: datetime) -> str:
    local = at.astimezone(TZ)
    if local.date() == now.astimezone(TZ).date():
        return local.strftime("%H:%M")
    return local.strftime("%d %b" if now - at > timedelta(days=6) else "%a %H:%M")


def _cut(text: Optional[str], limit: int) -> str:
    # Only this renderer prints a double quote mark, so no title and nobody's words can look like one of its lines (orion/harness/thread_claims.py).
    text = " ".join(re.sub('["“”„‟＂]', "'", text or "").split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _some(n: int, one: str, many: Optional[str] = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def _first_line(kept: Kept, open_threads: int, now: datetime) -> tuple[str, Health]:
    last = f"last kept {_at(kept.last_kept, now)}" if kept.last_kept else "none kept yet"
    if kept.not_read:
        said, health = f"{_some(kept.not_read, 'message')} not read yet, {last}", "behind"
        if kept.waiting:
            said, health = f"{said}, waiting for a cool machine", "waiting"
    else:
        upto = f"kept up to {_at(kept.last_kept, now)}" if kept.last_kept else "nothing new to read in the last 3 days"
        said, health = (f"{upto}, nothing waiting", "ok") if open_threads else (f"no open threads, {upto}", "quiet")
    if kept.failed_today:
        said += f"; {_some(kept.failed_today, 'message')} could not be read today"
    if kept.never_read:      # a loss, so this is not "ok"
        said += f"; {_some(kept.never_read, 'older message was', 'older messages were')} never read, or only half of it"
        health = health if health == "waiting" else "behind"
    return f"{BLOCK_HEAD} ({said})", health


CUT_WORDS = "in words that may say a cause you cut"      # stands for a quote. No code can tell which cause a "because" means


def _cut_words(quote_chars: int) -> str:
    return CUT_WORDS + (" (recollect open shows them)" if quote_chars >= 50 else "")


def _owed(o: Owed, cuts: Cuts, now: datetime, quote_chars: int = QUOTE_CHARS) -> str:
    if o.kind == "stands":
        return "You kept your memory of it after a doubt. You have not told Juniper that yet."
    if o.about_a_telling:
        return "You have not said yet what is different in its last telling (recollect fix ... changed)."
    who = {"juniper": "Juniper owes you", "orion": "You owe Juniper"}.get(o.by, "Somebody else owes")
    what = "an answer" if o.kind == "asks" else "a yes or no"
    again = f", asked again {_some(o.asked_again, 'time')}" if o.asked_again else ""
    return f"{who} {what} since {_at(o.since, now)}{again}" + (f", asked {_cut_words(quote_chars)}." if cuts.in_words(str(o.quote)) else f': "{_cut(o.quote, quote_chars)}"')


def _doubt(state: ThreadState, cuts: Cuts, now: datetime, quote_chars: int = QUOTE_CHARS) -> str:
    open_ones = {d for d, _ in state.doubts}
    last = next((m for m in reversed(state.moves) if m.move_id in open_ones), None)
    if last is None:
        return "IN DOUBT."
    who = {"juniper": "Juniper said", "orion": "you said"}.get(last.side or "", "")
    if last.made_by == "night" or not who:
        return "IN DOUBT: your look back at night found a part that may not belong here."
    return f"IN DOUBT: {who} so, {_cut_words(quote_chars)}." if cuts.in_words(str(last.quote)) else f'IN DOUBT: {who} "{_cut(last.quote, quote_chars)}"'


def _line(state: ThreadState, owed: Sequence[Owed], cuts: Sequence[CutPair], now: datetime, limit: int = LINE_CHARS, must: Optional[Owed] = None) -> str:
    """``must`` is the question this thread has its place for, so it is said whatever else has to go."""
    line = ""
    for size in SIZES:
        line = _line_of(state, owed, cuts, now, limit, must, *size)
        if len(line) <= limit:
            break
    return line


def _line_of(state: ThreadState, owed: Sequence[Owed], cuts: Sequence[CutPair], now: datetime, limit: int, must: Optional[Owed], title_chars: int, quote_chars: int,
             counted: bool) -> str:
    parts, mine = [f"- {_cut(title_of(state, cuts), title_chars)} [{str(state.thread_id)[:8]}]."], cuts_of(state, cuts)
    if state.in_doubt:
        parts.append(_doubt(state, mine, now, quote_chars))
    # That question first, then what Orion owes, then the oldest. A line that would run long says how many more there are.
    ordered = sorted(owed, key=lambda o: (o is not must, o.by != "orion", o.since))
    tail = f"Open since {_at(state.opened_at, now)}, last touched {_at(state.last_touched, now)}."
    counts = [f"came back {_some(state.came_back, 'time')}" if state.came_back else "", f"doubted {_some(state.doubted, 'time')}" if state.doubted else "",
              f"you stood by it {_some(state.stood, 'time')}" if state.stood else ""]
    if counted and any(counts):
        said = ", ".join(c for c in counts if c)
        tail += f" {said[0].upper()}{said[1:]}."
    left = len(ordered)
    for o in ordered:
        said = _owed(o, mine, now, quote_chars)
        if o is not must and len(" ".join([*parts, said, tail])) > limit - 20:
            break
        parts.append(said)
        left -= 1
    if left:
        parts.append(f"{left} more owed.")
    return " ".join([*parts, tail])


def unread_block() -> ThreadsBlock:
    return ThreadsBlock(f"{BLOCK_HEAD}: threads could not be read. You cannot see what is open or owed right now. That is not the same as nothing open.",
                        (), "unread")


def _newest_question(ranked: Sequence[ThreadState]) -> Optional[tuple[int, Owed]]:
    asked = [(n, o) for n, s in enumerate(ranked) for o in s.owed if o.by == "juniper" and not o.about_a_telling]
    return max(asked, key=lambda a: (a[1].since, -a[0])) if asked else None


def _places(ranked: Sequence[ThreadState]) -> list[int]:
    """Who gets a place, first to last, as positions in ``ranked``. Three lines always fit (``render_block``), so the first three are the
    three that must be there: the newest question that Juniper owes an answer to (she may be answering it right now), the one that needs
    Orion most, and the thread touched last (she may just have answered it). A doubt has no age, so without this six old ones would hide both."""
    asked = _newest_question(ranked)
    first = [asked[0]] if asked else []
    last = [max(range(len(ranked)), key=lambda n: (ranked[n].last_touched, -n))] if ranked else []
    return list(dict.fromkeys([*first, *range(min(1, len(ranked))), *last, *range(len(ranked))]))


def render_block(states: Iterable[ThreadState], cuts: Sequence[CutPair], kept: Kept, now: datetime, *, not_read: int = 0) -> ThreadsBlock:
    """At most 6 threads and 1,200 characters: a doubt first, then what Orion owes, then what is owed to them, then the newest.
    That is the order on the page. Who gets a place is another matter (``_places``): old doubts must not push out what she talks about now.
    What does not fit is counted on the last line, and so is ``not_read``: older threads that were not looked at for this turn.
    ``cuts`` is every cause Orion has cut, in any thread: no title may still say one, and a quote that does is shown without its words."""
    states = list(states)
    # One question about a telling at a time, the newest. It may sit on a thread that rests.
    asked = sorted(((o.since, str(s.thread_id)) for s in states for o in s.owed if o.about_a_telling and s.standing != "not_kept"), reverse=True)
    newest = asked[0][1] if asked else None

    def owed(s: ThreadState) -> list[Owed]:
        return [o for o in s.owed if not o.about_a_telling or str(s.thread_id) == newest]

    live = [s for s in states if s.standing != "not_kept"]
    shown_first = by_need(s for s in live if s.standing == "open" or s.in_doubt or str(s.thread_id) == newest)
    first, health = _first_line(kept, sum(s.standing == "open" for s in live), now)
    listed = {s.thread_id for s in shown_first}
    resting = [s for s in live if s.standing == "resting" and s.thread_id not in listed]

    def last_line(left: int) -> list[str]:
        said = [f"{left} more open" if left else "",
                f"{len(resting)} resting" + (f" ({n} with something you owe)" if (n := sum(any(o.by == "orion" for o in s.owed) for s in resting)) else "")
                if resting else "", f"{not_read} older" if not_read else "", f"{_some(len(asked) - 1, 'more telling')} you have not described" if len(asked) > 1 else ""]
        said = [x for x in said if x]
        return [f"Not shown: {', '.join(said)}. See them with: recollect list"] if said else []

    # What the first line and the longest last line leave, in three parts. Mostly that is more than LINE_CHARS.
    limit = min(LINE_CHARS, (BLOCK_CHARS - len("\n".join([first, *last_line(len(shown_first))])) - 3) // 3)
    question = _newest_question(shown_first)
    chosen: dict[int, str] = {}      # place on the page -> its line
    for n in _places(shown_first):
        more = {**chosen, n: _line(shown_first[n], owed(shown_first[n]), cuts, now, limit, question[1] if question and question[0] == n else None)}
        if len(more) > BLOCK_THREADS or len("\n".join([first, *more.values(), *last_line(len(shown_first) - len(more))])) > BLOCK_CHARS:
            break
        chosen = more
    page = sorted(chosen)
    return ThreadsBlock("\n".join([first, *(chosen[n] for n in page), *last_line(len(shown_first) - len(page))]),
                        tuple(str(shown_first[n].thread_id) for n in page), health)


__all__ = ["BLOCK_CHARS", "BLOCK_HEAD", "BLOCK_THREADS", "Kept", "READ_BACK", "ThreadsBlock", "kept_from_rows", "render_block", "unread_block"]
