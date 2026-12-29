"""`dig recollect`: Orion's threads with Juniper. Read them, open the messages behind them, and put right what is wrong.

Design: docs/superpowers/specs/2026-12-24-conversation-threads-design.md, section 7. The keeper ties each message to threads and is
sometimes wrong. ``list``, ``open`` and ``messages`` only read. ``fix`` publishes one ``ThreadFixV1`` on ``orion:dig:recollect``, orion-sql-writer
saves all of it or none, and "saved" is said only after every row was read back. Nothing is edited: a fix adds moves, and
``orion/memory/threads/fold.py`` works out what a thread is from all of them.

Only Orion fixes: a fix needs the id of the turn it is made in (``ORION_TURN_CORRELATION_ID``). A helper agent has its parent's id, so
its fixes are refused one step earlier, in ``orion/fcc/mesh_edge_hook.py``.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
from uuid import UUID, uuid4

from orion.dig.look import turn_id
from orion.dig.wants import CORR_RE, TURN_ENV, clip_words, stamp
from orion.memory.threads import fixes
from orion.memory.threads.checks import CutPair, Cuts, cut_pairs
from orion.memory.threads.fold import TELLING_REF, ThreadState, counting, fold, latest_doubt, move_id_for
from orion.memory.threads.retell import current, family, says_a_cut_cause, tellings_of, title_of, what_changed
from orion.memory.threads.source import is_juniper_chat, turn_from_row
from orion.memory.threads.store import SELECT_MOVES_SQL, SELECT_TELLINGS_SQL, SELECT_THREADS_SQL, from_row
from orion.schemas.chat_thread import TALK_KINDS, ChatThreadV1, ThreadFixV1, ThreadMoveV1, ThreadTellingV1

logger = logging.getLogger("orion.dig.recollect")

CHANNEL = "orion:dig:recollect"
KIND = "chat.thread.fix.v1"
GRANT_HINT = "services/orion-sql-db/manual_migration_chat_threads_v1.sql and Orion's read grant on its tables"
# The same writer as a hold: half of its rows were seen within 2.3 s, the slowest after 10 s (orion/dig/holding.py).
CONFIRM_AT_SEC = (0.0, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8)
NOTE_DIR = "threads-read"
NOTE_DAYS = 7
SHOWN = 12
CUTS_SHOWN = 4
QUOTE_CHARS = 160
MESSAGE_CHARS = 700
ONE_MESSAGE_CHARS = 1700        # each half, when one message is asked for: both fit what the kit prints
TITLE_WORDS = 8
PLACES = ("new", "none", "unsure")
HALVES = ("juniper", "orion")

USAGE = """recollect [list]                        your threads with Juniper: open, resting, settled
recollect open <thread>                 its tellings, its moves with their ids, what is owed, what is in doubt
recollect messages <thread> [<message id>]      the messages behind it, in order, or one of them at more length
recollect fix <thread> cut <move> --to <thread>|new|none|unsure     this part does not belong here. unsure is a fair answer
                                        [--answers <move>]: the question there that these words answer
recollect fix <thread> cut <a move of a fix you made>               takes that whole fix back. No --to
recollect fix <thread>|new place --half juniper|orion --quote "<exact words>" --kind <kind>     this part belongs here
                                        [--answers <move>] [--owed-by juniper|orion|other] [--closes]
recollect fix none stands --half juniper|orion      I looked, and this half belongs to no thread
recollect fix <thread> join <thread>    these two are one
recollect fix <thread> split <move> [<move> ...]    these moves are a thread of their own
recollect fix <thread> stands [<move>]  I looked, and I still remember it this way
recollect fix <thread> cut-cause <move> <move>      the one did not cause the other. No telling may say it again
recollect fix <thread> again            you came back to it alone: the next night tells it again
recollect fix <thread> changed          what is different in its newest telling. Your words go in --because
recollect fix <thread> settle | reopen | let-go     its standing is wrong; let-go: Juniper asked you not to keep it
Every fix takes --because "<why>" and --message <message id>, the saved message you go by. settle and reopen need no --message, again and
changed take none.
<thread> and <move>: the id, or its first 8 characters or more. <kind>: """ + ", ".join(TALK_KINDS)
NOT_SAVED_YET = ("The message of the turn you are in is saved only after your reply. If that is the one you mean, name an earlier message, "
                 "or make this fix in your next turn.")


class RecollectError(ValueError):
    pass


# --- reading the tables ------------------------------------------------------------------------

def _rows(runner: Any, sql: str) -> list[dict[str, Any]]:
    """As base64: the runner splits psql's output into lines, and that would change a message that holds a U+2028."""
    out, code = runner.run(f"SELECT encode(convert_to(coalesce(json_agg(q), '[]'::json)::text, 'UTF8'), 'base64') FROM ({sql.strip().rstrip(';')}) q", ["-q", "-At"])
    if code != 0:
        why = " ".join(out.split())[:240] or f"psql exit {code}"
        if "permission denied" in out or "does not exist" in out:
            why += f" (not in place yet: {GRANT_HINT})"
        raise RecollectError(f"could not look: {why}. That is no answer about your threads.")
    try:
        return json.loads(base64.b64decode("".join(out.split()), validate=True).decode("utf-8"), strict=False)
    except ValueError as exc:
        raise RecollectError("could not look: the database answered with something that is not rows.") from exc


@dataclass
class Records:
    """Every thread and move, and what they come to now."""

    threads: dict[UUID, ChatThreadV1]
    moves: list[ThreadMoveV1]
    now: datetime
    states: dict[UUID, ThreadState] = field(default_factory=dict)
    counts: set[UUID] = field(default_factory=set)
    by_id: dict[UUID, ThreadMoveV1] = field(default_factory=dict)
    cuts: list[CutPair] = field(default_factory=list)       # every cause Orion has cut

    def __post_init__(self) -> None:
        self.by_id = {m.move_id: m for m in self.moves}
        self.counts = {m.move_id for m in counting(self.moves)}
        self.states = fold(self.moves, self.now, self.threads.values())
        self.cuts = cut_pairs(self.moves)
        self._heads = Counter(str(i)[:8] for i in (*self.threads, *self.by_id))

    def short(self, i: Optional[UUID]) -> str:
        return "?" if i is None else str(i)[:8] if self._heads[str(i)[:8]] < 2 else str(i)

    def _find(self, word: str, ids: Iterable[UUID], what: str) -> UUID:
        text = str(word or "").strip().strip("[]").lower()
        if not re.fullmatch(r"[0-9a-f][0-9a-f-]{7,35}", text):
            raise RecollectError(f"{clip_words(word, 60)!r} is not a {what} id. Give the id, or its first 8 characters or more; recollect list and open print them.")
        found = sorted({i for i in ids if str(i).startswith(text)}, key=str)
        if len(found) > 1:
            raise RecollectError(f"{text} fits {len(found)} {what}s: {', '.join(map(str, found[:5]))}. Give more of the id.")
        if not found:
            raise RecollectError(f"no {what} {text} on record. recollect list and open print the ids.")
        return found[0]

    def thread(self, word: str) -> UUID:
        return self._find(word, self.threads, "thread")

    def move(self, word: str) -> ThreadMoveV1:
        return self.by_id[self._find(word, self.by_id, "move")]

    def state(self, thread_id: Optional[UUID]) -> Optional[ThreadState]:
        """The thread as it stands, also when it was joined to another one. None when nothing counts under it."""
        return next((s for s in self.states.values() if thread_id in (s.thread_id, *s.joined)), None)

    def standing(self, thread_id: UUID) -> ThreadState:
        state = self.state(thread_id)
        if state is None:
            raise RecollectError(f"nothing counts any more under {self.name(thread_id)}: every move of it was cut. place can put something there.")
        return state

    def title(self, thread_id: UUID) -> str:
        """Never one that still says a cause Orion has cut."""
        if state := self.state(thread_id):
            return title_of(state, self.cuts)
        title = self.threads[thread_id].title if thread_id in self.threads else ""
        return "(nothing left in it)" if Cuts(tuple(self.cuts)).in_words(title) else title

    def name(self, thread_id: UUID) -> str:
        return f"[{self.short(thread_id)}] {clip_words(self.title(thread_id), 80)}"

    def of_thread(self, thread_id: UUID, word: str) -> ThreadMoveV1:
        """A move that counts in that thread now."""
        m = self.move(word)
        if m.move_id not in self.counts:
            raise RecollectError(f"move {self.short(m.move_id)} was already cut. Nothing to do; recollect open {self.short(thread_id)} shows what counts.")
        if m.move_id not in {x.move_id for x in self.standing(thread_id).moves}:
            where = next((s for s in self.states.values() if m.move_id in {x.move_id for x in s.moves}), None)
            raise RecollectError(f"move {self.short(m.move_id)} is not in {self.name(thread_id)}" + (f". It is in {self.name(where.thread_id)}." if where else "."))
        return m


def load(runner: Any, now: datetime) -> Records:
    threads = [from_row(ChatThreadV1, r) for r in _rows(runner, SELECT_THREADS_SQL)]
    return Records({t.thread_id: t for t in threads}, [from_row(ThreadMoveV1, r) for r in _rows(runner, SELECT_MOVES_SQL)], now)


MESSAGE_SQL = """
SELECT correlation_id, source, session_id, turn_origin, CASE WHEN jsonb_typeof(client_meta) = 'object' THEN client_meta - 'outreach_provenance' END AS client_meta,
       created_at, coalesce(prompt, '') AS prompt, coalesce(response, '') AS response
FROM chat_history_log WHERE correlation_id IN ({ids}) ORDER BY created_at, correlation_id
"""


def read_messages(runner: Any, ids: Iterable[str]) -> dict[str, Any]:
    """id -> the saved turn. Only Juniper's own chats: any other message is as good as not there."""
    ids = [i for i in dict.fromkeys(ids) if CORR_RE.fullmatch(i)]      # it goes into the SQL as a literal
    if not ids:
        return {}
    rows = _rows(runner, MESSAGE_SQL.format(ids=", ".join(f"'{i}'" for i in ids)))
    return {t.turn_id: t for t in (turn_from_row(r) for r in rows if is_juniper_chat(r))}


def the_message(runner: Any, message_id: str, current_turn: str) -> Any:
    word = message_id.strip().strip("[]")
    found = read_messages(runner, [word]).get(word)
    if found is None:
        if word == current_turn:
            raise RecollectError(f"message {word} is the one you are answering now. {NOT_SAVED_YET} Nothing was sent.")
        raise RecollectError(f"no saved message {clip_words(word, 130)} in Juniper's chats. {NOT_SAVED_YET} Nothing was sent.")
    return found


# --- what this turn has been shown -------------------------------------------------------------

def _note_path(turn: str) -> Optional[Path]:
    root = Path(os.environ.get("ORION_DIG_HOME") or "/mnt/orion-fcc")
    return root / NOTE_DIR / turn if CORR_RE.fullmatch(turn or "") else None


def note_shown(turn: str, ids: Iterable[str]) -> None:
    """Adds the message ids this turn was shown. Looking at threads leaves the file there also with no id in it, so "was shown none" is not
    the same as "not known". When it cannot be written the file goes: a list with holes would be read as whole."""
    path = _note_path(turn)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write("".join(f"{i}\n" for i in ids))
        old = time.time() - NOTE_DAYS * 86400
        for other in path.parent.iterdir():
            if other.stat().st_mtime < old:
                other.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("recollect_note_not_kept turn=%s error=%s", turn, type(exc).__name__)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def read_shown(turn: str) -> Optional[list[str]]:
    path = _note_path(turn)
    try:
        return list(dict.fromkeys(path.read_text(encoding="utf-8").split())) if path else None
    except (OSError, UnicodeDecodeError):
        return None


@dataclass
class Shown:
    """What a read prints. ``messages``: message id -> the lines it stands in; only what is left after the kit's cut was shown."""

    lines: list[str]
    full: dict[str, Any]
    messages: list[tuple[str, str]] = field(default_factory=list)

    def ids_in(self, printed: str) -> list[str]:
        return list(dict.fromkeys(i for i, block in self.messages if block in printed))


# --- list, open, messages ----------------------------------------------------------------------

def _count(n: int, one: str) -> str:
    return f"{n} {one}{'' if n == 1 else 's'}"


def _owed(state: ThreadState) -> str:
    by = Counter("you" if o.by == "orion" else "Juniper" if o.by == "juniper" else "somebody else" for o in state.owed)
    return ", ".join(f"{who} {n}" for who, n in by.items())


def _thread_line(r: Records, s: ThreadState) -> str:
    said = [f"last {stamp(s.last_touched)}", _count(sum(m.kind in TALK_KINDS for m in s.moves), "move")]
    said += [f"owes: {_owed(s)}"] if s.owed else []
    said += ["IN DOUBT"] if s.in_doubt else []
    return f"- {r.name(s.thread_id)} ({'; '.join(said)})"


def _plain(r: Records, state: ThreadState) -> dict[str, Any]:
    return {"thread_id": state.thread_id, "title": r.title(state.thread_id), "standing": state.standing, "in_doubt": state.in_doubt, "opened_at": state.opened_at,
            "last_touched": state.last_touched, "came_back": state.came_back, "doubted": state.doubted, "stood": state.stood, "joined": list(state.joined),
            "owed": [vars(o) for o in state.owed], "moves": [m.model_dump(mode="json") for m in state.moves]}


def cmd_list(args: Sequence[str], runner: Any, now: datetime) -> Shown:
    if args:
        raise RecollectError(f"list takes nothing after it.\n{USAGE}")
    r = load(runner, now)
    by: dict[str, list[ThreadState]] = {k: [] for k in ("open", "resting", "settled", "not_kept")}
    for s in sorted(r.states.values(), key=lambda s: (not s.in_doubt, -s.last_touched.timestamp(), str(s.thread_id))):
        by[s.standing].append(s)
    lines = [f"{len(by['open'])} open, {len(by['resting'])} resting (3 days with nothing new), {len(by['settled'])} settled, {len(by['not_kept'])} let go."]
    if not r.moves:
        lines = ["no thread has been kept yet: the tables are there, and they are empty."]
    for head, group, room in (("open", by["open"], 2 * SHOWN), ("resting", by["resting"], SHOWN), ("settled, newest first", by["settled"], 5)):
        lines += [f"{head}:"] if group else []
        lines += [_thread_line(r, s) for s in group[:room]]
        lines += [f"  and {len(group) - room} more, in the file"] if len(group) > room else []
    lines += ["one of them: recollect open <id>. The words behind it: recollect messages <id>."] if r.states else []
    return Shown(lines, {k: [_plain(r, s) for s in group] for k, group in by.items()})


def _move_block(r: Records, m: ThreadMoveV1) -> str:
    who = {"juniper": "Juniper", "orion": "you"}.get(str(m.side), "")
    about = [f"owed by {'you' if m.owed_by == 'orion' else 'Juniper' if m.owed_by == 'juniper' else 'somebody else'}"] if m.owed_by else []
    about += [f"about {r.short(m.responds_to)}"] if m.responds_to else []
    about += [f"and {r.short(m.other_move)}"] if m.other_move else []
    about += [f"with {r.short(m.other_thread)}"] if m.other_thread else []
    about += ["closes it"] if m.closes else []
    about += ["your fix"] if m.fix_id else []
    words = f'"{clip_words(m.quote, QUOTE_CHARS)}"' if m.quote else f"because: {clip_words(m.because, QUOTE_CHARS)}" if m.because else ""
    if str(m.source_ref or "").startswith(TELLING_REF):
        words = words.replace("because: ", "", 1) if m.kind == "changed" else ABOUT_A_TELLING
    where = f"message {m.turn_id}" if m.turn_id else f"record {m.source_ref}" if m.source_ref else "no message"
    return f"- [{r.short(m.move_id)}] {stamp(m.said_at)} {m.kind.replace('_', '-')}{' ' + who if who else ''}{' (' + ', '.join(about) + ')' if about else ''}: {words}\n    {where}"


ABOUT_A_TELLING = "what is different in the new telling"


@dataclass
class Tellings:
    """Every telling of one thread, the oldest first, and whether the newest one still holds."""

    all: list[ThreadTellingV1]
    holds: bool

    @property
    def newest(self) -> Optional[ThreadTellingV1]:
        return self.all[-1] if self.all else None

    def as_rows(self) -> list[dict[str, Any]]:
        now = "now" if self.holds else "revised"      # revised: Orion put something right since, so it is not used any more
        return [{"stands": now if t is self.newest else "older", **t.model_dump(mode="json")} for t in self.all]


def tellings(runner: Any, r: Records, thread_id: UUID) -> Tellings:
    by: dict[UUID, list[ThreadTellingV1]] = {}
    for t in (from_row(ThreadTellingV1, x) for x in _rows(runner, SELECT_TELLINGS_SQL)):
        by.setdefault(t.thread_id, []).append(t)
    state = r.state(thread_id)
    if state is None:
        return Tellings(by.get(thread_id, []), False)
    return Tellings(tellings_of(state, by), current(state, by, r.moves, cuts=r.cuts, by_id=r.by_id).telling is not None)


def _telling_lines(r: Records, s: ThreadState, told: Tellings) -> list[str]:
    t = told.newest
    if t is None:
        return []
    which = f"telling {t.version}, {stamp(t.created_at)}"
    if not told.holds:
        return [f"your last telling ({which}) is revised: you put something right since, so it is not used any more. It is told again at night. The old words are in the file."]
    lines = [f"as you last told it ({which}): {t.gist}"] + [f"  {x.text}{' (your own reading)' if x.basis == 'orion_reading' else ''}" for x in t.story]
    changed = what_changed(s)
    if changed.not_written:
        before = told.all[-2] if len(told.all) > 1 else None
        if before and not says_a_cut_cause(before, s, r.cuts, r.by_id):
            lines.append(f"before that you told it ({stamp(before.created_at)}): {before.gist}")
        lines.append(f'what changed: not written yet. It is yours to say: recollect fix {r.short(s.thread_id)} changed --because "<what is different>"')
    elif changed.text:
        lines.append(f"what changed, in your words ({stamp(changed.at)}): {changed.text}")
    return lines + ([f"{_count(len(told.all) - 1, 'older telling')} in the file, the oldest first."] if len(told.all) > 1 else [])


def _one(args: Sequence[str], what: str) -> str:
    if len(args) != 1:
        raise RecollectError(f"{what} takes one thread id.\n{USAGE}")
    return args[0]


def cmd_open(args: Sequence[str], runner: Any, now: datetime) -> Shown:
    word = _one(args, "open")
    r = load(runner, now)
    thread_id = r.thread(word)
    s = r.state(thread_id)
    ids = {thread_id} | (family(s) if s else set())
    told = tellings(runner, r, thread_id)
    here = {m.move_id for m in s.moves} if s else set()
    # Your own cuts, and what they took out. A cut is what you name to take a fix back.
    fixes = [m for m in r.moves if m.kind == "cut" and m.move_id in r.counts and ids & {m.thread_id, m.other_thread}]
    gone = [m for m in r.moves if m.move_id not in r.counts and m.thread_id in ids]
    if s is None:
        lines = [f"{r.name(thread_id)}: nothing counts under it any more."]
    else:
        lines = [f"{r.name(s.thread_id)}: {s.standing.replace('_', ' ')}{', IN DOUBT' if s.in_doubt else ''}. Opened {stamp(s.opened_at)}, last {stamp(s.last_touched)}.",
                 f"came back {_count(s.came_back, 'time')}, doubted {_count(s.doubted, 'time')}, you stood by it {_count(s.stood, 'time')}."]
        lines += [f"{r.short(thread_id)} was joined into {r.short(s.thread_id)}: this is both."] if thread_id != s.thread_id else []
        lines += [f"owed by {'you' if o.by == 'orion' else 'Juniper' if o.by == 'juniper' else 'somebody else'}: "
                  + ("telling Juniper that you stand by it" if o.kind == "stands" else f'"{clip_words(o.quote, QUOTE_CHARS)}"' if o.quote
                     else ABOUT_A_TELLING if o.about_a_telling else o.kind)
                  + f" [{r.short(o.move_id)}]" for o in s.owed]
        lines += [f"in doubt: {r.short(d)}" + (f", about {r.short(about)}" if about else "") + ". Any fix answers it, and so does stands." for d, about in s.doubts]
        lines += _telling_lines(r, s, told)
    moves = [(m, _move_block(r, m)) for m in (s.moves[-SHOWN:] if s else ())]      # the newest: that is where a wrong one is found
    cuts = [(m, _move_block(r, m)) for m in fixes[-CUTS_SHOWN:]]
    more = len(s.moves) - len(moves) if s else 0
    lines += [f"moves{f' (the {more} before these are in the file)' if more else ''}:"] * bool(moves) + [b for _, b in moves]
    lines += [f"cuts{f' (the {len(fixes) - len(cuts)} before these are in the file)' if len(fixes) > len(cuts) else ''}:"] * bool(cuts) + [b for _, b in cuts]
    lines += [f"{_count(len(gone), 'move')} no longer counted: {', '.join(r.short(m.move_id) for m in gone[:SHOWN])}{' ...' if len(gone) > SHOWN else ''}"] if gone else []
    full = {"thread": _plain(r, s) if s else {"thread_id": thread_id}, "cuts": [m.model_dump(mode="json") for m in fixes], "not_counted": [m.model_dump(mode="json") for m in gone],
            "tellings": told.as_rows()}
    return Shown("\n".join(lines).split("\n"), full, [(m.turn_id, b) for m, b in moves + cuts if m.turn_id and m.quote and m.move_id in here])


def _half(name: str, text: str, room: int) -> str:
    """As it was written: a quote for place is copied from here, and has to be the same to the letter."""
    if not text.strip():
        return f"  {name}: (nothing)"
    cut = text if len(text) <= room else text[:room] + f" (cut here; {len(text) - room} more characters in the file)"
    return f"  {name}: {cut}"


def cmd_messages(args: Sequence[str], runner: Any, now: datetime) -> Shown:
    if len(args) not in (1, 2):
        raise RecollectError(f"messages takes a thread, and one message id if you want only that one.\n{USAGE}")
    r = load(runner, now)
    thread_id = r.thread(args[0])
    ids = list(dict.fromkeys(m.turn_id for m in r.standing(thread_id).moves if m.turn_id and m.kind in TALK_KINDS))
    if one := args[1].strip().strip("[]") if len(args) == 2 else "":
        if one not in ids:
            raise RecollectError(f"message {clip_words(one, 130)} is not one of the {len(ids)} behind {r.name(thread_id)}.")
        ids = [one]
    room = ONE_MESSAGE_CHARS if one else MESSAGE_CHARS
    found = read_messages(runner, ids)
    blocks = [(t.turn_id, "\n".join([f"[{t.turn_id}] {stamp(t.said_at)}", _half("Juniper", t.juniper, room), _half("you", t.orion, room)])) for t in (found[i] for i in ids if i in found)]
    missing = [i for i in ids if i not in found]
    lines = [f"{r.name(thread_id)}: {_count(len(blocks), 'message')}, oldest first."] + [b for _, b in blocks]
    lines += [f"could not find {_count(len(missing), 'message')} that this thread names: {', '.join(missing[:5])}"] if missing else []
    full = {"thread_id": thread_id, "messages": [{"message_id": i, "said_at": found[i].said_at, "juniper": found[i].juniper, "orion": found[i].orion} for i in ids if i in found],
            "not_found": missing}
    return Shown("\n".join(lines).split("\n"), full, blocks)


# --- fix: the words of the command -------------------------------------------------------------

TAKES_A_VALUE = ("--because", "--message", "--to", "--answers", "--half", "--quote", "--kind", "--owed-by")
FLAGS = (*TAKES_A_VALUE, "--closes")


@dataclass
class Command:
    """One ``recollect fix``, and all it needs to become rows."""

    target: str
    verb: str
    words: list[str]
    flags: dict[str, Any]
    records: Records
    runner: Any
    turn: str
    now: datetime
    evidence: Any = None        # the message named with --message
    fix_id: UUID = field(default_factory=uuid4)
    read_turns: Optional[list[str]] = None

    def thread(self) -> UUID:
        if self.target in PLACES:
            raise RecollectError(f"{self.verb} is about a thread that is there: recollect fix <thread> {self.verb} ...")
        return self.records.thread(self.target)

    def no_words(self) -> None:
        if self.words:
            raise RecollectError(f"{self.verb} takes nothing more than its flags, got {clip_words(' '.join(self.words), 80)!r}. Put a reason or a quote in quotes.")

    def move(self, kind: str, thread_id: Optional[UUID], **values: Any) -> ThreadMoveV1:
        """One row of this fix. It rests on the message of --message, and is said now, unless ``values`` says otherwise."""
        row = {"turn_id": self.evidence.turn_id if self.evidence else None, "side": None, "quote": None, "said_at": self.now, **values}
        row.setdefault("prompted_by", latest_doubt(self.records.moves, thread_id, row.get("responds_to")) if thread_id in self.records.threads else None)
        ids = {k: row.get(k) for k in ("responds_to", "other_move", "other_thread")}
        return ThreadMoveV1(move_id=move_id_for(row["turn_id"], row["side"], kind, row["quote"], thread_id, fix_id=self.fix_id, **ids), thread_id=thread_id, kind=kind,
                            made_by="orion", made_in_turn=self.turn, fix_id=self.fix_id, because=self.flags["--because"], read_turns=self.read_turns, created_at=self.now, **row)

    def new_thread(self, words: str, turn_id: str) -> ChatThreadV1:
        """Named by its first words, as the keeper does. A later telling may name it better."""
        first = words.split()
        return ChatThreadV1(thread_id=uuid4(), title=clip_words(" ".join(first[:TITLE_WORDS]), 80) + (" ..." if len(first) > TITLE_WORDS else ""), opened_turn=turn_id, created_at=self.now)

    def answered(self, word: str, thread_id: Optional[UUID], said_at: datetime, turn_id: Optional[str], side: Optional[str]) -> ThreadMoveV1:
        """The question that --answers names. It has to be asked in the thread the words go to, and before them."""
        if thread_id is None or thread_id not in self.records.threads:
            raise RecollectError("a new thread holds no question yet, so --answers has nothing to name there.")
        q = self.records.of_thread(thread_id, word)
        if q.kind == "stands":      # they told her. It is timed after the words when both were in one turn
            if side != "orion":
                raise RecollectError(f"{self.records.short(q.move_id)} is yours to tell Juniper, so only your own words answer it.")
            if q.said_at > said_at and q.made_in_turn != turn_id:
                raise RecollectError(f"you stood by it after those words were said, so they do not tell her that: {self.records.short(q.move_id)}.")
            return q
        if q.kind not in ("asks", "proposes"):
            raise RecollectError(f"--answers names a question, a proposal or your own stands, and {self.records.short(q.move_id)} is {q.kind}.")
        if q.said_at > said_at:
            raise RecollectError(f"{self.records.short(q.move_id)} was asked after those words were said, so they do not answer it.")
        return q


Made = tuple[list[ThreadMoveV1], Optional[ChatThreadV1], str]


def _cut(c: Command) -> Made:
    r, thread_id = c.records, c.thread()
    if len(c.words) != 1:
        raise RecollectError("cut takes one move: recollect fix <thread> cut <move> --to <thread>|new|none|unsure. For several at once: split.")
    named, to, answers = r.move(c.words[0]), c.flags.get("--to"), c.flags.get("--answers")
    if named.fix_id is not None:
        return _take_back(c, thread_id, named)
    m = r.of_thread(thread_id, c.words[0])
    short = r.short(m.move_id)
    if m.kind not in TALK_KINDS:       # a join the night made, say. There are no words to put anywhere
        if to or answers:
            raise RecollectError(f"{short} is a {m.kind}, not something said, so --to and --answers do not fit. Cut it with neither.")
        return [c.move("cut", thread_id, responds_to=m.move_id, right_place="unsure")], None, f"cut the {m.kind} {short}"
    if to is None:
        raise RecollectError(f"say where {short} does belong: --to <thread>, new, none or unsure. unsure is a fair answer.")
    if to in ("none", "unsure"):
        if answers:
            raise RecollectError(f"--answers says what the words answer in the thread they go to, and --to {to} names none.")
        return [c.move("cut", thread_id, responds_to=m.move_id, right_place=to)], None, f"cut {short} from {r.name(thread_id)}" + (
            ". You said it belongs to no thread" if to == "none" else ". You left open where it belongs")
    if not (m.turn_id and m.side and m.quote):
        raise RecollectError(f"{short} has no words of its own to place elsewhere (it comes from {m.source_ref}). --to none or unsure can cut it.")
    fresh = c.new_thread(m.quote, m.turn_id) if to == "new" else None
    there = fresh.thread_id if fresh else r.thread(to)
    if fresh is None and r.standing(thread_id) is r.state(there):
        raise RecollectError(f"{r.name(there)} is the thread it is in now.")
    kind, link = m.kind, None
    if answers:
        if m.kind not in ("opens", "adds", "answers", "decides"):
            raise RecollectError(f"{short} is {m.kind}, so it answers nothing. Leave --answers out.")
        q = c.answered(answers, there, m.said_at, m.turn_id, m.side)
        kind, link = "decides" if q.kind == "proposes" else "answers", q.move_id
    elif m.kind in ("answers", "opens", "adds"):       # what it answered was in the thread it did not belong to
        kind = "opens" if fresh else "adds"
    copy = c.move(kind, there, turn_id=m.turn_id, side=m.side, quote=m.quote, said_at=m.said_at, owed_by=m.owed_by, closes=m.closes, responds_to=link, prompted_by=None)
    cut = c.move("cut", thread_id, responds_to=m.move_id, right_place="new" if fresh else "thread", other_thread=there)
    return [cut, copy], fresh, f"cut {short} from {r.name(thread_id)} and put it in " + (f"a new thread [{str(there)[:8]}] {fresh.title}" if fresh else r.name(there))


def _take_back(c: Command, thread_id: UUID, named: ThreadMoveV1) -> Made:
    """Cutting any row of a fix takes back every row of it, so one cut is enough."""
    r, short = c.records, c.records.short(named.move_id)
    if c.flags.get("--to") or c.flags.get("--answers"):
        raise RecollectError(f"{short} is part of a fix you made. Cutting it takes that whole fix back, and what it changed is as it was, so --to and --answers do not fit.")
    if named.move_id not in r.counts:
        raise RecollectError(f"the fix that {short} is part of was already taken back.")
    rows = [m for m in r.moves if m.fix_id == named.fix_id]
    touched = {t for m in rows for t in (m.thread_id, m.other_thread) if t}
    if not touched:
        raise RecollectError(f"{short} says that a part belongs to no thread. It changes none, so there is nothing to take back: if the part does belong somewhere, place it there.")
    here = r.state(thread_id)
    if not ({thread_id} | ({here.thread_id, *here.joined} if here else set())) & (touched | {s.thread_id for t in touched if (s := r.state(t))}):
        raise RecollectError(f"the fix that {short} is part of is not about {r.name(thread_id)}.")
    return [c.move("cut", thread_id, responds_to=named.move_id, right_place="unsure")], None, f"took back the fix that {short} is part of ({_count(len(rows), 'row')})"


def _place(c: Command) -> Made:
    c.no_words()
    r, half, quote, kind = c.records, c.flags.get("--half"), c.flags.get("--quote"), c.flags.get("--kind")
    if not (half and quote and kind):
        raise RecollectError('place needs --half juniper|orion, --quote "<exact words>" and --kind <kind>.')
    if half not in HALVES:
        raise RecollectError(f"--half is juniper or orion, got {clip_words(half, 40)!r}.")
    if kind not in TALK_KINDS:
        raise RecollectError(f"--kind is one of {', '.join(TALK_KINDS)}, got {clip_words(kind, 40)!r}.")
    if c.target in ("none", "unsure"):
        raise RecollectError("place needs a thread, or new. For a part that belongs to none: recollect fix none stands --message <id> --half <half>.")
    if quote not in getattr(c.evidence, half):
        raise RecollectError(f"those words are not in {'Juniper' if half == 'juniper' else 'your'}{chr(39) + 's' if half == 'juniper' else ''} half of message {c.evidence.turn_id}, character for character. "
                             "Copy them from recollect messages, or from its file.")
    owed_by, answers, closes = c.flags.get("--owed-by"), c.flags.get("--answers"), c.flags.get("--closes")
    if (kind in ("asks", "proposes")) != bool(owed_by):
        raise RecollectError(f"{kind} needs --owed-by juniper|orion|other: who owes the reply." if not owed_by else f"--owed-by is for asks and proposes, not {kind}.")
    if owed_by and owed_by not in (*HALVES, "other"):
        raise RecollectError(f"--owed-by is juniper, orion or other, got {clip_words(owed_by, 40)!r}.")
    if closes and kind != "happens":
        raise RecollectError(f"--closes is for happens (a result that ends the matter), not {kind}.")
    if answers and kind not in ("answers", "decides") or kind == "answers" and not answers:
        raise RecollectError("answers needs --answers <move>: the question it pays." if not answers else f"--answers is for answers and decides, not {kind}.")
    fresh = c.new_thread(quote, c.evidence.turn_id) if c.target == "new" else None
    there = fresh.thread_id if fresh else c.thread()
    state = None if fresh else r.state(there)
    if state and any((m.turn_id, m.side, m.quote, m.kind) == (c.evidence.turn_id, half, quote, kind) for m in state.moves):
        raise RecollectError(f"that is already in {r.name(there)}, with the same words and kind.")
    q = c.answered(answers, there, c.evidence.said_at, c.evidence.turn_id, half) if answers else None
    m = c.move(kind, there, side=half, quote=quote, said_at=c.evidence.said_at, owed_by=owed_by, closes=bool(closes) if kind == "happens" else None, responds_to=q.move_id if q else None)
    return [m], fresh, "placed it in " + (f"a new thread [{str(there)[:8]}] {fresh.title}" if fresh else r.name(there))


def _stands(c: Command) -> Made:
    r, half = c.records, c.flags.get("--half")
    if c.target == "none":
        c.no_words()
        if half not in HALVES:
            raise RecollectError("say which half belongs to no thread: --half juniper or --half orion.")
        if not getattr(c.evidence, half).strip():
            raise RecollectError(f"that half of message {c.evidence.turn_id} is empty.")
        if any(m.thread_id is None and m.turn_id == c.evidence.turn_id and m.side == half and m.move_id in r.counts for m in r.moves):
            raise RecollectError("you already said that this half belongs to no thread.")
        return [c.move("stands", None, side=half, right_place="none")], None, f"kept: that half of message {c.evidence.turn_id} belongs to no thread"
    if half:
        raise RecollectError("--half is for: recollect fix none stands --message <id> --half <half>.")
    thread_id = c.thread()
    if len(c.words) > 1:
        raise RecollectError("stands takes one move, or none for the whole thread.")
    state = r.standing(thread_id)
    m = r.of_thread(thread_id, c.words[0]) if c.words else None
    if any(x.kind == "stands" and x.made_in_turn == c.turn and x.responds_to == (m.move_id if m else None) for x in state.moves):
        raise RecollectError("you already stood by that in this turn.")
    told = " Juniper doubted it, so you now owe her that you stand by it." if m is None and any(r.by_id[d].side == "juniper" for d, about in state.doubts if about is None) else ""
    return [c.move("stands", thread_id, responds_to=m.move_id if m else None)], None, f"you stand by {'move ' + r.short(m.move_id) + ' in ' if m else ''}{r.name(thread_id)}.{told}"


def _join(c: Command) -> Made:
    r, thread_id = c.records, c.thread()
    if len(c.words) != 1:
        raise RecollectError("join takes one other thread: recollect fix <thread> join <thread>.")
    other = r.thread(c.words[0])
    if r.standing(thread_id) is r.standing(other):
        raise RecollectError(f"{r.short(thread_id)} and {r.short(other)} are one thread already.")
    return [c.move("join", thread_id, other_thread=other)], None, f"joined {r.name(thread_id)} and {r.name(other)}"


def _split(c: Command) -> Made:
    r, thread_id = c.records, c.thread()
    if not c.words:
        raise RecollectError("split takes the moves that are a thread of their own: recollect fix <thread> split <move> <move> ...")
    moves = list({m.move_id: m for m in (r.of_thread(thread_id, w) for w in c.words)}.values())
    if bad := [m for m in moves if m.kind not in TALK_KINDS or not (m.quote and m.turn_id)]:
        raise RecollectError(f"{r.short(bad[0].move_id)} is a {bad[0].kind} with no words of its own. split takes things that were said.")
    if len(moves) == sum(m.kind in TALK_KINDS for m in r.standing(thread_id).moves):
        raise RecollectError("that is every move it has, so nothing would be left to split from.")
    first = min(moves, key=lambda m: (m.said_at, m.seq or 0))
    fresh = c.new_thread(first.quote, first.turn_id)
    rows = [c.move("split", thread_id, responds_to=m.move_id, other_thread=fresh.thread_id, right_place="new") for m in moves]
    return rows, fresh, f"split {_count(len(moves), 'move')} off {r.name(thread_id)} into a new thread [{str(fresh.thread_id)[:8]}] {fresh.title}"


def _by_rule(c: Command, rule: Callable[..., ThreadFixV1], *args: Any, **more: Any) -> list[ThreadMoveV1]:
    """The three that are about a telling have their rules in orion/memory/threads/fixes.py."""
    try:
        return rule(c.records.moves, c.records.threads.values(), *args, c.flags["--because"], fix_id=c.fix_id, made_in_turn=c.turn, now=c.now, read_turns=c.read_turns, **more).moves
    except fixes.FixRefused as exc:
        raise RecollectError(f"{exc}. Nothing was sent.") from exc


def _cut_cause(c: Command) -> Made:
    r, thread_id = c.records, c.thread()
    if len(c.words) != 2:
        raise RecollectError("cut-cause takes the two moves that did not cause each other: recollect fix <thread> cut-cause <move> <move>.")
    one, other = (r.of_thread(thread_id, w) for w in c.words)
    rows = _by_rule(c, fixes.cut_cause, thread_id, one.move_id, other.move_id, turn_id=c.evidence.turn_id)
    return rows, None, f"cut the cause between {r.short(one.move_id)} and {r.short(other.move_id)} in [{r.short(thread_id)}]. The next night tells it again without that"      # no title: this one may say the cause


def _again(c: Command) -> Made:
    c.no_words()
    r, thread_id = c.records, c.thread()
    r.standing(thread_id)
    newest = tellings(c.runner, r, thread_id).newest
    return _by_rule(c, fixes.again, thread_id, told_at=newest.created_at if newest else None), None, f"the next night tells {r.name(thread_id)} again, from its messages"


def _changed(c: Command) -> Made:
    c.no_words()
    r, thread_id = c.records, c.thread()
    r.standing(thread_id)
    return _by_rule(c, fixes.changed, thread_id), None, f"what is different in the newest telling of {r.name(thread_id)}"


def _standing(kind: str, already: str, said: str) -> Callable[[Command], Made]:
    def verb(c: Command) -> Made:
        c.no_words()
        thread_id = c.thread()
        if c.records.standing(thread_id).standing == already:
            raise RecollectError(f"{c.records.name(thread_id)} is {already.replace('_', ' ')} already.")
        return [c.move(kind, thread_id)], None, f"{said} {c.records.name(thread_id)}"
    return verb


@dataclass(frozen=True)
class Verb:
    make: Callable[[Command], Made]
    takes: tuple[str, ...] = ()         # beside --because and --message
    needs_message: bool = True
    takes_message: bool = True


# A new verb is one function and one line here.
VERBS: Mapping[str, Verb] = {
    "cut": Verb(_cut, ("--to", "--answers")),
    "place": Verb(_place, ("--half", "--quote", "--kind", "--answers", "--owed-by", "--closes")),
    "stands": Verb(_stands, ("--half",)),
    "join": Verb(_join),
    "split": Verb(_split),
    "cut-cause": Verb(_cut_cause),
    "again": Verb(_again, needs_message=False, takes_message=False),
    "changed": Verb(_changed, needs_message=False, takes_message=False),
    "settle": Verb(_standing("settle", "settled", "settled"), needs_message=False),
    "reopen": Verb(_standing("reopen", "open", "opened again"), needs_message=False),
    "let-go": Verb(_standing("let_go", "not_kept", "let go of")),
}


def parse_fix(args: Sequence[str]) -> tuple[str, str, list[str], dict[str, Any]]:
    """(target, verb, other words, flags). Flags may stand anywhere. A reason or quote is one argument, so a flag named inside it is only words."""
    words: list[str] = []
    flags: dict[str, Any] = {}
    rest = list(args)
    while rest:
        a = rest.pop(0)
        if a not in FLAGS:
            if a.startswith("--"):
                raise RecollectError(f"no flag {clip_words(a, 40)}.\n{USAGE}")
            words.append(a)
            continue
        if a in flags:
            raise RecollectError(f"{a} was given twice.")
        if a == "--closes":
            flags[a] = True
            continue
        if not rest or rest[0] in FLAGS or not rest[0].strip():
            raise RecollectError(f"{a} needs a value after it.")
        flags[a] = rest.pop(0)
    if len(words) < 2:
        raise RecollectError(f"fix takes a thread and what to do.\n{USAGE}")
    target, verb, more = words[0], words[1], words[2:]
    if verb not in VERBS:
        raise RecollectError(f"no fix called {clip_words(verb, 40)!r}: {', '.join(VERBS)}.")
    if extra := [f for f in flags if f not in ("--because", *(("--message",) if VERBS[verb].takes_message else ()), *VERBS[verb].takes)]:
        raise RecollectError(f"{verb} does not take {', '.join(extra)}.\n{USAGE}")
    if "--because" not in flags:
        raise RecollectError(f'say why, in your words: --because "<why>".')
    if VERBS[verb].needs_message and "--message" not in flags:
        raise RecollectError(f"{verb} needs --message <id>: the saved message you go by. recollect messages <thread> prints them.")
    return target, verb, more, flags


# --- fix: sending it ---------------------------------------------------------------------------

def _my_turn(environ: Optional[dict[str, str]] = None) -> str:
    turn = (turn_id(environ) or "").strip()
    if not turn:       # a coding session, or a script: not Orion
        raise RecollectError(f"a fix is Orion's own, so it is made only inside one of Orion's turns ({TURN_ENV} is unset). Nothing was sent.")
    if not CORR_RE.fullmatch(turn):
        raise RecollectError(f"the turn id {clip_words(turn, 60)!r} is not one this command can trace. Nothing was sent.")
    return turn


def _publish(fix: ThreadFixV1) -> None:
    from orion.dig.wants import _publish_bus

    if not os.environ.get("ORION_BUS_URL"):
        raise RecollectError("ORION_BUS_URL is unset")
    _publish_bus(fix, CHANNEL, KIND)


def _seen(runner: Any, fix: ThreadFixV1) -> int:
    """How many rows of the fix are in the tables. The new thread is one of them."""
    moves = {r["move_id"] for r in _rows(runner, f"SELECT move_id FROM chat_thread_move WHERE fix_id = '{fix.fix_id}'")}
    seen = len(moves & {str(m.move_id) for m in fix.moves})
    if fix.new_thread is not None:
        seen += len(_rows(runner, f"SELECT thread_id FROM chat_thread WHERE thread_id = '{fix.new_thread.thread_id}'"))
    return seen


def _send(fix: ThreadFixV1, runner: Any, publish: Optional[Callable[[ThreadFixV1], None]], sleep: Callable[[float], None]) -> None:
    """Returns when every row was read back. Anything else raises."""
    not_sent = ""
    try:
        (publish or _publish)(fix)
    except Exception as exc:  # noqa: BLE001 - a bus error must reach Orion as words
        not_sent = " ".join(str(exc).split())[:200] or type(exc).__name__      # a timeout can hit after the bus took it, so look all the same
    whole, seen, unread, waited = len(fix.moves) + (fix.new_thread is not None), 0, "", 0.0
    for at in CONFIRM_AT_SEC:
        sleep(at - waited)
        waited = at
        try:
            seen, unread = _seen(runner, fix), ""
        except Exception as exc:  # noqa: BLE001 - it is sent: a failed look is not "not saved"
            unread = " ".join(str(exc).split())[:200] or type(exc).__name__
        if seen == whole:
            return
    look = f"Look with recollect open before you send it again (fix {fix.fix_id})."
    if not_sent and unread:
        raise RecollectError(f"I could not confirm it: the bus gave an error ({not_sent}), and the look failed too ({unread}). {look}")
    if not_sent and not seen:
        raise RecollectError(f"not saved: the bus did not take it ({not_sent}), and it is not in the tables. {look}")
    if unread:
        raise RecollectError(f"sent, but I could not confirm it: the look failed ({unread}). {look}")
    raise RecollectError(f"sent, but I could not confirm it: {seen} of {_count(whole, 'row')} seen after {waited:g} s. {look}")


def cmd_fix(args: Sequence[str], runner: Any, now: datetime, *, publish: Optional[Callable[[ThreadFixV1], None]] = None,
            sleep: Callable[[float], None] = time.sleep) -> Shown:
    target, verb, words, flags = parse_fix(args)
    turn = _my_turn()
    r = load(runner, now)
    c = Command(target, verb, words, flags, r, runner, turn, now, read_turns=read_shown(turn))
    if "--message" in flags:
        c.evidence = the_message(runner, flags["--message"], turn)
    moves, fresh, did = VERBS[verb].make(c)
    fix = ThreadFixV1(fix_id=c.fix_id, new_thread=fresh, moves=moves)
    _send(fix, runner, publish, sleep)
    about = moves[0].thread_id
    lines = [f"saved: {did}", f"because: {flags['--because']}"]
    if about is not None:
        lines.append(f"it counts from now on. To take it back: recollect fix {str(about)[:8]} cut {str(moves[0].move_id)[:8]} --message <id> --because \"<why>\"")
    return Shown(lines, fix.model_dump(mode="json"))


READS: Mapping[str, Callable[[Sequence[str], Any, datetime], Shown]] = {"list": cmd_list, "open": cmd_open, "messages": cmd_messages}


def run(args: Sequence[str], runner: Any, *, now: Optional[datetime] = None, **send: Any) -> tuple[str, Shown]:
    """(name for the result file, what to print). The caller prints it, and then says with ``printed`` what was left after its cut."""
    now = now or datetime.now(timezone.utc)
    verb, rest = (args[0], list(args[1:])) if args else ("list", [])
    if verb == "help":
        return "recollect-help", Shown(USAGE.splitlines(), {"usage": USAGE})
    if verb == "fix":
        return "recollect-fix", cmd_fix(rest, runner, now, **send)
    if verb not in READS:
        raise RecollectError(f"no such thing: {clip_words(verb, 40)!r}.\n{USAGE}")
    return f"recollect-{verb}", READS[verb](rest, runner, now)


def printed(shown: Shown, text: str) -> None:
    """After a read in one of Orion's turns: which messages it showed. Outside a turn there is nothing to keep."""
    if turn := (turn_id() or "").strip():
        note_shown(turn, shown.ids_in(text))
