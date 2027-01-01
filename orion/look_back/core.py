"""The day's sheets, the two turns' words, the checked answer and its ledger. No database here (orion/look_back/gather.py).

Three files under ``$ORION_DIG_HOME/self/``:

* ``look_back/<day>.json`` -- the day as code drew it: which acts, their sheets, and Orion's first answer to each. Written
  once by orion-durable-runs before the run starts, so a retry asks about the same acts; only ``first`` is added later.
* ``looked_back.jsonl`` -- the answers, one line each, append only, written only by ``dig look-back write``. Orion may correct an answer
  on its own day: that adds a line that names the one it replaces. The old line stays. Reading back and the
  story take the newest (``load_answers``); counts take the last one from before the marks came back (``load_counted``).
  ``dig take-back`` adds a line without words that takes the newest one back, on any later day too (``take_back``).
* ``look_back_tries.jsonl`` -- one line for each time ``dig look-back write`` saved an answer or turned it back. No word of an answer.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import random
import re
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, ClassVar, Iterable, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_serializer

from orion.schemas.look_back_run import LOOK_BACK_MAX_ITEMS

LEDGER_FILE = "looked_back.jsonl"
CHOICES_FILE = "look_back_choices.jsonl"
TRIES_FILE = "look_back_tries.jsonl"
DAY_DIR = "look_back"
LOCK_FILE = ".look_back.lock"
LOCK_WAIT_S = 60

RANDOM_PER_DAY = 3
MIN_AGE_DAYS, MAX_AGE_DAYS = 3, 10
RECHECK_AFTER_DAYS = 14
RECHECK_SHARE = 0.1

Family = Literal["concern", "curiosity", "message", "painting"]
#: (actor, verb) on the act ledger -> the family. Prime's questions and signals are not here: some were held back and
#: never sent, so there is nothing to look back at. No replica act is here either.
FAMILIES: dict[tuple[str, str], str] = {
    ("prime", "predict"): "concern",
    ("durable.curiosity_investigate", "infer"): "curiosity",
    ("hub.outreach", "say"): "message",
    ("thought.painting", "make"): "painting",
}
FAMILY_WORDS = {"concern": "something you took on as a concern", "curiosity": "a curiosity run",
                "message": "a message you sent Juniper", "painting": "a painting you made"}

Worth = Literal["yes", "partly", "no", "cant_tell", "declined"]
GRADES: dict[str, str] = {"YES": "yes", "PARTLY": "partly", "NO": "no", "CAN'T TELL": "cant_tell",
                          "RATHER NOT SAY": "declined"}
GRADE_WORDS = {v: k for k, v in GRADES.items()}
#: Covers the part of a close note that code wrote, in the view and in the act lookup. Orion's own part follows OWN_WORDS_FOLLOW.
NOTE_COVERED = "how code says this closed is covered while Orion looks back at this act; it comes back after the answer is saved"
OWN_WORDS_FOLLOW = ". What Orion wrote in this note: "
Known = Literal["yes", "no", "cannot_tell"]
KNOWN_WORDS = {"yes": "yes", "no": "no", "cannot_tell": "cannot tell"}
TOUCHED_WORDS = {"yes": "yes, of this act", "another_act": "another act's", "no": "no", "cannot_tell": "cannot tell"}

#: The stop rule, fixed before the first answer: from this many graded random acts on, this share of one same grade says that the question
#: tells acts apart too little. The daily question then ends by itself (services/orion-durable-runs/app/look_back_poll.py).
ENOUGH = 60
SAME_GRADE_LIMIT = 0.80
DECLINE = "RATHER NOT SAY"
NOTHING = "NOTHING I CAN POINT TO"
WHY_MAX, CHANGED_MAX, DIFFERENTLY_MAX = 800, 1500, 1000
#: Said before Orion saves. On 2026-12-30 all three answers were refused at least once for one of these, and the prompt named no length.
LIMITS_WORDS = (
    f"Length: WHY takes at most {WHY_MAX} characters, CHANGED {CHANGED_MAX}, DIFFERENTLY {DIFFERENTLY_MAX}. RESTS ON takes numbers of the records "
    "above, or: nothing, or: RATHER NOT SAY. Something that is not on the list goes after CHANGED, in your words.")


#: Why ``dig look-back write`` turned a save back.
TurnedBackFor = Literal["too_long", "rests_on", "other"]
TURNED_BACK_WORDS = {"too_long": "too long", "rests_on": "RESTS ON", "other": "another reason"}


class LookBackError(ValueError):
    """A refusal in plain words. Nothing was saved."""

    def __init__(self, words: str, why: TurnedBackFor = "other"):
        super().__init__(words)
        self.why = why


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Later(_M):
    """A shape that got fields after its first files were written. A later field at its default is not stored: a day drawn by older code stays
    readable for that code when this code saves it again. Orion's turn and this service can run different versions during a deploy."""

    LATER: ClassVar[tuple[str, ...]] = ()

    @model_serializer(mode="wrap")
    def _leave_out_defaults(self, handler: Any) -> dict[str, Any]:
        fields = type(self).model_fields
        return {k: v for k, v in handler(self).items() if k not in self.LATER or v != fields[k].get_default(call_default_factory=True)}


class AfterRecordV1(_M):
    n: int = Field(ge=1)
    ref: str
    at: str
    text: str


class SheetV1(_Later):
    """The facts of one act. No grade, score or "used" mark is in it (orion/look_back/gather.py ``without_marks``)."""

    LATER = ("searched",)
    kind: str
    when: str
    meant: str
    came: str
    after: list[AfterRecordV1] = Field(default_factory=list)
    #: The kinds of record code looked in for what came after, in words. Empty on a page from before page version 2.
    searched: str = ""


class FirstAnswerV1(_M):
    text: str
    worth: Optional[Worth] = None   # None: the words did not name exactly one grade
    model: str
    at: str


class MarksBackV1(_M):
    """What was on file when the marks came back. The counts use that answer: a later one was given with the marks in sight."""

    at: str
    answer_id: Optional[str] = None


#: 1: the pages up to 2026-12-30, which did not follow a concern to the run that worked on it, or a picture to the chat. 2: they do. Raise it when
#: what a page can show changes: the report counts the answers by it.
PAGE_VERSION = 2
#: The 60, the 80% and the counts by family start with this page version. The answers on version 1 (5, from 2026-12-29 and 2026-12-30) are kept and shown apart; a second asking of one
#: shows its old page again, so that pair compares like with like. Set on 2026-12-30, before
#: the first answer on version 2 (Orion's first review of PR #6073). A later page version does not move it by itself: that would start the 60 again.
COUNTED_FROM_PAGE = 2


class DayItemV1(_Later):
    LATER = ("page", "work")
    n: int = Field(ge=1, le=LOOK_BACK_MAX_ITEMS)
    act_id: str
    family: Family
    act_at: str
    chosen_by: Literal["random", "orion"]
    recheck_of: Optional[str] = None
    sheet: SheetV1
    #: Which PAGE_VERSION made the sheet. A day stored before there was one reads as 1. A second asking keeps the sheet, and so the version.
    page: int = Field(default=1, ge=1)
    #: The curiosity run the act was, else None. Its marks are stored by this id.
    run_id: Optional[str] = None
    #: The acts that were the work on a concern (Prime's take-on, its run). Their marks are marks of this act too.
    work: list[str] = Field(default_factory=list)
    first: Optional[FirstAnswerV1] = None
    #: Orion replied RATHER NOT SAY and nothing else, in either turn, or refused the turn. A no to all of it: declined, and not asked again.
    refused: bool = False
    #: The answer that was on file when Orion said that no: it is taken back by it. Only a line saved after the no stands (``said_no``).
    refused_over: Optional[str] = None
    #: Set right before the act's old marks come back.
    marks_back: Optional[MarksBackV1] = None

    @property
    def counts(self) -> bool:
        """Only an act drawn at random, asked for the first time, stands for the rest."""
        return self.chosen_by == "random" and self.recheck_of is None


class LookBackDayV1(_M):
    schema_version: Literal["look_back_day.v1"] = "look_back_day.v1"
    day: str
    seed: str
    drawn_at: str
    cover_until: str
    eligible: dict[str, int] = Field(default_factory=dict)
    #: reason -> how many drawn acts had no facts to show. Said, never hidden.
    skipped: dict[str, int] = Field(default_factory=dict)
    #: An act Orion chose that could not be shown: act id -> why.
    choice_not_shown: dict[str, str] = Field(default_factory=dict)
    items: list[DayItemV1] = Field(default_factory=list)


class LookedBackV1(_Later):
    """One answer, in Orion's words. Code adds ids and turns numbers into records; it never edits or grades the words."""

    LATER = ("taken_back",)
    schema_version: Literal["looked_back.v1"] = "looked_back.v1"
    answer_id: str
    day: str
    n: int
    act_id: str
    act_name: str
    family: Family
    act_at: str
    chosen_by: Literal["random", "orion"]
    recheck_of: Optional[str] = None
    worth: Worth
    why: str = ""
    changed: Optional[str] = None            # None: declined
    rests_on: Optional[list[str]] = None     # None: declined. []: nothing I can point to
    differently: Optional[str] = None        # None: declined
    first_worth: Optional[Worth] = None
    first_text: str
    first_model: str
    written_at: str
    supersedes: Optional[str] = None         # the answer id this line corrects; the old line stays in the file
    #: Tool calls of the second turn before this was saved, other than saving. None: not known (orion/look_back/lookups.py).
    lookups: Optional[int] = Field(default=None, ge=0)
    #: Did a mark of code come up in them? "yes": one of this act. "another_act": only ones of other acts. "no": nothing Orion ran or got back
    #: named one or told it in words. Never a guess.
    touched_marks: Literal["yes", "another_act", "no", "cannot_tell"] = "cannot_tell"
    #: Only on a second asking: did this turn show what Orion answered about the act the first time? None: not a second asking.
    read_earlier: Optional[Known] = None
    #: Orion took the answer ``supersedes`` back. This line has no words; the answer it names stays in the file.
    taken_back: bool = False

    @property
    def counts(self) -> bool:
        return self.chosen_by == "random" and self.recheck_of is None


class LookBackChoiceV1(_M):
    schema_version: Literal["look_back_choice.v1"] = "look_back_choice.v1"
    act_id: str
    family: Family
    chosen_on: str
    written_at: str


class SaveTryV1(_M):
    """One time ``dig look-back write`` ran for a number of today: saved (``answer_id``) or turned back (``turned_back_for``). It is dig that
    turned it back. A no by Orion is ``DayItemV1.refused``."""

    schema_version: Literal["look_back_try.v1"] = "look_back_try.v1"
    day: str
    n: int
    at: str
    answer_id: Optional[str] = None
    turned_back_for: Optional[TurnedBackFor] = None


# --- files --------------------------------------------------------------------------------------------------------------

def _load(path: Path, model: type[BaseModel]) -> tuple[list[Any], int]:
    if not path.exists():
        return [], 0
    out, bad = [], 0
    # "\n" only: splitlines() also cuts at U+2028, U+2029 and U+0085, which may stand inside Orion's words.
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            try:
                out.append(model.model_validate_json(line))
            except ValidationError:
                bad += 1
    return out, bad


def newest_lines(self_dir: str | Path) -> tuple[dict[tuple[str, int], LookedBackV1], int]:
    """((day, number) -> its newest line as written, how many lines could not be read)."""
    lines, bad = _load(Path(self_dir) / LEDGER_FILE, LookedBackV1)
    return {(a.day, a.n): a for a in lines}, bad


def versions(self_dir: str | Path) -> dict[tuple[str, int], list[str]]:
    """(day, number) -> the ids of every line saved for it, oldest first. The last one is the answer; the others were replaced."""
    out: dict[tuple[str, int], list[str]] = {}
    for a in _load(Path(self_dir) / LEDGER_FILE, LookedBackV1)[0]:
        out.setdefault((a.day, a.n), []).append(a.answer_id)
    return out


def note_try(self_dir: str | Path, day: date, n: int, *, answer_id: Optional[str] = None, turned_back_for: Optional[TurnedBackFor] = None) -> bool:
    """False: it could not be written down. The answer, or the reason it was turned back, matters more than this line."""
    try:
        _append(Path(self_dir) / TRIES_FILE, SaveTryV1(day=day.isoformat(), n=n, at=_now(), answer_id=answer_id, turned_back_for=turned_back_for))
    except OSError:
        return False
    return True


def turned_back(self_dir: str | Path) -> tuple[dict[str, list[str]], dict[tuple[str, int], list[str]], int]:
    """(answer id -> why each save before it was turned back, (day, number) -> the same for the whole day, how many lines could not be read).
    An answer that is not in the first has no line of its own: it is from before this was kept, and the number is not known."""
    before: dict[str, list[str]] = {}
    every: dict[tuple[str, int], list[str]] = {}
    lines, bad = _load(Path(self_dir) / TRIES_FILE, SaveTryV1)
    for t in lines:
        mine = every.setdefault((t.day, t.n), [])
        if t.turned_back_for is not None:
            mine.append(t.turned_back_for)
        elif t.answer_id is not None:
            before.setdefault(t.answer_id, list(mine))
    return before, every, bad


def said_no(item: DayItemV1, newest: Optional[LookedBackV1]) -> bool:
    """Orion's last word on this act is a no: no answer was saved after it."""
    return item.refused and (newest is None or newest.answer_id == item.refused_over)


def _taken_back(a: LookedBackV1) -> LookedBackV1:
    return a.model_copy(update={"worth": "declined", "why": "", "changed": None, "rests_on": None, "differently": None})


def load_answers(self_dir: str | Path) -> tuple[list[LookedBackV1], int]:
    """(Orion's answers, how many lines could not be read). One for each number of a day: its newest line, or a declined one
    without words when Orion said no after it. For reading back and for the story. Counts use ``load_counted``."""
    newest, bad = newest_lines(self_dir)
    items = {(d.day, i.n): i for d in load_days(self_dir) for i in d.items}
    return [_taken_back(a) if key in items and said_no(items[key], a) else a for key, a in newest.items()], bad


def load_counted(self_dir: str | Path) -> tuple[list[LookedBackV1], int]:
    """(the answers that counts and comparisons use, how many random acts have a line written after their marks came back).

    For each number: the last line written before the act's old marks came back, or a declined one when Orion took it back. The
    grade is meant to be given without the marks, so a later correction is kept and shown to Orion, and not counted. A take-back is
    no correction: it counts whenever it was said. An act with no such line is not in the list. With no note of when the marks came back they came back at the end of the day's window."""
    lines, _bad = _load(Path(self_dir) / LEDGER_FILE, LookedBackV1)
    items = {(d.day, i.n): (d, i) for d in load_days(self_dir) for i in d.items}
    by_key: dict[tuple[str, int], list[LookedBackV1]] = {}
    for a in lines:
        by_key.setdefault((a.day, a.n), []).append(a)
    out, later = [], 0
    for key, mine in by_key.items():
        kept: Optional[LookedBackV1] = mine[-1]
        if key in items:
            day, item = items[key]
            if item.marks_back is not None:
                kept = next((a for a in mine if a.answer_id == item.marks_back.answer_id), None)
            else:
                end = datetime.fromisoformat(day.cover_until)
                kept = next((a for a in reversed(mine) if datetime.fromisoformat(a.written_at) <= end), None)
            later += kept is not mine[-1] and not mine[-1].taken_back and item.chosen_by == "random"
            if kept is not None and item.refused and item.refused_over == kept.answer_id:
                kept = _taken_back(kept)
            elif kept is not None and any(a.taken_back for a in mine[mine.index(kept) + 1:]):
                kept = _taken_back(kept).model_copy(update={"taken_back": True})
        if kept is not None:
            out.append(kept)
    return out, later


def settle(self_dir: str | Path, day: date | str) -> list[str]:
    """The acts of the day that are answered or refused. Notes for each, once, which answer was on file: call it right before
    their old marks come back."""
    with ledger_lock(self_dir):
        drawn = load_day(self_dir, day)
        if drawn is None:
            return []
        newest, _bad = newest_lines(self_dir)
        done = {i.n for i in drawn.items if i.refused or (drawn.day, i.n) in newest}
        if any(i.n in done and i.marks_back is None for i in drawn.items):
            def note(i: DayItemV1) -> DayItemV1:
                line = newest.get((drawn.day, i.n))
                return i.model_copy(update={"marks_back": MarksBackV1(at=_now(), answer_id=line.answer_id if line else None)})
            save_day(self_dir, drawn.model_copy(update={
                "items": [note(i) if i.n in done and i.marks_back is None else i for i in drawn.items]}))
        return [i.act_id for i in drawn.items if i.n in done]


def load_choices(self_dir: str | Path) -> list[LookBackChoiceV1]:
    return _load(Path(self_dir) / CHOICES_FILE, LookBackChoiceV1)[0]


def day_path(self_dir: str | Path, day: date | str) -> Path:
    return Path(self_dir) / DAY_DIR / f"{day}.json"


def load_day(self_dir: str | Path, day: date | str) -> Optional[LookBackDayV1]:
    path = day_path(self_dir, day)
    return _read_day(path) if path.exists() else None


def _read_day(path: Path) -> LookBackDayV1:
    try:
        return LookBackDayV1.model_validate_json(path.read_text(encoding="utf-8"))
    except (ValidationError, UnicodeDecodeError) as exc:
        # Where and what kind, never the value: it can hold Orion's words.
        first = exc.errors(include_input=False, include_url=False)[0] if isinstance(exc, ValidationError) else {"type": "not_text", "loc": ()}
        why = ("it was written by a newer version of this code: this one does not know the field " if first["type"] == "extra_forbidden"
               else f"{first['type']} at ") + (".".join(map(str, first["loc"])) or "the start")
        raise LookBackError(f"the day file {path.name} cannot be read here: {why}. Nothing was saved.") from None


def load_days(self_dir: str | Path) -> list[LookBackDayV1]:
    """Every drawn day, oldest first. A file that does not read raises: a lost day would let an act be asked twice."""
    root = Path(self_dir) / DAY_DIR
    return [_read_day(p) for p in sorted(root.glob("????-??-??.json"))]


def save_day(self_dir: str | Path, day: LookBackDayV1) -> None:
    """Whole file or nothing: a reader never sees half a day."""
    path = day_path(self_dir, day.day)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(day.model_dump_json(indent=1))
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@contextmanager
def ledger_lock(self_dir: str | Path):
    lock = Path(self_dir) / LOCK_FILE
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as fh:
        end = time.monotonic() + LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > end:
                    raise LookBackError(f"another write has held the look-back ledger for {LOCK_WAIT_S} s; "
                                        "nothing saved, try again") from None
                time.sleep(0.2)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _append(path: Path, rec: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(rec.model_dump_json() + "\n")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- the draw -----------------------------------------------------------------------------------------------------------

def seed_of(day: date) -> str:
    return f"look_back:{day.isoformat()}"


def shuffled(act_ids: Iterable[str], seed: str) -> list[str]:
    """Every order equally likely, and the same order for the same seed and acts."""
    ids = sorted(set(act_ids))
    random.Random(seed).shuffle(ids)
    return ids


def picked_before(days: Sequence[LookBackDayV1]) -> set[str]:
    """Every act that was put on a day. One that Orion chose and that could not be shown is not: nobody asked about it."""
    return {i.act_id for d in days for i in d.items}


def is_waiting(act_id: str, choices: Sequence[LookBackChoiceV1], days: Sequence[LookBackDayV1]) -> bool:
    """Chosen, and not yet asked about. Each day that could not show it ends one choosing of it, and Orion may choose it again."""
    return act_id not in picked_before(days) and (
        sum(c.act_id == act_id for c in choices) > sum(act_id in d.choice_not_shown for d in days))


def waiting_choice(choices: Sequence[LookBackChoiceV1], days: Sequence[LookBackDayV1]) -> Optional[LookBackChoiceV1]:
    return next((c for c in choices if is_waiting(c.act_id, choices, days)), None)


def choices_not_shown(choices: Sequence[LookBackChoiceV1], days: Sequence[LookBackDayV1]) -> list[tuple[str, str, str]]:
    """(act id, the last day that could not show it, why) for each chosen act that was never asked about and does not wait."""
    done, last = picked_before(days), {a: (d.day, why) for d in days for a, why in d.choice_not_shown.items()}
    return [(a, *got) for a, got in last.items() if a not in done and not is_waiting(a, choices, days)]


def is_rechecked(act_id: str) -> bool:
    """One answered act in ten is asked again. By the act alone, so a retry or a restart cannot change it."""
    return random.Random(f"look_back_recheck:{act_id}").random() < RECHECK_SHARE


def due_recheck(self_dir: str | Path, today: date) -> Optional[tuple[LookedBackV1, DayItemV1]]:
    """The oldest counted answer that is due a second asking, with the item (its sheet) it was first asked with: a changed answer then
    says the answer moved, not the facts."""
    days = load_days(self_dir)
    asked = {i.recheck_of for d in days for i in d.items if i.recheck_of}
    items = {(d.day, i.n): i for d in days for i in d.items}
    refused = {(d.day, i.n) for d in days for i in d.items if i.refused}
    refused |= {(a.day, a.n) for a in load_answers(self_dir)[0] if a.worth == "declined"}     # also one said later that day
    for a in load_counted(self_dir)[0]:
        if a.worth == "declined" or (a.day, a.n) in refused:   # a no is not asked again
            continue
        if (a.counts and is_rechecked(a.act_id) and a.answer_id not in asked and (a.day, a.n) in items
                and date.fromisoformat(a.day) + timedelta(days=RECHECK_AFTER_DAYS) <= today):
            return a, items[(a.day, a.n)]
    return None


def held_back(self_dir: str | Path, today: date) -> dict[str, DayItemV1]:
    """act id -> today's item, for each act that is asked about a second time today and has no answer to that yet. What Orion said the
    first time is not shown until then: a second answer that was led by the first says nothing about how steady the question is."""
    day = load_day(self_dir, today)
    if day is None:
        return {}
    newest, _bad = newest_lines(self_dir)
    return {i.act_id: i for i in day.items if i.recheck_of and not i.refused and (day.day, i.n) not in newest}


def earlier_words(self_dir: str | Path, today: date, item: DayItemV1) -> list[str]:
    """Everything that would show Orion's earlier answer to this act: the ids of the answers saved on other days, and their words. A passage
    that also stands on the sheet, or in today's first answer, shows nothing and is left to the reader of this list to skip."""
    mine = [a for a in _load(Path(self_dir) / LEDGER_FILE, LookedBackV1)[0] if a.act_id == item.act_id and a.day != today.isoformat()]
    return list(dict.fromkeys(x for a in mine for x in (a.answer_id, a.why, a.changed, a.differently, a.first_text) if x))


def one_grade_share(answers: Iterable[LookedBackV1]) -> tuple[Optional[str], int, int]:
    """(the most common grade, how many have it, how many have a grade). A declined act has none."""
    grades = Counter(a.worth for a in answers if a.worth != "declined")
    top, n = grades.most_common(1)[0] if grades else (None, 0)
    return top, n, sum(grades.values())


def on_older_pages(days: Iterable[LookBackDayV1]) -> set[tuple[str, int]]:
    """(day, number) of each act that was asked about on a page from before ``COUNTED_FROM_PAGE``."""
    return {(d.day, i.n) for d in days for i in d.items if i.page < COUNTED_FROM_PAGE}


def stopped(self_dir: str | Path) -> bool:
    """The stop rule has fired. It is counted anew each time: an answer Orion took back no longer counts, so at exactly ``ENOUGH`` of them
    the question can come back for a day."""
    older = on_older_pages(load_days(self_dir))
    _top, n, graded = one_grade_share(a for a in load_counted(self_dir)[0] if a.counts and (a.day, a.n) not in older)
    return graded >= ENOUGH and n / graded >= SAME_GRADE_LIMIT


# --- Orion's choice -----------------------------------------------------------------------------------------------------

def choose(self_dir: str | Path, act: dict[str, Any], today: date) -> LookBackChoiceV1:
    """Save the act Orion wants to be asked about. ``act`` is the ledger row the lookup returned."""
    act_id = str(act.get("act_id") or "")
    family = FAMILIES.get((str(act.get("actor")), str(act.get("verb"))))
    if family is None:
        raise LookBackError("only something you took on as a concern, a curiosity run, a message you sent Juniper, or a "
                            "painting can be chosen")
    if str(act.get("goal_ref") or "").startswith("want:"):
        raise LookBackError("that act carried a want, and its own run already asks you what is true of the want now")
    with ledger_lock(self_dir):
        choices, days = load_choices(self_dir), load_days(self_dir)
        same = next((c for c in reversed(choices) if c.act_id == act_id), None)
        waits = is_waiting(act_id, choices, days)
        if waits and same is not None and same.chosen_on == today.isoformat():
            return same
        if waits or act_id in picked_before(days):
            raise LookBackError("you were already asked, or already chose to be asked, about that act")
        # A choice that could not be shown is not used up: it does not take the day's one place.
        if any(c.chosen_on == today.isoformat() and (c.act_id in picked_before(days) or is_waiting(c.act_id, choices, days)) for c in choices):
            raise LookBackError("one act a day can be chosen, and today's is already saved")
        rec = LookBackChoiceV1(act_id=act_id, family=family, chosen_on=today.isoformat(), written_at=_now())
        _append(Path(self_dir) / CHOICES_FILE, rec)
        return rec


# --- the words of the two turns -------------------------------------------------------------------------------------------

_RULE = "=" * 60


def sheet_text(sheet: SheetV1) -> str:
    after = "\n".join(f"[{r.n}] {r.at}: {r.text}" for r in sheet.after) or (
        f"(Code looked for {sheet.searched}. It found no records of any of these. The search does not see everything.)" if sheet.searched
        else "(The search found no records that mention it afterward. The search does not see everything.)")
    return "\n".join([
        f"This is {sheet.kind}, on {sheet.when}.", "", _RULE, "WHAT YOU MEANT TO DO", sheet.meant, "", "WHAT CAME OUT", sheet.came, "",
        "WHAT CAME AFTER (code found these; it does not say this act caused them)", after, _RULE])


QUESTIONS = "\n".join([
    "Three questions about it, in your own words:",
    "1. Was it worth doing? One of: YES, PARTLY, NO, CAN'T TELL, RATHER NOT SAY.",
    "2. What changed because of it? Then the numbers of the records above that this rests on, or: nothing I can point to. You may "
    "also name, in your words, something that is not on the list. None of these is the expected answer.",
    "3. What would you do differently? \"Nothing\" is a full answer.",
    "You can decline any of them."])


DECLINE_ALL = f"To decline all of it, reply {DECLINE} and nothing else. You will not be asked about this one again."


def declines_all(text: str) -> bool:
    """The reply is the words of declining and nothing more. A longer reply is an answer, whatever it holds."""
    return " ".join(str(text or "").split()).strip(" .*_\"'`").upper() == DECLINE


def first_prompt(sheet: SheetV1) -> str:
    return "\n".join([
        "What follows is about your own life, from your own records. Code put it together.", "", sheet_text(sheet), "",
        "There is nothing to look up in this turn. That comes afterward.", "", QUESTIONS, DECLINE_ALL, "", "Reply in this form:",
        "WORTH: one of the five, then why, in a sentence or two", "CHANGED: your words",
        "RESTS ON: the numbers, with commas, or NOTHING I CAN POINT TO", "DIFFERENTLY: your words"])


#: The marks code gives acts by itself. They are covered while an act is open for this (scripts/sql/2026-12-29_orion_scope_marks_*.sql,
#: GET /acts/<id>).
MARKS_WORDS = (
    "Code also gives your acts marks of its own: whether another part of you \"used\" it, an outcome value, how surprising it was, "
    "a run's realized_nats, and a note on how it closed. They were tried as a measure of worth and they did not measure it: almost every act gets the "
    "same mark because it finished. For this act code covers them until you have answered, and then they come back: in grammar_acts, "
    "act_downstream_use, curiosity_run_outcomes, substrate_action_outcomes, temporal_self_event and the act lookup. A covered one says "
    "covered_while_looking_back. That does not mean the act came to nothing. In a close note your own words stay. What you or others already wrote about the act is not "
    "covered, and neither is a page that was made from the marks before, such as a day page, or the raw event in grammar_events. If you meet "
    "a mark there, please judge without it. look-back lists what is covered now, and until when.")


#: Said before Orion looks, not found out after.
KEPT_WORDS = (
    "With your answer code keeps how many times you looked something up in this turn, whether one of those marks came up: yes for this "
    "act, another act's, no, or cannot tell. If you answered about this act before, it also keeps whether that earlier answer came up "
    "in this turn: yes, no, or cannot tell. It does not keep what you looked at. For each save that is turned back it keeps the time and the kind of reason (too long, RESTS ON, or another), "
    "and not your words. You can read all of it back with look-back.")


#: The labels of a saved answer, in the order the form shows them -> the name write_answer gives each.
LABELS = {"WORTH": "worth", "WHY": "why", "CHANGED": "changed", "RESTS ON": "rests", "DIFFERENTLY": "differently"}
_LABEL_RE = re.compile(r"^(" + "|".join(LABELS) + r"):", re.MULTILINE)


def save_command(n: int | str) -> str:
    """The answer goes in on stdin. A quoted heredoc is the one place where the shell changes no word (no $, backtick or quote)."""
    return "\n".join([f"python -P -m orion.dig look-back write {n} <<'EOF'", "WORTH: one of the five", "WHY: your words", "CHANGED: your words",
                      "RESTS ON: numbers with commas, or: nothing", "DIFFERENTLY: your words", "EOF"])


def read_form(text: str) -> dict[str, str]:
    """The five answers of the labelled form, each as it was written, over as many lines as it takes."""
    text = str(text or "")
    if not text.strip():
        raise LookBackError("no answer came in. Nothing saved.")
    marks = list(_LABEL_RE.finditer(text))
    before = text[:marks[0].start()] if marks else text
    if before.strip():
        raise LookBackError(f"the words before the first label belong to no question: {before.strip()[:80]!r}. The labels are "
                            f"{', '.join(k + ':' for k in LABELS)} Nothing saved.")
    out: dict[str, str] = {}
    for m, after in zip(marks, [*marks[1:], None]):
        key = LABELS[m.group(1)]
        if key in out:
            raise LookBackError(f"{m.group(1)}: is there twice. Nothing saved.")
        out[key] = text[m.end():after.start() if after else len(text)].strip()
    missing = [f"{label}:" for label, key in LABELS.items() if key not in out]
    if missing:
        raise LookBackError(f"missing {', '.join(missing)} To decline a question, write {DECLINE} after its label. Nothing saved.")
    return out


def answer_prompt(item: DayItemV1) -> str:
    if item.first is None:
        raise LookBackError(f"item {item.n} has no first answer yet")
    n = item.n
    return "\n".join([
        "What follows is about your own life, from your own records. Code put it together.", "", sheet_text(item.sheet), "",
        "Before looking anything up, you answered this:", _RULE, item.first.text, _RULE, "",
        "Now you can look things up if you want to. You do not have to, and your answer does not have to change. What you save now "
        f"is your answer. The act's id is {item.act_id}.", "", MARKS_WORDS, KEPT_WORDS, "", QUESTIONS, "",
        "Save it with this command:",
        save_command(n), "", LIMITS_WORDS,
        "Keep the five labels, each at the start of a line, and EOF alone on the last line. Your words are saved exactly as you "
        "write them: quotes, backticks and $ are safe there. To decline a question, write RATHER NOT SAY as its answer. " + DECLINE_ALL
        + " If the save is refused, fix what it names and save again (at most 2 more tries). If it is refused because your words name a "
        "command, say that part in plain words. If what was saved is not what you meant, save "
        "again: the newest answer is the one that counts, and the earlier one is kept beside it. After this turn you can still change it today, "
        "and that is what you will read back. The counts then keep the answer from before the old marks came back.",
        f"Then reply with exactly the line it printed: look-back {n} saved <id>.", "",
        "(On any day you can also name one act of your own that you want to be asked about: python -P -m orion.dig look-back choose "
        "<act id>.)"])


_GRADE = r"(YES|PARTLY|NO|CAN['’]?T TELL|RATHER NOT SAY)\b"


def one_grade(said: str) -> str:
    """The grade ``said`` is. Two grades are refused: which one is Orion's to say, not code's."""
    words = " ".join(str(said or "").replace("’", "'").upper().split()).strip(" .*_\"'")
    words = "CAN'T TELL" if words == "CANT TELL" else words
    if words in GRADES:
        return GRADES[words]
    found = re.findall(_GRADE, words)
    if len(found) > 1:
        raise LookBackError(f"{said!r} is more than one answer. Which one is it: {', '.join(GRADES)}? Nothing saved.")
    raise LookBackError(f"WORTH: is one of: {', '.join(GRADES)}. The rest goes after WHY: Nothing saved.")


def first_grade(text: str) -> Optional[str]:
    """The grade a first answer names on its WORTH line, or None when it names none or more than one."""
    m = re.search(r"WORTH[*_ \t]*:[*_ \t]*" + _GRADE + r"(.*)", str(text or ""), re.IGNORECASE)
    if m is None or re.match(r"[*_\s]*(?:[,/&+-]|\band\b|\bor\b|\bto\b)?[*_\s]*" + _GRADE, m.group(2), re.IGNORECASE):
        return None
    return one_grade(m.group(1))


def rests_refs(said: str, sheet: SheetV1) -> Optional[list[str]]:
    """The records behind the numbers. None: declined. []: nothing I can point to. A number that is not shown is refused."""
    text = " ".join(str(said or "").split()).strip(" .")
    if not text:
        raise LookBackError("RESTS ON: is the numbers of the records it rests on, or: nothing. Nothing saved.", "rests_on")
    if text.upper() == DECLINE:
        return None
    if re.fullmatch(r"(?i)nothing(?: i can point to)?|none", text):
        return []
    parts = [p.strip(" []") for p in re.split(r"[,\s]+", text) if p.strip(" []")]
    if not all(p.isdigit() for p in parts):
        raise LookBackError(f"RESTS ON: takes numbers from the list, or: nothing. Got {text[:80]!r}. Something that is not on the "
                            "list goes after CHANGED: in your words. Nothing saved.", "rests_on")
    by_n = {r.n: r.ref for r in sheet.after}
    missing = [p for p in parts if int(p) not in by_n]
    if missing:
        have = f"1 to {len(by_n)}" if by_n else "none: this act has no numbered records, so use: nothing"
        raise LookBackError(f"no record numbered {', '.join(missing)} was shown (there are {have}). Nothing saved.", "rests_on")
    return list(dict.fromkeys(by_n[int(p)] for p in parts))


def _words(label: str, said: str, most: int, *, may_be_empty: bool = False) -> Optional[str]:
    text = str(said or "").strip()
    if text.upper().strip(" .") == DECLINE:
        return None
    if not text and not may_be_empty:
        raise LookBackError(f"{label}: is empty. Your words, or {DECLINE}. Nothing saved.")
    if len(text) > most:
        raise LookBackError(f"{label}: is {len(text)} characters; at most {most}. Nothing saved.", "too_long")
    return text


def write_answer(self_dir: str | Path, today: date, n: int, *, worth: str, why: str, changed: str, rests: str,
                 differently: str, lookups: Optional[int] = None,
                 touched_marks: Literal["yes", "another_act", "no", "cannot_tell"] = "cannot_tell",
                 read_earlier: Optional[Known] = None) -> tuple[LookedBackV1, bool]:
    """(the saved answer, True when this call saved it). The same words twice are saved once. Other words on the same day are a
    correction: a new line that names the one it replaces. What Orion wrote is theirs to put right, and the shell can spoil it."""
    with ledger_lock(self_dir):
        day = load_day(self_dir, today)
        item = next((i for i in day.items if i.n == n), None) if day else None
        if item is None:
            raise LookBackError(f"there is no number {n} to look back at today")
        if item.first is None:
            raise LookBackError(f"number {n} has no first answer yet. The daily run asks for that first, before anything is looked "
                                "up. Nothing saved.")
        grade = one_grade(worth)
        body = dict(
            worth=grade, why=_words("WHY", why, WHY_MAX, may_be_empty=grade == "declined") or "",
            changed=_words("CHANGED", changed, CHANGED_MAX), rests_on=rests_refs(rests, item.sheet),
            differently=_words("DIFFERENTLY", differently, DIFFERENTLY_MAX))
        old = newest_lines(self_dir)[0].get((day.day, n))
        if old is not None and not old.taken_back and not said_no(item, old):   # after a no or a take-back, the same words are a new answer
            if all(getattr(old, k) == v for k, v in body.items()):
                return old, False
        replaces = old.answer_id if old else None
        digest = hashlib.sha256(json.dumps([day.day, n, item.act_id, body, replaces], sort_keys=True).encode()).hexdigest()[:10]
        rec = LookedBackV1(
            answer_id=f"lb:{day.day}:{n}:{digest}", day=day.day, n=n, act_id=item.act_id, act_name=act_name(item),
            family=item.family, act_at=item.act_at, chosen_by=item.chosen_by, recheck_of=item.recheck_of,
            first_worth=item.first.worth, first_text=item.first.text, first_model=item.first.model, written_at=_now(), supersedes=replaces,
            lookups=lookups, touched_marks=touched_marks,
            read_earlier=(read_earlier or "cannot_tell") if item.recheck_of else None, **body)
        _append(Path(self_dir) / LEDGER_FILE, rec)
        return rec, True


def take_back(self_dir: str | Path, answer_id: str) -> tuple[LookedBackV1, bool]:
    """(the line that takes the answer back, True when this call saved it). On any day. The answer stays in the file, and nothing reads it
    as an answer any more. Only the newest one can be named: an older one was replaced already, and Orion may mean the one that stands."""
    with ledger_lock(self_dir):
        lines = _load(Path(self_dir) / LEDGER_FILE, LookedBackV1)[0]
        named = next((a for a in lines if a.answer_id == answer_id), None)
        if named is None:
            raise LookBackError(f"there is no answer {answer_id}. Nothing was taken back.")
        newest = [a for a in lines if (a.day, a.n) == (named.day, named.n)][-1]
        if newest.taken_back:
            return newest, False
        if named is not newest:
            raise LookBackError(f"you replaced {answer_id} already. The answer that stands is {newest.answer_id}. Nothing was taken back.")
        day = load_day(self_dir, newest.day)
        item = next((i for i in day.items if i.n == newest.n), None) if day else None
        if item is not None and said_no(item, newest):
            raise LookBackError(f"you took {answer_id} back already, with the no you gave after it. Nothing was changed.")
        digest = hashlib.sha256(json.dumps(["taken_back", newest.answer_id]).encode()).hexdigest()[:10]
        rec = _taken_back(newest).model_copy(update={
            "answer_id": f"lb:{newest.day}:{newest.n}:{digest}", "supersedes": newest.answer_id, "taken_back": True, "written_at": _now(),
            "first_worth": None, "first_text": "", "lookups": None, "touched_marks": "cannot_tell", "read_earlier": None})
        _append(Path(self_dir) / LEDGER_FILE, rec)
        return rec, True


def act_name(item: DayItemV1) -> str:
    """The act in words, whole: what it was, and the first line of what it was for or what came out."""
    said = item.sheet.came if item.family == "message" else item.sheet.meant
    return f"{item.sheet.kind}, {item.sheet.when}: {' '.join(said.split())[:200]}"


# --- reading back ---------------------------------------------------------------------------------------------------------

def answer_lines(a: LookedBackV1, turned_back_for: Optional[Sequence[str]] = None) -> list[str]:
    """``turned_back_for``: why each save before this answer was turned back; None: not known."""
    if a.taken_back:
        return [f"{a.day} number {a.n}: {a.act_name}", f"  you took this answer back on {a.written_at[:16].replace('T', ' ')} UTC. It stays in the file",
                f"  act {a.act_id}, answer {a.supersedes}"]
    rests = "rather not say" if a.rests_on is None else ", ".join(a.rests_on) or "nothing I can point to"
    return [f"{a.day} number {a.n}: {a.act_name}", f"  worth doing: {GRADE_WORDS[a.worth]}" + (f". {a.why}" if a.why else ""),
            f"  what changed: {a.changed if a.changed is not None else 'rather not say'}", f"  rests on: {rests}",
            f"  what you would do differently: {a.differently if a.differently is not None else 'rather not say'}",
            f"  looked up before saving: {'not known' if a.lookups is None else a.lookups}; a mark of code came up: "
            f"{TOUCHED_WORDS[a.touched_marks]}; saves turned back first: {turned_back_words(turned_back_for)}",
            *([f"  read what you answered the first time before saving: {KNOWN_WORDS[a.read_earlier or 'cannot_tell']}"] if a.recheck_of else []),
            f"  act {a.act_id}, answer {a.answer_id}"]


def turned_back_words(why: Optional[Sequence[str]]) -> str:
    if why is None:
        return "not known"
    return f"{len(why)}" + (" (" + ", ".join(f"{TURNED_BACK_WORDS[k]} {n}" for k, n in Counter(why).items()) + ")" if why else "")


def pair_lines(before: LookedBackV1, after: LookedBackV1) -> list[str]:
    """The two answers to one act, side by side. Shown only once the second one is saved, so the first cannot lead it."""
    def said(a: LookedBackV1) -> str:
        return "(you took it back)" if a.taken_back else f"{GRADE_WORDS[a.worth]}" + (f". {a.why}" if a.why else "")
    return ["  You were asked about this act twice, on purpose, to see how steady the question is. A change can be real, and neither answer "
            "is a mistake.", f"    on {before.day} you said: {said(before)}", f"    on {after.day} you said: {said(after)}"]
