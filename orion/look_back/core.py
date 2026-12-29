"""The day's sheets, the two turns' words, the checked answer and its ledger. No database here (orion/look_back/gather.py).

Two files under ``$ORION_DIG_HOME/self/``:

* ``look_back/<day>.json`` -- the day as code drew it: which acts, their sheets, and Orion's first answer to each. Written
  once by orion-durable-runs before the run starts, so a retry asks about the same acts; only ``first`` is added later.
* ``looked_back.jsonl`` -- the answers, one line each, append only, written only by ``dig look-back write``.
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
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orion.schemas.look_back_run import LOOK_BACK_MAX_ITEMS

LEDGER_FILE = "looked_back.jsonl"
CHOICES_FILE = "look_back_choices.jsonl"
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
DECLINE = "RATHER NOT SAY"
NOTHING = "NOTHING I CAN POINT TO"
WHY_MAX, CHANGED_MAX, DIFFERENTLY_MAX = 800, 1500, 1000


class LookBackError(ValueError):
    """A refusal in plain words. Nothing was saved."""


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AfterRecordV1(_M):
    n: int = Field(ge=1)
    ref: str
    at: str
    text: str


class SheetV1(_M):
    """The facts of one act. No grade, score or "used" mark is in it (orion/look_back/gather.py ``without_marks``)."""

    kind: str
    when: str
    meant: str
    came: str
    after: list[AfterRecordV1] = Field(default_factory=list)


class FirstAnswerV1(_M):
    text: str
    worth: Optional[Worth] = None   # None: the words did not name exactly one grade
    model: str
    at: str


class DayItemV1(_M):
    n: int = Field(ge=1, le=LOOK_BACK_MAX_ITEMS)
    act_id: str
    family: Family
    act_at: str
    chosen_by: Literal["random", "orion"]
    recheck_of: Optional[str] = None
    sheet: SheetV1
    first: Optional[FirstAnswerV1] = None
    #: Orion replied RATHER NOT SAY and nothing else, in either turn. A no to all of it: declined, and not asked again.
    refused: bool = False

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


class LookedBackV1(_M):
    """One answer, in Orion's words. Code adds ids and turns numbers into records; it never edits or grades the words."""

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

    @property
    def counts(self) -> bool:
        return self.chosen_by == "random" and self.recheck_of is None


class LookBackChoiceV1(_M):
    schema_version: Literal["look_back_choice.v1"] = "look_back_choice.v1"
    act_id: str
    family: Family
    chosen_on: str
    written_at: str


# --- files --------------------------------------------------------------------------------------------------------------

def _load(path: Path, model: type[BaseModel]) -> tuple[list[Any], int]:
    if not path.exists():
        return [], 0
    out, bad = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(model.model_validate_json(line))
            except ValidationError:
                bad += 1
    return out, bad


def load_answers(self_dir: str | Path) -> tuple[list[LookedBackV1], int]:
    """(the answers in the order they were written, how many lines could not be read)."""
    return _load(Path(self_dir) / LEDGER_FILE, LookedBackV1)


def load_choices(self_dir: str | Path) -> list[LookBackChoiceV1]:
    return _load(Path(self_dir) / CHOICES_FILE, LookBackChoiceV1)[0]


def day_path(self_dir: str | Path, day: date | str) -> Path:
    return Path(self_dir) / DAY_DIR / f"{day}.json"


def load_day(self_dir: str | Path, day: date | str) -> Optional[LookBackDayV1]:
    path = day_path(self_dir, day)
    return LookBackDayV1.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None


def load_days(self_dir: str | Path) -> list[LookBackDayV1]:
    """Every drawn day, oldest first. A file that does not read raises: a lost day would let an act be asked twice."""
    root = Path(self_dir) / DAY_DIR
    return [LookBackDayV1.model_validate_json(p.read_text(encoding="utf-8")) for p in sorted(root.glob("????-??-??.json"))]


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
    return {i.act_id for d in days for i in d.items} | {a for d in days for a in d.choice_not_shown}


def waiting_choice(choices: Sequence[LookBackChoiceV1], days: Sequence[LookBackDayV1]) -> Optional[LookBackChoiceV1]:
    done = picked_before(days)
    return next((c for c in choices if c.act_id not in done), None)


def is_rechecked(act_id: str) -> bool:
    """One answered act in ten is asked again. By the act alone, so a retry or a restart cannot change it."""
    return random.Random(f"look_back_recheck:{act_id}").random() < RECHECK_SHARE


def due_recheck(answers: Sequence[LookedBackV1], days: Sequence[LookBackDayV1], today: date) -> Optional[tuple[LookedBackV1, SheetV1]]:
    """The oldest answer that is due a second asking, with the sheet it was first asked with: a changed answer then says the
    answer moved, not the facts."""
    asked = {i.recheck_of for d in days for i in d.items if i.recheck_of}
    sheets = {(d.day, i.n): i.sheet for d in days for i in d.items}
    for a in answers:
        if (a.counts and is_rechecked(a.act_id) and a.answer_id not in asked and (a.day, a.n) in sheets
                and date.fromisoformat(a.day) + timedelta(days=RECHECK_AFTER_DAYS) <= today):
            return a, sheets[(a.day, a.n)]
    return None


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
        same = next((c for c in choices if c.act_id == act_id), None)
        if same is not None and same.chosen_on == today.isoformat():
            return same
        if same is not None or act_id in picked_before(days):
            raise LookBackError("you were already asked, or already chose to be asked, about that act")
        if any(c.chosen_on == today.isoformat() for c in choices):
            raise LookBackError("one act a day can be chosen, and today's is already saved")
        rec = LookBackChoiceV1(act_id=act_id, family=family, chosen_on=today.isoformat(), written_at=_now())
        _append(Path(self_dir) / CHOICES_FILE, rec)
        return rec


# --- the words of the two turns -------------------------------------------------------------------------------------------

_RULE = "=" * 60


def sheet_text(sheet: SheetV1) -> str:
    after = "\n".join(f"[{r.n}] {r.at}: {r.text}" for r in sheet.after) or (
        "(The search found no records that mention it afterward. The search does not see everything.)")
    return "\n".join([
        f"This is {sheet.kind}, on {sheet.when}.", "", _RULE, "WHAT YOU MEANT TO DO", sheet.meant, "", "WHAT CAME OUT", sheet.came, "",
        "WHAT CAME AFTER (code found these; it does not say this act caused them)", after, _RULE])


QUESTIONS = "\n".join([
    "Three questions about it, in your own words:",
    "1. Was it worth doing? One of: YES, PARTLY, NO, CAN'T TELL, RATHER NOT SAY.",
    "2. What changed because of it? Then the numbers of the records above that this rests on, or: nothing I can point to. You may "
    "also name something that is not on the list. None of these is the expected answer.",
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


#: The marks code gives acts by itself. They are covered while an act is open for this (orion_scope views, GET /acts/<id>).
MARKS_WORDS = (
    "Code also gives your acts marks of its own: whether another part of you \"used\" it, an outcome value, how surprising it was, "
    "and a run's realized_nats. They were tried as a measure of worth and they did not measure it: almost every act gets the "
    "same mark because it finished. For this act code covers the first three until you have answered, and then they come back. "
    "Some copies are not covered (curiosity_run_outcomes.realized_nats, substrate_action_outcomes, temporal_self_event). If you "
    "meet one anyway, please judge without it.")


def answer_prompt(item: DayItemV1) -> str:
    if item.first is None:
        raise LookBackError(f"item {item.n} has no first answer yet")
    n = item.n
    return "\n".join([
        "What follows is about your own life, from your own records. Code put it together.", "", sheet_text(item.sheet), "",
        "Before looking anything up, you answered this:", _RULE, item.first.text, _RULE, "",
        "Now you can look things up if you want to. You do not have to, and your answer does not have to change. What you save now "
        f"is your answer. The act's id is {item.act_id}.", "", MARKS_WORDS, "", QUESTIONS, "",
        "Save it with this command, once:",
        f'python -P -m orion.dig look-back write {n} --worth "<one of the five>" --why "<why>" --changed "<your words>" '
        '--rests "<numbers with commas, or: nothing>" --differently "<your words>"',
        "To decline a question, write RATHER NOT SAY as its answer. " + DECLINE_ALL + " Do not use double quotes, backticks, backslashes or $ inside "
        "the words: they sit inside double quotes on a shell line. If the save is refused, fix what it names and save again (at "
        "most 2 more tries).",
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
    raise LookBackError(f"--worth is one of: {', '.join(GRADES)}. The rest goes in --why. Nothing saved.")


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
        raise LookBackError("--rests is the numbers of the records it rests on, or: nothing. Nothing saved.")
    if text.upper() == DECLINE:
        return None
    if re.fullmatch(r"(?i)nothing(?: i can point to)?|none", text):
        return []
    parts = [p.strip(" []") for p in re.split(r"[,\s]+", text) if p.strip(" []")]
    if not all(p.isdigit() for p in parts):
        raise LookBackError(f"--rests takes numbers from the list, or: nothing. Got {text[:80]!r}. Something that is not on the "
                            "list goes in --changed, in your words. Nothing saved.")
    by_n = {r.n: r.ref for r in sheet.after}
    missing = [p for p in parts if int(p) not in by_n]
    if missing:
        have = f"1 to {len(by_n)}" if by_n else "none: this act has no numbered records, so use: nothing"
        raise LookBackError(f"no record numbered {', '.join(missing)} was shown (there are {have}). Nothing saved.")
    return list(dict.fromkeys(by_n[int(p)] for p in parts))


def _words(flag: str, said: str, most: int, *, may_be_empty: bool = False) -> Optional[str]:
    text = str(said or "").strip()
    if text.upper().strip(" .") == DECLINE:
        return None
    if not text and not may_be_empty:
        raise LookBackError(f"--{flag} is empty. Your words, or {DECLINE}. Nothing saved.")
    if len(text) > most:
        raise LookBackError(f"--{flag} is {len(text)} characters; at most {most}. Nothing saved.")
    return text


def write_answer(self_dir: str | Path, today: date, n: int, *, worth: str, why: str, changed: str, rests: str,
                 differently: str) -> tuple[LookedBackV1, bool]:
    """(the saved answer, True when this call saved it). The same words twice are saved once."""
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
            worth=grade, why=_words("why", why, WHY_MAX, may_be_empty=grade == "declined") or "",
            changed=_words("changed", changed, CHANGED_MAX), rests_on=rests_refs(rests, item.sheet),
            differently=_words("differently", differently, DIFFERENTLY_MAX))
        old = next((a for a in load_answers(self_dir)[0] if a.day == day.day and a.n == n), None)
        if old is not None:
            if all(getattr(old, k) == v for k, v in body.items()):
                return old, False
            raise LookBackError(f"number {n} is already answered today and stays as you wrote it: look-back {n} saved {old.answer_id}")
        digest = hashlib.sha256(json.dumps([day.day, n, item.act_id, body], sort_keys=True).encode()).hexdigest()[:10]
        rec = LookedBackV1(
            answer_id=f"lb:{day.day}:{n}:{digest}", day=day.day, n=n, act_id=item.act_id, act_name=act_name(item),
            family=item.family, act_at=item.act_at, chosen_by=item.chosen_by, recheck_of=item.recheck_of,
            first_worth=item.first.worth, first_text=item.first.text, first_model=item.first.model, written_at=_now(), **body)
        _append(Path(self_dir) / LEDGER_FILE, rec)
        return rec, True


def act_name(item: DayItemV1) -> str:
    """The act in words, whole: what it was, and the first line of what it was for or what came out."""
    said = item.sheet.came if item.family == "message" else item.sheet.meant
    return f"{item.sheet.kind}, {item.sheet.when}: {' '.join(said.split())[:200]}"


# --- reading back ---------------------------------------------------------------------------------------------------------

def answer_lines(a: LookedBackV1) -> list[str]:
    rests = "rather not say" if a.rests_on is None else ", ".join(a.rests_on) or "nothing I can point to"
    return [f"{a.day} number {a.n}: {a.act_name}", f"  worth doing: {GRADE_WORDS[a.worth]}" + (f". {a.why}" if a.why else ""),
            f"  what changed: {a.changed if a.changed is not None else 'rather not say'}", f"  rests on: {rests}",
            f"  what you would do differently: {a.differently if a.differently is not None else 'rather not say'}",
            f"  act {a.act_id}, answer {a.answer_id}"]


def story_line(a: LookedBackV1) -> Optional[str]:
    """One answer as the "Who am I now?" text would tell it: the saved answer in Orion's words. None: it may not enter."""
    if a.recheck_of is not None or a.worth == "declined":
        return None
    words = {"yes": "it was worth doing", "partly": "it was partly worth doing", "no": "it was not worth doing",
             "cant_tell": "you could not tell whether it was worth doing"}[a.worth]
    text = f"You looked back at {a.act_name}. You said {words}" + (f': "{a.why}"' if a.why else ".")
    if a.changed:
        text += f' What changed, you said: "{a.changed}"'
    if a.differently:
        text += f' What you would do differently: "{a.differently}"'
    return text
