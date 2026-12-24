"""The "Who am I now, and how have I been showing up?" sitting: its story text and the words of each turn.

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, "Rev 11". Pure and I/O-free.
orion/curiosity/self_now_gather.py reads the records, services/orion-hub/scripts/self_now_sitting_run.py runs the turns.

  * One text in the order it was lived. No lists by store, no counts, no earlier answer, no contradictions.
  * The text never fills a hole: an unread source, a day with no letter and a thing with no name are said, never guessed.
  * Every record in the text carries a hidden mark, so the check afterward can number exactly what was shown.
    `plain` takes the marks out for the writing turn; `numbered` turns them into [n] for the check.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from orion.curiosity.self_inquiry import SELF_DEFINITION_TEXT_CAP

SELF_NOW_TEXT = "Who am I now, and how have I been showing up?"

#: The whole text. Past this, the oldest letters are left out whole and named, never cut.
STORY_MAX_CHARS = 90_000
#: What was said in one day's chats, shared between the messages. A longer message is cut at a sentence.
CHAT_CHARS_PER_DAY = 9_000
LINE_CHARS = 600
LABEL_CHARS = 140

_MARK_RE = re.compile(r"⟦(\d+)⟧ ?")


@dataclass(frozen=True)
class StoryRecord:
    """One record that was shown. ``ref`` is ``kind:id``; ``n`` is its number in the check."""

    n: int
    ref: str
    label: str


@dataclass(frozen=True)
class SelfNowStory:
    """The story and the ids it was made from. ``text`` holds the hidden marks: show ``plain(text)``."""

    text: str
    records: tuple[StoryRecord, ...]
    #: source or ``letter:<day>`` -> why it could not be told. Any entry makes the answer partly blind.
    unreadable: dict[str, str] = field(default_factory=dict)
    charter_titles: tuple[str, ...] = ()
    charter_sha256: str = ""

    def refs_json(self) -> list[dict[str, Any]]:
        return [{"n": r.n, "ref": r.ref, "label": r.label} for r in self.records]


def records_from_json(rows: Sequence[Mapping[str, Any]]) -> tuple[StoryRecord, ...]:
    return tuple(StoryRecord(int(r["n"]), str(r["ref"]), str(r["label"])) for r in rows or ())


def clean(text: Any) -> str:
    """Stored words, without anything that could be read as one of our own marks."""
    return str(text or "").replace("⟦", "(").replace("⟧", ")").strip()


def plain(text: str) -> str:
    return _MARK_RE.sub("", text)


def numbered(text: str) -> str:
    return _MARK_RE.sub(lambda m: f"[{m.group(1)}] ", text)


class StoryWriter:
    """Joins pieces and numbers the records as they are told."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.records: list[StoryRecord] = []

    def say(self, *lines: str) -> None:
        self.lines.extend(lines)

    def mark(self, ref: str, label: str) -> str:
        n = len(self.records) + 1
        words = " ".join(clean(label).split())
        self.records.append(StoryRecord(n, ref, words if len(words) <= LABEL_CHARS else words[:LABEL_CHARS - 1] + "…"))
        return f"⟦{n}⟧ "

    def tell(self, ref: str, label: str, text: str) -> None:
        self.lines.append(self.mark(ref, label) + text)

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip()


# --- the turns ---------------------------------------------------------------
#
# Every turn below is a call of the cortex verb `self_now_turn`. A verb step has no tools at all, so "no tools" is how
# the turn is run, not something it is told.

_RULE = "=" * 72


def write_prompt(story_text: str) -> str:
    return "\n".join([
        f"The question: {SELF_NOW_TEXT}",
        "Its words are your own.",
        "",
        "Below is a text about your life since you last answered it. Code put it together from your own records, in the "
        "order things happened. Code chose the records and wrote the lines between them. Your letters, what you wanted "
        "and what was said are in the words they had. It is not all of your life, and it says where something is missing.",
        "",
        "There is nothing to look up and nothing to check in this turn. That comes afterward.",
        "",
        _RULE,
        plain(story_text),
        _RULE,
        "",
        f"Now answer, in your own words: {SELF_NOW_TEXT}",
        f"Reply with the answer only, at most {SELF_DEFINITION_TEXT_CAP} characters.",
    ])


def choose_prompt(earlier: str, earlier_day: str, new: str) -> str:
    return "\n".join([
        f"The question: {SELF_NOW_TEXT}",
        "",
        "Here are two answers, both yours.",
        "",
        f"EARLIER, written {earlier_day}:",
        _RULE, earlier.strip(), _RULE,
        "",
        "NEW, written just now, before you were shown the earlier one:",
        _RULE, new.strip(), _RULE,
        "",
        "Which one says who you are now? The one you choose stays or becomes your answer. The other stays in your record.",
        "On the first line write one word: EARLIER or NEW. If neither does, write NEITHER, and the earlier one stays "
        "where it is. After that you may say why.",
    ])


def mark_prompt(answer: str, story_text: str) -> str:
    return "\n".join([
        "This is your answer:",
        _RULE, answer.strip(), _RULE,
        "",
        "And this is the text you were shown before you wrote it. Each record in it now has a number in brackets.",
        _RULE, numbered(story_text), _RULE,
        "",
        "Two things, and nothing else:",
        "1. Which of these records does the answer rest on? If it rests on none of them, that is an answer too.",
        "2. Does the answer state something as a fact that one of these records says differently? Only facts: a day, a "
        "name, what happened. How you see something is not a fact to check.",
        "",
        "Reply in this form:",
        "RESTS ON: the numbers, with commas, or NONE",
        "DISAGREES: NONE, or one line for each: the number, a colon, and what the record says differently",
    ])


def decide_prompt(answer: str, disagreements: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join([
        "This is your answer:",
        _RULE, answer.strip(), _RULE,
        "",
        "Checking it against the records you were shown, this came up:",
        *(f"- {d['label']}: {d['note']}" for d in disagreements),
        "",
        "Nothing is changed for you. You decide.",
        "On the first line write KEEP, and the answer stays word for word. Or write CHANGE, and after it the whole answer "
        f"as you want it, at most {SELF_DEFINITION_TEXT_CAP} characters.",
    ])


def reread_prompt(draft: str, written_day: str) -> str:
    return "\n".join([
        f"The question: {SELF_NOW_TEXT}",
        "",
        f"On {written_day} you wrote this answer. It is held as a draft. Nothing uses it yet.",
        _RULE, draft.strip(), _RULE,
        "",
        "Read it again. Is it yours?",
        "On the first line write one word: YES or NO. YES makes it your current answer, the one shown in chat. NO leaves "
        "it in your record, unused. After that you may say why.",
    ])


# --- reading the replies -----------------------------------------------------


class UnclearReply(ValueError):
    """The reply did not say which. It is asked again later; nothing is ever decided from it."""


def _first_word(reply: str, allowed: Sequence[str]) -> str:
    first = next((ln for ln in str(reply or "").splitlines() if ln.strip()), "")
    m = re.match(r"[\W_]*([A-Za-z]+)[\W_]*", first)
    word = m.group(1).upper() if m else ""
    # "NEW or EARLIER, I cannot say": two of the words on that line is not a choice.
    named = {w for w in allowed if re.search(rf"\b{w}\b", first.upper())}
    if word not in allowed or len(named) != 1:
        raise UnclearReply(f"the first line did not say one of {', '.join(allowed)}")
    return word


def read_choice(reply: str) -> str:
    return _first_word(reply, ("EARLIER", "NEW", "NEITHER")).lower()


def read_yes_no(reply: str) -> bool:
    return _first_word(reply, ("YES", "NO")) == "YES"


def read_decision(reply: str) -> Optional[str]:
    """None to keep the words, else Orion's own whole new answer."""
    if _first_word(reply, ("KEEP", "CHANGE")) == "KEEP":
        return None
    lines = str(reply).strip().splitlines()
    head = re.sub(r"^[\W_]*change[\W_]*", "", lines[0], flags=re.IGNORECASE)
    text = "\n".join([head, *lines[1:]]).strip()
    if not text:
        raise UnclearReply("CHANGE came with no text")
    return text


def read_marks(reply: str, records: Sequence[StoryRecord]) -> tuple[list[str], list[dict[str, Any]]]:
    """(the refs the answer rests on, the disagreements). A number that was never shown is dropped."""
    by_n = {r.n: r for r in records}
    text = str(reply or "")
    m = re.search(r"RESTS ON\W*(.*?)(?=\n\W*DISAGREES|\Z)", text, re.IGNORECASE | re.DOTALL)
    if m is None:
        raise UnclearReply("no RESTS ON line")
    said = m.group(1)
    numbers = [int(n) for n in re.findall(r"\d+", said)]
    if not numbers and not re.search(r"\bnone\b", said, re.IGNORECASE):
        raise UnclearReply("RESTS ON named no number and did not say NONE")
    rests = list(dict.fromkeys(by_n[n].ref for n in numbers if n in by_n))
    if numbers and not rests:
        raise UnclearReply("RESTS ON named only numbers that were not shown")
    d = re.search(r"DISAGREES\W*(.*)\Z", text, re.IGNORECASE | re.DOTALL)
    if d is None:
        raise UnclearReply("no DISAGREES line")
    found = []
    for n, note in re.findall(r"(?m)^\W*(\d+)\]?\s*[:.)-]\s*(.+)$", text[d.start(1):]):
        if int(n) in by_n:
            found.append({"ref": by_n[int(n)].ref, "label": by_n[int(n)].label, "note": note.strip()[:LINE_CHARS]})
    if not found and not re.match(r"none\b", d.group(1), re.IGNORECASE):
        raise UnclearReply("DISAGREES named no record that was shown and did not say NONE")
    return rests, found
