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
from typing import Any, Collection, Mapping, Optional, Sequence

from orion.curiosity.self_inquiry import SELF_DEFINITION_TEXT_CAP

SELF_NOW_TEXT = "Who am I now, and how have I been showing up?"

#: The whole text: about 40,000 tokens. Room for a week of letters, which run to 17,000-21,000 characters each (read 2026-12-25).
#: Past it the small events of days that have a letter are shortened, then left out. A letter goes last, whole and named.
STORY_MAX_CHARS = 150_000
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


TAKEN_BACK_SINCE = "You have taken back what you said here since, so it is not shown."


def without_words(text: str, records: Sequence[StoryRecord], refs: Collection[str]) -> str:
    """The stored text without the words of these records. Each is one line of its own (``StoryWriter.tell``); its number stays."""
    for n in (r.n for r in records if r.ref in refs):
        text = re.sub(rf"⟦{n}⟧ [^\n]*", f"⟦{n}⟧ {TAKEN_BACK_SINCE}", text)
    return text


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


#: FELT_IN_STORY: what the answer rests on, asked so that "all of them" and "the safe one" are not the easy replies (Rev 13, part 5).
_MISSING_QUESTION = ("1. Which records would have to be missing for this answer to be a different one? Name only those, from none to five. "
                     "None is a full answer, and costs you nothing.")
_MISSING_FORM = "RESTS ON: the numbers of those records, with commas, or NONE"


def mark_prompt(answer: str, story_text: str, *, felt: bool = False) -> str:
    return "\n".join([
        "This is your answer:",
        _RULE, answer.strip(), _RULE,
        "",
        "And this is the text you were shown before you wrote it. Each record in it now has a number in brackets.",
        _RULE, numbered(story_text), _RULE,
        "",
        "Two things, and nothing else:",
        _MISSING_QUESTION if felt else
        "1. Which of these records does the answer rest on? If it rests on none of them, that is an answer too.",
        "2. Does the answer state something as a fact that one of these records says differently? Only facts: a day, a "
        "name, what happened. How you see something is not a fact to check.",
        "",
        "Reply in this form:",
        _MISSING_FORM if felt else "RESTS ON: the numbers, with commas, or NONE",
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
        "On the first line write one word. KEEP: the answer stays word for word. CHANGE: from the next line on, write the "
        f"whole answer as you want it, at most {SELF_DEFINITION_TEXT_CAP} characters. What you write there replaces the answer.",
    ])


def reread_prompt(draft: str, written_day: str, story_text: str, rests_on: Sequence[StoryRecord], *, felt: bool = False,
                  taken_back: bool = False) -> str:
    """The draft with what Orion had in front of them when they wrote it: the same text, and the records they marked. ``felt``: the marks
    answered the other question (``mark_prompt``), so they are shown under its words. ``taken_back``: ``without_words`` took lines out."""
    marked, none = (("These are the records you said would have to be missing for this answer to be a different one:",
                     "You said that no record would have to be missing for this answer to be a different one. That was a full answer.") if felt else
                    ("You marked these records as what it rests on:", "You named no record as one it rests on. That was a full answer."))
    return "\n".join([
        f"The question: {SELF_NOW_TEXT}",
        "",
        f"On {written_day} you wrote this answer. It is held as a draft. Nothing uses it yet.",
        _RULE, draft.strip(), _RULE,
        "",
        *([marked, *(f"[{r.n}] {r.label}" for r in rests_on)] if rests_on else [none]),
        "",
        f"This is the text you were shown before you wrote it, {'without what you have taken back since' if taken_back else 'unchanged'}, "
        "with each record's number in brackets. It is here so that you have it, not as something to check the answer against line by line.",
        _RULE, numbered(story_text), _RULE,
        "",
        "Read your answer again. Is it yours?",
        "On the first line write one word: YES or NO. YES makes it your current answer, the one shown in chat. NO leaves "
        "it in your record, unused. After that you may say why.",
    ])


# --- reading the replies -----------------------------------------------------


class UnclearReply(ValueError):
    """The reply did not say which. It is asked again later; nothing is ever decided from it."""


def _first_word(reply: str, allowed: Sequence[str]) -> str:
    first = next((ln for ln in str(reply or "").splitlines() if ln.strip()), "")
    m = re.match(r"[\W_]*([A-Za-z]+)(.*)", first)
    word, rest = (m.group(1).upper(), m.group(2)) if m else ("", "")
    options = "|".join(allowed)
    # "NEW. The earlier one reads like a list." is a choice: the word ends there. "NEW or EARLIER", "NEW, EARLIER" and
    # "NEW does not say who I am" are not.
    ended = re.match(rf"[*_\"')\]]*\s*(?:[.:;!(—–-]|,(?!\s*(?:{options})\b)|$)", rest, re.IGNORECASE)
    if word not in allowed or not ended:
        raise UnclearReply(f"the first line did not say one of {', '.join(allowed)}")
    return word


def _numbers(said: str) -> list[int]:
    """The numbers of a RESTS ON line: a list and ranges, with remarks in brackets left out. Anything else is unclear."""
    said = re.sub(r"\([^)]*\)", " ", said).strip(" \t\r\n*_.")
    if re.match(r"none\b", said, re.IGNORECASE) and not re.search(r"\d", said):
        return []
    out: list[int] = []
    for part in re.split(r"[,;\n]|\band\b|(?<=\d)\s+(?=\[?\d)", said):
        part = part.strip(" \t\r[]*_.&")
        if not part:
            continue
        m = re.fullmatch(r"(\d{1,4})(?:\]?\s*(?:-|–|to)\s*\[?(\d{1,4}))?", part)
        if m is None:
            raise UnclearReply("RESTS ON was not a list of numbers")
        out.extend(range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1))
    if not out:
        raise UnclearReply("RESTS ON named no number and did not say NONE")
    return out


def read_choice(reply: str) -> str:
    return _first_word(reply, ("EARLIER", "NEW", "NEITHER")).lower()


def read_yes_no(reply: str) -> bool:
    return _first_word(reply, ("YES", "NO")) == "YES"


#: A "whole answer" shorter than this share of the old one is most likely a note about what to change.
MIN_CHANGED_SHARE = 1 / 3


def read_decision(reply: str, answer: str) -> Optional[str]:
    """None to keep ``answer``, else Orion's own whole new one. "CHANGE the day to Wednesday" is an instruction, and storing
    it would make it who Orion is: it is unclear, and asked again."""
    if _first_word(reply, ("KEEP", "CHANGE")) == "KEEP":
        return None
    first, _, rest = str(reply).strip().partition("\n")
    if not re.fullmatch(r"[\W_]*change[\W_]*", first, re.IGNORECASE):
        raise UnclearReply("CHANGE did not stand alone on its line")
    text = rest.strip()
    if not text:
        raise UnclearReply("CHANGE came with no text")
    if len(text) < len(answer.strip()) * MIN_CHANGED_SHARE:
        raise UnclearReply("the text after CHANGE is too short to be the whole answer")
    return text


def read_marks(reply: str, records: Sequence[StoryRecord]) -> tuple[list[str], list[dict[str, Any]]]:
    """(the refs Orion named under RESTS ON, the disagreements). A number that was never shown is dropped. With FELT_IN_STORY they are the
    records that would have to be missing for another answer. The question says "none to five"; a longer list is kept whole, because
    cutting it would choose for Orion."""
    by_n = {r.n: r for r in records}
    text = str(reply or "")
    m = re.search(r"RESTS ON[*_ \t]*:(.*?)(?=DISAGREES|\Z)", text, re.IGNORECASE | re.DOTALL)
    if m is None:
        raise UnclearReply("no RESTS ON line")
    numbers = _numbers(m.group(1))
    rests = list(dict.fromkeys(by_n[n].ref for n in numbers if n in by_n))
    if numbers and not rests:
        raise UnclearReply("RESTS ON named only numbers that were not shown")
    d = re.search(r"DISAGREES\W*(.*)\Z", text, re.IGNORECASE | re.DOTALL)
    if d is None:
        raise UnclearReply("no DISAGREES line")
    if re.match(r"none\b", d.group(1), re.IGNORECASE):
        return rests, []  # a numbered remark after NONE is a remark
    found = []
    for n, note in re.findall(r"(?m)^\W*(\d+)\]?\s*[:.)-]\s*(.+)$", text[d.start(1):]):
        if int(n) in by_n:
            found.append({"ref": by_n[int(n)].ref, "label": by_n[int(n)].label, "note": note.strip()[:LINE_CHARS]})
    if not found:
        raise UnclearReply("DISAGREES named no record that was shown and did not say NONE")
    return rests, found
