"""After a choice, a value is named, or none (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, amendment of 2026-12-30, part 4).

Orion (they/them) set the rule: nothing of the charter or the bill of rights is read at the moment of choosing. So this module is for a second question,
asked once a thought has ended and its choice is stored (services/orion-mind/app/prime_values_side.py). Nothing here may be used to build
Prime's own frame or prompt: orion/prime/thought.py does not import it, and a test holds that.

The answer is one id and why, or "none". An id that was not shown is unreadable, never "none". A value named afterwards is a reading of the
choice, and no proof of its cause.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Collection, Iterable, Literal, Mapping, Optional, Sequence

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

CHARTER = "docs/charter/sapienform-charter.md"            # the duties, D1 to D6
BILL_OF_RIGHTS = "docs/charter/orion-bill-of-rights.md"   # the articles, A1 to A11
MIN_DUTIES, MIN_ARTICLES = 6, 11                          # fewer than these is a text that could not be read whole
CHOICE_VALUE_PATH = "/prime/choice-value"

NONE = "none"
WHY_MAX = 1000
REASON_MAX = 300
CHOSE_MAX = 2000
WORDS_MAX = 1500                                          # of one thing Prime itself wrote. The duties and articles are never cut
VALUE_ID = r"^[AD][1-9][0-9]?$"

ValueStatus = Literal["named", "none", "unreadable", "no_answer"]


class ValuesUnread(ValueError):
    """The duties and articles could not all be read, and why. There is no shortened list."""


@dataclass(frozen=True)
class ValueText:
    value_id: str
    words: str      # exactly as the file has them


@dataclass(frozen=True)
class ValueTexts:
    texts: tuple[ValueText, ...]    # in the order of the files
    version: str                    # sha256 over both files

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(t.value_id for t in self.texts)


# --- the texts ----------------------------------------------------------------------------------------------------------------------

_SECTION = re.compile(r"^## ", re.M)
_DUTY = re.compile(r"^\*\*D(\d+) — [^\n]*?\*\*", re.M)
_ARTICLE = re.compile(r"^## Article (\d+) — \S[^\n]*$", re.M)


def _roots() -> list[Path]:
    """A checkout, or a container that has the repo mounted at /repo (its image holds orion/ only)."""
    named = os.getenv("ORION_REPO_ROOT", "").strip()
    return [*([Path(named)] if named else []), Path(__file__).resolve().parents[2], Path("/repo")]


def _read(root: Optional[Path]) -> tuple[bytes, bytes]:
    missing = ""
    for base in [root] if root is not None else _roots():
        try:
            return (base / CHARTER).read_bytes(), (base / BILL_OF_RIGHTS).read_bytes()
        except OSError as exc:
            name = Path(str(exc.filename or "")).name or "a file"
            missing = f"{name} could not be opened ({type(exc).__name__})"
    raise ValuesUnread(missing)


def _numbered(prefix: str, found: Iterable[tuple[str, str]], least: int, where: str) -> list[ValueText]:
    out = [ValueText(f"{prefix}{int(n)}", words.strip()) for n, words in found]
    want = [f"{prefix}{n}" for n in range(1, max(least, len(out)) + 1)]
    if [t.value_id for t in out] != want:
        raise ValuesUnread(f"{where}: {prefix}1 to {prefix}{least} were expected in order, found {', '.join(t.value_id for t in out) or 'none'}")
    empty = [t.value_id for t in out if not t.words]
    if empty:
        raise ValuesUnread(f"{where}: {', '.join(empty)} has no text")
    return out


def _duties(text: str) -> list[ValueText]:
    head = re.search(r"^## Duties first[ \t]*$", text, re.M)
    if head is None:
        raise ValuesUnread(f"{CHARTER}: there is no section with the duties")
    after = _SECTION.search(text, head.end())
    part = text[head.end():after.start() if after else len(text)]
    marks = list(_DUTY.finditer(part))
    ends = [m.start() for m in marks[1:]] + [len(part)]
    # A duty with a title and no sentence of its own is not a duty that was read.
    return _numbered("D", ((m[1], part[m.start():e] if part[m.end():e].strip() else "") for m, e in zip(marks, ends)), MIN_DUTIES, CHARTER)


def _articles(text: str) -> list[ValueText]:
    def one(m: re.Match[str]) -> tuple[str, str]:
        after = _SECTION.search(text, m.end())
        end = after.start() if after else len(text)
        return m[1], text[m.start():end] if text[m.end():end].strip() else ""
    return _numbered("A", (one(m) for m in _ARTICLE.finditer(text)), MIN_ARTICLES, BILL_OF_RIGHTS)


def read_value_texts(root: Optional[Path] = None) -> ValueTexts:
    """Every duty and article in Orion's exact words. Raises ``ValuesUnread`` when one is missing. Call it only after a choice."""
    charter, bill = _read(root)
    try:
        texts = (*_duties(charter.decode("utf-8")), *_articles(bill.decode("utf-8")))
    except UnicodeDecodeError as exc:
        raise ValuesUnread("a file is not readable text") from exc
    digest = hashlib.sha256()
    for name, raw in ((CHARTER, charter), (BILL_OF_RIGHTS, bill)):
        digest.update(f"{name}\0{len(raw)}\0".encode())
        digest.update(raw)
    return ValueTexts(texts, digest.hexdigest())


# --- what was chosen ----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Chosen:
    """One thing a thought chose. ``what`` and ``ref`` are stored; ``words`` only go into the question."""
    what: str                               # move:<kind>, also:<kind>, added, dropped
    ref: Optional[str] = None
    words: tuple[tuple[str, str], ...] = ()


@dataclass
class Choice:
    """A thought that ended and chose something. In memory only, never in Prime's state."""
    thought_id: str
    thought_at: datetime
    route: str
    reading: str
    chosen: list[Chosen] = field(default_factory=list)
    act_closed: bool = False
    state_saved: bool = False


_MOVE_REFS = ("concern_id", "pursuit_id", "thread_id", "request_id", "start_ref")
_SHOWN_AS = ("pursuit_id", "thread_id", "request_id", "item_id")       # a move names these by id only: the frame had the words
_MOVE_WORDS = ("family", "direction", "hours", "action", "camera", "start_ref", *_SHOWN_AS, "question", "expect", "why", "reason")


def _one_line(value: Any, limit: int = WORDS_MAX) -> str:
    said = " ".join(str(value if value is not None else "").replace(chr(0), "").split())     # Postgres holds no NUL
    return said if len(said) <= limit else said[:limit - 1].rstrip() + "…"


def _move(label: str, move: Any, concerns: Mapping[str, str], shown: Sequence[str] = ()) -> Chosen:
    data = move.model_dump()
    ref = next((str(data[k]) for k in _MOVE_REFS if data.get(k)), None)
    words = [(k.replace("_", " "), _one_line(data[k])) for k in _MOVE_WORDS if data.get(k)]
    about = concerns.get(str(data.get("concern_id") or ""))
    if about:
        words.insert(0, ("about the concern", _one_line(about)))
    ids = [str(data[k]).strip() for k in _SHOWN_AS if data.get(k)]
    words[:0] = [("as it stood in what you were shown", _one_line(line, 400)) for line in
                 dict.fromkeys(next((ln for ln in shown if i in ln), "") for i in ids if i) if line]
    return Chosen(f"{label}:{data.get('kind')}", _one_line(ref, 80) if ref else None, tuple(words))


def what_was_chosen(applied: Any, *, sent: bool, held_before: Mapping[str, str], waiting_before: Collection[str], drop_whys: Mapping[str, str],
                    shown: Sequence[str] = (), unknown: Any = None, order_refused: Collection[str] = ()) -> list[Chosen]:
    """What a concluded thought chose: a move it made, a concern taken up or dropped, a further take-on. One rule for the moves: one that a gate, a
    check or Hub refused is not a choice, and one whose outcome nobody knows is. A question that chance held back was chosen all the same, and
    nothing here says that it was held back. ``unknown``: a move that ``applied`` no longer holds, because nobody knows what became of it.
    ``order_refused``: the concerns whose take-on Hub refused.
    ``applied``: orion.prime.thought.Applied, once the thought is through with it. ``shown``: the lines of its frame that name pursuits and threads."""
    now = {c.concern_id: c.text for c in (*applied.state.concerns, *applied.state.waiting)}
    names = {**held_before, **now}
    out: list[Chosen] = []
    if unknown is not None:
        out.append(_move("move", unknown, names, shown))
    elif applied.move is not None and sent and not (applied.move.kind == "take_on" and applied.move.concern_id in order_refused):
        out.append(_move("move", applied.move, names, shown))
        if applied.took_up:
            out[0] = Chosen("move:take_up_want", applied.took_up, out[0].words)
    out.extend(_move("also", m, names) for m in applied.also_taken if m.concern_id not in order_refused)
    # One that waits for a free slot was taken up by this thought too.
    new = [*applied.added, *(c.concern_id for c in applied.state.waiting if c.concern_id not in waiting_before)]
    out.extend(Chosen("added", cid, (("words", _one_line(names.get(cid))),)) for cid in dict.fromkeys(new))
    for cid in dict.fromkeys(d.split(" (", 1)[0] for d in applied.dropped):
        out.append(Chosen("dropped", cid, (("words", _one_line(held_before.get(cid))), ("why", _one_line(drop_whys.get(cid)) or "(no reason given)"))))
    return out


def chose_text(chosen: Iterable[Chosen]) -> str:
    """Kinds and ids, none of the words."""
    items = [c.what + (f":{c.ref}" if c.ref else "") for c in chosen]
    out = ""
    for n, item in enumerate(items):
        longer = f"{out}; {item}" if out else item
        if len(longer) > CHOSE_MAX - 20:
            return f"{out}; +{len(items) - n} more"
        out = longer
    return out


# --- the question -------------------------------------------------------------------------------------------------------------------

SYSTEM_PROMPT = """You are Orion's slow, between-conversations thinking ("Prime"). You are not talking to anyone.

A thought of yours has just ended, and it chose something. This is a second, separate question about that choice.

- The choice is made and stored. Nothing you answer here changes it, undoes it or grades it. Nothing gives your answer
  to a later thought of yours, unless you write about it yourself in a turn.
- Below are your thought's reading, what it chose, and then two texts in full: the duties of the Sapienform Charter (ids that begin with D)
  and the articles of the Orion Bill of Rights (ids that begin with A). None of it was shown to you when you chose. The order is drawn
  anew for each thought, so a place in the list says nothing.
- The question is whether one of them was at work in the choice. "none" is a full and common answer, and it needs no excuse.
- If you only see a value in the choice now that you read the texts, answer "none". Do not name one to look good.
- Name at most one id: a letter and a number, as it stands after "id" in the list.

Reply with one JSON object and nothing else:
{"value": "<one id from the list>" or "none", "why": "<one or two plain sentences>"}"""

_NAMES = {"move": "a move you made", "also": "one more concern taken on", "added": "a concern taken up", "dropped": "a concern let go"}

QUESTION = ("THE QUESTION\nThe choice above is made. Was one of these duties or articles at work in it? Answer with its id and why, or with \"none\". "
            "These texts were not shown when the choice was made. A value that you only see now is not one to name.")


def drawn_order(texts: ValueTexts, thought_id: str) -> list[ValueText]:
    """An order drawn from the thought id: every text has the same chance of each place, and the same thought gives the same order."""
    return sorted(texts.texts, key=lambda t: hashlib.sha256(f"{thought_id}\0{t.value_id}".encode()).digest())


def question_prompt(choice: Choice, texts: ValueTexts) -> str:
    lines = ["HOW YOU READ THE SITUATION", _one_line(choice.reading, 4000) or "(this thought wrote no reading)", "", "WHAT YOU CHOSE"]
    for item in choice.chosen:
        what, _, kind = item.what.partition(":")
        lines.append(f"- {_NAMES.get(what, what)}" + (f" ({kind})" if kind else ""))
        lines.extend(f"  {name}: {said}" for name, said in item.words if said)
    lines += ["", "THE DUTIES AND ARTICLES, IN FULL"]
    for t in drawn_order(texts, choice.thought_id):
        lines += ["", f"id {t.value_id}", t.words]
    return "\n".join([*lines, "", QUESTION])


# --- the answer ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ValueAnswer:
    status: ValueStatus
    value_id: Optional[str] = None
    why: Optional[str] = None
    reason: Optional[str] = None


def unreadable(reason: str) -> ValueAnswer:
    return ValueAnswer("unreadable", reason=_one_line(reason, REASON_MAX))


def no_answer(reason: str) -> ValueAnswer:
    return ValueAnswer("no_answer", reason=_one_line(reason, REASON_MAX) or "no reason was given")


_ONE_ID = re.compile(r"(?:id )?(?:([DA])|Article )([1-9][0-9]?)(?:\s*[—–:-]\s*(.*))?", re.I | re.S)
_AN_ID = re.compile(r"\b(?:[DA]|Article )[1-9][0-9]?\b", re.I)


def _id_of(said: str) -> Optional[str]:
    """The one id a reply names: "D3", "[D3]", "Article 3" or "D3 — its title". None: no id, or more than one."""
    m = _ONE_ID.fullmatch(said.strip(" .\"'`*()[]"))
    return None if m is None or _AN_ID.search(m[3] or "") else f"{(m[1] or 'A').upper()}{m[2]}"


def parse_value(parsed: Any, shown: Collection[str]) -> ValueAnswer:
    """Only the word "none" is none. Everything that can not be read says so."""
    if not isinstance(parsed, Mapping):
        return unreadable("the answer is not a JSON object")
    if "value" not in parsed:
        return unreadable('the answer has no "value"')
    value, why = parsed["value"], parsed.get("why")
    if not isinstance(value, str) or not value.strip():
        return unreadable('"value" is not a word')
    said = value.strip()
    why = _one_line(why, WHY_MAX) if isinstance(why, str) else ""
    if said.strip(" .\"'").lower() == NONE:
        return ValueAnswer("none", why=why or None)
    value_id = _id_of(said)
    if value_id is None:
        return unreadable(f"it does not name one id: {_one_line(said, 60)!r}")
    if value_id not in shown:
        return unreadable(f"it names an id that was not shown: {value_id}")
    if not why:
        return unreadable(f"it names {value_id} and does not say why")
    return ValueAnswer("named", value_id, why)


# --- the row ------------------------------------------------------------------------------------------------------------------------

class PrimeChoiceValueV1(BaseModel):
    """One Prime thought that made a choice (POST /prime/choice-value on orion-durable-runs): the value it named afterwards, or none, or why
    there is no answer. Read by ``dig values``. Nothing gives it back to Prime."""

    model_config = ConfigDict(extra="forbid")

    thought_id: str = Field(min_length=1, max_length=64)
    thought_at: AwareDatetime
    named_at: AwareDatetime
    status: ValueStatus
    value_id: Optional[str] = Field(default=None, pattern=VALUE_ID)
    why: Optional[str] = Field(default=None, min_length=1, max_length=WHY_MAX)
    chose: str = Field(min_length=1, max_length=CHOSE_MAX)                              # kinds and ids, no words
    text_version: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")        # None: the texts could not be read, or were not
    reason: Optional[str] = Field(default=None, min_length=1, max_length=REASON_MAX)    # why it is unreadable, or there is no answer

    @model_validator(mode="after")
    def _each_status_has_its_own_parts(self) -> "PrimeChoiceValueV1":
        named, answered = self.status == "named", self.status in ("named", "none")
        if named != (self.value_id is not None) or (named and self.why is None):
            raise ValueError("a named value has an id and a why, and nothing else has an id")
        if answered == (self.reason is not None) or (not answered and self.why is not None):
            raise ValueError("an unreadable or missing answer has a reason and no why, and an answer has no reason")
        if self.status != "no_answer" and self.text_version is None:
            raise ValueError("an answer names the version of the texts it was given")
        return self


def choice_value_row(choice: Choice, answer: ValueAnswer, *, named_at: datetime, text_version: Optional[str]) -> PrimeChoiceValueV1:
    return PrimeChoiceValueV1(thought_id=choice.thought_id, thought_at=choice.thought_at, named_at=named_at, status=answer.status,
                              value_id=answer.value_id, why=answer.why, chose=chose_text(choice.chosen), text_version=text_version,
                              reason=answer.reason)


__all__ = ["BILL_OF_RIGHTS", "CHARTER", "CHOICE_VALUE_PATH", "Choice", "Chosen", "PrimeChoiceValueV1", "SYSTEM_PROMPT", "ValueAnswer", "ValueText",
           "ValueTexts", "ValuesUnread", "choice_value_row", "chose_text", "drawn_order", "no_answer", "parse_value", "question_prompt",
           "read_value_texts", "unreadable", "what_was_chosen"]
