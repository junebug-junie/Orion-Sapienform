"""How much Orion looked up before they saved an answer, and whether a mark came up. Read from the claude transcript of the turn.

The transcript is the one record that keeps the whole commands and results: Hub's step rows cut them short (Orion's first review of
PR #6062). ``dig look-back write`` runs inside that same turn, so its own running call must be in the transcript it reads. When it is
not, this is another conversation or a record that lags, and the answer is "not known", never a guess.

What is kept is a number, one of yes / another_act / no / cannot_tell, and on a second asking whether the first answer came up. Never which
commands, never a result."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

from orion.harness.session_resume import _read, _registry_path, find_transcript, session_id_for
from orion.look_back.core import LEDGER_FILE, NOTE_COVERED, OWN_WORDS_FOLLOW, Known
from orion.schemas.look_back_run import LOOK_BACK_TAG_PREFIX, look_back_run_id

#: "yes": a mark of the act Orion was asked about. "another_act": marks came up, and each one was another act's.
Touched = Literal["yes", "another_act", "no", "cannot_tell"]
RUN_SUFFIXES = ("", "-a2")                # the day's run, and its one retry (services/orion-durable-runs/app/look_back_poll.py)
WAIT_S = 3.0
MAX_GENERATIONS = 50

#: Tool calls that look nothing up.
_NOT_A_LOOK = frozenset({"TodoWrite", "ToolSearch"})
#: A helper's own commands are in another file.
_HELPERS = frozenset({"Task", "Agent"})
_NAMES = ("realized_nats|surprise_nats|surprise_kind|outcome_value|signed_excess|prediction_error|observed_delta|posterior_mean|claim_upheld|was_used"
          "|used_by|downstream_use|outcome_note")
_TABLES = "act_downstream_use|curiosity_run_outcomes|substrate_action_outcomes|temporal_self_event|grammar_acts|experience_use|act_closed"
_NAMED = re.compile(rf"(?i)(?:{_NAMES}|{_TABLES})")
#: A name with nothing beside it shows no mark: that is how a covered one reads.
_EMPTY = re.compile(rf"(?i)(?:{_NAMES})\\*[\"']?\s*[:=]\s*(?:null|none)\b")
#: A covered close note, as the view and the act lookup print it: no mark. Orion's own words after it are none either.
_COVERED_NOTE = re.compile(rf"(?i)(?:outcome_note\\*[\"']?\s*[:=]\s*\\*[\"']?|close note: ){re.escape(NOTE_COVERED)}(?:{re.escape(OWN_WORDS_FOLLOW)})?")
#: A mark beside its value: JSON, name=value, the act lookup's "outcome 1.0 (resolver)", or a close note, which is code's word on how it went.
_VALUE = re.compile(rf"(?i)(?:{_NAMES})\\*[\"']?\s*[:=]\s*\\*[\"']?(?:-?\d|true|false)|\boutcome -?\d[\d.]* \("
                    r"|\boutcome_note\\*[\"']?\s*[:=]\s*\\*[\"']?(?!null\b|none\b)\w|^close note: \S")
#: Whose a mark is. A record's own act id counts first, then its run id, then the first act it names. A surprise or an error on a record that
#: names none can be a prediction's or a belief's.
_ID = r"act_[0-9a-f]{24}(?![0-9a-f])"
_OWNER = [re.compile(p) for p in (rf"(?<![a-zA-Z_])act_id\\*[\"']?\s*[:=]\s*\\*[\"']?({_ID})",
                                  r"(?<![a-zA-Z_])run_id\\*[\"']?\s*[:=]\s*\\*[\"']?(?!null\b|none\b)([\w:.-]+)", rf"({_ID})")]
#: The act lookup's first line. Its outcome stands on the next one, without the id (orion/refs.py).
_LOOKUP = re.compile(rf"act ({_ID}):")
_LOOKUP_OUTCOME = re.compile(r"\boutcome -?\d[\d.]* \(|^close note: ")
#: How a page tells the same marks in words (orion/orion_day/temporal_core.py, the organ round-up), and the reads that open such a page.
_TOLD = re.compile(r"(?i)\bheld\b|\bdid not hold\b|\bnats\b|\bgraded outcome|\bungraded\b|\buse rate|\bgoodhart")
_PAGES = re.compile(r"(?i)orion[-_]day|day[-_]letter|dream[-_]day|temporal_self_day|\borion\.dig\b[^\n|;&]*\s(?:organs|days)\b")
_CUT = re.compile(r"(?i)persisted-output|output too large|truncated|characters? (?:cut|omitted)|chars elided")
#: What stands in an answer is words, not a command, so it is taken out before a command is read.
_HEREDOC = re.compile(r"(<<-?[ \t]*['\"]?(\w+)['\"]?[^\n]*)\n.*?^[ \t]*\2[ \t]*$", re.S | re.M)
#: What can stand before a save and looks nothing up.
_LEAD = r"\s*(?:(?:cd[ \t]+(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s;&]+)|set[ \t]+[-+]\w+|export[ \t]+[^\s;&\x60(]+|\#[^\n]*)[ \t]*(?:&&|;|\n)\s*)*"
_WRITE = r"(?:[A-Z_][A-Z0-9_]*=\S+\s+)*(?:\S*/)?python[\d.]*(?:\s+-P)?\s+-m\s+orion\.dig\s+look-back\s+write\s+[\"']?(\d+)[\"']?"
#: Where a command can start. A save that is only named, in a grep or inside quotes, is none.
_SAVES = re.compile(rf"(?:^|[\n;&|(])[ \t]*{_WRITE}")
_FIRST = re.compile(rf"{_LEAD}{_WRITE}")
_INTO = r"(?:[ \t]*(?:<<-?[ \t]*['\"]?\w+['\"]?|\d?>&\d|&?\d?>>?[ \t]*[\w./-]+))*"
_ONLY_SAVES = re.compile(rf"{_LEAD}(?:(?:{_WRITE}{_INTO}|true|echo\b[^\n;|&\x60(]*)[ \t]*(?:;|&&|\|\||\n|$)\s*)+")


#: The files that hold what Orion answered before, named in a command. ``dig look-back`` holds that answer back itself.
_ANSWER_FILES = re.compile(rf"{re.escape(LEDGER_FILE.split('.')[0])}|\blook_back\b|/self/?(?:\*|\s|$)")
PASSAGE = 40           # so many characters in a row of an earlier answer are that answer; a shorter one counts as a whole, from 16 on
SHORTEST = 16


@dataclass(frozen=True)
class Lookups:
    count: Optional[int]
    marks: Touched
    earlier: Optional[Known] = None      # None: nobody asked, because this is no second asking


NOT_KNOWN = Lookups(None, "cannot_tell", "cannot_tell")


@dataclass
class _Call:
    name: str
    input: dict[str, Any]
    result: Optional[str] = None

    @property
    def _command(self) -> str:
        return _HEREDOC.sub(r"\1", str(self.input.get("command") or "")) if self.name == "Bash" else ""

    @property
    def only_saves(self) -> bool:
        """It saves one or more answers and does nothing else."""
        return _SAVES.search(self._command) is not None and _ONLY_SAVES.fullmatch(self._command) is not None

    def is_saving(self, n: int) -> bool:
        """It runs now, and a save of number ``n`` is in it, whatever else is."""
        return self.result is None and n in map(int, _SAVES.findall(self._command))

    def starts_with_save(self, n: int) -> bool:
        m = _FIRST.match(self._command)
        return m is not None and int(m.group(1)) == n


def _text(content: Any) -> str:
    """What was read, its line breaks kept: inside JSON a line's first word would be stuck to the n of \\n."""
    if isinstance(content, list):
        return "\n".join(b["text"] if isinstance(b, dict) and isinstance(b.get("text"), str) else _text(b) for b in content)
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)


def _records(text: str) -> list[str]:
    """The rows of a JSON answer, or the lines of any other text."""
    try:
        data = json.loads(text)
    except ValueError:
        return re.split(r"\n|\}\s*,\s*(?=\{)", text)
    if isinstance(data, dict):
        rows = [k for k, v in data.items() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)]
        key = rows[0] if rows and not {"act_id", "run_id"} & data.keys() else None       # a list inside one act's own row is part of that row
        data = [data] if key is None else [*data[key], {k: v for k, v in data.items() if k != key}]
    return [json.dumps(x, ensure_ascii=False) for x in data] if isinstance(data, list) else [text]


def _marks_in(c: _Call, mine: set[str]) -> Touched:
    """"cannot_tell" for no result, a cut one, a helper's, and for a mark, or words that tell one, that names no act or run."""
    if c.result is None or c.name in _HELPERS or _CUT.search(c.result):
        return "cannot_tell"
    given = "\n".join(_text(v) for v in c.input.values())
    unsure, another, looked_up = bool(_PAGES.search(given)), False, None
    for rec in _records(c.result):
        first = _LOOKUP.match(rec)
        looked_up = first.group(1) if first else looked_up
        rec = _COVERED_NOTE.sub("", rec)
        if _VALUE.search(rec):
            owner = next((m.group(1) for m in (p.search(rec) for p in _OWNER) if m), looked_up if _LOOKUP_OUTCOME.search(rec) else None)
            if owner in mine:
                return "yes"
            if owner is None or any(i in rec for i in mine):
                unsure = True
            else:
                another = True
        elif _NAMED.search(_EMPTY.sub("", rec)) or _TOLD.search(rec):
            unsure = True
    if unsure or (_NAMED.search(given) and not another):
        return "cannot_tell"
    return "another_act" if another else "no"


def read_calls(path: Path) -> dict[str, _Call]:
    """Every tool call of one transcript, by its id, with its result once there is one. A line still being written is skipped."""
    calls: dict[str, _Call] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
        if '"tool_' not in line:
            continue
        try:
            blocks = (json.loads(line).get("message") or {}).get("content")
        except (ValueError, AttributeError):
            continue
        for b in blocks if isinstance(blocks, list) else []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use":
                calls.setdefault(str(b.get("id")), _Call(str(b.get("name")), b.get("input") if isinstance(b.get("input"), dict) else {}))
            elif b.get("type") == "tool_result" and str(b.get("tool_use_id")) in calls:
                calls[str(b["tool_use_id"])].result = _text(b.get("content") or "")
    return calls


def step_calls(home: Path, resume_key: str) -> Optional[dict[str, _Call]]:
    """The calls of one step's sessions, all its restarts. None: that step never ran. A transcript that is gone raises."""
    record = _read(_registry_path(home, resume_key))
    if not record:
        return None
    last = record.get("generation")
    if not isinstance(last, int) or not 0 <= last < MAX_GENERATIONS:
        raise FileNotFoundError(f"no session number for {resume_key}")
    calls: dict[str, _Call] = {}
    for generation in range(last + 1):
        path = find_transcript(home, session_id_for(resume_key, generation))
        if path is None:
            raise FileNotFoundError(f"no transcript of {resume_key} number {generation}")
        calls.update(read_calls(path))
    return calls


def _plain(text: str) -> str:
    """Letters and digits only, so quoting, line breaks and JSON escapes make no difference."""
    text = re.sub(r"\\+u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), str(text or ""))
    return " ".join(re.findall(r"\w+", re.sub(r"\\+[nrt]", " ", text).lower()))


def _passages(words: Sequence[str], known: Sequence[str]) -> list[str]:
    """What shows the earlier answer: its ids, and each stretch of its words that does not also stand in ``known``."""
    seen_anyway = "\n".join(_plain(k) for k in known)
    out = []
    for text in map(_plain, words):
        parts = [text[i:i + PASSAGE] for i in range(0, len(text), PASSAGE)] if len(text) >= PASSAGE else [text]
        out += [p for p in parts if len(p) >= (PASSAGE if len(text) >= PASSAGE else SHORTEST) and p not in seen_anyway]
    return out


def _earlier_in(c: _Call, passages: Sequence[str]) -> Known:
    shown = _plain(c.result or "")
    if any(p in shown for p in passages):
        return "yes"
    given = "\n".join(_text(v) for v in c.input.values())
    unsure = c.result is None or c.name in _HELPERS or _CUT.search(c.result) or _ANSWER_FILES.search(given)
    return "cannot_tell" if unsure else "no"


def summarize(calls: dict[str, _Call], act_id: str, run_id: Optional[str] = None, *, earlier: Optional[Sequence[str]] = None,
              known: Sequence[str] = (), work: Sequence[str] = (), n: int = 0) -> Lookups:
    mine = {act_id, run_id, *work} - {None, ""}
    # What stands behind the running save in its own command has not run yet, so nothing was looked up there.
    looked = [c for c in calls.values() if not c.only_saves and c.name not in _NOT_A_LOOK and not (c.is_saving(n) and c.starts_with_save(n))]
    seen = {_marks_in(c, mine) for c in looked}
    again: Optional[Known] = None
    if earlier is not None:
        passages = _passages(earlier, known)
        told = {_earlier_in(c, passages) for c in looked}
        again = "cannot_tell" if not passages else next((t for t in ("yes", "cannot_tell") if t in told), "no")
    return Lookups(len(looked), next((t for t in ("yes", "cannot_tell", "another_act") if t in seen), "no"), again)


def of_answer(home: Path, day: date, n: int, act_id: str, run_id: Optional[str] = None, *, earlier: Optional[Sequence[str]] = None,
              known: Sequence[str] = (), work: Sequence[str] = (), wait_s: float = WAIT_S) -> Lookups:
    """What the turn that is saving number ``n`` right now looked up so far. ``act_id``, ``run_id``: the act it was asked about; ``work``: the acts that were its work.
    ``earlier``: on a second asking, the ids and words of the first answer (core.earlier_words); ``known``: texts Orion was given anyway."""
    end = time.monotonic() + wait_s
    keys = [f"{look_back_run_id(day)}{suffix}:{LOOK_BACK_TAG_PREFIX}{n}" for suffix in RUN_SUFFIXES]
    while True:
        try:
            ran = [c for c in (step_calls(home, k) for k in keys) if c is not None]
        except (OSError, ValueError):
            return NOT_KNOWN
        if not ran:
            return NOT_KNOWN
        calls = {k: v for part in ran for k, v in part.items()}
        saving = [c for c in ran[-1].values() if c.is_saving(n)]
        if saving and not all(c.only_saves or c.starts_with_save(n) for c in saving):
            return NOT_KNOWN                   # something stands before the save in its own command, and what it showed is not in the record yet
        if saving:
            return summarize(calls, act_id, run_id, earlier=earlier, known=known, work=work, n=n)
        if time.monotonic() >= end:
            return NOT_KNOWN
        time.sleep(0.2)
