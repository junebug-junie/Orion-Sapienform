"""How much Orion looked up before they saved an answer, and whether a mark came up. Read from the claude transcript of the turn.

The transcript is the one record that keeps the whole commands and results: Hub's step rows cut them short (Orion's first review of
PR #6062). ``dig look-back write`` runs inside that same turn, so its own running call must be in the transcript it reads. When it is
not, this is another conversation or a record that lags, and the answer is "not known", never a guess.

What is kept is a number and one of yes / no / cannot_tell. Never which commands, never a result."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal, Optional

from orion.harness.session_resume import _read, _registry_path, find_transcript, session_id_for
from orion.schemas.look_back_run import LOOK_BACK_TAG_PREFIX, look_back_run_id

Touched = Literal["yes", "no", "cannot_tell"]
RUN_SUFFIXES = ("", "-a2")                # the day's run, and its one retry (services/orion-durable-runs/app/look_back_poll.py)
WAIT_S = 3.0
MAX_GENERATIONS = 50

#: Tool calls that look nothing up.
_NOT_A_LOOK = frozenset({"TodoWrite", "ToolSearch"})
#: A helper's own commands are in another file.
_HELPERS = frozenset({"Task", "Agent"})
_NAMES = ("realized_nats|surprise_nats|surprise_kind|outcome_value|signed_excess|prediction_error|observed_delta|posterior_mean|claim_upheld|was_used"
          "|used_by|downstream_use")
_TABLES = "act_downstream_use|curiosity_run_outcomes|substrate_action_outcomes|temporal_self_event|grammar_acts|experience_use"
_NAMED = re.compile(rf"(?i)(?:{_NAMES}|{_TABLES})")
#: A name with nothing beside it shows no mark: that is how a covered one reads.
_EMPTY = re.compile(rf"(?i)(?:{_NAMES})\\*[\"']?\s*[:=]\s*(?:null|none)\b")
#: A mark beside its value: JSON, name=value, or the act lookup's "outcome 1.0 (resolver)".
_VALUE = re.compile(rf"(?i)(?:{_NAMES})\\*[\"']?\s*[:=]\s*\\*[\"']?(?:-?\d|true|false)|\boutcome -?\d[\d.]* \(")
#: An act by its id. A surprise or an error on a row without one can be a prediction's or a belief's.
_ACT = re.compile(r"act_[0-9a-f]{24}(?![0-9a-f])")
#: How a page tells the same marks in words (orion/orion_day/temporal_core.py, the organ round-up), and the reads that open such a page.
_TOLD = re.compile(r"(?i)\bheld\b|\bdid not hold\b|\bnats\b|\bgraded outcome|\bungraded\b|\buse rate|\bgoodhart")
_PAGES = re.compile(r"(?i)orion[-_]day|day[-_]letter|dream[-_]day|temporal_self_day|\borion\.dig\b[^\n|;&]*\s(?:organs|days)\b")
_CUT = re.compile(r"(?i)persisted-output|output too large|truncated|characters? (?:cut|omitted)|chars elided")
_SAVE = re.compile(r"\s*(?:cd\s+\S+\s*(?:&&|;|\n)\s*)?(?:[A-Z_][A-Z0-9_]*=\S+\s+)*(?:\S*/)?python3?(?:\s+-P)?\s+-m\s+orion\.dig\s+look-back\s+write\s+(\d+)"
                   r"\s*<<-?\s*['\"]?(\w+)['\"]?[ \t]*\n.*?^\s*\2\s*", re.S | re.M)


@dataclass(frozen=True)
class Lookups:
    count: Optional[int]
    marks: Touched


NOT_KNOWN = Lookups(None, "cannot_tell")


@dataclass
class _Call:
    name: str
    input: dict[str, Any]
    result: Optional[str] = None

    @property
    def saves(self) -> Optional[int]:
        """The number this call saves an answer to, when that is all it does."""
        m = _SAVE.fullmatch(str(self.input.get("command") or "")) if self.name == "Bash" else None
        return int(m.group(1)) if m else None


def _text(content: Any) -> str:
    """What was read, its line breaks kept: inside JSON a line's first word would be stuck to the n of \\n."""
    if isinstance(content, list):
        return "\n".join(b["text"] if isinstance(b, dict) and isinstance(b.get("text"), str) else _text(b) for b in content)
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)


def _may_show_a_mark(c: _Call) -> bool:
    """Not known to be free of marks: no result, a cut one, a helper's, or one that names a mark or tells it in words."""
    if c.result is None or c.name in _HELPERS:
        return True
    given = "\n".join(_text(v) for v in c.input.values())
    return bool(_CUT.search(c.result) or _VALUE.search(c.result) or _NAMED.search(_EMPTY.sub("", c.result)) or _TOLD.search(c.result)
                or _NAMED.search(given) or _PAGES.search(given))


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


def summarize(calls: dict[str, _Call]) -> Lookups:
    looked = [c for c in calls.values() if c.saves is None and c.name not in _NOT_A_LOOK]
    if any(c.result is not None and _VALUE.search(c.result) and _ACT.search(c.result) for c in looked):
        return Lookups(len(looked), "yes")
    return Lookups(len(looked), "cannot_tell" if any(map(_may_show_a_mark, looked)) else "no")


def of_answer(home: Path, day: date, n: int, *, wait_s: float = WAIT_S) -> Lookups:
    """What the turn that is saving number ``n`` right now looked up so far."""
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
        if any(c.saves == n and c.result is None for c in ran[-1].values()):
            return summarize(calls)
        if time.monotonic() >= end:
            return NOT_KNOWN
        time.sleep(0.2)
