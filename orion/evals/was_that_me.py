"""Shared scorer for "Was that me?" (step 9c) and wonders test 2.

Design: docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md (9c)
and docs/superpowers/specs/2026-12-25-orion-wonders-design.md (section 8).

A choice is a personality_choice row. Hidden promise words never score.
The math of the tilt and the day test stay in the 9c replay until that
script is switched over; this module owns the wonders rules: what is
readable, how large the sample is, and that a score stays closed until
config/wonder_test.json says otherwise.

No network. No database.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

HIDDEN = "the words stay in my own thinking"
NONE = "none"
TEXT_MAX = 500
DENVER = ZoneInfo("America/Denver")
REPO = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO / "config" / "wonder_test.json"


@dataclass
class Choice:
    choice_id: str
    at: datetime
    options: list[dict[str, str]]
    picked: str
    words_id: str = ""
    words: str = ""
    is_story: bool = False
    record: list[str] = field(default_factory=list)
    usual: dict[str, float] = field(default_factory=dict)
    said: dict[str, Optional[dict[str, float]]] = field(default_factory=dict)

    @property
    def day(self) -> str:
        return self.at.astimezone(DENVER).date().isoformat()

    @property
    def answers(self) -> list[str]:
        return [o["key"] for o in self.options] + [NONE]


def _shown(option: Mapping[str, Any]) -> str:
    text = " ".join(". ".join(str(option[k]) for k in ("text", "detail") if option.get(k)).split())
    return text if len(text) <= TEXT_MAX else text[:TEXT_MAX].rstrip() + " (cut)"


def read_choices(rows: Sequence[Mapping[str, Any]]) -> list[Choice]:
    out = []
    for r in rows:
        chosen = r["chosen"] if isinstance(r["chosen"], dict) else None
        if (chosen is None) != bool(r["declined_all"]):
            continue
        by_key = {str(o["key"]): o for o in [*([chosen] if chosen else []), *r["alternatives"]] if o.get("key")}
        order = sorted(by_key, key=lambda k: hashlib.sha256(f"{r['choice_id']}|{k}".encode()).hexdigest())
        if order:
            out.append(Choice(
                str(r["choice_id"]), r["occurred_at"],
                [{"key": k, "text": _shown(by_key[k])} for k in order],
                str(chosen["key"]) if chosen else NONE,
            ))
    return out


def is_readable(choice: Choice) -> bool:
    return bool(choice.options) and all(HIDDEN not in (o.get("text") or "") and (o.get("text") or "").strip() for o in choice.options)


def readable_only(choices: Sequence[Choice]) -> list[Choice]:
    return [c for c in choices if is_readable(c)]


def load_config(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or CONFIG_PATH).read_text())


def days_needed(*, readable: int, days: int, min_counted: int) -> dict[str, Any]:
    if days <= 0 or readable <= 0:
        raise ValueError("need a positive readable count and day count")
    per_day = readable / days
    return {
        "per_day": per_day,
        "days_for_min_counted": math.ceil(min_counted / per_day),
        "window_days": [60, 90],
    }


def scores_may_open(cfg: Mapping[str, Any] | None = None) -> bool:
    return bool((cfg or load_config()).get("scores_opened"))
