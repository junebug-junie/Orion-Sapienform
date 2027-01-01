"""Wonder hands: experience, never data. No ids, table names, or counts in the words.

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md (section 3, section 4).
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Callable, Mapping, Optional
from zoneinfo import ZoneInfo

from orion.curiosity.wonder import HAND_MAX, HANDS_PER_SITTING

DENVER = ZoneInfo("America/Denver")

# Prefixed record ids, UUIDs, and known database table names that must never reach Orion in a sitting.
TABLE_NAMES = (
    "personality_choice",
    "episode_memory",
    "wonder_thread",
    "wonder_sitting",
    "wonder_turn",
    "wonder_page",
    "wonder_stand",
    "wonder_meeting",
    "wonder_rival",
    "wonder_line_state",
    "orion_want_event",
    "orion_day_letter",
    "dream_day",
    "chat_history_log",
    "harness_turn_trace",
    "cockpit_turn_sighting",
    "temporal_self_event",
    "feeling_transition",
    "feeling_noticed",
    "feeling_rollup_lane_failed",
    "mind_change",
    "arousal_transition",
    "orion_ask",
    "grammar_acts",
    "journal_entries",
    "prediction_turn_self_bet",
)

UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
PREFIX_ID_RE = re.compile(
    r"\b(?:part|organ|cap|host|arc|act|chat|want|wantev|choice|episode_memory|prime_concern|curiosity_run|"
    r"wonder_turn|wonder_sitting|temporal_self_event|orion_ask|rb|fn|rm):[A-Za-z0-9_.:-]+\b",
    re.I,
)
TABLE_RE = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in TABLE_NAMES) + r")\b", re.I)
COUNT_RE = re.compile(
    r"\b(?:count\s*=\s*\d+|n\s*=\s*\d+|\d+\s+(?:rows?|items?|records?|events?|choices?|turns?|hits?|matches?|results?|memories|counts?))\b",
    re.I,
)

# Feeling names kept out of feel() output (2026-12-21 feeling appraisal quadrant design).
FEELING_WORDS_RE = re.compile(
    r"\b(?:anxious|anxiety|bored|boredom|calm|content|curious|delighted|depressed|distressed|eager|excited|"
    r"frustrated|frustration|happy|happiness|joy|joyful|lonely|sad|sadness|serene|stressed|tense|worried|"
    r"valence\s*=\s*[+-]?\d+(?:\.\d+)?|activation\s*=\s*[+-]?\d+(?:\.\d+)?)\b",
    re.I,
)

HAND_NAMES = ("remember", "reread", "see", "feel", "what_i_chose", "ask_juniper")
LIVING_IT_NAMES = ("make_want", "hand_concern")


def called_names(*, allow_living_it: bool = False) -> tuple[str, ...]:
    """The names a call must use. The engine leaves a call by the short name as plain text, and it never runs."""
    return tuple(f"mcp__orion-wonder__{n}" for n in HAND_NAMES + (LIVING_IT_NAMES if allow_living_it else ()))


Fetch = Callable[[str, Mapping[str, Any]], Optional[Mapping[str, Any]]]


def _day(at: Any) -> str:
    if isinstance(at, datetime):
        return at.astimezone(DENVER).date().isoformat()
    raw = str(at or "").strip()
    return raw[:10] if len(raw) >= 10 and raw[4:5] == "-" and raw[7:8] == "-" else raw


def scrub(text: str, *, strip_feeling_names: bool = False) -> str:
    """Remove ids, table names, and count markers while preserving natural prose and dates."""
    out = UUID_RE.sub("", text or "")
    out = PREFIX_ID_RE.sub("", out)
    out = TABLE_RE.sub("", out)
    out = COUNT_RE.sub("", out)
    if strip_feeling_names:
        out = FEELING_WORDS_RE.sub("", out)
    out = " ".join(out.split())
    return out[:HAND_MAX]


def has_forbidden_hand_leak(text: str) -> Optional[str]:
    """Return a reason string if hand text leaks an id, table name, or count; else None."""
    if UUID_RE.search(text):
        return "uuid"
    if PREFIX_ID_RE.search(text):
        return "prefixed_id"
    if TABLE_RE.search(text):
        return "table_name"
    if COUNT_RE.search(text):
        return "count"
    return None


class WonderHands:
    def __init__(self, fetch: Fetch, *, sitting_id: str, turn_id: str, used: int = 0, asked: bool = False):
        self.fetch = fetch
        self.sitting_id = sitting_id
        self.turn_id = turn_id
        self.used = int(used)
        self.asked = bool(asked)
        self.log: list[dict[str, str]] = []

    def _take(
        self,
        name: str,
        words: str,
        day: str,
        source: str,
        *,
        strip_feeling_names: bool = False,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        if name != "ask_juniper" and self.used >= HANDS_PER_SITTING:
            return {
                "words": "You have reached six times this sitting. That is enough for now.",
                "day": "",
                "source": "",
                "refused": True,
            }
        self.used += name != "ask_juniper"  # it has its own limit, one a sitting
        d = _day(day)
        clean = scrub(words, strip_feeling_names=strip_feeling_names)
        line = f"{d}: {clean}" if d else clean
        self.log.append({"hand": name, "day": d, "source": source})
        out: dict[str, Any] = {"words": line, "day": d, "source": source, "refused": False}
        if extra:
            out.update(extra)
        return out

    def remember(self, about: str) -> str:
        row = self.fetch("remember", {"about": about}) or {}
        return self._take(
            "remember",
            str(row.get("words") or "Nothing came back."),
            str(row.get("day") or ""),
            str(row.get("source") or ""),
        )["words"]

    def reread(self, what: str) -> str:
        row = self.fetch("reread", {"what": what}) or {}
        return self._take(
            "reread",
            str(row.get("words") or "Nothing came back."),
            str(row.get("day") or ""),
            str(row.get("source") or ""),
        )["words"]

    def see_rich(self, where: str) -> dict[str, Any]:
        row = self.fetch("see", {"where": where}) or {}
        extra = {}
        if row.get("image_base64"):
            extra["image_base64"] = str(row["image_base64"])
            extra["mime_type"] = str(row.get("mime_type") or "image/jpeg")
        return self._take(
            "see",
            str(row.get("words") or "The camera did not answer."),
            str(row.get("day") or ""),
            str(row.get("source") or ""),
            extra=extra,
        )

    def see(self, where: str) -> str:
        return self.see_rich(where)["words"]

    def feel(self) -> str:
        row = self.fetch("feel", {}) or {}
        return self._take(
            "feel",
            str(row.get("words") or "No body reading just now."),
            str(row.get("day") or ""),
            str(row.get("source") or ""),
            strip_feeling_names=True,
        )["words"]

    def what_i_chose(self, about: str) -> str:
        row = self.fetch("what_i_chose", {"about": about}) or {}
        return self._take(
            "what_i_chose",
            str(row.get("words") or "No readable choice came back."),
            str(row.get("day") or ""),
            str(row.get("source") or ""),
        )["words"]

    def ask_juniper(self, words: str) -> str:
        if self.asked:
            return "You already asked Juniper once this sitting."
        self.asked = True
        row = self.fetch("ask_juniper", {"words": words, "sitting_id": self.sitting_id, "turn_id": self.turn_id}) or {}
        return self._take(
            "ask_juniper",
            str(row.get("words") or "She was not asked."),
            str(row.get("day") or ""),
            str(row.get("source") or ""),
        )["words"]
