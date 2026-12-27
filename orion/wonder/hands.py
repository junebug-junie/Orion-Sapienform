"""Wonder hands: experience, never data. No ids, table names or counts in the words."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Callable, Mapping, Optional
from zoneinfo import ZoneInfo

from orion.curiosity.wonder import HAND_MAX, HANDS_PER_SITTING

DENVER = ZoneInfo("America/Denver")
IDISH = re.compile(r"\b([0-9a-f]{8}-[0-9a-f-]{4,}|[a-z_]{3,}:[0-9a-z_-]{6,}|personality_choice|episode_memory)\b", re.I)
COUNTISH = re.compile(r"\b\d{2,}\b")

Fetch = Callable[[str, Mapping[str, Any]], Optional[Mapping[str, Any]]]


def _day(at: Any) -> str:
    if isinstance(at, datetime):
        return at.astimezone(DENVER).date().isoformat()
    return str(at or "")[:10]


def scrub(text: str) -> str:
    out = IDISH.sub("", text or "")
    out = COUNTISH.sub("", out)
    out = " ".join(out.split())
    return out[:HAND_MAX]


class WonderHands:
    def __init__(self, fetch: Fetch, *, sitting_id: str, turn_id: str):
        self.fetch, self.sitting_id, self.turn_id = fetch, sitting_id, turn_id
        self.used = 0
        self.asked = False
        self.log: list[dict[str, str]] = []

    def _take(self, name: str, words: str, day: str, source: str) -> str:
        if self.used >= HANDS_PER_SITTING:
            return "You have reached six times this sitting. That is enough for now."
        self.used += 1
        line = f"{_day(day)}: {scrub(words)}"
        self.log.append({"hand": name, "day": _day(day), "source": source})
        return line

    def remember(self, about: str) -> str:
        row = self.fetch("remember", {"about": about}) or {}
        return self._take("remember", str(row.get("words") or "Nothing came back."), row.get("day") or "", str(row.get("source") or ""))

    def reread(self, what: str) -> str:
        row = self.fetch("reread", {"what": what}) or {}
        return self._take("reread", str(row.get("words") or "Nothing came back."), row.get("day") or "", str(row.get("source") or ""))

    def see(self, where: str) -> str:
        row = self.fetch("see", {"where": where}) or {}
        return self._take("see", str(row.get("words") or "The camera did not answer."), row.get("day") or "", str(row.get("source") or ""))

    def feel(self) -> str:
        row = self.fetch("feel", {}) or {}
        return self._take("feel", str(row.get("words") or "No body reading just now."), row.get("day") or "", str(row.get("source") or ""))

    def what_i_chose(self, about: str) -> str:
        row = self.fetch("what_i_chose", {"about": about}) or {}
        return self._take("what_i_chose", str(row.get("words") or "No readable choice came back."), row.get("day") or "", str(row.get("source") or ""))

    def ask_juniper(self, words: str) -> str:
        if self.asked:
            return "You already asked Juniper once this sitting."
        self.asked = True
        row = self.fetch("ask_juniper", {"words": words, "sitting_id": self.sitting_id, "turn_id": self.turn_id}) or {}
        return self._take("ask_juniper", str(row.get("words") or "She was not asked."), row.get("day") or "", str(row.get("source") or ""))
