"""Anchor file loading, runtime voice sha256 verification, challenge selection, and second reading.

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md (sections 4 and 6).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import yaml

ANCHORS_PATH = Path(__file__).resolve().parents[2] / "config" / "curiosity" / "wonder_anchors.yaml"
VALID_MOVES = frozenset({"parts", "borrowed", "agreeing", "settled", "vague", "open"})
VALID_SECOND_READINGS = frozenset({"fits", "against", "nothing_to_do_with_it"})


def load_anchors(path: Path | None = None) -> dict[str, Any]:
    data = yaml.safe_load((path or ANCHORS_PATH).read_text(encoding="utf-8")) or {}
    return {
        "version": data.get("version", 1),
        "voices": {str(v["id"]): dict(v) for v in (data.get("voices") or [])},
        "challenges": [dict(c) for c in (data.get("challenges") or [])],
    }


def verify_voice_slice(
    full_text: Optional[str],
    *,
    start: int,
    length: int,
    expected_sha256: str,
) -> Optional[str]:
    """1-based character slice verified against its pinned sha256. Drops the voice on any mismatch."""
    if not full_text or start < 1 or length <= 0:
        return None
    idx = start - 1
    sliced = full_text[idx : idx + length]
    if len(sliced) != length:
        return None
    digest = hashlib.sha256(sliced.encode("utf-8")).hexdigest()
    if digest != expected_sha256.strip().lower():
        return None
    return sliced


def format_voice_quote(who: str, words: str) -> str:
    speaker = "Juniper once said" if who == "juniper" else "You once wrote"
    return f'{speaker}: "{words}"'


def parse_wonder_move(reply: Optional[str]) -> str:
    """Parse one move from wonder_move output. Any failure or unknown word falls back to ``open``."""
    text = (reply or "").strip().lower()
    if not text:
        return "open"
    first = re.split(r"[\s.,:;!?]+", text)[0]
    if first in VALID_MOVES:
        return first
    for move in ("parts", "borrowed", "agreeing", "settled", "vague", "open"):
        if re.search(rf"\b{move}\b", text):
            return move
    return "open"


def pick_challenge(
    anchors: Mapping[str, Any],
    *,
    move: str,
    recent_challenge_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Pick the least-recently-used challenge for ``move`` (falls back to ``open``)."""
    challenges = [dict(c) for c in (anchors.get("challenges") or [])]
    matching = [c for c in challenges if str(c.get("for")) == move]
    if not matching:
        matching = [c for c in challenges if str(c.get("for")) == "open"] or challenges
    if not matching:
        return {"id": "other-side", "for": "open", "words": "Take the side you have been avoiding, and go as far with it as you honestly can."}

    # recent_challenge_ids is newest first; lower index = more recent, so we want the highest index (or unused).
    last_pos: dict[str, int] = {}
    for idx, cid in enumerate(recent_challenge_ids):
        if cid not in last_pos:
            last_pos[cid] = idx

    def _lru_key(c: Mapping[str, Any]) -> tuple[int, int, str]:
        cid = str(c["id"])
        if cid not in last_pos:
            return (0, 0, cid)  # never used comes first
        return (1, -last_pos[cid], cid)  # higher index (older) comes before lower index (newer)

    return min(matching, key=_lru_key)


def second_reading_prompt(*, holds: str, so: str, choice_words: str) -> str:
    """Separate reading of one position and one choice: no names, no history (section 4)."""
    return (
        "Read one stated position and one later choice. Answer with one phrase only: "
        "fits, against, or nothing to do with it.\n\n"
        f"Position: {holds}\n"
        f"How it would show: {so or 'nothing named'}\n"
        f"Later choice: {choice_words}"
    )


def parse_second_reading(reply: Optional[str]) -> Optional[str]:
    """Parse ``fits``, ``against``, or ``nothing_to_do_with_it``. Returns None on failure so it is retried."""
    text = (reply or "").strip().lower()
    if not text:
        return None
    if "nothing to do with it" in text or "nothing_to_do_with_it" in text:
        return "nothing_to_do_with_it"
    m = re.match(r"^(fits|against)\b", text)
    if m:
        return m.group(1)
    hits = [w for w in ("fits", "against") if re.search(rf"\b{w}\b", text)]
    if len(hits) == 1:
        return hits[0]
    return None
