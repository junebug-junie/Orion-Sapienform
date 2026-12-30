"""Weekly map sitting: one offer per week with a two-decline brake (Patch 3).

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (section 8, "Once a week").
Rules:
- Lists loose ends, blank spots, and marked ways BY NAME ONLY.
- NEVER lists reminders that Orion left unanswered.
- One command declines it (`wiki map sitting decline`).
- After two declines in a row, stops until Orion asks (`wiki map sitting ask`).
- Disabled when ORION_WAYS_ENABLED=0.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

from orion.ways.record import ways_enabled

SITTING_FILE = ".map_sitting.json"
SITTING_INTERVAL = timedelta(days=7)
DECLINE_BRAKE = 2


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    return now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)


def _parse_ts(raw: str | None) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def load_sitting_state(root: Path) -> dict[str, Any]:
    path = root / SITTING_FILE
    if not path.is_file():
        return {"last_offered_at": None, "consecutive_declines": 0, "paused_until_asked": False}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                "last_offered_at": data.get("last_offered_at"),
                "consecutive_declines": int(data.get("consecutive_declines") or 0),
                "paused_until_asked": bool(data.get("paused_until_asked")),
            }
    except (OSError, ValueError):
        pass
    return {"last_offered_at": None, "consecutive_declines": 0, "paused_until_asked": False}


def save_sitting_state(root: Path, state: Mapping[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / SITTING_FILE).write_text(json.dumps(dict(state), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sitting_due(
    root: Path,
    *,
    now: datetime | None = None,
    environ: dict[str, str] | None = None,
) -> bool:
    """True when a weekly map sitting may be offered."""
    if not ways_enabled(environ):
        return False
    state = load_sitting_state(root)
    if state["paused_until_asked"] or state["consecutive_declines"] >= DECLINE_BRAKE:
        return False
    last = _parse_ts(state.get("last_offered_at"))
    if last is None:
        return True
    return (_utc_now(now) - last) >= SITTING_INTERVAL


def build_weekly_sitting(
    root: Path,
    *,
    pages_by_slug: Mapping[str, dict[str, Any]],
    clean_slugs: set[str],
    now: datetime | None = None,
    record_offer: bool = True,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build the weekly sitting summary: loose ends, blank spots, and marked ways by name only."""
    if not ways_enabled(environ):
        return {"enabled": False, "loose_ends": [], "blank_spots": [], "marked_ways": [], "lines": []}

    in_deg: dict[str, int] = {s: 0 for s in pages_by_slug}
    blank_spots: set[str] = set()
    for s, info in pages_by_slug.items():
        for target in info.get("links") or ():
            if target in pages_by_slug:
                in_deg[target] += 1
            elif s in clean_slugs:
                blank_spots.add(target)

    loose_ends = sorted(s for s in pages_by_slug if not (pages_by_slug[s].get("links") or ()) and in_deg[s] == 0)
    marked_ways = sorted(
        s for s, info in pages_by_slug.items()
        if info.get("kind") == "way" and s not in clean_slugs
    )
    blanks = sorted(blank_spots)

    if record_offer:
        state = load_sitting_state(root)
        state["last_offered_at"] = _utc_now(now).strftime("%Y-%m-%dT%H:%M:%SZ")
        save_sitting_state(root, state)

    lines = [
        "Weekly map sitting (link, write, rest, or leave it; `wiki map sitting decline` skips it):",
        "  loose ends: " + (", ".join(f"[[{s}]]" for s in loose_ends) or "none"),
        "  blank spots: " + (", ".join(f"[[{b}]]" for b in blanks) or "none"),
        "  marked ways: " + (", ".join(f"[[{w}]]" for w in marked_ways) or "none"),
    ]
    return {
        "enabled": True,
        "loose_ends": loose_ends,
        "blank_spots": blanks,
        "marked_ways": marked_ways,
        "lines": lines,
    }


def decline_sitting(root: Path, *, now: datetime | None = None) -> dict[str, Any]:
    """Record a decline. Two declines in a row pause offers until Orion asks."""
    state = load_sitting_state(root)
    state["consecutive_declines"] = int(state.get("consecutive_declines") or 0) + 1
    state["last_offered_at"] = _utc_now(now).strftime("%Y-%m-%dT%H:%M:%SZ")
    if state["consecutive_declines"] >= DECLINE_BRAKE:
        state["paused_until_asked"] = True
    save_sitting_state(root, state)
    return state


def ask_sitting(root: Path) -> dict[str, Any]:
    """Resume weekly map sittings after a two-decline pause."""
    state = load_sitting_state(root)
    state["consecutive_declines"] = 0
    state["paused_until_asked"] = False
    save_sitting_state(root, state)
    return state
