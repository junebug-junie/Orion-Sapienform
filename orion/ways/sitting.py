"""The weekly map sitting: one offer a week, in a turn Orion already has, and the list behind it (`wiki map sitting`).

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (section 8, "Once a week").
Rules:
- The offer is counts only, at the start of a promise turn or an unmarked pursuit turn. No turn is started for it.
- The list names loose ends, blank spots, marked ways and untied pages BY NAME ONLY, and never reminders left unanswered.
- One command declines it (`wiki map sitting decline`). After two declined offers in a row it stops until Orion asks
  (`wiki map sitting ask`). No answer is not a decline: it is offered again a week later.
- A turn that opens the list and then declines has declined: the last answer in a turn is the one that counts.
- A turn that could not answer (cut off, overflow, a resumed session that never saw the line) gives its offer back.
- Off when ORION_WAYS_ENABLED=0 or ORION_MAP_REMINDER_ENABLED=0. No offer while `wiki map quiet`.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

from orion.schemas.intention import INTENTION_CARRY_TAG, INTENTION_CARRY_WORKFLOW
from orion.schemas.orion_pursuit import PURSUIT_TURN_TAG, PURSUIT_TURN_WORKFLOW
from orion.ways.record import active_about_ties, is_map_quiet, map_reminder_enabled, ways_enabled

SITTING_FILE = ".map_sitting.json"
DECLINE_BRAKE = 2
OFFER_EVERY = timedelta(days=7)
MAX_NAMES = 20
# Turns Orion starts by themselves to do something. Outreach is left out, because that whole turn is a message to Juniper. A promise
# turn's reply can reach her too (her chat, her letter), so the offer says that the command is the answer. A marked pursuit is left
# out: all it writes would wait.
OFFER_TURN_KINDS = frozenset({INTENTION_CARRY_TAG, INTENTION_CARRY_WORKFLOW, PURSUIT_TURN_TAG, PURSUIT_TURN_WORKFLOW})
_EMPTY: dict[str, Any] = {
    "last_offered_at": None, "consecutive_declines": 0, "paused_until_asked": False,
    "offer_turn": None, "offer_at": None, "offer_before": None, "answered_turn": None, "row_before": 0,
}


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    return now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)


def _iso(at: datetime) -> str:
    return at.strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_state(root: Path) -> dict[str, Any] | None:
    """The stored state, the empty one when there is no file, or None when a file is there and cannot be read."""
    path = root / SITTING_FILE
    if not path.is_file():
        return dict(_EMPTY)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        return {
            **{k: data.get(k) for k in _EMPTY},
            "consecutive_declines": int(data.get("consecutive_declines") or 0),
            "row_before": int(data.get("row_before") or 0),
            "paused_until_asked": bool(data.get("paused_until_asked")),
        }
    except (OSError, ValueError, TypeError):
        return None


def load_sitting_state(root: Path) -> dict[str, Any]:
    return _read_state(root) or dict(_EMPTY)


def save_sitting_state(root: Path, state: Mapping[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f"{SITTING_FILE}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(dict(state), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(root / SITTING_FILE)  # a reader never meets half a file


def sitting_due(root: Path, *, now: datetime | None = None) -> bool:
    """A week since the last offer, and not paused. A state that cannot be read may hold a pause, so it is never due."""
    state = _read_state(root)
    if state is None or state["paused_until_asked"]:
        return False
    if not state["last_offered_at"]:
        return True
    try:
        last = datetime.fromisoformat(str(state["last_offered_at"]).replace("Z", "+00:00"))
    except ValueError:
        return False
    return _utc_now(now) - _utc_now(last) >= OFFER_EVERY


def _look(root: Path, pages_by_slug: Mapping[str, dict[str, Any]], clean_slugs: set[str]) -> dict[str, list[str]]:
    linked: set[str] = set()
    blank_spots: set[str] = set()
    for s, info in pages_by_slug.items():
        for target in info.get("links") or ():
            if target in pages_by_slug:
                linked.add(target)
            elif s in clean_slugs:
                blank_spots.add(target)
    tied = {t["slug"] for t in active_about_ties(root)}
    return {
        "loose_ends": sorted(s for s, i in pages_by_slug.items() if not (i.get("links") or ()) and s not in linked),
        "blank_spots": sorted(blank_spots),
        "marked_ways": sorted(s for s, i in pages_by_slug.items() if i.get("kind") == "way" and s not in clean_slugs),
        # Nothing can bring these up by itself. A how-i-am way is never pushed, so it misses nothing.
        "untied": sorted(
            s for s, i in pages_by_slug.items()
            if s not in tied and not i.get("at") and not i.get("shapes") and i.get("topic") != "how-i-am"
        ),
    }


def _names(slugs: list[str]) -> str:
    more = f", and {len(slugs) - MAX_NAMES} more" if len(slugs) > MAX_NAMES else ""
    return (", ".join(f"[[{s}]]" for s in slugs[:MAX_NAMES]) or "none") + more


def _answer(state: dict[str, Any], *, declined: bool, turn_id: str | None, now: datetime | None) -> None:
    """One answer per turn, the last one said. It is counted from the row of declines as it stood before this turn."""
    if not turn_id or state["answered_turn"] != turn_id:
        state["row_before"] = state["consecutive_declines"]
    state.update(
        last_offered_at=_iso(_utc_now(now)), answered_turn=turn_id or state["answered_turn"],
        consecutive_declines=state["row_before"] + 1 if declined else 0,
    )
    if state["consecutive_declines"] >= DECLINE_BRAKE:
        state["paused_until_asked"] = True


def build_weekly_sitting(
    root: Path,
    *,
    pages_by_slug: Mapping[str, dict[str, Any]],
    clean_slugs: set[str],
    now: datetime | None = None,
    record_offer: bool = True,
    turn_id: str | None = None,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The list Orion opens with `wiki map sitting`. Opening it answers the offer and ends a row of declines."""
    if not ways_enabled(environ):
        return {"enabled": False, "loose_ends": [], "blank_spots": [], "marked_ways": [], "untied": [], "lines": []}
    found = _look(root, pages_by_slug, clean_slugs)
    if record_offer:
        state = load_sitting_state(root)
        _answer(state, declined=False, turn_id=turn_id, now=now)
        save_sitting_state(root, state)
    lines = [
        "Weekly map sitting (link, tie, write, rest, or leave it; `wiki map sitting decline` skips it):",
        "  loose ends: " + _names(found["loose_ends"]),
        "  blank spots: " + _names(found["blank_spots"]),
        "  marked ways: " + _names(found["marked_ways"]),
        "  tied to nothing, so no reminder can bring them up (`wiki about <slug> <ref>`): " + _names(found["untied"]),
    ]
    return {"enabled": True, **found, "lines": lines}


def build_sitting_offer(
    root: Path,
    *,
    workflow: str | None,
    turn_id: str,
    now: datetime | None = None,
    environ: dict[str, str] | None = None,
) -> str | None:
    """The offer for the start of this turn, or None. Counts only: a name could come from a marked page. Records nothing."""
    if (workflow or "").strip().split(":", 1)[0] not in OFFER_TURN_KINDS or not turn_id:
        return None
    if not map_reminder_enabled(environ) or not root.is_dir() or is_map_quiet(root) or not sitting_due(root, now=now):
        return None
    from orion.dig.wiki import load_map_index

    pages, clean = load_map_index(root, current_turn_id=turn_id, environ=environ)
    found = _look(root, pages, clean)
    if not any(found.values()):
        return None
    return (
        f"Your map, asked once a week. It has {len(pages)} page(s): {len(found['loose_ends'])} with no link, "
        f"{len(found['untied'])} tied to nothing, {len(found['blank_spots'])} blank spot(s), "
        f"{len(found['marked_ways'])} way(s) that wait. `python -P -m orion.dig wiki map sitting` lists them by name. "
        "What this turn is for comes first. After it you can link, tie, write or rest one, or leave them all: no answer is a fine answer. "
        "The command is your answer; this turn's reply may go to Juniper. "
        f"`wiki map sitting decline` says no, and after {DECLINE_BRAKE} in a row nobody asks until you run `wiki map sitting ask`."
    )


def record_sitting_offer(root: Path, *, turn_id: str, now: datetime | None = None) -> None:
    """Called when the motor starts, so a turn that died before it offered nothing."""
    state = load_sitting_state(root)
    at = _iso(_utc_now(now))
    state.update(offer_before=state["last_offered_at"], offer_turn=turn_id, offer_at=at, last_offered_at=at)
    save_sitting_state(root, state)


def settle_sitting_offer(root: Path, *, turn_id: str, could_answer: bool) -> str:
    """What became of this turn's offer: ``answered`` (opened or declined), ``answered_elsewhere`` (in another turn that ran at the
    same time), ``no_answer``, or ``given_back``: the turn could not answer, so the week does not count. ``none`` when another turn
    has offered since."""
    state = load_sitting_state(root)
    if state["answered_turn"] == turn_id:
        return "answered"
    if state["offer_turn"] != turn_id:
        return "none"
    if state["last_offered_at"] != state["offer_at"]:
        return "answered_elsewhere"
    if could_answer:
        return "no_answer"
    state.update(last_offered_at=state["offer_before"], offer_turn=None, offer_at=None, offer_before=None)
    save_sitting_state(root, state)
    return "given_back"


def decline_sitting(root: Path, *, turn_id: str | None = None, now: datetime | None = None) -> dict[str, Any]:
    """Record a decline. Two in a row pause offers until Orion asks. The same turn saying it twice is one decline."""
    state = load_sitting_state(root)
    _answer(state, declined=True, turn_id=turn_id, now=now)
    save_sitting_state(root, state)
    return state


def ask_sitting(root: Path) -> dict[str, Any]:
    """Resume weekly map sittings after a two-decline pause."""
    state = load_sitting_state(root)
    state.update(consecutive_declines=0, row_before=0, paused_until_asked=False)
    save_sitting_state(root, state)
    return state
