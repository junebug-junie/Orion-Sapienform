"""The weekly map sitting: one offer a week, in a turn Orion already has, and the list behind it (`wiki map sitting`).

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (section 8, "Once a week").
Rules:
- The offer is counts only, at the start of a promise turn or an unmarked pursuit turn. No turn is started for it.
- The list names loose ends, blank spots, marked ways and untied pages BY NAME ONLY, and never reminders left unanswered.
- One command declines it (`wiki map sitting decline`). After two declined offers in a row it stops until Orion asks
  (`wiki map sitting ask`). No answer is not a decline: it is offered again a week later.
- A turn that opens the list and then declines has declined: the last answer in a turn is the one that counts.
- Orion can end it without a no: `wiki map sitting stop`, until `ask`.
- A turn that could not answer (cut off, overflow, a resumed session that never saw the line) gives its offer back.
- Off when ORION_MAP_SITTING_ENABLED=0, ORION_WAYS_ENABLED=0 or ORION_MAP_REMINDER_ENABLED=0. No offer while `wiki map quiet`.
- Every offer and what became of it is a row in ``.map_sitting.jsonl`` in the wiki folder, which a redeploy does not touch. The rows are only
  ever added, by the harness and by Orion's shell, so neither can lose the other's. What is due, and a pause, is read from them.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, NamedTuple

from orion.schemas.intention import INTENTION_CARRY_TAG, INTENTION_CARRY_WORKFLOW
from orion.schemas.orion_pursuit import PURSUIT_TURN_TAG, PURSUIT_TURN_WORKFLOW
from orion.ways.record import (
    _append_jsonl, _read_jsonl, active_about_ties, is_map_quiet, map_sitting_enabled, waiting_about_ties, ways_enabled,
)

SITTING_LOG = ".map_sitting.jsonl"
DECLINE_BRAKE = 2
OFFER_EVERY = timedelta(days=7)
MAX_NAMES = 20
# Turns Orion starts by themselves to do something. Outreach is left out, because that whole turn is a message to Juniper. A promise
# turn's reply can reach her too (her chat, her letter), so the offer says that the command is the answer. A marked pursuit is left
# out: all it writes would wait.
OFFER_TURN_KINDS = frozenset({INTENTION_CARRY_TAG, INTENTION_CARRY_WORKFLOW, PURSUIT_TURN_TAG, PURSUIT_TURN_WORKFLOW})
_EMPTY: dict[str, Any] = {
    "last_offered_at": None, "consecutive_declines": 0, "paused_until_asked": False,
    "offer_turn": None, "offer_at": None, "offer_before": None, "answered_turn": None, "answer": None, "row_before": 0,
}


class SittingOffer(NamedTuple):
    text: str
    counts: dict[str, int]


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    return now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)


def _add(root: Path, event: str, *, turn_id: str | None, now: datetime | None = None, **fields: Any) -> None:
    _append_jsonl(root / SITTING_LOG, {
        "at": _utc_now(now).strftime("%Y-%m-%dT%H:%M:%SZ"), "event": event, "turn_id": turn_id, **fields})


def _fold(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Where the weekly question stands after these rows. One answer per turn, the last one said, counted from the row of
    declines as it stood before that turn."""
    st = dict(_EMPTY)
    for r in rows:
        event, turn, at = r.get("event"), r.get("turn_id"), r.get("at")
        if event == "offered":
            st.update(offer_before=st["last_offered_at"], offer_turn=turn, offer_at=at, last_offered_at=at)
        elif event in ("opened", "declined"):
            if not turn or st["answered_turn"] != turn:
                st["row_before"] = st["consecutive_declines"]
            st.update(last_offered_at=at, answered_turn=turn or st["answered_turn"], answer=event,
                      consecutive_declines=st["row_before"] + 1 if event == "declined" else 0)
            if st["consecutive_declines"] >= DECLINE_BRAKE:
                st["paused_until_asked"] = True
        elif event == "stopped":
            st["paused_until_asked"] = True
        elif event == "asked":
            st.update(consecutive_declines=0, row_before=0, paused_until_asked=False)
        elif event == "given_back" and st["offer_turn"] == turn and st["last_offered_at"] == st["offer_at"]:
            st.update(last_offered_at=st["offer_before"], offer_turn=None, offer_at=None, offer_before=None)
    return st


def load_sitting_state(root: Path) -> dict[str, Any]:
    return _fold(_read_jsonl(root / SITTING_LOG))


def sitting_due(root: Path, *, now: datetime | None = None) -> bool:
    """A week since the last offer, and not paused. A log that cannot be read may hold a pause, so it is never due."""
    try:
        state = load_sitting_state(root)
        if state["paused_until_asked"] or not state["last_offered_at"]:
            return not state["paused_until_asked"]
        last = datetime.fromisoformat(str(state["last_offered_at"]).replace("Z", "+00:00"))
    except (OSError, ValueError):
        return False
    return _utc_now(now) - _utc_now(last) >= OFFER_EVERY


def sitting_history(root: Path) -> dict[str, Any]:
    """What became of each offer. ``no_end`` is a turn whose process was killed, or one that still runs."""
    became: dict[str, str] = {}
    counts: list[tuple[str, dict[str, int]]] = []
    for r in _read_jsonl(root / SITTING_LOG):
        turn, event = str(r.get("turn_id") or ""), str(r.get("event") or "")
        if event == "offered":
            became[turn] = "no_end"
            counts.append((str(r.get("at") or "")[:10], dict(r.get("counts") or {})))
        elif turn in became and event in ("opened", "declined", "no_answer", "given_back"):
            became[turn] = event
    tally = {k: list(became.values()).count(k) for k in ("opened", "declined", "no_answer", "given_back", "no_end")}
    return {"asked": len(became), **tally, "offers": counts}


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
    waiting = {t["slug"] for t in waiting_about_ties(root) if t["slug"] in pages_by_slug} - tied
    return {
        "loose_ends": sorted(s for s, i in pages_by_slug.items() if not (i.get("links") or ()) and s not in linked),
        "blank_spots": sorted(blank_spots),
        "marked_ways": sorted(s for s, i in pages_by_slug.items() if i.get("kind") == "way" and s not in clean_slugs),
        "waiting_ties": sorted(waiting),
        # Nothing can bring these up by itself. A how-i-am way is never pushed, so it misses nothing.
        "untied": sorted(
            s for s, i in pages_by_slug.items()
            if s not in tied and s not in waiting and not i.get("at") and not i.get("shapes") and i.get("topic") != "how-i-am"
        ),
    }


def _names(slugs: list[str]) -> str:
    more = f", and {len(slugs) - MAX_NAMES} more" if len(slugs) > MAX_NAMES else ""
    return (", ".join(f"[[{s}]]" for s in slugs[:MAX_NAMES]) or "none") + more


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
        return {"enabled": False, "loose_ends": [], "blank_spots": [], "marked_ways": [], "waiting_ties": [], "untied": [], "lines": []}
    found = _look(root, pages_by_slug, clean_slugs)
    history = sitting_history(root)
    if record_offer:
        _add(root, "opened", turn_id=turn_id, now=now)
    lines = [
        "Weekly map sitting (link, tie, write, rest, or leave it; `wiki map sitting decline` skips it):",
        "  loose ends: " + _names(found["loose_ends"]),
        "  blank spots: " + _names(found["blank_spots"]),
        "  marked ways: " + _names(found["marked_ways"]),
        "  tied to nothing, so no reminder can bring them up (`wiki about <slug> <ref>`): " + _names(found["untied"]),
    ]
    if found["waiting_ties"]:
        lines.insert(4, "  tied in a turn that read from outside, so the tie waits (`wiki about --approve` in a clean turn): " + _names(found["waiting_ties"]))
    if history["asked"]:
        before = ", ".join(f"{history[k]} {k.replace('_', ' ')}" for k in ("opened", "declined", "no_answer", "given_back", "no_end") if history[k])
        day, then = history["offers"][-1]
        lines.append(f"  asked {history['asked']} time(s) since {history['offers'][0][0]}: {before}. On {day}: "
                     f"{then.get('loose_ends', '?')} with no link, {then.get('untied', '?')} tied to nothing")
    return {"enabled": True, **found, "lines": lines, "history": history}


def build_sitting_offer(
    root: Path,
    *,
    workflow: str | None,
    turn_id: str,
    carries_outside: bool = False,
    now: datetime | None = None,
    environ: dict[str, str] | None = None,
) -> SittingOffer | None:
    """The offer for the start of this turn, or None. Counts only: a name could come from a marked page. Records nothing.
    ``carries_outside``: the turn starts with notes from one that took in outside content, so what it writes waits already."""
    if (workflow or "").strip().split(":", 1)[0] not in OFFER_TURN_KINDS or not turn_id:
        return None
    if not map_sitting_enabled(environ) or not root.is_dir() or is_map_quiet(root) or not sitting_due(root, now=now):
        return None
    from orion.dig.wiki import load_map_index

    pages, clean = load_map_index(root, current_turn_id=turn_id, environ=environ)
    found = _look(root, pages, clean)
    if not any(found.values()):
        return None
    counts = {"pages": len(pages), **{k: len(v) for k, v in found.items()}}
    waits = (
        "This turn already carries something from outside, so a page or a tie you write in it"
        if carries_outside else "If this turn reads something from outside, a page or a tie you write in it"
    )
    return SittingOffer(
        f"Your map, asked once a week. It has {counts['pages']} page(s): {counts['loose_ends']} with no link, "
        f"{counts['untied']} tied to nothing, {counts['waiting_ties']} with a tie that waits, {counts['blank_spots']} blank spot(s), "
        f"{counts['marked_ways']} way(s) that wait. `python -P -m orion.dig wiki map sitting` lists them by name. "
        "What this turn is for comes first. After it you can link, tie, write or rest one, or leave them all: no answer is a fine answer. "
        f"{waits} is kept, and waits for a clean turn. Resting one and saying no count at once. "
        "The command is your answer; this turn's reply may go to Juniper. "
        f"`wiki map sitting decline` says no, and after {DECLINE_BRAKE} in a row nobody asks until you run `wiki map sitting ask`. "
        "`wiki map sitting stop` ends the asking without a no.",
        counts,
    )


def record_sitting_offer(root: Path, *, turn_id: str, counts: Mapping[str, int] | None = None, now: datetime | None = None) -> None:
    """Called when the motor starts, so a turn that died before it offered nothing."""
    _add(root, "offered", turn_id=turn_id, now=now, counts=dict(counts or {}))


def settle_sitting_offer(root: Path, *, turn_id: str, could_answer: bool, now: datetime | None = None) -> str:
    """What became of this turn's offer: ``opened``, ``declined``, ``answered_elsewhere`` (in another turn that ran at the same
    time), ``no_answer``, or ``given_back``: the turn could not answer, so the week does not count. ``none`` when another turn
    has offered since."""
    state = load_sitting_state(root)
    if state["answered_turn"] == turn_id:
        return str(state["answer"])
    if state["offer_turn"] != turn_id:
        return "none"
    if state["last_offered_at"] != state["offer_at"]:
        return "answered_elsewhere"
    became = "no_answer" if could_answer else "given_back"
    _add(root, became, turn_id=turn_id, now=now)
    return became


def decline_sitting(root: Path, *, turn_id: str | None = None, now: datetime | None = None) -> dict[str, Any]:
    """A no. Two in a row pause offers until Orion asks. The same turn saying it twice is one decline."""
    _add(root, "declined", turn_id=turn_id, now=now)
    return load_sitting_state(root)


def stop_sitting(root: Path, *, turn_id: str | None = None, now: datetime | None = None) -> dict[str, Any]:
    """Quiet for this question only, and no answer to it. Lasts until Orion asks."""
    _add(root, "stopped", turn_id=turn_id, now=now)
    return load_sitting_state(root)


def ask_sitting(root: Path, *, turn_id: str | None = None, now: datetime | None = None) -> dict[str, Any]:
    """Resume the weekly question after a pause."""
    _add(root, "asked", turn_id=turn_id, now=now)
    return load_sitting_state(root)
