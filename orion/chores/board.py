"""The chore board.

Juniper and Orion each keep an ordered list of GitHub issue numbers. First means
cared about most. The order Prime will see puts every issue Orion ranked first,
in Orion's order, then the rest in Juniper's order, then anything neither ranked,
most recently updated first.

This module does not fetch GitHub and does not start a turn. The turn lives in
orion/chores/turn.py: a daily offer, a two-hour carry, a draft pull request or
one email. Column placement is painted from the progress string after assemble.
"""

from __future__ import annotations

import json
from typing import Any, Optional

# One chore, once Prime has said yes: two hours of the carry turn (TIMEOUT_SEC
# on that order). The concern horizon stays about a day. This is not a GPU lease.
DEV_BUDGET_SEC = 2 * 60 * 60
ISSUE_WINDOW = 100
STORED_ORDER_LIMIT = 200
# Two strings, not one document. A save of Juniper's list must not replace Orion's.
JUNIPER_KEY = "orion:chores:board:juniper"
ORION_KEY = "orion:chores:board:orion"
# Offer, refusal, the card column, and whether the blocker email already went.
# Orion's rank stays on ORION_KEY. A Juniper save does not write this string.
PROGRESS_KEY = "orion:chores:board:progress"
ACTORS = ("juniper", "orion")

COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("open", "Open", "Drag a card, or use the arrows, to say what you care about."),
    ("chosen", "Chosen", "Prime said yes, and the turn has not started."),
    ("working", "Working", "The turn is running. It stops at two hours."),
    ("review", "In review", "A draft pull request shows up here."),
    ("blocked", "Blocked", "A block shows up here after one email."),
    ("done", "Done", "A merged pull request is not marked done yet."),
)

ENCOURAGEMENT = (
    "Taking one a day is strongly encouraged. It is not required. Prime chooses, and a no is a no."
)
NOT_RUNNING = (
    "Prime is offered one open issue a day. A yes gets up to two hours, then a draft pull request. "
    "A block sends one email."
)


def parse_issues(payload: Any) -> list[dict[str, Any]]:
    """GitHub's issue JSON into cards. Unknown shapes are dropped, not guessed."""
    if not isinstance(payload, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item in payload:
        if not isinstance(item, dict):
            continue
        try:
            number = int(item.get("number"))
        except (TypeError, ValueError):
            continue
        if number <= 0 or number in seen:
            continue
        seen.add(number)
        title = str(item.get("title") or "").strip() or f"Issue {number}"
        labels: list[str] = []
        raw_labels = item.get("labels") or []
        if isinstance(raw_labels, list):
            for label in raw_labels:
                name = str(label.get("name") or "").strip() if isinstance(label, dict) else str(label or "").strip()
                if name and name not in labels:
                    labels.append(name)
                if len(labels) >= 12:
                    break
        out.append({
            "number": number,
            "title": title[:300],
            "url": str(item.get("url") or "").strip()[:500],
            "labels": labels,
            "updated_at": str(item.get("updatedAt") or item.get("updated_at") or "").strip()[:40],
        })
    out.sort(key=lambda issue: (issue["updated_at"], -issue["number"]), reverse=True)
    return out[:ISSUE_WINDOW]


def clean_order(order: Any, *, limit: int = STORED_ORDER_LIMIT) -> list[int]:
    """Positive issue numbers, first occurrence wins, capped."""
    if isinstance(order, bool) or not isinstance(order, list):
        return []
    seen: set[int] = set()
    out: list[int] = []
    for item in order:
        if isinstance(item, bool):
            continue
        try:
            number = int(item)
        except (TypeError, ValueError):
            continue
        if number <= 0 or number in seen:
            continue
        seen.add(number)
        out.append(number)
        if len(out) >= limit:
            break
    return out


def merge_juniper_save(stored: Any, submitted: Any) -> list[int]:
    """Her new order, then any saved numbers the page did not send.

    The page only sends issues in the current window. A number that has aged
    out of that window stays at the end, in its old order.
    """
    fresh = clean_order(submitted)
    seen = set(fresh)
    kept = [number for number in clean_order(stored) if number not in seen]
    return fresh + kept


def ranks_outside_window(issues: list[dict[str, Any]], order: Any) -> list[int]:
    """Saved issue numbers that are not on the board right now."""
    valid = {issue["number"] for issue in issues}
    return [number for number in clean_order(order) if number not in valid]


def outside_window_note(juniper_off: list[int], orion_off: list[int]) -> Optional[str]:
    """One sentence for the card. None when every saved rank is on the board."""
    parts: list[str] = []
    if orion_off:
        parts.append("Orion " + ", ".join(f"#{number}" for number in orion_off[:8]))
    if juniper_off:
        parts.append("Juniper " + ", ".join(f"#{number}" for number in juniper_off[:8]))
    if not parts:
        return None
    more = len(orion_off) + len(juniper_off) - sum(min(len(group), 8) for group in (orion_off, juniper_off))
    tail = f" and {more} more" if more else ""
    return f"Saved ranks outside this window of {ISSUE_WINDOW}: " + "; ".join(parts) + tail + "."


def effective_order(issues: list[dict[str, Any]], juniper: list[int], orion: list[int]) -> tuple[list[int], list[int]]:
    """(order Prime sees, every in-window issue Orion ranked).

    Orion's whole list leads. It is not interleaved with Juniper's. Every issue
    Orion ranked that is on the board sits ahead of every issue only she ranked.
    """
    valid = {issue["number"] for issue in issues}
    orion_placed = [number for number in clean_order(orion) if number in valid]
    placed = set(orion_placed)
    juniper_rest = [number for number in clean_order(juniper) if number in valid and number not in placed]
    known = placed | set(juniper_rest)
    leftovers = [issue["number"] for issue in issues if issue["number"] not in known]
    return orion_placed + juniper_rest + leftovers, orion_placed


def juniper_order_view(issues: list[dict[str, Any]], juniper: list[int]) -> list[int]:
    """Juniper's order alone, as if Orion had not ranked anything."""
    return effective_order(issues, juniper, [])[0]


def dump_order(order: Any) -> str:
    """One actor's list, as a Redis string."""
    return json.dumps(clean_order(order), separators=(",", ":"))


def order_from_raw(raw: Any) -> list[int]:
    """A Redis string back into issue numbers. Junk is an empty list."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    if raw is None or raw == "":
        return []
    if isinstance(raw, list):
        return clean_order(raw)
    if not isinstance(raw, str):
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return clean_order(data)


def empty_state() -> dict[str, list[int]]:
    return {"juniper_order": [], "orion_order": []}


def state_from_raw(raw: Any) -> dict[str, list[int]]:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    if raw is None or raw == "":
        return empty_state()
    if not isinstance(raw, str):
        return empty_state()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return empty_state()
    if not isinstance(data, dict):
        return empty_state()
    return {
        "juniper_order": clean_order(data.get("juniper_order")),
        "orion_order": clean_order(data.get("orion_order")),
    }


def dump_state(state: dict[str, Any]) -> str:
    return json.dumps({
        "juniper_order": clean_order(state.get("juniper_order")),
        "orion_order": clean_order(state.get("orion_order")),
    }, separators=(",", ":"))


def with_order(state: dict[str, list[int]], actor: str, issue_numbers: Any) -> dict[str, list[int]]:
    if actor not in ACTORS:
        raise ValueError(actor)
    nxt = {"juniper_order": list(state.get("juniper_order") or []),
           "orion_order": list(state.get("orion_order") or [])}
    nxt[f"{actor}_order"] = clean_order(issue_numbers)
    return nxt


def assemble(issues: list[dict[str, Any]], *, juniper_order: list[int], orion_order: list[int],
             issues_error: Optional[str] = None, order_error: Optional[str] = None) -> dict[str, Any]:
    prime_numbers, overridden = effective_order(issues, juniper_order, orion_order)
    mine = juniper_order_view(issues, juniper_order)
    outside_juniper = ranks_outside_window(issues, juniper_order)
    outside_orion = ranks_outside_window(issues, orion_order)
    by_number = {issue["number"]: issue for issue in issues}
    overridden_set = set(overridden)
    cards = []
    for index, number in enumerate(prime_numbers):
        card = dict(by_number[number])
        card["column"] = "open"
        card["place"] = index + 1
        card["orion_overrode"] = number in overridden_set
        cards.append(card)
    return {
        "encouragement": ENCOURAGEMENT,
        "not_running": NOT_RUNNING,
        "dev_budget_sec": DEV_BUDGET_SEC,
        "taken_today": False,
        "prime_chose": None,
        "first_in_line": cards[0]["number"] if cards else None,
        "orion_overrode": overridden,
        "prime_order": prime_numbers,
        "my_order": mine,
        "columns": [{"id": cid, "title": title, "detail": detail} for cid, title, detail in COLUMNS],
        "cards": cards,
        "issues_error": issues_error,
        "order_error": order_error,
        "outside_ranks": {"juniper": outside_juniper, "orion": outside_orion},
        "outside_window": outside_window_note(outside_juniper, outside_orion),
        "window": ISSUE_WINDOW,
    }
