"""Pure decisions for one chore turn. No Redis, GitHub, or mail.

A chore concern lives 24 hours (``HORIZON_SEC``). The two hours are
``TIMEOUT_SEC`` on that one order. Hub refuses an order when now is within
``MIN_RUN_ROOM_SEC`` (also two hours) of ``horizon_at``. A horizon of yes+7200
would be refused at once, so this module never treats the two hours as a horizon.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

from orion.chores.board import COLUMNS, ENCOURAGEMENT
from orion.chores.experience import label as experience_label
from orion.prime.state import CONCERN_TEXT_CAP, PrimeConcernV1
from orion.schemas.orion_day import ORION_DAY_TIMEZONE

PREFIX = "chore:"
HORIZON_SEC = 24 * 3600
TIMEOUT_SEC = 2 * 3600
CHECK_SEC = 900
DEFAULT_REPO = "junebug-junie/Orion-Sapienform"
COLUMN_IDS = frozenset(col[0] for col in COLUMNS)
_LATER = frozenset({"review", "blocked", "done"})

_PR_URL = re.compile(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/pull/\d+")
_BLOCKED = re.compile(r"(?m)^[ \t]*BLOCKED:[ \t]*(\S.*?)\s*$")


def denver_day(now: datetime) -> str:
    when = now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
    return when.astimezone(ZoneInfo(ORION_DAY_TIMEZONE)).date().isoformat()


def issue_number(event_ref: Optional[str]) -> Optional[int]:
    ref = event_ref or ""
    if not ref.startswith(PREFIX):
        return None
    try:
        number = int(ref[len(PREFIX):])
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def event_ref(issue: int) -> str:
    return f"{PREFIX}{int(issue)}"


def concern_id_for(issue: int, day: str, known: set[str]) -> str:
    """Same issue, same Denver day, same id. The next day is a new id."""
    digest = hashlib.sha256(f"chore:{int(issue)}@{day}".encode()).hexdigest()[:16]
    while digest in known:
        digest = hashlib.sha256(f"{digest}#".encode()).hexdigest()[:16]
    return digest


def concern_text(issue: int, title: str) -> str:
    title_s = " ".join(str(title or "").split()) or f"Issue {int(issue)}"
    return f"{ENCOURAGEMENT} Issue #{int(issue)}: {title_s}"[:CONCERN_TEXT_CAP]


def concern_for(issue: int, title: str, day: str, known: set[str], now: datetime) -> PrimeConcernV1:
    return PrimeConcernV1(
        concern_id=concern_id_for(issue, day, known),
        text=concern_text(issue, title),
        event_ref=event_ref(issue),
        opened_at=now,
        last_evidence_at=now,
    )


def card_title(board: dict[str, Any], issue: int) -> str:
    for card in board.get("cards") or []:
        if isinstance(card, dict) and card.get("number") == issue:
            return str(card.get("title") or "")
    return ""


def chore_is_open(state: Any, intentions: Any) -> bool:
    held = list(getattr(state, "concerns", None) or []) + list(getattr(state, "waiting", None) or [])
    if any((getattr(c, "event_ref", None) or "").startswith(PREFIX) for c in held):
        return True
    return any(getattr(op, "source", None) == "chore" for op in (getattr(intentions, "open", None) or []))


def decide(board: Any, *, today: str, chore_open: bool) -> Optional[int]:
    """The first open card in Prime's order, or None when today already has an answer."""
    if chore_open or not isinstance(board, dict) or "prime_order" not in board:
        return None
    if board.get("order_error"):
        return None
    if board.get("taken_day") == today or board.get("taken_today"):
        return None
    if board.get("refused_day") == today or board.get("offered_day") == today:
        return None
    cards = {c.get("number"): c for c in (board.get("cards") or []) if isinstance(c, dict)}
    for number in board.get("prime_order") or []:
        card = cards.get(number)
        if not isinstance(card, dict):
            continue
        if (card.get("column") or "open") != "open":
            continue
        try:
            issue = int(number)
        except (TypeError, ValueError):
            continue
        if issue > 0:
            return issue
    return None


def lived_retry_issue(board: Any, state: Any, today: str) -> Optional[int]:
    """A chore concern is already open and Hub has not stored today's offer."""
    if not isinstance(board, dict) or board.get("offered_day") == today or board.get("refused_day") == today:
        return None
    held = list(getattr(state, "concerns", None) or []) + list(getattr(state, "waiting", None) or [])
    for concern in held:
        number = issue_number(getattr(concern, "event_ref", None))
        if number is not None:
            return number
    return None


def refusal_from_answer(state: Any, intentions: Any, answer: Any) -> Optional[int]:
    """A drop of a seated chore that was not taken on. Letting go of a running turn is not a no."""
    drops = getattr(getattr(answer, "concerns", None), "drop", None) or []
    drop_ids = {getattr(drop, "concern_id", None) for drop in drops}
    open_ids = {getattr(op, "concern_id", None) for op in (getattr(intentions, "open", None) or [])}
    move = getattr(answer, "move", None)
    taking = getattr(move, "concern_id", None) if getattr(move, "kind", None) == "take_on" else None
    for concern in getattr(state, "concerns", None) or []:
        if getattr(concern, "concern_id", None) not in drop_ids:
            continue
        if getattr(concern, "concern_id", None) in open_ids or getattr(concern, "concern_id", None) == taking:
            continue
        number = issue_number(getattr(concern, "event_ref", None))
        if number is not None:
            return number
    return None


def empty_progress() -> dict[str, Any]:
    return {
        "offered_day": None,
        "offered_issue": None,
        "refused_day": None,
        "refused_issue": None,
        "taken_day": None,
        "taken_issue": None,
        "cards": {},
    }


def _day(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and len(value) == 10 else None


def _issue(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def progress_from_raw(raw: Any) -> dict[str, Any]:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    base = empty_progress()
    if raw is None or raw == "":
        return base
    if not isinstance(raw, str):
        return base
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return base
    if not isinstance(data, dict):
        return base
    for key in ("offered_day", "refused_day", "taken_day"):
        base[key] = _day(data.get(key))
    for key in ("offered_issue", "refused_issue", "taken_issue"):
        base[key] = _issue(data.get(key))
    cards: dict[str, dict[str, Any]] = {}
    raw_cards = data.get("cards")
    if isinstance(raw_cards, dict):
        for key, value in raw_cards.items():
            number = _issue(key)
            if number is None or not isinstance(value, dict):
                continue
            column = value.get("column") if value.get("column") in COLUMN_IDS else "open"
            card: dict[str, Any] = {"column": column, "emailed": bool(value.get("emailed"))}
            if isinstance(value.get("pr"), str) and value["pr"].strip():
                card["pr"] = value["pr"].strip()[:500]
            if isinstance(value.get("act_id"), str) and value["act_id"].strip():
                card["act_id"] = value["act_id"].strip()[:200]
            if value.get("taken_event") is True:
                card["taken_event"] = True
            cards[str(number)] = card
    base["cards"] = cards
    return base


def dump_progress(progress: dict[str, Any]) -> str:
    clean = progress_from_raw(json.dumps(progress))
    return json.dumps(clean, separators=(",", ":"))


def _copied(progress: dict[str, Any]) -> dict[str, Any]:
    nxt = progress_from_raw(json.dumps(progress))
    return nxt


def note_lived(progress: dict[str, Any], verb: str, issue: int, day: str) -> dict[str, Any]:
    """Record an offer or a refusal. Neither one writes Orion's rank."""
    nxt = _copied(progress)
    number = int(issue)
    if verb == "offered":
        nxt["offered_day"] = day
        nxt["offered_issue"] = number
    elif verb == "refused":
        nxt["refused_day"] = day
        nxt["refused_issue"] = number
    return nxt


def queue_lived(pending: list[tuple[str, int, str]], verb: str, issue: int, day: str, *,
                stored: bool) -> list[tuple[str, int, str]]:
    """Keep every lived post that has not landed. A refusal must not drop an unstored offer."""
    item = (verb, int(issue), day)
    nxt = [one for one in pending if one != item]
    if not stored:
        nxt.append(item)
    return nxt


def lived_still_due(pending: list[tuple[str, int, str]], today: str) -> list[tuple[str, int, str]]:
    """Drop a post whose Denver day has passed. Today is tried again."""
    return [one for one in pending if one[2] == today]


def rank_update(progress: dict[str, Any], _orion_order: list[int], *, issue: int, act_id: str,
                day: str) -> tuple[dict[str, Any], list[int], Optional[dict[str, Any]]]:
    """Orion's order becomes this one issue. The previous list is replaced, not merged.

    The act id is kept even when the temporal row has not landed, so a later read can
    write it. The event is omitted once ``taken_event`` is set.
    """
    nxt = _copied(progress)
    number = int(issue)
    key = str(number)
    card = dict((nxt.get("cards") or {}).get(key) or {})
    if card.get("column") not in _LATER:
        card["column"] = "working"
    landed = bool(card.get("taken_event"))
    if not landed:
        card["act_id"] = str(act_id)[:200]
    cards = dict(nxt.get("cards") or {})
    cards[key] = card
    nxt["cards"] = cards
    nxt["taken_day"] = day
    nxt["taken_issue"] = number
    event = None
    if not landed:
        event = {"issue": number, "verdict": "taken", "act_id": card.get("act_id") or act_id,
                 "day": day, "pr_url": None, "label": experience_label("taken", number)}
    return nxt, [number], event


def unwritten_taken(progress: dict[str, Any]) -> Optional[dict[str, Any]]:
    """A yes whose temporal row has not landed. None once it has, or when the act id was lost."""
    issue = _issue(progress.get("taken_issue"))
    day = _day(progress.get("taken_day"))
    if issue is None or day is None:
        return None
    card = (progress.get("cards") or {}).get(str(issue)) or {}
    if card.get("taken_event"):
        return None
    act_id = card.get("act_id")
    if not isinstance(act_id, str) or not act_id.strip():
        return None
    return {"issue": issue, "day": day, "act_id": act_id.strip()}


def mark_emailed(progress: dict[str, Any], issue: int) -> dict[str, Any]:
    """The blocker email went out. Leave the column where it is.

    Moving the card to Blocked is what stops a second temporal row. This flag is
    what stops a second email. Notify does not refuse a repeat before SMTP, so
    the flag has to be stored before the temporal write.
    """
    nxt = _copied(progress)
    key = str(int(issue))
    card = dict((nxt.get("cards") or {}).get(key) or {"column": "working", "emailed": False})
    card["emailed"] = True
    cards = dict(nxt.get("cards") or {})
    cards[key] = card
    nxt["cards"] = cards
    return nxt


def mark_rank_event(progress: dict[str, Any], issue: int, act_id: str) -> dict[str, Any]:
    """Call after the taken event lands. A missing flag is what a later read retries."""
    nxt = _copied(progress)
    key = str(int(issue))
    card = dict((nxt.get("cards") or {}).get(key) or {"column": "working", "emailed": False})
    card["act_id"] = str(act_id)[:200]
    card["taken_event"] = True
    cards = dict(nxt.get("cards") or {})
    cards[key] = card
    nxt["cards"] = cards
    return nxt


def _last_line(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""


def read_carry_reply(text: str) -> dict[str, Any]:
    """Only the last non-empty line counts. A line that starts with BLOCKED is a block even when it also ends with a pull request URL."""
    last = _last_line(text)
    blocked = _BLOCKED.search(last)
    if blocked:
        return {"kind": "blocked", "reason": " ".join(blocked.group(1).split())[:300]}
    found = _PR_URL.search(last)
    if found and last.endswith(found.group(0)):
        return {"kind": "pr", "url": found.group(0)}
    return {"kind": "unclear"}


def apply_reply(progress: dict[str, Any], issue: int, reply: dict[str, Any], *,
                 emailed: bool = False) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    nxt = _copied(progress)
    number = int(issue)
    key = str(number)
    card = dict((nxt.get("cards") or {}).get(key) or {"column": "working", "emailed": False})
    kind = reply.get("kind")
    event = None
    if kind == "pr":
        url = str(reply.get("url") or "")
        already = card.get("column") == "review" and card.get("pr") == url
        card["column"] = "review"
        card["pr"] = url[:500]
        if url and not already:
            event = {"issue": number, "verdict": "review", "act_id": card.get("act_id"), "pr_url": url,
                     "label": experience_label("review", number)}
    elif kind == "blocked" and emailed:
        already = card.get("column") == "blocked" and card.get("emailed")
        card["column"] = "blocked"
        card["emailed"] = True
        if not already:
            event = {"issue": number, "verdict": "blocked", "act_id": card.get("act_id"), "pr_url": None,
                     "label": experience_label("blocked", number)}
    elif kind == "unclear" and card.get("column") not in _LATER:
        # An open card is not still open after the turn ended. Later columns stay.
        card["column"] = "working"
    cards = dict(nxt.get("cards") or {})
    cards[key] = card
    nxt["cards"] = cards
    return nxt, event


def blocker_email(*, issue: int, reason: str, day: str, repo: str) -> dict[str, Any]:
    reason_s = " ".join(str(reason or "").split()) or "no reason given"
    return {
        "source_service": "orion-hub",
        "event_kind": "chore_blocked",
        "severity": "info",
        "title": f"Chore blocked on issue #{int(issue)}",
        "body_md": (
            f"Issue #{int(issue)} in {repo} is blocked.\n\n{reason_s}\n\n"
            f"https://github.com/{repo}/issues/{int(issue)}\n"
        ),
        "channels_requested": ["email"],
        "recipient_group": "juniper_primary",
        "dedupe_key": f"chore-blocked:{int(issue)}:{day}",
        "tags": ["chore"],
    }


def close_from_detail(detail: Optional[str]) -> dict[str, Any]:
    text = " ".join(str(detail or "").split())
    if text.startswith("pull request "):
        return {"outcome": "carried", "produced": True, "pinged": False}
    if text.startswith("blocked: emailed"):
        return {"outcome": "carried", "produced": False, "pinged": True}
    if text.startswith("the turn ended without"):
        return {"outcome": "carried", "produced": False, "pinged": False}
    return {"outcome": "not_carried", "produced": False, "pinged": None}


def delivery_detail(reply: dict[str, Any], *, emailed: bool) -> str:
    if reply.get("kind") == "pr":
        return f"pull request {reply.get('url') or ''}"[:500]
    if reply.get("kind") == "blocked" and emailed:
        return "blocked: emailed Juniper"
    if reply.get("kind") == "unclear":
        return "the turn ended without a pull request or a block"
    return ""


def carry_instructions(issue: int, why: str, repo: str) -> str:
    why_s = " ".join(str(why or "").split()) or "(no why)"
    return (
        f"This is a chore: GitHub issue #{int(issue)} in {repo}.\n"
        f"Why this order was placed: {why_s}\n\n"
        "Work in a new worktree from scripts/new_worktree.sh. "
        "Do not work in the primary checkout.\n"
        "Spend at most two hours. Open a draft pull request. Do not merge. "
        "Do not start a second issue.\n"
        "End the reply with the pull request URL "
        "(https://github.com/<owner>/<repo>/pull/<number>) "
        "or one line that starts with BLOCKED: and the reason."
    )


def repo_name() -> str:
    import os
    return os.environ.get("HUB_SESSION_ROUNDUP_GITHUB_REPO", "").strip() or DEFAULT_REPO


def horizon_from(opened_at: datetime) -> datetime:
    return opened_at + timedelta(seconds=HORIZON_SEC)


def ordered_horizon(ordered_at: datetime) -> datetime:
    """The deadline a run keeps when the order is sent again. Not the two-hour budget."""
    from orion.schemas.intention import aware
    return aware(ordered_at) + timedelta(seconds=HORIZON_SEC)


def paint(board: dict[str, Any], progress: dict[str, Any], *, today: str) -> dict[str, Any]:
    """Cards leave Open when progress says so. Taken today is the issue Prime took."""
    stored = progress.get("cards") or {}
    cards = []
    for card in board.get("cards") or []:
        nxt = dict(card)
        saved = stored.get(str(nxt.get("number"))) or {}
        column = saved.get("column") if saved.get("column") in COLUMN_IDS else "open"
        nxt["column"] = column
        if saved.get("pr"):
            nxt["pr"] = saved["pr"]
        cards.append(nxt)
    taken = progress.get("taken_issue") if progress.get("taken_day") == today else None
    out = dict(board)
    out.update({
        "cards": cards,
        "taken_today": taken is not None,
        "prime_chose": taken,
        "offered_day": progress.get("offered_day"),
        "offered_issue": progress.get("offered_issue"),
        "refused_day": progress.get("refused_day"),
        "refused_issue": progress.get("refused_issue"),
        "taken_day": progress.get("taken_day"),
        "taken_issue": progress.get("taken_issue"),
    })
    return out
