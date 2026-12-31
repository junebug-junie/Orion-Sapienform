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
from typing import Any, Iterator, Optional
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
_PR_COORDS = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/pull/(\d+)$")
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


def chore_is_open(state: Any, intentions: Any, now: datetime) -> bool:
    """Prime holds one, has one waiting, has one running, or ended one whose run is not known to have stopped."""
    held = list(getattr(state, "concerns", None) or []) + list(getattr(state, "waiting", None) or [])
    if any((getattr(c, "event_ref", None) or "").startswith(PREFIX) for c in held):
        return True
    return intentions.counts_as_open("chore", now)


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
    """A chore concern is open and Hub never stored its offer.

    Hub keeps the concern id of the last offer it stored. The same id on an earlier
    day is the same offer, and sending it again after Denver midnight would use up
    the new day too (issue #5624). An order Hub could not read says nothing about
    what is stored, so the next check asks again.
    """
    if not isinstance(board, dict) or board.get("order_error"):
        return None
    if board.get("offered_day") == today or board.get("refused_day") == today:
        return None
    held = list(getattr(state, "concerns", None) or []) + list(getattr(state, "waiting", None) or [])
    chores = [(getattr(c, "concern_id", None), number) for c in held
              if (number := issue_number(getattr(c, "event_ref", None))) is not None]
    stored = board.get("offered_concern_id")
    if stored and any(concern_id == stored for concern_id, _number in chores):
        return None
    return chores[0][1] if chores else None


def placed_concern(state: Any, issue: int) -> Optional[tuple[str, bool]]:
    """(concern id, holds a slot) for the chore Prime holds or has waiting now, else None."""
    ref = event_ref(issue)
    for seated, group in ((True, "concerns"), (False, "waiting")):
        for concern in getattr(state, group, None) or []:
            if getattr(concern, "event_ref", None) == ref:
                return str(concern.concern_id), seated
    return None


def dropped_without_take_on(state: Any, intentions: Any, answer: Any) -> Iterator[Any]:
    """Seated concerns this answer drops without taking them on. Letting go of a running turn is not a no, and
    neither is tidying up a concern whose turn is already over."""
    drops = getattr(getattr(answer, "concerns", None), "drop", None) or []
    drop_ids = {getattr(drop, "concern_id", None) for drop in drops}
    open_ids = {getattr(op, "concern_id", None) for group in ("open", "done")
                for op in (getattr(intentions, group, None) or [])}
    move = getattr(answer, "move", None)
    taking = {getattr(m, "concern_id", None) for m in (move, *(getattr(answer, "take_on", None) or ()))
              if getattr(m, "kind", None) == "take_on"}
    for concern in getattr(state, "concerns", None) or []:
        if getattr(concern, "concern_id", None) not in drop_ids:
            continue
        if getattr(concern, "concern_id", None) in open_ids or getattr(concern, "concern_id", None) in taking:
            continue
        yield concern


def refusal_from_answer(state: Any, intentions: Any, answer: Any) -> Optional[int]:
    """The issue of a seated chore this answer drops. That is a no."""
    for concern in dropped_without_take_on(state, intentions, answer):
        number = issue_number(getattr(concern, "event_ref", None))
        if number is not None:
            return number
    return None


def empty_progress() -> dict[str, Any]:
    return {
        "offered_day": None,
        "offered_issue": None,
        "offered_concern_id": None,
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


def merged_when(merged_at: str, *, fallback: Optional[datetime] = None) -> Optional[datetime]:
    """The timestamp GitHub put on a merge. ``fallback`` when the text is not one."""
    text = (merged_at or "").strip()
    if not text:
        return fallback
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return fallback
    if parsed.tzinfo is None:
        return fallback
    return parsed


def merged_at_of(payload: Any) -> Optional[str]:
    """The ``merged_at`` string, or None when the pull request is not merged.

    A closed pull request that was not merged has no timestamp. A bare
    ``merged: true`` without the timestamp does not count.
    """
    if not isinstance(payload, dict):
        return None
    raw = payload.get("merged_at")
    if not isinstance(raw, str) or merged_when(raw) is None:
        return None
    return raw.strip()[:40]


def denver_day_of_merge(merged_at: str, *, fallback: str) -> str:
    when = merged_when(merged_at)
    if when is None:
        return fallback
    return denver_day(when)


def pull_coords(url: str) -> Optional[tuple[str, str, int]]:
    """owner, repo, number. None when the stored text is not a pull request URL."""
    match = _PR_COORDS.fullmatch((url or "").strip())
    if not match:
        return None
    return match.group(1), match.group(2), int(match.group(3))


def pull_in_repo(url: str, repo: str) -> bool:
    """True when the pull request URL names ``owner/repo``."""
    coords = pull_coords(url)
    if coords is None:
        return False
    owner, name, _number = coords
    return f"{owner}/{name}" == (repo or "").strip()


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
    offered_concern = data.get("offered_concern_id")
    if isinstance(offered_concern, str) and offered_concern.strip():
        base["offered_concern_id"] = offered_concern.strip()[:64]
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
            if value.get("done_event") is True:
                card["done_event"] = True
            done_day = _day(value.get("done_day"))
            if done_day:
                card["done_day"] = done_day
            merged_at = value.get("merged_at")
            if isinstance(merged_at, str) and merged_when(merged_at) is not None:
                card["merged_at"] = merged_at.strip()[:40]
            title = value.get("title")
            if isinstance(title, str) and title.strip():
                card["title"] = title.strip()[:300]
            url = value.get("url")
            if isinstance(url, str) and url.strip().startswith("https://github.com/"):
                card["url"] = url.strip()[:500]
            cards[str(number)] = card
    base["cards"] = cards
    return base


def dump_progress(progress: dict[str, Any]) -> str:
    clean = progress_from_raw(json.dumps(progress))
    return json.dumps(clean, separators=(",", ":"))


def _copied(progress: dict[str, Any]) -> dict[str, Any]:
    nxt = progress_from_raw(json.dumps(progress))
    return nxt


def note_lived(progress: dict[str, Any], verb: str, issue: int, day: str, *,
               concern_id: Optional[str] = None) -> dict[str, Any]:
    """Record an offer or a refusal. Neither one writes Orion's rank. An offer keeps Prime's concern id."""
    nxt = _copied(progress)
    number = int(issue)
    if verb == "offered":
        if concern_id is None and nxt.get("offered_day") == day and nxt.get("offered_concern_id"):
            return nxt  # a late retry for a chore Prime no longer has must not replace the one Prime was offered since
        nxt["offered_day"] = day
        nxt["offered_issue"] = number
        nxt["offered_concern_id"] = concern_id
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


def reviews_to_check(progress: dict[str, Any]) -> list[dict[str, Any]]:
    """Review cards with a stored pull request. Done cards are not asked again."""
    waiting: list[dict[str, Any]] = []
    for key, card in (progress.get("cards") or {}).items():
        if not isinstance(card, dict) or card.get("column") != "review":
            continue
        url = card.get("pr")
        number = _issue(key)
        if number is None or not isinstance(url, str) or pull_coords(url) is None:
            continue
        waiting.append({"issue": number, "url": url})
    waiting.sort(key=lambda item: item["issue"])
    return waiting


def note_merged(progress: dict[str, Any], issue: int, *, day: str, pr_url: str,
                merged_at: str) -> dict[str, Any]:
    """Move a review card to Done. The temporal flag stays unset until the row lands.

    ``done_day`` is the Denver day of the merge, kept from the first time we saw it,
    so a later read does not write a second event id.
    """
    if pull_coords(pr_url) is None or _day(day) is None or merged_when(merged_at) is None:
        return progress
    nxt = _copied(progress)
    key = str(int(issue))
    card = dict((nxt.get("cards") or {}).get(key) or {})
    if card.get("column") not in ("review", "done"):
        return progress
    if card.get("pr") and card.get("pr") != pr_url:
        return progress
    card["column"] = "done"
    card["pr"] = str(card.get("pr") or pr_url)[:500]
    if not _day(card.get("done_day")):
        card["done_day"] = day
    if not card.get("merged_at"):
        card["merged_at"] = merged_at.strip()[:40]
    cards = dict(nxt.get("cards") or {})
    cards[key] = card
    nxt["cards"] = cards
    return nxt


def mark_done_event(progress: dict[str, Any], issue: int) -> dict[str, Any]:
    """Call after the done row lands. A missing flag is what a later read retries."""
    nxt = _copied(progress)
    key = str(int(issue))
    card = dict((nxt.get("cards") or {}).get(key) or {"column": "done", "emailed": False})
    card["column"] = "done"
    card["done_event"] = True
    cards = dict(nxt.get("cards") or {})
    cards[key] = card
    nxt["cards"] = cards
    return nxt


def unwritten_done(progress: dict[str, Any]) -> list[dict[str, Any]]:
    """Done cards whose temporal row has not landed."""
    pending: list[dict[str, Any]] = []
    for key, card in (progress.get("cards") or {}).items():
        if not isinstance(card, dict) or card.get("column") != "done" or card.get("done_event"):
            continue
        number = _issue(key)
        day = _day(card.get("done_day"))
        pr_url = card.get("pr")
        if number is None or day is None or not isinstance(pr_url, str) or not pr_url.strip():
            continue
        pending.append({
            "issue": number,
            "day": day,
            "act_id": card.get("act_id") if isinstance(card.get("act_id"), str) else None,
            "pr_url": pr_url,
            "merged_at": card.get("merged_at") if isinstance(card.get("merged_at"), str) else None,
            "label": experience_label("done", number),
        })
    pending.sort(key=lambda item: item["issue"])
    return pending


def remember_faces(progress: dict[str, Any], issues: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep a review or done card's title and URL after the issue leaves the open list."""
    faces: dict[int, tuple[str, str]] = {}
    for issue in issues or []:
        if not isinstance(issue, dict):
            continue
        number = _issue(issue.get("number"))
        if number is None:
            continue
        title = str(issue.get("title") or "").strip()[:300]
        url = str(issue.get("url") or issue.get("html_url") or "").strip()[:500]
        if not url.startswith("https://github.com/"):
            url = ""
        if title or url:
            faces[number] = (title, url)
    if not faces:
        return progress
    nxt = _copied(progress)
    cards = dict(nxt.get("cards") or {})
    changed = False
    for key, card in cards.items():
        if not isinstance(card, dict) or card.get("column") not in ("review", "done"):
            continue
        number = _issue(key)
        face = faces.get(number) if number is not None else None
        if face is None:
            continue
        title, url = face
        updated = dict(card)
        wrote = False
        if title and updated.get("title") != title:
            updated["title"] = title
            wrote = True
        if url and updated.get("url") != url:
            updated["url"] = url
            wrote = True
        if wrote:
            cards[key] = updated
            changed = True
    if not changed:
        return progress
    nxt["cards"] = cards
    return nxt


def done_cards_outside(issues: list[dict[str, Any]], progress: dict[str, Any], *,
                       repo: str) -> list[dict[str, Any]]:
    """Done cards whose issue is no longer open. They stay on the board, not in Prime's order."""
    present: set[int] = set()
    for issue in issues or []:
        if isinstance(issue, dict):
            number = _issue(issue.get("number"))
            if number is not None:
                present.add(number)
    extras: list[dict[str, Any]] = []
    parts = repo.split("/") if isinstance(repo, str) else []
    safe_repo = ""
    if len(parts) == 2 and all(part and part not in (".", "..") and " " not in part for part in parts):
        safe_repo = "/".join(parts)
    for key, card in (progress.get("cards") or {}).items():
        if not isinstance(card, dict) or card.get("column") != "done":
            continue
        number = _issue(key)
        if number is None or number in present:
            continue
        title = str(card.get("title") or "").strip() or f"Issue {number}"
        url = str(card.get("url") or "").strip()
        if not url.startswith("https://github.com/") and safe_repo:
            url = f"https://github.com/{safe_repo}/issues/{number}"
        pr_url = card.get("pr") if isinstance(card.get("pr"), str) else ""
        extras.append({
            "number": number,
            "title": title[:300],
            "url": url[:500],
            "labels": [],
            "updated_at": str(card.get("merged_at") or "")[:40],
            "column": "done",
            "pr": pr_url,
            "orion_overrode": False,
        })
    extras.sort(key=lambda card: card["number"])
    return extras


_CARD_FIELDS = ("column", "pr", "act_id", "taken_event", "done_event", "done_day",
                "merged_at", "title", "url", "emailed")


def overlay_settled(latest: dict[str, Any], before: dict[str, Any],
                    after: dict[str, Any]) -> dict[str, Any]:
    """Copy the cards this read changed onto the latest progress.

    The GitHub read takes long enough that a delivery can write the board in
    between. Replacing the whole string would drop that write.
    """
    if dump_progress(before) == dump_progress(after):
        return latest
    before_cards = before.get("cards") or {}
    after_cards = after.get("cards") or {}
    nxt = _copied(latest)
    cards = dict(nxt.get("cards") or {})
    changed = False
    for key, card in after_cards.items():
        if not isinstance(card, dict):
            continue
        prior = before_cards.get(key) if isinstance(before_cards.get(key), dict) else {}
        if card == prior:
            continue
        current = dict(cards.get(key) or {})
        wrote = False
        for field in _CARD_FIELDS:
            if field in card and card.get(field) != prior.get(field):
                current[field] = card[field]
                wrote = True
        if wrote:
            cards[key] = current
            changed = True
    if not changed:
        return latest
    nxt["cards"] = cards
    return nxt


def last_line(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""


def pull_url_at_end(line: str) -> Optional[str]:
    found = _PR_URL.search(line)
    return found.group(0) if found and line.endswith(found.group(0)) else None


def read_carry_reply(text: str) -> dict[str, Any]:
    """Only the last non-empty line counts. A line that starts with BLOCKED is a block even when it also ends with a pull request URL."""
    last = last_line(text)
    blocked = _BLOCKED.search(last)
    if blocked:
        return {"kind": "blocked", "reason": " ".join(blocked.group(1).split())[:300]}
    url = pull_url_at_end(last)
    return {"kind": "pr", "url": url} if url else {"kind": "unclear"}


def apply_reply(progress: dict[str, Any], issue: int, reply: dict[str, Any], *,
                 emailed: bool = False) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    nxt = _copied(progress)
    number = int(issue)
    key = str(number)
    card = dict((nxt.get("cards") or {}).get(key) or {"column": "working", "emailed": False})
    kind = reply.get("kind")
    event = None
    if card.get("column") == "done":
        # A later reply must not move a merged card back to review, blocked, or working.
        cards = dict(nxt.get("cards") or {})
        cards[key] = card
        nxt["cards"] = cards
        return nxt, None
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
        "offered_concern_id": progress.get("offered_concern_id"),
        "refused_day": progress.get("refused_day"),
        "refused_issue": progress.get("refused_issue"),
        "taken_day": progress.get("taken_day"),
        "taken_issue": progress.get("taken_issue"),
    })
    return out
