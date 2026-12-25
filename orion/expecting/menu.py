"""What Orion may be asked to guess about, and how each thing is settled. Pure: no database, no clock.

orion-prediction's live menu and settler and scripts/analysis/replay_expecting.py on past data use these same functions.
Design: docs/superpowers/specs/2026-12-24-expecting-loop-design.md ("What can be on the menu", "Check").
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from orion.expecting.score import OFFER_MAX, OFFER_MIN
from orion.expecting.usual import UsualRate, clock_rate, juniper_writes_rate
from orion.grammar.promise_acts import PROMISE_SIGNAL, VOID_NOTE_PREFIX
from orion.grammar.reply_base_rate import BASE_RATE_DAYS, BASE_RATE_MIN_DAYS, BASE_RATE_TZ
from orion.schemas.expecting import ExpectationMenuItemV1

MENU_MAX, CAN_CAUSE_MAX, TOPICS_MAX, FORECASTS_MAX = 8, 2, 3, 1
MAX_WINDOW = timedelta(hours=72)  # except where an open act sets its own
HISTORY = timedelta(days=45)  # what a live menu reads: 28 days of windows, their wait, and the longest act horizon

MEMORY_WAIT = timedelta(hours=14)  # 95% of memories are stored within this of the event
STREAM_WAIT = timedelta(hours=2)
# A visit to the office is one event, stored after it is over and quiet. In the 30 days to 2026-12-25 every fifth visit on the office
# camera was stored more than 2 hours after it began, and 99 in 100 within 4.5 hours.
OFFICE_CAMERA = "carbon"  # cam0 no longer looks at the office: its last session there was before 2026-12-21
OFFICE_WAIT = timedelta(hours=6)
MESSAGE_WAIT = timedelta(minutes=300)  # orion-prediction's reachable.SETTLE_GRACE; a test there keeps them equal
GIVE_UP = timedelta(days=7)  # after the deadline, how long something nobody could settle is waited for
# A thing could not have been seen when its sensor or service was up for less than this share of the window. Half a
# window of darkness is not that: the usual rate was counted with the same dark hours in it, and calling those windows
# unknown would keep only the ones where the thing did happen.
COULD_NOT_SEE = 0.20

# (key, source kind, words)
STREAMS = (
    ("office_24h", "office_session", "someone is seen in the office"),
    ("street_24h", "street_event", "something unusual is seen on the street camera"),
    ("step_24h", "project_step", "a step of one of my own projects lands"),
)
STREAM_KINDS = {key: kind for key, kind, _ in STREAMS}
STREAM_CAN_CAUSE = frozenset({"project_step"})
JUNIPER_HOURS = {"juniper_3h": 3, "juniper_12h": 12}
ACT_FAMILY = {"juniper_replied": "juniper_message", "juniper_answered": "juniper_answered", "promise_kept": "promise",
              "artifact_produced": "concern"}
ACT_CAN_CAUSE = frozenset({"promise_kept", "artifact_produced"})
FINDING, STREET = "forecast:finding:", "forecast:street:"

_ZONE = ZoneInfo(BASE_RATE_TZ)
_KEY_MAX, _TEXT_MAX = 300, 400
_AUTO_LABEL = re.compile(r"#[0-9a-f]{4,}\b")  # a name code gave someone it does not know: says nothing to Orion
Times = Sequence[tuple[datetime, datetime]]


@dataclass(frozen=True)
class Forecast:
    """A yes/no chance the prediction service already holds. ``graded``: how many such forecasts, or days, stand behind it."""

    key: str
    text: str
    chance: float
    graded: int
    deadline: datetime


@dataclass
class Past:
    """What is stored. A menu for a past moment uses only what was stored by then."""

    messages: list[datetime]  # sorted
    streams: Mapping[str, Times]
    streams_began: datetime
    topics: Mapping[str, Times]
    acts: Sequence[Mapping[str, Any]]  # oldest first
    act_words: Mapping[str, str]  # act_id -> what it was about
    forecasts: Sequence[Forecast] = field(default_factory=tuple)


@dataclass(frozen=True)
class Seen:
    """``happened`` None: unknown, and ``why`` says what proves that it could not have been seen."""

    happened: Optional[bool]
    at: datetime
    ref: Optional[str] = None
    why: Optional[str] = None


def topic_words(key: str) -> str:
    return re.sub(r"[-_]+", " ", key.split(":", 1)[-1]).strip()


def span(delta: timedelta) -> str:
    hours = delta.total_seconds() / 3600
    return (f"{max(1, round(hours * 60))} minutes" if hours < 1.5 else f"{round(hours)} hours" if hours < 48
            else f"{round(hours / 24)} days")


def act_answer(act: Mapping[str, Any]) -> Optional[bool]:
    """Did it come true? None: open, or closed without anyone having seen the answer.

    The ledger writes 0 on both a real no and "nobody can tell", and says which in the source and the note: a void note is censored, and
    "expired" means nobody reported (orion/grammar/act_ledger.py outcome_unreported). An expired promise is a real no: it is only
    called that when Juniper wrote in time and no reply kept it; the rest are void (orion/grammar/promise_acts.py)."""
    if act["closed_at"] is None or act["outcome_value"] is None or str(act.get("outcome_note") or "").startswith(VOID_NOTE_PREFIX):
        return None
    if act.get("outcome_source") == "expired" and act["signal_id"] != PROMISE_SIGNAL:
        return None
    return act["outcome_value"] >= 0.5


def act_rate(acts: Sequence[Mapping[str, Any]], act: Mapping[str, Any], at: datetime) -> Optional[UsualRate]:
    """How often acts of this kind, by this part of Orion, came true, among those that were still open at the same age.

    Only acts whose whole horizon had passed by "at": counting the ones that closed early would count mostly successes."""
    age = at - act["opened_at"]
    like = [a for a in acts if (a["signal_id"], a["actor"]) == (act["signal_id"], act["actor"])
            and at - timedelta(days=BASE_RATE_DAYS) <= a["opened_at"] and a["horizon_at"] <= at
            and act_answer(a) is not None and a["closed_at"] - a["opened_at"] > age]
    if len(like) < BASE_RATE_MIN_DAYS:
        return None
    return UsualRate((sum(bool(act_answer(a)) for a in like) + 0.5) / (len(like) + 1), len(like), "act_kind")


def wait_for(key: str) -> timedelta:
    """How long after the deadline the last row about this thing may still arrive."""
    if key in JUNIPER_HOURS:
        return MESSAGE_WAIT
    if key.startswith("topic:"):
        return MEMORY_WAIT
    if key == "office_24h":
        return OFFICE_WAIT
    if key in STREAM_KINDS or key.startswith(("act:", "forecast:")):
        return STREAM_WAIT
    raise ValueError(f"no way to check {key.split(':', 1)[0]!r}")


def street_words(label: str, start: datetime, end: datetime) -> Optional[str]:
    label = " ".join(str(label or "").split())
    if not label or _AUTO_LABEL.search(label):
        return None
    a, b = start.astimezone(_ZONE), end.astimezone(_ZONE)
    return f"{label} is seen on the street between {a:%A %H:%M} and {b:%H:%M}"


# ----------------------------------------------------------------------------------------------- the menu

def build_menu(past: Past, at: datetime, *, open_until: Mapping[str, datetime], picture_words: str = "",
               limit: int = MENU_MAX, checked_by: Optional[datetime] = None) -> list[ExpectationMenuItemV1]:
    """At most ``limit`` things, chosen by code. ``open_until``: key -> until when an earlier guess about it runs.

    ``checked_by`` is for past data: a thing is left out when its window and wait are not over by then, so that offering
    never depends on how it ended."""
    limit = max(1, min(limit, MENU_MAX))

    def offer(to: list[ExpectationMenuItemV1], key: str, family: str, text: str, rate: Optional[UsualRate], deadline: datetime,
              *, can_cause: bool = False, act_id: Optional[str] = None) -> bool:
        if rate is None or not OFFER_MIN <= rate.rate <= OFFER_MAX or open_until.get(key, at) > at or len(key) > _KEY_MAX:
            return False
        if checked_by is not None and deadline + wait_for(key) > checked_by:
            return False
        to.append(ExpectationMenuItemV1(
            key=key, family=family, text=text if len(text) <= _TEXT_MAX else text[:_TEXT_MAX - 1] + "…", usual=rate.rate,
            usual_n=rate.n, usual_kind=rate.kind, opened_at=at, deadline=deadline, act_id=act_id, orion_can_cause=can_cause))
        return True

    def known(times: Times) -> list[tuple[datetime, datetime]]:
        return [t for t in times if t[1] <= at]

    main: list[ExpectationMenuItemV1] = []
    own: list[ExpectationMenuItemV1] = []
    for key, hours in JUNIPER_HOURS.items():
        length = timedelta(hours=hours)
        offer(main, key, "juniper_message", f"Juniper writes to me within {hours} hours",
              juniper_writes_rate(past.messages, at=at, length=length), at + length)

    day = timedelta(hours=24)
    for key, kind, words in STREAMS:
        times = past.streams.get(kind, [])
        can = kind in STREAM_CAN_CAUSE
        began = max(past.streams_began, times[0][0]) if times and can else past.streams_began
        offer(own if can else main, key, kind, f"{words} within 24 hours",
              clock_rate(known(times), at=at, length=day, began=began, wait=wait_for(key)), at + day, can_cause=can)

    offered: Counter[str] = Counter()
    for act in reversed(past.acts):  # newest first, one per kind
        signal, closed = act["signal_id"], act["closed_at"]
        if act["opened_at"] > at or act["horizon_at"] <= at or (closed is not None and closed <= at) or offered[signal]:
            continue
        about = past.act_words.get(act["act_id"], "")
        if not about and signal != "juniper_replied":
            continue
        ago, left = span(at - act["opened_at"]), span(act["horizon_at"] - at)
        words = {
            "juniper_replied": f"Juniper writes to me within {left}, after the message I sent her {ago} ago",
            "juniper_answered": f"Juniper can tell me, within {left}, what I asked her {ago} ago: {about}",
            "promise_kept": f"I keep, within {left}, the promise I made {ago} ago: {about}",
            "artifact_produced": f"the concern I took on {ago} ago is answered, not let go, within {left}: {about}",
        }[signal]
        can = signal in ACT_CAN_CAUSE
        offered[signal] += offer(own if can else main, f"act:{signal}", ACT_FAMILY[signal], words, act_rate(past.acts, act, at),
                                 act["horizon_at"], can_cause=can, act_id=act["act_id"])

    held: list[ExpectationMenuItemV1] = []
    for f in past.forecasts:
        if at < f.deadline <= at + MAX_WINDOW:
            offer(held, f.key, f.key.rsplit(":", 1)[0], f.text, UsualRate(f.chance, f.graded, "forecast"), f.deadline)
    held = sorted(held, key=lambda i: (abs(i.usual - 0.5), i.key))[:FORECASTS_MAX]

    topics: list[ExpectationMenuItemV1] = []
    two = timedelta(hours=48)
    first = min((t for times in past.topics.values() for t, _ in times), default=at)
    for key, times in past.topics.items():
        offer(topics, f"topic:{key}", f"topic:{key}",
              f"{topic_words(key)} ({key.split(':', 1)[0]}) comes up in something that happens within 48 hours",
              clock_rate(known(times), at=at, length=two, began=first, wait=MEMORY_WAIT), at + two)
    said_now = picture_words.casefold()
    topics.sort(key=lambda i: (topic_words(i.key.split(":", 1)[1]).casefold() not in said_now, abs(i.usual - 0.5), i.key))

    own = own[:min(CAN_CAUSE_MAX, limit)]
    held = held[:limit - len(own)]
    topics = topics[:TOPICS_MAX - len(held)]  # a forecast takes a topic's place
    room = limit - len(own) - len(held)
    return [*main[:max(0, room - len(topics))], *topics][:room] + held + own


# ----------------------------------------------------------------------------------------------- the check

def first_in(rows: Iterable[Sequence[Any]], lo: datetime, hi: datetime, wait: timedelta) -> Optional[Sequence[Any]]:
    """The first row (when it happened, when it was stored, ...) inside (lo, hi] that was stored by the end of the wait."""
    return min((r for r in rows if lo < r[0] <= hi and r[1] <= hi + wait), key=lambda r: r[0], default=None)


def settle_window(rows: Iterable[Sequence[Any]], *, opened: datetime, deadline: datetime, wait: timedelta,
                  not_seen_because: Optional[str] = None) -> Seen:
    """A quiet stream did not happen. Unknown only with ``not_seen_because``: separate proof that it could not have been seen.
    ``rows``: (happened, stored[, ref])."""
    row = first_in(rows, opened, deadline, wait)
    if row is not None:
        return Seen(True, row[0], str(row[2]) if len(row) > 2 else None)
    return Seen(None, deadline, why=not_seen_because) if not_seen_because else Seen(False, deadline)


def settle_act(act: Optional[Mapping[str, Any]], *, deadline: datetime, now: datetime) -> Optional[Seen]:
    """The act ledger's own outcome. None: nobody has closed the act yet, so wait."""
    if act is None:
        return Seen(None, deadline, why="the act is not in the ledger")
    ref = f"act:{act['act_id']}"
    if act["closed_at"] is None:
        return Seen(None, deadline, ref, "nobody closed the act") if now > deadline + GIVE_UP else None
    at = min(act["closed_at"], act["horizon_at"])
    happened = act_answer(act)
    if happened is None:
        return Seen(None, at, ref, f"nobody could see how the act ended: {act.get('outcome_note') or 'no outcome stored'}"[:200])
    return Seen(happened, at, ref)


_FORECAST_STATUS: dict[str, Optional[bool]] = {
    "happened": True, "not_happened": False, "void": None,  # a graded finding bet
    "met": True, "missed": False, "unscorable": None,  # a scored street forecast
}


def settle_forecast(status: Optional[str], *, deadline: datetime, now: datetime, ref: Optional[str] = None,
                    void_reason: Optional[str] = None) -> Optional[Seen]:
    """The result the forecast's own grader stored. None: not graded yet, so wait."""
    if status not in _FORECAST_STATUS:
        return (Seen(None, deadline, ref, "nobody graded the forecast") if now > deadline + GIVE_UP else None)
    happened = _FORECAST_STATUS[status]
    if happened is None:
        return Seen(None, deadline, ref, "the camera was not watching" if status == "unscorable"
                    else f"the bet was void: {void_reason or 'no reason stored'}"[:200])
    return Seen(happened, deadline, ref)


def share_up(changes: Iterable[tuple[datetime, bool]], lo: datetime, hi: datetime) -> float:
    """The share of (lo, hi] a service was up. ``changes``: (when, is it up now). Nothing recorded: up."""
    up, since, total = True, lo, timedelta(0)
    for when, now_up in sorted(changes):
        when = min(max(when, lo), hi)
        total += (when - since) if up else timedelta(0)
        up, since = now_up, when
    total += (hi - since) if up else timedelta(0)
    return total / (hi - lo) if hi > lo else 1.0


def seen_in_past(past: Past, item: ExpectationMenuItemV1) -> Seen:
    """What became of a thing, from the same stored rows the menu was built on. For past data."""
    if item.key in JUNIPER_HOURS:
        rows: Iterable[Sequence[Any]] = ((t, t) for t in past.messages)
    elif item.key in STREAM_KINDS:
        rows = past.streams.get(STREAM_KINDS[item.key], [])
    elif item.key.startswith("topic:"):
        rows = past.topics.get(item.key.split(":", 1)[1], [])
    elif item.act_id is not None:
        act = next((a for a in past.acts if a["act_id"] == item.act_id), None)
        return settle_act(act, deadline=item.deadline, now=item.deadline) or Seen(None, item.deadline, why="nobody closed the act")
    else:
        raise ValueError(f"no way to check {item.key.split(':', 1)[0]!r} in past data")
    return settle_window(rows, opened=item.opened_at, deadline=item.deadline, wait=wait_for(item.key))
