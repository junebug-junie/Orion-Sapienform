"""What may be guessed about: at most MENU_MAX things code can check, each with its usual rate. Pure.

The rules are the replay's (scripts/analysis/replay_expecting.py, PR #5885), for a live moment: nothing here knows an outcome. Off the
menu: the self-check's verdicts (Orion's review: they grade what Orion does), whether a run made something (nearly always), whether an
output was used, how Orion's own turn will go (the turn self-bets own that), and Juniper's next hour (reachable.py owns it)."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Collection, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from orion.expecting.words import USUAL_MAX, USUAL_MIN
from orion.grammar.reply_base_rate import BASE_RATE_DAYS, BASE_RATE_MIN_DAYS, BASE_RATE_TZ, base_rate_from_turns
from orion.schemas.expecting import ExpectationItemV1

MENU_MAX, CAN_CAUSE_MAX, TOPICS_MAX = 8, 2, 3
MEMORY_WAIT = timedelta(hours=14)  # 95% of memories are stored within this of the event
STREAM_WAIT = timedelta(hours=2)
MESSAGE_WAIT = timedelta(minutes=300)  # services/orion-prediction/app/reachable.py SETTLE_GRACE: saved when the reply ends
DAY, TWO_DAYS = timedelta(hours=24), timedelta(hours=48)

# source kind -> (words, can Orion bring it about)
STREAMS: dict[str, tuple[str, bool]] = {
    "office_session": ("Juniper is seen at the office laptop", False),
    "street_event": ("something unusual is seen on the street camera", False),
    "project_step": ("a step of one of my own projects lands", True),
}
# (signal, actor) -> (family, can Orion bring it about). Which open acts may be guessed about.
ACT_KINDS: dict[tuple[str, str], tuple[str, bool]] = {
    ("juniper_replied", "hub.outreach"): ("juniper_message", False),
    ("juniper_answered", "vision.ask"): ("juniper_answered", False),
    ("promise_kept", "hub.promise"): ("promise", True),
    ("artifact_produced", "prime"): ("concern", True),
}

Times = Sequence[tuple[datetime, datetime]]  # (when it happened, when it was stored)


@dataclass
class Past:
    """What was stored before the moment."""

    messages: list[datetime] = field(default_factory=list)  # sorted
    streams: Mapping[str, Times] = field(default_factory=dict)
    streams_began: Mapping[str, datetime] = field(default_factory=dict)  # since when each kind could have been seen
    topics: Mapping[str, Times] = field(default_factory=dict)
    acts: Sequence[Mapping[str, Any]] = ()
    act_words: Mapping[str, str] = field(default_factory=dict)


def wait_for(family: str) -> timedelta:
    """How long after the deadline a late row may still arrive."""
    return MESSAGE_WAIT if family == "juniper_message" else MEMORY_WAIT if family.startswith("topic:") else STREAM_WAIT


def daily_rate(times: Times, *, at: datetime, length: timedelta, began: datetime,
               wait: timedelta = timedelta(0)) -> Optional[tuple[float, int]]:
    """(usual rate, windows it rests on): in how many of the last 28 same-clock windows did it happen? None under 7 windows. A window
    counts only when it and its wait ended before ``at``, and a row only when it was stored within that wait: as the result will be read."""
    n = hits = 0
    local = at.astimezone(ZoneInfo(BASE_RATE_TZ))
    for k in range(1, BASE_RATE_DAYS + 1):
        lo = (local - timedelta(days=k)).astimezone(timezone.utc)
        hi = lo + length
        if lo < began or hi + wait > at:
            continue
        n += 1
        hits += any(lo < t <= hi and stored <= hi + wait for t, stored in times)
    return ((hits + 0.5) / (n + 1), n) if n >= BASE_RATE_MIN_DAYS else None


def _expired_or_void(act: Mapping[str, Any]) -> bool:
    return act.get("outcome_source") == "expired" or str(act.get("outcome_note") or "").startswith("void:")


def act_result(act: Mapping[str, Any]) -> Optional[tuple[str, Optional[str]]]:
    """(result, why unknown) of an act the ledger closed; None while it is open. "expired" and a void act say nothing: not a miss."""
    if act.get("closed_at") is None:
        return None
    if _expired_or_void(act):
        return "unknown", "the act ledger closed it as expired or void"
    if act.get("outcome_value") is None:
        return "unknown", "the act closed without an outcome"
    return ("happened" if float(act["outcome_value"]) >= 0.5 else "did_not_happen"), None


def act_rate(acts: Sequence[Mapping[str, Any]], act: Mapping[str, Any], at: datetime) -> Optional[tuple[float, int]]:
    """How often acts like this one really came true, among those that were still open at the same age. Only acts whose whole horizon
    has passed: counting the ones that closed early would count mostly successes. Never the act's own stated chance."""
    age = at - act["opened_at"]
    like = [a for a in acts if (a["signal_id"], a["actor"]) == (act["signal_id"], act["actor"])
            and at - timedelta(days=BASE_RATE_DAYS) <= a["opened_at"] and a["horizon_at"] <= at
            and (r := act_result(a)) is not None and r[0] != "unknown" and a["closed_at"] - a["opened_at"] > age]
    if len(like) < BASE_RATE_MIN_DAYS:
        return None
    return (sum(act_result(a)[0] == "happened" for a in like) + 0.5) / (len(like) + 1), len(like)


def topic_words(key: str) -> str:
    return re.sub(r"[-_]+", " ", key.split(":", 1)[-1]).strip()


def span(delta: timedelta) -> str:
    hours = delta.total_seconds() / 3600
    return f"{max(1, round(hours * 60))} minutes" if hours < 1.5 else f"{round(hours)} hours" if hours < 48 else f"{round(hours / 24)} days"


def _act_text(act: Mapping[str, Any], about: str, at: datetime) -> str:
    ago, left = span(at - act["opened_at"]), span(act["horizon_at"] - at)
    return {
        "juniper_replied": f"Juniper writes to me within {left}, after the message I sent her {ago} ago",
        "juniper_answered": f"Juniper answers, within {left}, the question I asked her {ago} ago: {about}",
        "promise_kept": f"I keep, within {left}, the promise I made {ago} ago: {about}",
        "artifact_produced": f"the concern I took on {ago} ago is answered, not let go, within {left}: {about}",
    }[act["signal_id"]]


def build_menu(past: Past, at: datetime, *, open_keys: Collection[str] = (), picture_words: str = "") -> list[ExpectationItemV1]:
    """``open_keys``: what an open guess is already about. It is not offered again until that one is settled."""
    main: list[ExpectationItemV1] = []
    own: list[ExpectationItemV1] = []
    topics: list[ExpectationItemV1] = []

    def offer(to: list[ExpectationItemV1], key: str, family: str, text: str, rate: Optional[tuple[float, int]], deadline: datetime,
              can_cause: bool = False, act_id: Optional[str] = None) -> bool:
        if rate is None or not USUAL_MIN <= rate[0] <= USUAL_MAX or key in open_keys:
            return False
        to.append(ExpectationItemV1(key=key, family=family, text=text, usual=rate[0], usual_n=rate[1], deadline=deadline, act_id=act_id,
                                    orion_can_cause=can_cause))
        return True

    messages = [t for t in past.messages if t <= at]
    for hours in (3, 12):
        base = base_rate_from_turns(messages, opened_at=at, horizon_sec=hours * 3600.0, first_turn_at=messages[0] if messages else None)
        offer(main, f"juniper_{hours}h", "juniper_message", f"Juniper writes to me within {hours} hours",
              (base.rate, base.days) if base else None, at + timedelta(hours=hours))

    for kind, (words, can) in STREAMS.items():
        if kind not in past.streams_began:
            continue
        times = [t for t in past.streams.get(kind, ()) if t[1] <= at]
        offer(own if can else main, f"{kind}_24h", kind, f"{words} within 24 hours",
              daily_rate(times, at=at, length=DAY, began=past.streams_began[kind]), at + DAY, can)

    offered: Counter[tuple[str, str]] = Counter()
    for act in sorted(past.acts, key=lambda a: a["opened_at"], reverse=True):  # the newest open one of each kind
        kind_of = (act["signal_id"], act["actor"])
        about = past.act_words.get(act["act_id"], "")
        if (kind_of not in ACT_KINDS or offered[kind_of] or act["opened_at"] > at or act["horizon_at"] <= at
                or act["closed_at"] is not None or (not about and act["signal_id"] != "juniper_replied")):
            continue
        family, can = ACT_KINDS[kind_of]
        offered[kind_of] += offer(own if can else main, f"act:{act['act_id']}", family, _act_text(act, about, at),
                                  act_rate(past.acts, act, at), act["horizon_at"], can, act["act_id"])

    known = {key: [t for t in times if t[1] <= at] for key, times in past.topics.items()}
    first = min((t for times in known.values() for t, _ in times), default=at)
    for key, times in known.items():
        offer(topics, f"topic:{key}", f"topic:{key}", f"{topic_words(key)} ({key.split(':', 1)[0]}) comes up in something that happens "
              "within 48 hours", daily_rate(times, at=at, length=TWO_DAYS, began=first, wait=MEMORY_WAIT), at + TWO_DAYS)
    said = picture_words.casefold()
    topics.sort(key=lambda i: (topic_words(i.key.split(":", 1)[1]).casefold() not in said, abs(i.usual - 0.5), i.key))

    own = own[:CAN_CAUSE_MAX]
    room = MENU_MAX - len(own)
    return [*main[:max(0, room - min(TOPICS_MAX, len(topics)))], *topics[:TOPICS_MAX]][:room] + own
