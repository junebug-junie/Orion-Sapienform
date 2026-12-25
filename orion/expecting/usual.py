"""How often a thing usually happens. The live menu and the replay on past data use these same functions.

``times`` is always (when it happened, when it was stored): a window counts only what was stored by the end of its wait, as
the outcome will be counted."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence
from zoneinfo import ZoneInfo

from orion.grammar.reply_base_rate import BASE_RATE_DAYS, BASE_RATE_MIN_DAYS, BASE_RATE_TZ
from orion.schemas.expecting import UsualRateKind

JUST_WROTE = timedelta(minutes=30)
START_GAP = timedelta(hours=3)  # her messages closer than this are one start, or one long talk would count many times
_ZONE = ZoneInfo(BASE_RATE_TZ)
Times = Sequence[tuple[datetime, datetime]]


@dataclass(frozen=True)
class UsualRate:
    rate: float  # (hits + 0.5) / (n + 1): never exactly 0 or 1
    n: int
    kind: UsualRateKind


def _rate(hits: int, n: int, kind: UsualRateKind) -> Optional[UsualRate]:
    return UsualRate((hits + 0.5) / (n + 1), n, kind) if n >= BASE_RATE_MIN_DAYS else None


def _hit(times: Times, lo: datetime, hi: datetime, wait: timedelta) -> bool:
    return any(lo < t <= hi and stored <= hi + wait for t, stored in times)


def clock_rate(times: Times, *, at: datetime, length: timedelta, began: datetime, wait: timedelta = timedelta(0),
               quiet_only: Optional[Sequence[datetime]] = None) -> Optional[UsualRate]:
    """The same clock window on each of the last 28 days. Only windows that ended, with their wait, before ``at`` count.

    ``quiet_only``: her messages, sorted. Days when one came in the 30 minutes before the window are left out."""
    n = hits = 0
    local = at.astimezone(_ZONE)
    for k in range(1, BASE_RATE_DAYS + 1):
        lo = (local - timedelta(days=k)).astimezone(timezone.utc)
        hi = lo + length
        if lo < began or hi + wait > at:
            continue
        if quiet_only is not None and bisect_right(quiet_only, lo) > bisect_left(quiet_only, lo - JUST_WROTE):
            continue
        n += 1
        hits += _hit(times, lo, hi, wait)
    return _rate(hits, n, "clock" if quiet_only is None else "quiet")


def just_wrote(messages: Sequence[datetime], at: datetime) -> bool:
    """``messages`` sorted. A message at ``at`` itself counts."""
    i = bisect_right(messages, at)
    return i > 0 and at - messages[i - 1] <= JUST_WROTE


def after_writing_rate(messages: Sequence[datetime], *, at: datetime, length: timedelta) -> Optional[UsualRate]:
    """After she starts writing, how often does she write again within the window? The window opens as long after the start
    as ``at`` is after her last message, so the rate describes the same moment of a talk."""
    i = bisect_right(messages, at)
    if i == 0:
        return None
    since = at - messages[i - 1]
    n = hits = 0
    before: Optional[datetime] = None  # her message before this one, counted or not: a talk lasts as long as she keeps writing
    for t in messages[:i]:
        before, gap = t, t - before if before else START_GAP
        if gap < START_GAP:
            continue
        lo, hi = t + since, t + since + length
        if t < at - timedelta(days=BASE_RATE_DAYS) or hi > at:
            continue
        n += 1
        hits += bisect_right(messages, hi) > bisect_right(messages, lo)
    return _rate(hits, n, "just_wrote")


def juniper_writes_rate(messages: Sequence[datetime], *, at: datetime, length: timedelta) -> Optional[UsualRate]:
    """The rate for "Juniper writes within ``length``", given whether she is already talking."""
    known = sorted(m for m in messages if m <= at)
    if not known:
        return None
    plain = [(m, m) for m in known]
    given = (after_writing_rate(known, at=at, length=length) if just_wrote(known, at)
             else clock_rate(plain, at=at, length=length, began=known[0], quiet_only=known))
    return given or clock_rate(plain, at=at, length=length, began=known[0])
