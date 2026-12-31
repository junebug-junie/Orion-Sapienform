"""Which attention wins are offered to Prime, and which are held back (attention winner design, patch 3).

Design: docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md. A WIN is one source holding the contest for
two rows in a row, at most 15 minutes apart. Each run is judged once, at its second row.

Every check here runs BEFORE the coin flip, so it treats both arms the same: a win counts only if an offer of it could wake
Prime right now. The coin is a true random draw stored once per win. It is never a hash of the win id, because anyone who can
read this code could compute that.

Pure: no I/O, no clock of its own. The reader is services/orion-durable-runs/app/attention_win_offers.py.
"""
from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
from uuid import NAMESPACE_URL, uuid5

from orion.feeling.attention import WON_ID_KEY

FAMILY = "attention.win"
REF_PREFIX = "attention_win:"
PRODUCER = "orion-durable-runs.attention_win"
# Each already has its own path to an act: chat, reading and games.
OWN_PATH = frozenset({"world:chat", "world:reading", "world:play", "node:prediction.chat_turn"})

MAX_ROW_GAP = timedelta(minutes=15)      # longer: the contest stopped in between
SAME_SOURCE_GAP = timedelta(hours=6)
ANY_WIN_GAP = timedelta(hours=2)
OFFER_LIFE = timedelta(hours=2)          # = ANY_WIN_GAP, so one offer is never open in the next win's window
DAY = timedelta(hours=24)
MAX_COUNTED_PER_DAY = 8
PRIME_THOUGHTS_CEILING = 20              # of Prime's 24 in 24 hours (orion/prime/hunger.py DAILY_BUDGET)
PROOF_WINDOW = timedelta(hours=24)
# A proof offer must wake Prime this soon. orion-mind without the attention.win rule wakes on it too, but at 90 minutes.
PROOF_WAKE = timedelta(minutes=30)
TARGET_COUNTED = 166
MAX_DAYS = 45
LOST_DAY_GAP = timedelta(hours=6)        # a day with a longer contest gap does not count toward MAX_DAYS


@dataclass(frozen=True)
class Tick:
    """One broadcast row. ``source`` None: nothing won."""
    at: datetime
    source: Optional[str]
    loop_id: Optional[str] = None
    salience: Optional[float] = None
    transition_id: Optional[str] = None  # the feeling change that won this row (orion/feeling/attention.py:WON_ID_KEY)


@dataclass(frozen=True)
class Win:
    win_id: str
    source: str
    loop_id: Optional[str]
    salience: Optional[float]
    first_at: datetime
    won_at: datetime
    transition_id: Optional[str] = None


@dataclass(frozen=True)
class Prior:
    """An earlier win that used a slot: counted, or the uncounted proof offer."""
    source: str
    won_at: datetime


def tick_from_row(at: datetime, contest: Any, loop_id: Optional[str]) -> Tick:
    """``contest``: the row's frame.debug.world_first. Salience is the winner's own percentile, as the contest computed it."""
    contest = contest if isinstance(contest, Mapping) else {}
    source = str(contest.get("winner") or "").strip() or None
    sal = None
    for c in contest.get("candidates") or []:
        if source and isinstance(c, Mapping) and c.get("source_id") == source:
            v = c.get("percentile_now")
            sal = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    return Tick(at=at, source=source, loop_id=loop_id or None, salience=sal, transition_id=contest.get(WON_ID_KEY) or None)


def win_id_for(source: str, first_at: datetime) -> str:
    return str(uuid5(NAMESPACE_URL, f"orion:attention_win:{source}:{first_at.timestamp():.3f}"))


def find_wins(ticks: Iterable[Tick]) -> list[Win]:
    """Every run's win, judged once at its second row. Ticks oldest first. A no-winner row or a gap ends a run.
    A caller that starts mid-run would name a different first row: read from well before the newest row."""
    out: list[Win] = []
    first: Optional[Tick] = None
    prev: Optional[Tick] = None
    n = 0
    for t in ticks:
        if t.source and prev is not None and prev.source == t.source and t.at - prev.at <= MAX_ROW_GAP:
            n += 1
        else:
            first, n = t, 1
        prev = t
        if t.source and n == 2 and first is not None:
            out.append(Win(win_id_for(t.source, first.at), t.source, t.loop_id, t.salience, first.at, t.at,
                           t.transition_id or first.transition_id))
    return out


def why_not_counted(win: Win, priors: Sequence[Prior], *, prime_thoughts_24h: Optional[int], quiet: bool,
                    has_own_want: bool, what_happened: Optional[str], prime_off: bool = False) -> Optional[str]:
    """None: the win counts, so the coin is flipped. Else the first reason it does not. Runs before the coin."""
    past = [p for p in priors if p.won_at <= win.won_at]
    if win.source in OWN_PATH:
        return "own_path"
    if win.salience is None:
        return "no_salience"
    if any(p.source == win.source and win.won_at - p.won_at < SAME_SOURCE_GAP for p in past):
        return "same_source_6h"
    if any(win.won_at - p.won_at < ANY_WIN_GAP for p in past):
        return "within_2h"
    if sum(1 for p in past if win.won_at - p.won_at < DAY) >= MAX_COUNTED_PER_DAY:
        return "day_full"
    if prime_off:
        return "prime_off"  # switched off in Hub (PR #5223): nothing can wake it
    if prime_thoughts_24h is None:
        return "prime_budget_unknown"
    if prime_thoughts_24h == 0:
        return "prime_silent"  # it thinks 8 to 24 times a day: none means the loop is down, and nothing could wake it
    if prime_thoughts_24h >= PRIME_THOUGHTS_CEILING:
        return "prime_budget"
    if quiet:
        return "source_quiet"
    if has_own_want:
        return "has_own_want"
    if not (what_happened or "").strip():
        return "nothing_found"
    return None


def source_is_quiet(last_offer_at: Optional[datetime], woke_did_something: Sequence[Optional[bool]],
                    now: datetime) -> bool:
    """The source's LAST offer, under 24 h ago, woke a thought that did nothing. ``woke_did_something``: the stored value of
    each thought that offer woke. Unknown (None) is not "did nothing", and an offer that woke nobody proves no boredom."""
    if last_offer_at is None or now - last_offer_at >= DAY:
        return False
    return any(v is False for v in woke_did_something) and not any(v is True for v in woke_did_something)


def draw_arm(randbelow: Callable[[int], int] = secrets.randbelow) -> str:
    return "offered" if randbelow(2) == 0 else "held_back"


def offer_ref(win_id: str) -> str:
    return f"{REF_PREFIX}{win_id}"


def proof_state(*, first_proof_at: Optional[datetime], proven_at: Optional[datetime], now: datetime) -> str:
    """``proving``: wins are offered without a coin and not counted. ``running``: the coin is on. ``failed``: no proof offer woke
    Prime within 24 hours, so the test stays stopped until its cause is fixed and a new test id is set."""
    if proven_at is not None:
        return "running"
    if first_proof_at is not None and now - first_proof_at >= PROOF_WINDOW:
        return "failed"
    return "proving"


def trial_state(*, started_at: datetime, now: datetime, counted_at: Sequence[datetime],
                gaps: Sequence[tuple[datetime, datetime]], changed_at: Optional[datetime]) -> str:
    """``running``, ``over``, or ``changed``: what Prime reads changed while the test ran (issue #5334), so it stops for good. A
    test that had already ended before the change is over, and stays over."""
    end = now if changed_at is None else min(now, changed_at)
    if trial_is_over(started_at=started_at, now=end, counted=sum(1 for at in counted_at if at <= end), gaps=gaps):
        return "over"
    return "running" if changed_at is None else "changed"


def read_by_one_prime(won_at: datetime, changed_at: Optional[datetime]) -> bool:
    """The win's whole two hours passed before Prime changed."""
    return changed_at is None or won_at + OFFER_LIFE <= changed_at


def trial_is_over(*, started_at: datetime, now: datetime, counted: int,
                  gaps: Sequence[tuple[datetime, datetime]]) -> bool:
    """166 counted wins, or 45 days. A day (24 h from the start) that the contest was silent for over 6 hours of is not
    one of the 45."""
    if counted >= TARGET_COUNTED:
        return True
    days = int((now - started_at) / DAY)
    if days < MAX_DAYS:
        return False

    def silent(d: int, gap: tuple[datetime, datetime]) -> timedelta:
        return min(gap[1], started_at + (d + 1) * DAY) - max(gap[0], started_at + d * DAY)

    lost: set[int] = set()
    for g in gaps:
        if g[1] - g[0] <= LOST_DAY_GAP:
            continue
        over = {d for d in range(days) if silent(d, g) > LOST_DAY_GAP}
        most = max(range(days), key=lambda d: silent(d, g))  # 7 h split over two days still costs one day
        lost |= over or ({most} if silent(most, g) > timedelta(0) else set())
    return days - len(lost) >= MAX_DAYS
