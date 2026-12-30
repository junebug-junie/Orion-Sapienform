"""Which look starts next, and who is turned away: the coordinator's rules, with no I/O (issue #5157, tasks C7 and C12).

Order, from the design (docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, section 3):

1. A domain that has waited 24 h goes first, from the thing that has waited longest.
2. Then a mode is drawn. Context-led is refused until the replay passes, so the draw is between coverage and wandering.
3. Cost divides the score: of two equal starts the cheaper one goes first.
4. A place just visited is held down until its source has had time to change.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Optional, Sequence, get_args

from orion.schemas.agenda import REQUEST_REF
from orion.schemas.exploration import Domain, ExplorationRequestV1, ExplorationWorkV1
from orion.schemas.presence import PrimePresenceV1, presence_now
from orion.schemas.regulation import ArousalLevel

DOMAINS: tuple[str, ...] = get_args(Domain)
DUE_AFTER = timedelta(hours=24)
# The same start and kind is one look in this window.
REPEAT_WINDOW = timedelta(hours=24)
# How ``asked_by`` begins when Prime or Juniper asked for the look: by itself, or by an answer that says to look there first.
DIRECTION_REF = "agenda_direction:"
ASKED_FOR = (REQUEST_REF, DIRECTION_REF)
# A model may choose a tied step while Prime is at rest or gathering, never while a thought needs the lane (issue #5707, Juniper's choice).
PICK_ACTIVATIONS = frozenset({"low_activity", "gathering"})
# A strained or unread body also reads as low_activity, so the body is asked by name. Any word not here is a no.
PICK_BODIES: frozenset[ArousalLevel] = frozenset({"engaged", "idle"})

# The context has not passed its replay (step 3b of the design). The patch that shows it passed changes this line, and that patch
# must also store the closing time of the comparison of modes before the first context-led look.
REPLAY_PASSED = False
CONTEXT_LED_WAITS = "context_led_waits_for_the_replay"
ONLY_PRIME_INVESTIGATES = "only_prime_asks_for_an_investigation"
# A closing time stored before the first context-led look, by a trial, that leaves less than the whole comparison: its arms would be
# readable while it runs. Only the database's owner can remove the row. A second comparison needs its own window name, here and in both views.
MODE_TEST_TOO_SHORT = "mode_test_window_closes_too_early"

# --- a graph look that died with the graph login still owes one (issue #6025) --------------------------------------
# While the explorers' graph login was gone (issue #5267) every graph look failed. That happened twice: 2026-12-19 20:33Z to 12-22 20:33Z,
# and 12-24 03:32Z to 12-29 03:33Z. 200 looks failed, from 84 starts. A look that failed leaves its start unvisited (orion-explorer coordinator._finish), so ``due`` and ``coverage`` can draw
# it again, and nothing makes sure of it. This is the making sure. A start stops owing in one of two ways, and both are a stored row: its
# graph record was opened, or it was written off by reason. Nothing stops owing because time went by. Each login failure is its own debt:
# only what came after a start's newest one can pay it, count as a try, or write it off.
GRAPH_DEBT_REF = "graph_debt:"          # asked_by of a look that pays back one lost to the outage, then the start's own ref
DEBT_TRIES = 3                         # looks that did not open it, all after its newest login failure; then it is written off
DEBT_OVER = timedelta(days=21)         # a start the agenda rules out is written off this long after its failure and the newest answer about it, by that reason
DEBT_SPACING = timedelta(hours=2)      # between two looks of this repair, and between two write-offs: at most 12 a day of each
UNTESTED = "untested_on_purpose"       # how a written-off start says so, at the front of its row's reason. orion/dig/mind.py reads it
# A row ``o`` of the ledger is a graph look that opened its start. The debt (orion-explorer store.GRAPH_DEBT) and mind-now both go by this one.
# It leaves ``mode`` out, because mind-now never asks how a look was picked. The debt adds that a check pays nothing. For mind-now a check that
# opened the start did look there.
OPENED_ITS_START = ("(o.kind = 'explorer' AND o.domain = 'graph' "
                    "AND (o.state = 'done' OR (o.state IN ('stopped', 'failed') AND o.start_ref = ANY(o.opened_refs))))")
# The failures this debt is made of: the read never happened because the login was gone (issue #5267). A graph look that failed for any
# other reason is not debt: the ordinary rules already try an unread start again the next day. The first is redis' own name for a login that
# is gone or has a wrong password. The second is a service that was started without the login's settings. A test holds both to what the reader
# stores, and /health counts the graph looks that failed for another reason, so a login failure in new words does not pass for "nothing owed".
OUTAGE_REASONS: tuple[str, ...] = ("AuthenticationError", "the read-only graph user is not set")


@dataclass(frozen=True)
class ChainLimits:
    depth: int = 3
    children: int = 2
    chain: int = 12


@dataclass(frozen=True)
class Start:
    """A thing an explorer can start from. ``changed_at``: its newest record. ``period_sec``: its source's measured pace."""

    ref: str
    domain: str
    first_at: datetime
    changed_at: datetime
    period_sec: Optional[float] = None


@dataclass(frozen=True)
class DebtStart:
    """A start that still owes the graph look that failed while the login was gone (issue #6025).

    ``last_fail_at``: its newest login failure. ``tries``: looks this repair made after that which did not open it, ``last_reason``: what
    the newest of them said. ``last_ask_at``: when this repair last asked for it, a refused ask included: that is what spaces the tries.
    """

    ref: str
    tries: int
    last_fail_at: datetime
    last_ask_at: Optional[datetime] = None
    last_reason: Optional[str] = None


# --- database time a day (EXPLORER_DB_SECONDS_PER_DAY), released evenly --------------------------------------------------------------------


def db_time_left(spent: Iterable[tuple[datetime, float, float]], now: datetime, *, per_day: float, first: float = 0.0, unbilled: float = 0.0) -> float:
    """Seconds that may be used now. ``spent``: when a look started, what it read, and what choosing it cost. Choosing is billed to the look
    in one sum, but it was spent since the look before, so what was released since then pays for it first. ``unbilled``: choosing that no
    look has been billed for yet. Time is released at ``per_day / 24`` an hour and what is not used carries over, up to one
    hour's release, or ``first`` if that is more: what the looks at one time may take. Less than that and no look would ever start. With
    nothing stored yet there is as much. More saved time would only be spent at once: at a day's worth, a restart that raised the budget
    could start about 1,900 looks in its first hour, and then none until that bill was 24 h old. The last 24 h never hold more than ``per_day``."""
    per_sec, begin = per_day / 86400.0, min(per_day, max(per_day / 24.0, first))
    rows = sorted((at, float(read), float(chose)) for at, read, chose in spent if at <= now)
    if not rows:
        return begin - unbilled
    left, last = begin, rows[0][0]
    for at, read, chose in rows:
        left = min(begin, left + (at - last).total_seconds() * per_sec - chose) - read
        last = at
    left = min(begin, left + (now - last).total_seconds() * per_sec - unbilled)
    return min(left, per_day - unbilled - sum(read + chose for at, read, chose in rows if at > now - timedelta(days=1)))


# --- the draw ---------------------------------------------------------------------------------------------------------


def mode_shares(configured: Mapping[str, float], *, replay_passed: bool = REPLAY_PASSED) -> dict[str, float]:
    """The shares that may be drawn. Before the replay passes, context-led has none, and the other two keep their ratio."""
    kept = {m: max(0.0, s) for m, s in configured.items() if replay_passed or m != "context_led"}
    total = sum(kept.values())
    if total <= 0:
        raise ValueError("no mode has a share")
    return {m: s / total for m, s in kept.items()}


def draw_mode(configured: Mapping[str, float], rng: random.Random, *, replay_passed: bool = REPLAY_PASSED) -> str:
    shares = mode_shares(configured, replay_passed=replay_passed)
    return rng.choices(list(shares), weights=list(shares.values()))[0]


def due_domains(last_look: Mapping[str, datetime], now: datetime, available: Iterable[str]) -> list[str]:
    """The domains past their 24 h, the one that has waited longest first."""
    waits = {d: last_look.get(d) for d in DOMAINS if d in set(available)}
    late = [d for d, at in waits.items() if at is None or now - at >= DUE_AFTER]
    return sorted(late, key=lambda d: (waits[d] is not None, waits[d] or now, DOMAINS.index(d)))


def held_down(start: Start, visited_at: Optional[datetime], now: datetime) -> bool:
    """Just visited, and its source has had no time to change. With no measured pace: until the source writes a new record."""
    if visited_at is None:
        return False
    if start.period_sec:
        return (now - visited_at).total_seconds() < start.period_sec
    return start.changed_at <= visited_at


def waited(start: Start, visited: Mapping[str, datetime], now: datetime) -> float:
    return max(0.0, (now - visited.get(start.ref, start.first_at)).total_seconds())


def pick_start(mode: str, starts: Sequence[Start], visited: Mapping[str, datetime], cost: Mapping[str, float], now: datetime,
               rng: random.Random, *, skip: frozenset[str] = frozenset()) -> Optional[Start]:
    """One start. ``due``: the thing that has waited longest, the cheaper of two equals. ``coverage``: longest wait per second
    of read time. ``wandering``: any thing, whatever its wait or cost. ``cost``: measured seconds per domain."""
    if mode == "context_led":
        raise ValueError(CONTEXT_LED_WAITS)
    here = [s for s in starts if s.ref not in skip]
    free = [s for s in here if not held_down(s, visited.get(s.ref), now)]
    if not free:
        # A penalty, not a ban: a domain that is due is still looked at once a day, if anything in it is a day old.
        free = [s for s in here if waited(s, visited, now) >= REPEAT_WINDOW.total_seconds()] if mode == "due" else []
        if not free:
            return None
    usual = _mean(cost.values()) or 1.0
    price = {d: max(cost.get(d) or usual, 1e-3) for d in {s.domain for s in free}}
    if mode == "wandering":
        return rng.choice(sorted(free, key=lambda s: s.ref))
    if mode == "due":
        return min(free, key=lambda s: (-waited(s, visited, now), price[s.domain], s.ref))
    if mode == "coverage":
        return min(free, key=lambda s: (-waited(s, visited, now) / price[s.domain], s.ref))
    raise ValueError(f"{mode} is not drawn")


def _mean(values: Iterable[float]) -> float:
    got = [v for v in values if v]
    return sum(got) / len(got) if got else 0.0


def full_pass_days(starts: int, looks_per_day: float) -> Optional[float]:
    """How long one visit to everything takes at the present pace."""
    return round(starts / looks_per_day, 1) if looks_per_day > 0 else None


def debt_plan(owing: Iterable[DebtStart], now: datetime, *, ruled_out: Mapping[str, datetime] = {}) -> tuple[list[DebtStart], list[tuple[DebtStart, str]]]:
    """``(look, write_off)``: of the starts that owe a graph look, which may get one now, and which end here with the reason to store.

    The oldest failure goes first. ``ruled_out``: the starts an answer on the agenda keeps the graph looks away from, and when the newest
    answer about each was given. They are not looked at. They go on owing, so a lifted answer brings the look back, and are written off once
    DEBT_OVER has passed since the failure and since that answer, so a new answer never ends a debt at once. A start this repair asked
    for inside REPEAT_WINDOW waits its turn: asking again would only store a ``repeat:`` row."""
    look, off = [], []
    for d in sorted(owing, key=lambda d: d.last_fail_at):
        failed = f"{d.last_fail_at:%Y-%m-%d}"
        if d.ref in ruled_out:
            said = ruled_out[d.ref]
            if now - max(d.last_fail_at, said) >= DEBT_OVER:
                off.append((d, f"{UNTESTED}: the answer of {said:%Y-%m-%d %H:%M}Z on the agenda rules it out, and so it stood for {DEBT_OVER.days} days, "
                               f"after the login failure of {failed} (#6025)"))
        elif d.last_ask_at is not None and now - d.last_ask_at < REPEAT_WINDOW:
            continue
        elif d.tries >= DEBT_TRIES:
            off.append((d, f"{UNTESTED}: {d.tries} looks after the login failure of {failed} did not open it, the last: {(d.last_reason or 'no reason')[:120]} (#6025)"))
        else:
            look.append(d)
    return look, off


# --- a model's choice between tied steps ---------------------------------------------------------------------------------


def pick_refusal(state: Optional[PrimePresenceV1], now: datetime) -> Optional[str]:
    """Why no model may choose a step now, or None. The explorer reads it before it asks, and orion-durable-runs again just before it
    sends the call. OFF comes first: a missing or old state also reads as low_activity."""
    presence, activation, _ = presence_now(state, now)
    if state is None or presence != "present":
        return "prime: off"
    if activation not in PICK_ACTIVATIONS:
        return f"prime: {activation}"
    if state.body not in PICK_BODIES:
        return f"prime: body {(state.body or '').strip() or 'blank'}"
    return None


# --- requests -----------------------------------------------------------------------------------------------------------


def why_refused(request: ExplorationRequestV1, parent: Optional[ExplorationWorkV1], chain: Sequence[ExplorationWorkV1],
                recent: Iterable[tuple[str, str, datetime]], now: datetime, limits: ChainLimits = ChainLimits(),
                *, mode: str = "request", replay_passed: bool = REPLAY_PASSED, asked_for: bool = False) -> Optional[str]:
    """Why this request is turned away, or None. ``recent``: (start, kind, asked at) of work that was not refused. ``asked_for``: Prime or
    Juniper asked for this look, and ``recent`` then holds only others that were asked for: what they ask about was mostly just found, so a
    look the explorers chose themselves never stands in its way."""
    if mode == "context_led" and not replay_passed:
        return CONTEXT_LED_WAITS
    if request.kind == "investigator":
        # An explorer can not start one. Prime asks for it, and orion-explorer's app/investigations.py keeps its row without asking here.
        return ONLY_PRIME_INVESTIGATES
    admitted = [w for w in chain if w.state != "refused"]
    if parent is not None:
        if parent.depth + 1 > limits.depth:
            return f"too_deep: {parent.depth + 1} from the first, at most {limits.depth}"
        if sum(w.parent_id == parent.work_id for w in admitted) >= limits.children:
            return f"enough_children: {limits.children} for one look"
    if len(admitted) >= limits.chain:
        return f"chain_full: {limits.chain} looks"
    if any(start == request.start_ref and kind == request.kind and now - at < REPEAT_WINDOW for start, kind, at in recent):
        return ("repeat: a look from the same start was asked for within 24 h" if asked_for
                else "repeat: the same start was looked at or is in line within 24 h")
    return None


def public_work(work: Mapping[str, Any], hidden: Iterable[str], *, hide: bool) -> dict[str, Any]:
    """One row as a route may show it: the hidden fields are left out while the comparison of modes runs."""
    gone = frozenset(hidden) if hide else frozenset()
    return {k: v for k, v in work.items() if k not in gone}


__all__ = [
    "ASKED_FOR", "CONTEXT_LED_WAITS", "ChainLimits", "DEBT_OVER", "DEBT_SPACING", "DEBT_TRIES", "DIRECTION_REF", "DOMAINS", "MODE_TEST_TOO_SHORT", "DebtStart", "GRAPH_DEBT_REF", "ONLY_PRIME_INVESTIGATES", "OPENED_ITS_START", "OUTAGE_REASONS", "PICK_ACTIVATIONS", "PICK_BODIES", "REPLAY_PASSED", "Start", "UNTESTED", "db_time_left", "debt_plan", "draw_mode", "due_domains",
    "full_pass_days", "held_down", "mode_shares", "pick_refusal", "pick_start", "public_work", "waited", "why_refused",
]
