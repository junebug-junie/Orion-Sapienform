"""Prime's 7 concern slots (3 until 2026-12-23), decided by the concern contest (design 2026-11-17 patch 2, #3574; #3656). Pure, CPU only.

Design: docs/superpowers/specs/2026-11-17-prime-concerns-decided-by-attention-design.md. The rules live in
orion/attention/concern_contest.py; this module applies them to ``PrimeStateV1``.

* **Nothing is lost for lack of room.** A letter thread, a dream concern or a concern Prime named while every slot
  is full goes to ``state.waiting`` (at most ``WAITING_MAX``), not to oblivion. Live 11-17..11-23, 4 of 6 letters
  got 0 threads held ("5 threads, 0 now held as concerns, 5 without room") and the threads were forgotten.
* **A waiting concern gets a free slot** on the next contest, best first, a letter at most ``LETTER_GROUP_CAP``.
* **The contest** (``PRIME_CONCERN_CONTEST_ENABLED``): a waiting concern takes the slot of the weakest held concern
  that has been quiet for half its life, has no act in flight, and that Prime has thought about at least once since
  it went quiet (Prime's last thought is after that moment), if it beats it (``concern_contest.displacements``).
* **A new promise always gets a slot** (#3656, Juniper 2026-11-24). Live 11-17 21:55Z and six times on 11-23 a promise
  was refused with "already holding 3 concerns" and lost. It now pushes out the weakest held concern that is not a
  promise and was not taken on (``concern_contest.intake_victim``); no quiet rule. A promise never pushes out a
  promise. One exception (issue #3777): a promise made in a chat with Juniper moves a promise made outside one (in
  a curiosity run, consult, letter or game sitting; ``state.promise_not_to_juniper``) back to waiting, before it
  would push out a non-promise. That promise is not closed: its life keeps running and it opens again when it can. (Until 2026-12-23
  the reason was that Hub could not carry such a promise. Now it can, on route ``next_letter``; the order Juniper chose stays.)
  If every slot holds a promise or something Prime took on, the promise waits, and the turn says so.
* **A promise made outside a chat with Juniper never pushes out Orion's live project** (issue #4777, Juniper 2026-12-09). A held
  project concern (``event_ref`` starts with ``project:``, not graded) is not an intake victim for such a promise: it
  takes the next weakest slot (never a promise or a taken-on concern), or it waits. A promise from a chat with Juniper still can, under the rule above.
* **A waiting concern never pushes out Orion's live project either** (issue #4864, Juniper 2026-12-09). In the
  contest a live project (same test) is not displaceable by a waiting letter thread, curiosity thread or any other
  non-promise: the waiting concern takes the next weakest displaceable slot, or it waits, with one recent-outcomes line
  saying so. Only a promise from a chat with Juniper (rule above) or the project's own act closing or lapsing ends it.
* **Waiting promises from a chat with Juniper open first.** Live 12-08, Orion's "I'm going to build it." waited 9th
  of 9 behind promises made elsewhere.
* **Every displacement is a close** (a concern whose act already closed, settled or lapsed, gets only the frame line):
  end ``displaced``, the note gives both scores and the reason, and Prime's next
  frame is told (``note_change``). A waiting concern that outlives its own life (24 h; 72 h for a promise) leaves
  the list with a line in the frame; a promise that expires that way is a change that wakes Prime.

A concern that is waiting has no act. Its act opens when it gets a slot (services/orion-mind/app/prime_loop.py
``_flush_concern_acts``), so a waiting concern never places a bet that it cannot win.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Callable, Optional

from orion.attention.concern_contest import (
    DEFAULT_MARGIN,
    MAX_DISPLACEMENTS_PER_TICK,
    ContestEntry,
    Displacement,
    displacements,
    intake_victim,
    score,
    score_words,
    standings,
    strength,
)
from orion.prime.state import (
    CARRIED_PROMISE_WHO,
    CONCERN_OUTCOME_DISPLACED_PREFIX,
    MAX_CONCERNS,
    MAX_RECENT_OUTCOMES,
    PROJECT_EVENT_PREFIX,
    PrimeConcernV1,
    PrimeStateV1,
    close_concern,
    concern_ttl,
    concern_turn_who,
    is_promise_concern,
    note_change,
    promise_not_to_juniper,
)

WAITING_MAX = 10
# orion/prime/day_letter.py LETTER_EVENT_PREFIX and LETTER_CONCERNS_MAX (a test pins them together): a letter holds
# at most 2 slots, so one letter never fills them.
LETTER_EVENT_PREFIX = "orion_day_letter:"
LETTER_GROUP_CAP = 2

PromiseBound = Callable[[PrimeStateV1, PrimeConcernV1], Optional[str]]
# The frame line when a promise from a chat with Juniper moves a never-carried promise back to waiting (issue #3777).
OTHER_PROMISE_INTAKE = "took the slot of a promise I made outside a chat with Juniper"
# Why a live project is not an intake victim for a promise I made outside a chat with Juniper (issue #4777).
PROJECT_SPARED = "my live project, and that promise was not made to Juniper in a chat"
# Why a live project is not a contest victim for a waiting non-promise (issue #4864).
PROJECT_KEPT = ("my live project; only a promise from a chat with Juniper, its own act closing, or its own life "
                "running out (it fades 24 h after its last evidence) ends it")


def _live_project(c: PrimeConcernV1) -> bool:
    """A held project concern whose act is still open (issue #4777)."""
    return (c.event_ref or "").startswith(PROJECT_EVENT_PREFIX) and c.graded is None


def _spare_live_projects(concerns: list[PrimeConcernV1], entries: list[ContestEntry],
                         why: str) -> list[ContestEntry]:
    """``entries`` (one per concern, same order) with every live project marked never displaced for ``why``."""
    return [replace(e, never_displaced=why) if _live_project(c) and not e.never_displaced else e
            for c, e in zip(concerns, entries)]


def _outcome_line(state: PrimeStateV1, text: str) -> PrimeStateV1:
    """A line for the next frame that does not wake Prime."""
    return state.model_copy(update={"recent_outcomes": [*state.recent_outcomes, text][-MAX_RECENT_OUTCOMES:]})


def letter_group(c: PrimeConcernV1) -> Optional[str]:
    ref = c.event_ref or ""
    return ref.split("#", 1)[0] if ref.startswith(LETTER_EVENT_PREFIX) else None


def _group_full(concerns: list[PrimeConcernV1], c: PrimeConcernV1) -> bool:
    group = letter_group(c)
    return group is not None and sum(1 for h in concerns if letter_group(h) == group) >= LETTER_GROUP_CAP


def known_ids(state: PrimeStateV1) -> set[str]:
    """Held, waiting, or already ended: such an id is never queued or opened again."""
    return ({c.concern_id for c in state.concerns} | {c.concern_id for c in state.waiting}
            | {r.concern_id for r in state.concern_record})


def entry(c: PrimeConcernV1, state: PrimeStateV1, now: datetime, *,
          taken_on: frozenset[str] = frozenset()) -> ContestEntry:
    never = ("I took it on" if c.concern_id in taken_on
             else "a promise" if is_promise_concern(c) and c.graded is None else None)
    asked = any(n.concern_id == c.concern_id for n in state.open_nominations)
    ttl = concern_ttl(c)
    # Prime must have thought once after it went quiet AND after it got its slot (a concern seated from the waiting
    # list with old evidence is new among Prime's concerns). Only set once the concern is quiet.
    went_quiet = max(c.last_evidence_at + ttl / 2, c.opened_at)
    is_quiet = now - c.last_evidence_at >= ttl / 2
    unseen = is_quiet and (state.last_thought_at is None or state.last_thought_at < went_quiet)
    return ContestEntry(concern_id=c.concern_id, last_evidence_at=c.last_evidence_at, ttl=ttl,
                        salience=c.evidence_salience, never_displaced=never,
                        in_flight="a question I asked about it is open" if asked else None,
                        done=c.graded is not None, unseen_quiet=unseen)


def _seat(state: PrimeStateV1, c: PrimeConcernV1, now: datetime) -> PrimeStateV1:
    seated = c.model_copy(update={"opened_at": now})
    return state.model_copy(update={"concerns": [*state.concerns, seated],
                                    "waiting": [w for w in state.waiting if w.concern_id != c.concern_id]})


def queue(state: PrimeStateV1, c: PrimeConcernV1, *, now: datetime) -> PrimeStateV1:
    """Put ``c`` on the waiting list (newest kept). Over ``WAITING_MAX`` the oldest non-promise leaves first; a
    promise that has to leave is a change Prime is told about, never silent."""
    if c.concern_id in {w.concern_id for w in state.waiting}:
        return state
    waiting = [*state.waiting, c]
    while len(waiting) > WAITING_MAX:
        gone = next((w for w in waiting if not is_promise_concern(w)), waiting[0])
        waiting = [w for w in waiting if w is not gone]
        line = f"no room on my waiting list, a waiting concern left it: {gone.text[:120]!r}"
        state = (note_change(state, line, code="waiting_list_full", ref=f"prime_concern:{gone.concern_id}", at=now)
                 if is_promise_concern(gone) else _outcome_line(state, line))
    return state.model_copy(update={"waiting": waiting})


def seat_or_wait(state: PrimeStateV1, c: PrimeConcernV1, now: datetime) -> tuple[PrimeStateV1, bool]:
    """A free slot (and room in its letter's share) seats ``c``; otherwise it waits. (state, seated). An id that is
    already held, waiting or ended changes nothing."""
    if c.concern_id in known_ids(state):
        return state, False
    if len(state.concerns) < MAX_CONCERNS and not _group_full(state.concerns, c):
        return _seat(state, c, now), True
    return queue(state, c, now=now), False


def displace(state: PrimeStateV1, held: PrimeConcernV1, by: PrimeConcernV1, *, now: datetime,
             held_score: Optional[float], by_score: Optional[float], reason: str) -> PrimeStateV1:
    """Close ``held`` (end ``displaced``, both scores and the reason in the note) and free its slot for ``by``."""
    note = (f"{CONCERN_OUTCOME_DISPLACED_PREFIX} by {by.concern_id}; score {score_words(held_score)} held vs {score_words(by_score)} new; "
            f"{reason}")
    state = close_concern(state, held, end="displaced", now=now, note=note)
    state = state.model_copy(update={"concerns": [c for c in state.concerns if c.concern_id != held.concern_id]})
    return note_change(state, f"concern displaced ({note[len(CONCERN_OUTCOME_DISPLACED_PREFIX) + 1:][:160]}): {held.text[:100]!r} gave its "
                              f"slot to {by.text[:100]!r}",
                       code="concern_displaced", ref=f"prime_concern:{held.concern_id}", at=now)


def seat_promise(state: PrimeStateV1, promise: PrimeConcernV1, now: datetime, *, taken_on: frozenset[str] = frozenset(),
                 contest: bool = True) -> tuple[PrimeStateV1, bool, Optional[str]]:
    """A new promise gets a slot (#3656). (state, seated, why it waits). A free slot seats it. Full: with the contest
    on it pushes out the weakest held concern that is not a promise and was not taken on, and, for a promise Hub can
    never carry, not Orion's live project (issue #4777); with none such (or the contest off) it waits."""
    if promise.concern_id in known_ids(state) and promise.concern_id not in {w.concern_id for w in state.waiting}:
        return state, False, "already held or ended"
    if len(state.concerns) < MAX_CONCERNS:
        return _seat(state, promise, now), True, None
    if contest:
        entries = [entry(c, state, now, taken_on=taken_on) for c in state.concerns]
        victim = intake_victim(entries, now)
        # A promise made outside a chat with Juniper does not push out Orion's live project (issue #4777): the project is protected
        # for this intake only, so the promise takes the next weakest slot or waits.
        spared: Optional[PrimeConcernV1] = None
        if victim is not None and promise_not_to_juniper(promise):
            first = next(c for c in state.concerns if c.concern_id == victim.concern_id)
            if _live_project(first):
                spared = first
                entries = _spare_live_projects(state.concerns, entries, PROJECT_SPARED)
                victim = intake_victim(entries, now)
        # A promise from a chat with Juniper takes the slot of a promise I made outside a chat with Juniper (issue #3777) before a live
        # non-promise (it may be Orion's project). A held concern that is already done goes first. The promise it
        # moves is not closed: it goes back to waiting with its own life, since Orion's next run may still keep it.
        other = None if victim is not None and victim.done else _other_promise_to_move(
            state, promise, now, taken_on=taken_on)
        if other is not None:
            age_h = max(0.0, (now - other.last_evidence_at).total_seconds() / 3600.0)
            state = state.model_copy(update={"concerns": [c for c in state.concerns if c.concern_id != other.concern_id]})
            # Seat first, so a promise that was itself waiting leaves the list before the moved one joins it: the other
            # order lets the list reach 11 for a moment, and queue then drops a waiter (Orion's review, PR #4770 round 3).
            state = _seat(state, promise, now)
            state = note_change(queue(state, other, now=now),
                                f"a promise I made in a chat with Juniper ({promise.concern_id}) {OTHER_PROMISE_INTAKE}"
                                f" ({other.concern_id}, evidence {age_h:.1f} h old, the oldest of those); it waits "
                                f"for a slot again and is not closed: my own next run may still keep it",
                                code="promise_took_slot", ref=f"prime_concern:{promise.concern_id}", at=now)
            return state, True, None
        if victim is not None:
            held = next(c for c in state.concerns if c.concern_id == victim.concern_id)
            reason = "a new promise always gets a slot; this was my weakest concern that is not a promise and not taken on"
            if spared is not None:
                # In the act's close note too (grammar_acts), so the sparing is readable after the fact, not only in
                # recent_outcomes in Redis (Orion's review of PR #4851, round 2).
                reason += f"; my live project ({spared.concern_id}) was spared for this promise, made outside a chat with Juniper"
            state = displace(state, held, promise, now=now, held_score=score(victim, now), by_score=None,
                             reason=reason)
            if spared is not None:
                state = _outcome_line(state, f"a promise I made outside a chat with Juniper ({promise.concern_id}) did not push my "
                                             f"project out of its slot ({spared.concern_id}, {spared.text[:100]!r}); "
                                             f"it took the slot of my next weakest concern instead")
            return _seat(state, promise, now), True, None
        if spared is not None:
            why = (f"waiting: all {MAX_CONCERNS} concerns I hold are promises, taken on, or my live project, which a "
                   f"promise made outside a chat with Juniper does not push out")
            # Once per promise: the waiting list retries every tick, and the line must not fill my recent outcomes. Keyed
            # on the lines already there, not on "not yet waiting": a promise the hand-back's loop guard queued first
            # reaches this rule only on a retry, and it must still get its line.
            # Keyed on the project, not the promise (Orion's review of PR #4904): 8 waiting never-carried promises
            # would otherwise write 8 of my 10 recent-outcome lines.
            if not any(f"did not push my project out of its slot ({spared.concern_id}" in o
                       for o in state.recent_outcomes):
                state = _outcome_line(state, f"a promise I made outside a chat with Juniper ({promise.concern_id}) did not push my "
                                             f"project out of its slot ({spared.concern_id}, {spared.text[:100]!r}); "
                                             f"it waits for a slot")
            return queue(state, promise, now=now), False, why
        why = f"waiting: all {MAX_CONCERNS} concerns I hold are promises or taken on"
    else:
        why = f"waiting: already holding {MAX_CONCERNS} concerns (the concern contest is off)"
    return queue(state, promise, now=now), False, why


def _other_promise_to_move(state: PrimeStateV1, promise: PrimeConcernV1, now: datetime, *,
                           taken_on: frozenset[str]) -> Optional[PrimeConcernV1]:
    """For a promise made in a chat with Juniper: the held promise made outside a chat with Juniper that goes back to waiting, or
    None (issue #3777). Only one the contest itself protects as "a promise" (``entry``: not done, not taken on), with no
    question in flight (moving it would orphan the answer). The oldest evidence goes: live promise concerns are
    unscored, so ``strength`` orders them by evidence age. Any other promise gets None: a promise never moves a
    promise."""
    if concern_turn_who(promise) != CARRIED_PROMISE_WHO:
        return None
    if len([w for w in state.waiting if w.concern_id != promise.concern_id]) >= WAITING_MAX:
        # A move must never push anything off a full waiting list. ``queue`` drops the oldest non-promise there with only
        # an outcome line, which does not wake Prime (Orion's review, PR #4770 rounds 2 and 3). The promise itself
        # leaves the list when it is seated, so it does not count. On a full list the old intake rule runs instead:
        # it closes its victim with a note that wakes Prime.
        return None
    movable = []
    for c in state.concerns:
        e = entry(c, state, now, taken_on=taken_on)
        if promise_not_to_juniper(c) and e.never_displaced == "a promise" and e.in_flight is None:
            movable.append((strength(e, now), c))
    if not movable:
        return None
    return min(movable, key=lambda sc: sc[0])[1]


@dataclass
class ContestReport:
    seated: list[str] = field(default_factory=list)
    # (held id, by id)
    displaced: list[tuple[str, str]] = field(default_factory=list)
    # (held id, by id): a promise I made outside a chat with Juniper, moved back to waiting by a chat promise (issue #3777); not closed.
    moved: list[tuple[str, str]] = field(default_factory=list)
    expired: list[str] = field(default_factory=list)
    # (project id, waiting id): the contest's only victim was a live project, so the waiting concern waits (#4864).
    kept: list[tuple[str, str]] = field(default_factory=list)


def run_contest(state: PrimeStateV1, now: datetime, *, taken_on: frozenset[str] = frozenset(), contest: bool = True,
                margin: float = DEFAULT_MARGIN, max_displacements: int = MAX_DISPLACEMENTS_PER_TICK,
                promise_bound: Optional[PromiseBound] = None) -> tuple[PrimeStateV1, ContestReport]:
    """One pass over the waiting list, on Prime's tick. Order: expire, waiting promises (those from a chat with
    Juniper first, then oldest first: a free slot, else the intake rule), free slots for the rest (best first), then
    the contest. ``promise_bound(state, promise)``: why a waiting promise may not open yet (the hand-back's loop guard, orion/prime/handback.py), or None.
    ``contest`` off: no displacement; waiting concerns still take free slots."""
    rep = ContestReport()
    ended = {r.concern_id for r in state.concern_record} | {c.concern_id for c in state.concerns}
    keep: list[PrimeConcernV1] = []
    for w in state.waiting:
        if w.concern_id in ended:
            continue
        if now - w.last_evidence_at > concern_ttl(w):
            rep.expired.append(w.concern_id)
            line = f"a concern waited for a slot until its own life ran out and left my list: {w.text[:120]!r}"
            state = (note_change(state, line, code="concern_slot_expired", ref=f"prime_concern:{w.concern_id}", at=now)
                     if is_promise_concern(w) else _outcome_line(state, line))
            continue
        keep.append(w)
    state = state.model_copy(update={"waiting": keep})

    # A promise from a chat with Juniper first (issue #3777); oldest first within each kind (sorted is stable).
    waiting_promises = sorted((w for w in state.waiting if is_promise_concern(w)),
                              key=lambda w: concern_turn_who(w) != CARRIED_PROMISE_WHO)
    for p in waiting_promises:
        if promise_bound is not None and promise_bound(state, p) is not None:
            continue
        before = {c.concern_id for c in state.concerns}
        state, seated, _why = seat_promise(state, p, now, taken_on=taken_on, contest=contest)
        if seated:
            rep.seated.append(p.concern_id)
            waiting_now = {w.concern_id for w in state.waiting}
            for cid in before - {c.concern_id for c in state.concerns}:
                (rep.moved if cid in waiting_now else rep.displaced).append((cid, p.concern_id))

    def ranked_rest() -> list[PrimeConcernV1]:
        rest = [w for w in state.waiting if not is_promise_concern(w)]
        order = {id(w): i for i, w in enumerate(rest)}
        return sorted(rest, key=lambda w: (strength(entry(w, state, now), now), -order[id(w)]), reverse=True)

    for w in ranked_rest():
        if len(state.concerns) >= MAX_CONCERNS:
            break
        if _group_full(state.concerns, w):
            continue
        state = _seat(state, w, now)
        rep.seated.append(w.concern_id)

    if not contest or len(state.concerns) < MAX_CONCERNS:
        return state, rep
    n = 0
    while n < max(0, int(max_displacements)):
        candidates = [w for w in ranked_rest() if not _group_full(state.concerns, w)]
        held = [entry(c, state, now, taken_on=taken_on) for c in state.concerns]
        waiting = [entry(w, state, now) for w in candidates]
        # A waiting non-promise never pushes out Orion's live project (issue #4864, Juniper 2026-12-09); it takes the
        # next weakest displaceable slot, or it waits.
        found = displacements(_spare_live_projects(state.concerns, held, PROJECT_KEPT), waiting, now, margin=margin,
                              max_n=1)
        if not found:
            blocked = displacements(held, waiting, now, margin=margin, max_n=1)
            kept = next((c for c in state.concerns if blocked and c.concern_id == blocked[0].held_id), None)
            if kept is not None and _live_project(kept):
                rep.kept.append((blocked[0].held_id, blocked[0].by_id))
                state = _project_kept_line(state, blocked[0], now)
            break
        d = found[0]
        h = next(c for c in state.concerns if c.concern_id == d.held_id)
        w = next(c for c in candidates if c.concern_id == d.by_id)
        state = displace(state, h, w, now=now, held_score=d.held_score, by_score=d.by_score, reason=d.reason)
        state = _seat(state, w, now)
        rep.seated.append(w.concern_id)
        rep.displaced.append((d.held_id, d.by_id))
        n += 1
    return state, rep


def _project_kept_line(state: PrimeStateV1, d: Displacement, now: datetime) -> PrimeStateV1:
    """Once per project: the contest's only victim was my live project, so the waiting concern waits (issue #4864).
    The waiting list retries every tick, and the top waiting concern can change between ticks; the line is keyed on
    the project in the lines already there, so it does not fill my recent outcomes."""
    key = f"my project kept its slot against a waiting concern ({d.held_id}"
    if any(key in o for o in state.recent_outcomes):
        return state
    project = next(c for c in state.concerns if c.concern_id == d.held_id)
    return _outcome_line(state, f"{key}, {project.text[:100]!r}) at {now.strftime('%H:%M')} UTC: {d.by_id} would "
                                f"have taken it ({d.reason}); the project is live work, and only a promise from a chat "
                                f"with Juniper, its own act closing, or its own life running out (24 h after its last "
                                f"evidence) ends it. That concern stays on my waiting list "
                                f"until a slot frees, its own life runs out, or the list overflows")


def standing_lines(state: PrimeStateV1, now: datetime, *, taken_on: frozenset[str] = frozenset()) -> dict[str, str]:
    """concern_id -> its standing in the contest, for Prime's frame."""
    out = {}
    # The contest's own view: a live project is never displaced by a waiting non-promise (issue #4864).
    entries = _spare_live_projects(state.concerns, [entry(c, state, now, taken_on=taken_on) for c in state.concerns],
                                   PROJECT_KEPT)
    for s in standings(entries, now):
        out[s.concern_id] = f"contest: score {score_words(s.score)}, quiet {s.quiet_h:.1f} h, {s.why}"
    return out


def waiting_lines(state: PrimeStateV1, now: datetime) -> list[str]:
    """The waiting list for Prime's frame, best first."""
    if not state.waiting:
        return ["(nothing is waiting for a slot)"]
    lines = []
    for w in sorted(state.waiting, key=lambda w: (is_promise_concern(w), strength(entry(w, state, now), now)),
                    reverse=True):
        age = max(0.0, (now - w.last_evidence_at).total_seconds() / 3600.0)
        kind = "a promise, it opens as soon as a slot can be freed" if is_promise_concern(w) else "waiting"
        lines.append(f"- {w.concern_id}: {w.text[:200]} ({kind}; score {score_words(score(entry(w, state, now), now))}, "
                     f"evidence {age:.1f} h ago)")
    return lines


__all__ = [
    "ContestReport",
    "OTHER_PROMISE_INTAKE",
    "LETTER_EVENT_PREFIX",
    "LETTER_GROUP_CAP",
    "WAITING_MAX",
    "displace",
    "entry",
    "known_ids",
    "letter_group",
    "queue",
    "run_contest",
    "seat_or_wait",
    "seat_promise",
    "standing_lines",
    "waiting_lines",
]
