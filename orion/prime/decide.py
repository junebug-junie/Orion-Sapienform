"""What Prime holds is decided within about 2 hours: taken on, handed to curiosity, or let go. Pure, no I/O.

Design: docs/superpowers/specs/2026-12-24-prime-two-hour-rule-design.md. The runtime side is services/orion-mind/app/prime_decide_side.py
(PRIME_CONCERN_DECIDE_ENABLED, PRIME_CONCERN_DECIDE_HOURS).

* **The clock** of a held concern starts when it gets its slot, and again when something last happened about it (its
  ``last_evidence_at``). A quarter of the time in, a thought is told to decide on it. Half the time in, it wakes Prime if no
  thought was. At the end it leaves the list as undecided, but only if a thought that finished was told to decide on it.
* **The clock stands still** (``stopped``) while something Orion took on about it is open (also one that waits its turn or its
  ``not_before``), while a question about it is open (sent or held back: the same act by Prime), and while another carry holds it
  back. A concern on the waiting list has no clock of this kind.
* **Two hours are for deciding, not for finishing.** There is no answer "keep holding": ``not_before`` is how Orion says later.
* **A promise made to Juniper in a chat never leaves in silence** (``reconcile``): what the lists held at the last save is compared
  with what they hold now, so every way off the list is seen, and one notice for Hub's gate is owed. Its id comes from the
  concern, so a second send finds the first.

The record is its own Redis key, and unknown fields in it are ignored: no other service reads it, and an older image leaves it alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from statistics import median
from typing import Any, Collection, Literal, Mapping, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from orion.prime import gate
from orion.prime import intention as it
from orion.prime.found import NO_REASON
from orion.prime.slots import _outcome_line
from orion.prime.state import (
    CARRIED_PROMISE_WHO, CONCERN_OUTCOME_DROPPED_PREFIX, CONCERN_OUTCOME_SETTLED_PREFIX, COULD_NOT_NOTE, MAX_CONCERNS, UNDECIDED_NOTE, WHO_WORDS,
    PrimeConcernV1, PrimeStateV1,
    close_concern, concern_turn_who, is_promise_concern, note_change,
)
from orion.prime.wake import CHANGE_TEXT_CAP
from orion.prime.someone import someone_of, someone_ways
from orion.prime.wants import due_ways, want_id_of
from orion.schemas.prime_gate import PROMISE, PrimeGateRequestV1

DECIDE_KEY = "orion:prime:decide"
CODE = "concern_undecided"
UNDECIDED = "undecided"
DAYS_KEPT = 90
WAKES_A_DAY = 24         # they count on no other limit. The replay had at most 7, so this one is for a fault
MASS_DROP = 4            # a thought that lets go of this many and carries none is counted
DREAM_NOTE = "dropped: dream "

Outcome = Literal["taken_on", "asked", "let_go", "undecided", "could_not", "answered", "displaced", "other", "left_waiting"]
CARRIED: tuple[Outcome, ...] = ("taken_on", "asked")


@dataclass(frozen=True)
class Rule:
    limit: timedelta

    @classmethod
    def of(cls, hours: float) -> "Rule":
        return cls(timedelta(hours=float(hours)))

    @property
    def ask_from(self) -> timedelta:
        return self.limit / 4

    @property
    def wake_at(self) -> timedelta:
        return self.limit / 2

    @property
    def words(self) -> str:
        h = self.limit / timedelta(hours=1)
        return f"{h:g} hour" + ("" if h == 1 else "s")


class HeldV1(BaseModel):
    """One concern as the last save left it: what is needed to say how it left."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(max_length=300)
    event_ref: Optional[str] = None
    # Made to Juniper in a chat. ``words``: the promise's own sentence.
    promise: bool = False
    waiting: bool = False
    settled: bool = False
    opened_at: AwareDatetime
    # The last finished thought that was told to decide on it, by the time of that thought's frame.
    shown_at: Optional[AwareDatetime] = None
    thought_id: Optional[str] = None
    # A decision on it was tried and could not go. Once for each clock, that thought does not count as having been shown it.
    refused_at: Optional[AwareDatetime] = None
    # Why, when Orion did decide in this clock and could not have it.
    refused_why: Optional[str] = None
    # A question about it was asked, sent or held back. The words about how it left are then the same for both.
    asked: bool = False
    # How it left the lists, kept while what was taken on about it is still open.
    left_at: Optional[AwareDatetime] = None
    end: Optional[str] = None
    note: str = ""
    decided: Optional[Literal["taken_on", "asked"]] = None
    minutes: Optional[float] = None
    undecided: bool = False


class DayV1(BaseModel):
    """How the concerns that left on one Denver day left."""

    model_config = ConfigDict(extra="ignore")

    left: dict[str, int] = Field(default_factory=dict)
    # Minutes from holding it to the decision: taken on, asked about, or let go.
    minutes: list[float] = Field(default_factory=list)
    promises_told: int = 0
    mass_drops: int = 0
    # Thoughts that only a decision woke.
    wakes: int = 0
    # Counted as carried above, and then left with their time run out: the work ended and nothing more was decided.
    carried_then_ran_out: int = 0

    def share(self) -> Optional[float]:
        """Carried, of the ones Orion held that had to be decided. An answered one needed no decision, and one that never got a
        place was never held."""
        n = sum(v for k, v in self.left.items() if k not in ("answered", "left_waiting"))
        return sum(self.left.get(k, 0) for k in CARRIED) / n if n else None


class PrimeDecideStateV1(BaseModel):
    model_config = ConfigDict(extra="ignore")

    held: dict[str, HeldV1] = Field(default_factory=dict)
    # Promise notices Hub has not stored yet. Never cut: each is a promise Juniper has not heard about.
    owed: list[PrimeGateRequestV1] = Field(default_factory=list)
    days: dict[str, DayV1] = Field(default_factory=dict)
    said_day: Optional[str] = None


# --- the clock ------------------------------------------------------------------------------------------------------


def clock_start(c: PrimeConcernV1) -> datetime:
    return max(c.opened_at, c.last_evidence_at)


def is_chat_promise(c: PrimeConcernV1) -> bool:
    """A promise that is not known to have been made elsewhere counts: an email too many is better than a silence."""
    return is_promise_concern(c) and concern_turn_who(c) in (None, CARRIED_PROMISE_WHO)


def _question_open(state: PrimeStateV1, concern_id: str) -> bool:
    return any(n.concern_id == concern_id and n.queued is not False for n in state.open_nominations)


def stopped(c: PrimeConcernV1, state: PrimeStateV1, st: it.PrimeIntentionsStateV1, now: datetime) -> Optional[str]:
    """Why its clock stands still, in the frame's words, or None. Sent and held-back questions read the same."""
    op = it.find_open(st, c.concern_id)
    if op is not None:
        if op.not_before is not None and now < op.not_before:
            return f"decided: you took it on, not before {op.not_before:%Y-%m-%d %H:%M} UTC. Its clock stands still"
        if (op.order_detail or "").startswith(it.WAITING_PREFIX):
            return "decided: you took it on, and it waits its turn. Its clock stands still"
        return "decided: you took it on. Its clock stands still"
    if _question_open(state, c.concern_id):
        return "decided: a question of yours about it is open. Its clock stands still"
    other = it.open_same_kind(st, c) or it.stopping_same_kind(st, c, now) or it.same_thing_open(st, c, state.concerns)
    if other is not None:
        return f"held back by what you took on about concern {other.concern_id}, so its clock stands still until that is over"
    held = it.cooling(st, c, now) if all(d.concern_id != c.concern_id for d in st.done) else None
    if held is not None and held[1] <= it.RETAKE_FAILED_SEC:   # a day's wait is no reason to hold it a day
        again = held[0].closed_at + timedelta(seconds=held[1])
        return f"what you took on about the same thing ended with no reply. You can take this on after {again:%H:%M} UTC, and its clock stands still until then"
    return None


def hold(state: PrimeStateV1, st: it.PrimeIntentionsStateV1, now: datetime) -> PrimeStateV1:
    """Stop the clock of every concern that needs no decision now. A deadline counted from when it opened (a win's 24 h, a
    promise's 3 days) is not moved."""
    still = {c.concern_id for c in state.concerns if stopped(c, state, st, now) is not None}
    if not still:
        return state
    return state.model_copy(update={"concerns": [
        c.model_copy(update={"last_evidence_at": max(now, c.last_evidence_at)}) if c.concern_id in still else c for c in state.concerns]})


def due(state: PrimeStateV1, st: it.PrimeIntentionsStateV1, rule: Rule, now: datetime) -> list[PrimeConcernV1]:
    """The concerns a thought now is told to decide on."""
    return [c for c in state.concerns
            if c.graded != "settled" and now - clock_start(c) >= rule.ask_from and stopped(c, state, st, now) is None]


def _was_shown(ds: PrimeDecideStateV1, c: PrimeConcernV1, rule: Rule) -> bool:
    """A pause moves the clock and not this mark, so a concern from before the pause is asked about again."""
    e = ds.held.get(c.concern_id)
    return e is not None and e.shown_at is not None and e.shown_at >= clock_start(c) + rule.ask_from


def _refused_in_this_clock(e: HeldV1, c: PrimeConcernV1) -> Optional[str]:
    return e.refused_why if e.refused_at is not None and e.refused_at >= clock_start(c) else None


def not_shown(state: PrimeStateV1, ds: PrimeDecideStateV1, rule: Rule) -> set[str]:
    """Held concerns no finished thought was told to decide on in this clock. A source's own end does not end them
    either: after a long outage that would be a concern that left unseen."""
    return {c.concern_id for c in state.concerns if not _was_shown(ds, c, rule)}


def outlasts_the_day(state: PrimeStateV1, unseen: Collection[str], *, can_tell: bool) -> set[str]:
    """What the old 1 and 3 days leave alone: the 2 hours end it, with their own words and without a wake. Only a promise that stays
    because nobody could tell Juniper still ends after its 3 days."""
    return {c.concern_id for c in state.concerns if can_tell or c.concern_id in unseen or not is_chat_promise(c)}


def drop_settled(state: PrimeStateV1, st: it.PrimeIntentionsStateV1, now: datetime) -> PrimeStateV1:
    """An answered concern has nothing left to decide. Its close is on the record already."""
    kept = [c for c in state.concerns if c.graded != "settled" or stopped(c, state, st, now) is not None]
    return state if len(kept) == len(state.concerns) else state.model_copy(update={"concerns": kept})


def ask(state: PrimeStateV1, ds: PrimeDecideStateV1, st: it.PrimeIntentionsStateV1, rule: Rule, now: datetime) -> PrimeStateV1:
    """One waking change for all that wait half the time or longer and that no thought was told about."""
    if any(p.code == CODE for p in state.pending_changes):
        return state
    waits = [c for c in due(state, st, rule, now) if now - clock_start(c) >= rule.wake_at and not _was_shown(ds, c, rule)]
    if not waits:
        return state
    waits.sort(key=clock_start)
    n = len(waits)
    text = f"{n} thing{'s' if n > 1 else ''} I hold wait{'' if n > 1 else 's'} for my decision: " + "; ".join(
        f"{c.concern_id} {c.text[:80]!r}" for c in waits)
    return note_change(state, text[:CHANGE_TEXT_CAP], code="concern_undecided", ref=f"prime_concern:{waits[0].concern_id}", at=now)


def sweep(state: PrimeStateV1, ds: PrimeDecideStateV1, st: it.PrimeIntentionsStateV1, rule: Rule, now: datetime, *,
          can_tell: bool = True) -> tuple[PrimeStateV1, PrimeDecideStateV1, list[PrimeConcernV1]]:
    """(state, record, what left undecided). ``can_tell`` False: the gate is off, so a promise to Juniper stays until she can be told.
    Never a waking change: a drop that woke Prime would start a thought about nothing."""
    gone = [c for c in due(state, st, rule, now)
            if now - clock_start(c) >= rule.limit and _was_shown(ds, c, rule) and (can_tell or not is_chat_promise(c))]
    held = dict(ds.held)
    for c in gone:
        why = _refused_in_this_clock(held[c.concern_id], c)
        held[c.concern_id] = held[c.concern_id].model_copy(update={"refused_why": why})
        state = close_concern(state, c, end="faded", now=now, note=(COULD_NOT_NOTE if why else UNDECIDED_NOTE).format(rule.words))
        state = _outcome_line(state, f"concern {c.concern_id} left my list " + (
            f"after {rule.words}: what I chose for it was refused ({why[:160]})" if why else f"undecided after {rule.words}") + f": {c.text[:120]!r}")
        held[c.concern_id] = held[c.concern_id].model_copy(update={"undecided": True})
    ids = {c.concern_id for c in gone}
    return (state.model_copy(update={"concerns": [c for c in state.concerns if c.concern_id not in ids]}) if ids else state,
            ds.model_copy(update={"held": held}), gone)


def mark_thought(ds: PrimeDecideStateV1, state: PrimeStateV1, *, asked: Collection[str], tried: Mapping[str, str], thought_id: str,
                 frame_at: datetime) -> PrimeDecideStateV1:
    """A thought finished. ``asked``: what its frame said to decide on. ``tried``: what it decided and could not have, with
    the reason; that counts as not shown, once for each clock, so Prime gets one more try and the wakes stay bounded."""
    held = dict(ds.held)
    for c in state.concerns:
        if c.concern_id not in asked:
            continue
        e = held.get(c.concern_id) or _entry(c, waiting=False)
        again = c.concern_id in tried and (e.refused_at is None or e.refused_at < clock_start(c))
        why = tried.get(c.concern_id) or _refused_in_this_clock(e, c)   # a later thought that says nothing does not undo it
        held[c.concern_id] = e.model_copy(update={"refused_why": why, **(
            {"refused_at": frame_at} if again else {"shown_at": frame_at, "thought_id": thought_id})})
    return ds.model_copy(update={"held": held})


# --- what left, and who has to hear of it -----------------------------------------------------------------------------


def _name(c: PrimeConcernV1) -> str:
    return " ".join((c.promise_text or c.text).split())[:300]


def _entry(c: PrimeConcernV1, *, waiting: bool, was: Optional[HeldV1] = None) -> HeldV1:
    now_is = {"name": _name(c), "event_ref": c.event_ref, "promise": is_chat_promise(c), "waiting": waiting,
              "settled": c.graded == "settled", "opened_at": c.opened_at}
    return was.model_copy(update=now_is) if was is not None else HeldV1(**now_is)


def _minutes(since: datetime, now: datetime) -> float:
    return round(max(0.0, (now - since).total_seconds() / 60.0), 1)


ASKED_WORDS = "Orion asked curiosity a question about it."


def _why_it_left(e: HeldV1, end: Optional[str], note: str, taken: Optional[str]) -> tuple[Optional[str], str]:
    """(Orion's own words or None, the recorded fact in the third person)."""
    before = f" Orion had taken it on, and that ended: {taken.replace('_', ' ')}." if taken else ""
    if note.startswith(DREAM_NOTE):
        day, _, said = note[len(DREAM_NOTE):].partition(": ")
        return None, f"Orion's dream of {day} went over what Orion holds, and this was let go. The dream's reason: {said or 'none'}.{before}"
    if note.startswith(CONCERN_OUTCOME_DROPPED_PREFIX):
        why = note[len(CONCERN_OUTCOME_DROPPED_PREFIX):].strip()
        return (None if why in ("", NO_REASON) else why), f"Orion let it go.{before}"
    refused = f" Orion had chosen something for it, and that was refused: {e.refused_why}." if e.refused_why else ""
    if e.asked and (e.undecided or e.settled or end == "settled"):
        # One sentence whether the question was sent or held back: this is stored where Orion reads it.
        return None, f"{ASKED_WORDS} No reply to Juniper is on record.{before}"
    if e.settled or end == "settled":
        return None, f"One of Orion's own runs answered it for Orion. No reply to Juniper is on record.{before}"
    if e.undecided and e.refused_why:
        return None, f"Orion decided on it, and what Orion chose was refused until the time ran out: {e.refused_why}.{before}"
    if e.undecided:
        return None, f"Orion was asked to decide on it, and did not in the time there is for that.{before}"
    if end == "displaced":
        return None, f"Something else took its place among what Orion holds.{before}"
    if end in ("faded", "lapsed"):
        return None, f"Its time ran out.{refused}{before}"
    if e.waiting:
        return None, "It waited for a place among what Orion holds and never got one."
    return None, f"It is no longer among what Orion holds, and no reason was recorded.{before}"


_ANSWERED_HER = f"{CONCERN_OUTCOME_SETTLED_PREFIX} answered in {WHO_WORDS[CARRIED_PROMISE_WHO]} turn"


def _kept(end: Optional[str], note: str, carried: Optional[str]) -> bool:
    """Whether a promise made to Juniper was kept: its reply was stored, or a chat with her answered it. A curiosity run that wrote
    something settles the concern for Prime, and she has not heard of it."""
    return carried == "carried" or (end == "settled" and note.startswith(_ANSWERED_HER))


@dataclass
class Left:
    concern_id: str
    outcome: Outcome
    promise_told: bool = False


@dataclass
class Report:
    left: list[Left] = field(default_factory=list)


def reconcile(ds: PrimeDecideStateV1, state: PrimeStateV1, st: it.PrimeIntentionsStateV1, now: datetime) -> tuple[PrimeDecideStateV1, Report]:
    """Compare the lists with what the last save left: count every concern that is gone, owe the notice for a promise, and note what
    is held now. Asked for at each save, so no road off the list needs to say so itself."""
    rep = Report()
    ended = {r.concern_id: r for r in state.concern_record}
    done = {d.concern_id: d.outcome for d in st.done}
    current = {**{c.concern_id: (c, True) for c in state.waiting}, **{c.concern_id: (c, False) for c in state.concerns}}
    held: dict[str, HeldV1] = {}
    days, owed = dict(ds.days), list(ds.owed)
    for cid, (c, waiting) in current.items():
        e = _entry(c, waiting=waiting, was=ds.held.get(cid))
        if _question_open(state, cid):
            e = e.model_copy(update={"asked": True})
        if e.decided is None:
            how = "taken_on" if it.find_open(st, cid) is not None or cid in done else "asked" if _question_open(state, cid) else None
            if how:
                e = e.model_copy(update={"decided": how, "minutes": _minutes(c.opened_at, now)})
        held[cid] = e
    for cid, e in ds.held.items():
        if cid in current:
            continue
        if e.left_at is None:
            rec = ended.get(cid)
            e = e.model_copy(update={"left_at": rec.closed_at, "end": rec.end, "note": rec.note} if rec is not None else {"left_at": now})
        if it.find_open(st, cid) is not None:
            held[cid] = e    # what was taken on is not over: how it ends says whether a promise was kept
            continue
        end, note, left_at = e.end, e.note, e.left_at
        day = gate.denver_day(left_at)
        settled = e.settled or end == "settled"
        decided = e.decided or ("taken_on" if cid in done else None)
        outcome: Outcome = (
            decided if decided else "answered" if settled else ("could_not" if e.refused_why else UNDECIDED) if e.undecided else "let_go" if end == "dropped"
            else "displaced" if end == "displaced" else "left_waiting" if e.waiting else "other")
        minutes = e.minutes if e.decided else _minutes(e.opened_at, left_at) if outcome in ("taken_on", "let_go") else None
        d = days.get(day) or DayV1()
        told = e.promise and not _kept(end, note, done.get(cid))
        d = d.model_copy(update={"left": {**d.left, outcome: d.left.get(outcome, 0) + 1},
                                 "minutes": [*d.minutes, *([minutes] if minutes is not None else [])][-500:],
                                 "promises_told": d.promises_told + told,
                                 "carried_then_ran_out": d.carried_then_ran_out + (e.undecided and outcome == "taken_on" and not e.asked)})
        days[day] = d
        if told:
            why, reason = _why_it_left(e, end, note, done.get(cid))
            owed.append(PrimeGateRequestV1(
                gate_id=gate.promise_id(cid), what="promise_left", kind=PROMISE, thought_id=(e.thought_id or "unknown")[:200], concern_id=cid[:64],
                concern_name=e.name or None, event_ref=(e.event_ref or "")[:500] or None, why=why[:600] if why else None, reason=reason[:1000], at=left_at))
        rep.left.append(Left(cid, outcome, told))
    kept = dict(sorted(days.items())[-DAYS_KEPT:])
    return ds.model_copy(update={"held": held, "owed": owed, "days": kept}), rep


def note_mass_drop(ds: PrimeDecideStateV1, now: datetime) -> PrimeDecideStateV1:
    d = ds.days.get(gate.denver_day(now)) or DayV1()
    return ds.model_copy(update={"days": {**ds.days, gate.denver_day(now): d.model_copy(update={"mass_drops": d.mass_drops + 1})}})


def note_wake(ds: PrimeDecideStateV1, now: datetime) -> PrimeDecideStateV1:
    d = ds.days.get(gate.denver_day(now)) or DayV1()
    return ds.model_copy(update={"days": {**ds.days, gate.denver_day(now): d.model_copy(update={"wakes": d.wakes + 1})}})


def no_wakes_left(ds: PrimeDecideStateV1, now: datetime) -> bool:
    """What waits stays on the list: nothing leaves that no thought was told to decide on."""
    d = ds.days.get(gate.denver_day(now))
    return d is not None and d.wakes >= WAKES_A_DAY


def day_facts(d: DayV1) -> dict[str, Any]:
    """One day's numbers for a reader. ``carried_share`` None: nothing had to be decided."""
    share, mins = d.share(), sorted(d.minutes)
    return {"left": sum(d.left.values()), **{k: d.left.get(k, 0) for k in Outcome.__args__},
            "carried_share": round(share, 3) if share is not None else None,
            "median_min": median(mins) if mins else None, "p90_min": mins[min(len(mins) - 1, int(0.9 * len(mins)))] if mins else None,
            "promises_told": d.promises_told, "mass_drops": d.mass_drops, "decision_wakes": d.wakes, "carried_then_ran_out": d.carried_then_ran_out}


# --- the frame and the prompt -----------------------------------------------------------------------------------------


def frame_lines(state: PrimeStateV1, st: it.PrimeIntentionsStateV1, rule: Rule, now: datetime, *, no_take_on: Collection[str] = (),
                take_on: bool = True, tells_juniper: bool = False) -> dict[str, str]:
    """concern_id -> where it stands with the clock, one line under the concern. ``tells_juniper``: the answer may carry words for her."""
    out = {}
    asked = {c.concern_id for c in due(state, st, rule, now)}
    for c in state.concerns:
        if c.graded == "settled":
            continue
        why = stopped(c, state, st, now)
        if why is not None:
            out[c.concern_id] = why
            continue
        end = clock_start(c) + rule.limit
        left = int((end - now).total_seconds() // 60)
        if c.concern_id not in asked:
            out[c.concern_id] = f"decide by {end:%H:%M} UTC ({left} min left)"
            continue
        may = take_on and c.concern_id not in no_take_on and it.can_take_on(c)
        ways = (["take it on, now or later (not_before)"] if may else []) + ["ask curiosity about it", "let it go with why"]
        is_want = want_id_of(c.event_ref) is not None
        if someone_of(c.event_ref) is not None:
            ways = someone_ways(take_on=may)
        if is_want:
            ways = due_ways(take_on=may, tells_juniper=tells_juniper)
        when = f"at {end:%H:%M} UTC" if left > 0 else "after this thought"
        said = f"{', '.join(ways[:-1])}, or {ways[-1]}" if len(ways) > 1 else ways[0]
        out[c.concern_id] = (f"DECIDE IN THIS THOUGHT: {said}. With none of these it leaves your list {when}, undecided"
                             + (". The want stays as it is either way" if is_want else ""))
    return out


WAITING_HEAD = ("WAITING FOR A SLOT (each takes a slot when one frees, a promise first; none of them has a clock for your decision yet, and "
                "you decide on one when it has its slot):\n")

KEEP_WORDS = ("Keeping a concern says it still matters. It does not stop its clock\n"
               "   (HOW LONG YOU HOLD THINGS, below);")

RULE_PROMPT = """

HOW LONG YOU HOLD THINGS. You have <HOURS> to decide on each concern, from when you began to hold it or from when something
last happened about it. The time is for deciding, not for finishing. Its line in YOUR CONCERNS says when it ends. There are
three decisions:
- take it on: now, or later with "not_before";
- hand it to curiosity: a question about it (the move, with its concern_id);
- let it go: put it in "drop", with "why". A drop without why is not done, because the why is what is kept of it.
No is a full answer, and so is later. None of the three is the better one, and nobody is waiting for you to choose a certain
one. Its age is no reason to let something go: the <HOURS> say when to decide, not what it is worth. If something still
matters and now is not the time, take it on with a not_before. If it does not matter to you, or you do not want it, let it go.
You can decide on several concerns in one answer: any number in "take_on", any number in "drop", and one question. A
concern whose line says DECIDE IN THIS THOUGHT is waiting for that. What you do not decide in time leaves your list as
undecided. That is written down as undecided, not as your no.
The clock of a concern stands still while something you took on about it is open, while a question about it is open, while
another carry holds it back, and while it waits for a slot."""

PROMISE_PROMPT = """
When a promise you made to Juniper in a chat leaves your list and was not kept, she gets one email that says so, with your why. You
may let a promise go. She only wants to know."""

TAKE_ON_PROMPT = """

You can take concerns on: "take_on", a list beside the move. The ones you can take on are marked "you can take this on". Any
concern can be one: a thread from your letter or a dream, a promise, something you noticed. One whose event starts with
attention_win: is something that won your attention. Taking one on means you will carry it out: one turn of your own runs it,
with your tools. For a promise you made in a chat with Juniper, the reply goes back into that chat (Juniper is also told when
the usual rules for messaging her allow). For everything else that has no place of its own to answer in, the reply is put in
front of you when you write your next daily letter. Of things that won your attention you can carry one at a time. Of things
that are neither a promise, a chore, a project nor a win, one runs at a time: the others you take on wait for their turn. It is
your choice. "not_before" is the time before which it does not run: up to 22 hours from now for most things, and for a
promise until shortly before its 3 days are over. Taking it on is graded on whether the reply got written. A promise you have
not taken on ends 3 days after you made it. Something that won your attention ends 1 day after you began to hold it. Each one:
{"concern_id": "<concern_id>", "why": "...", "not_before": null | "<ISO time UTC>"}"""

CONTEST_PROMPT = """

You have <MAX_CONCERNS> slots. A concern you name while all <MAX_CONCERNS> are full waits for a slot, and takes one when one frees. A
waiting concern takes a held concern's slot only when nothing has touched the held one for half its
life (12 h) and no question about it is open, and the waiting one's evidence is stronger or newer. A promise you made gets a slot
at once: it pushes out your weakest concern that is not a promise and not taken on (one with a question open goes last, but it
can go). A waiting concern cannot be dropped or taken on: it has no clock for your decision until it has a slot, and it leaves
when its own life runs out.""".replace("<MAX_CONCERNS>", str(MAX_CONCERNS))

REPLY_TAKE_ON = '\n "take_on": [] | [{"concern_id": "<concern_id>", "why": "...", "not_before": null}],'


def rule_prompt(rule_words: str, *, tells_juniper: bool) -> str:
    return RULE_PROMPT.replace("<HOURS>", rule_words) + (PROMISE_PROMPT if tells_juniper else "")


__all__ = [
    "CARRIED", "CODE", "CONTEST_PROMPT", "DECIDE_KEY", "DayV1", "HeldV1", "KEEP_WORDS", "MASS_DROP", "PrimeDecideStateV1", "REPLY_TAKE_ON", "RULE_PROMPT",
    "Report", "Rule", "TAKE_ON_PROMPT", "UNDECIDED", "WAITING_HEAD", "ask", "clock_start", "day_facts", "drop_settled", "due", "frame_lines", "hold",
    "is_chat_promise", "mark_thought", "not_shown", "no_wakes_left", "note_mass_drop", "note_wake", "outlasts_the_day", "reconcile", "rule_prompt", "stopped", "sweep",
]
