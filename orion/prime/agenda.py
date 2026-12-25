"""The rules of the work agenda (issue #5158): what joins it, which findings belong together, and when they wake Prime.

Contract: docs/superpowers/plans/2026-12-16-prime-presence-stage-d-build.md. Shapes: orion/schemas/agenda.py. Pure: no reads, no
clock. Every function takes the agenda and ``now`` and returns the agenda to save; ``seq`` moves only when something changed.

In each tick orion-mind calls, in this order: ``stop_agenda_clocks`` when it comes back from a pause, ``admit`` with the findings it read,
``hear_looks``, ``refresh``, then ``pick_agenda_wake``. After a thought that was answered: ``take_up`` first, then ``answer``, so that a thread
Prime has just split or joined does not count as new to them.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Collection, Iterable, Mapping, Optional, Sequence

from orion.exploration.findings import CONVERGE_WINDOW, one_source
from orion.prime.hunger import BUDGET_WINDOW
from orion.prime.presence import BODY_HOLDS_DOWN
from orion.prime.state import PrimeStateV1, new_id
from orion.schemas.agenda import (APPLIES_MAX, CHAIN_REF, CLOSED_ITEMS_MAX, CORE_MAX, DIRECTIONS_MAX, LOOKED_AT_MAX, LOOKS_MAX,
                                  LOOKS_OPEN_MAX, OPEN_ITEMS_MAX, REASON_CAP, REFUSALS_MAX, REQUEST_REF, SPLITS_MAX, SUPPORT_KEYS_MAX, SUPPORTS_MAX,
                                  THREAD_REF, THREADS_MAX, WORK_MAX, AgendaAnswerV1, AgendaDirectionV1, AgendaFindingV1, AgendaItemV1,
                                  AgendaRefusalV1, AgendaSplitV1, AgendaSupportV1, AgendaThreadV1, AgendaWorkV1, CommissionedLookReportV1,
                                  CommissionedLookV1, NoSupport, PrimeAgendaV1)
from orion.schemas.exploration_commission import START_BY, CommissionReportV1

# Juniper's question on issue #5158: may a sentinel's change wake Prime when there was no act to check it against? Until she answers,
# no. This one line decides it, for the threads here and for hunger (``hunger_grading``).
UNCHECKED_MAY_WAKE_PRIME = False

ITEM_TTL = CONVERGE_WINDOW                  # 72 h, AGENDA_ITEM_TTL_HOURS
CLOSED_KEPT = timedelta(hours=48)           # so that the recorder can not miss one
LOOK_BACK = CONVERGE_WINDOW                 # how far back a finding left off the agenda is looked at again
SUPPORTS_TO_RIPEN = 2
AGENDA_DAILY_BUDGET = 8                     # thoughts the agenda may start in any 24 h, beside hunger's 24
STEERS = frozenset({"narrow", "widen", "stop"})
WORK_OPEN = ("asked", "running")            # an investigation or a review that has not ended
NEVER_STARTED = "it never started, and it is not tried again"
WORK_STARTS_IN = START_BY + timedelta(minutes=1)    # work nobody knows after this never started: a request that old is refused


def new_agenda(now: datetime) -> PrimeAgendaV1:
    return PrimeAgendaV1(epoch=new_id(), as_of=now)


# --- support ----------------------------------------------------------------------------------------------------------------


def no_support(f: AgendaFindingV1) -> Optional[NoSupport]:
    """Why this finding adds nothing to its thread, or None when it counts. What Prime started, or did, never supports itself."""
    if f.started_by_prime:
        return "started_by_prime"
    if f.names_prime_act:
        return "names_prime_act"
    if f.kind != "deviation":
        return None
    if f.independent is False:
        return "not_independent"
    if f.independent is None or f.names_prime_act is None or f.acts_checked is None:
        return "grading_unknown"
    return "nothing_checked" if f.acts_checked == 0 and not UNCHECKED_MAY_WAKE_PRIME else None


def _echo(f: AgendaFindingV1, thread_id: Optional[str]) -> bool:
    """It was found from this very thread: one stored link away it names ``thread:<id>``, as a reverie that started from the
    thread does. Then the thread is hearing itself, not a second source (mind design step 5)."""
    return thread_id is not None and f"{THREAD_REF}{thread_id}" in {*f.things, *f.linked_refs, *f.source_keys, *f.evidence_refs, f.upstream}


def _on_thread(f: AgendaFindingV1, thread_id: Optional[str]) -> Optional[NoSupport]:
    return no_support(f) or ("own_echo" if _echo(f, thread_id) else None)


def hunger_grading(independent: Optional[bool], acts_checked: Optional[int]) -> dict[str, Any]:
    """How a sentinel's change reaches hunger: the same one line decides. No act checked, or nobody knows how many: not independent,
    and marked, so it can be told from a change whose cause was found."""
    if independent is True and not acts_checked and not UNCHECKED_MAY_WAKE_PRIME:
        return {"independent": False, "independent_unchecked": True}
    return {"independent": independent}


def support_groups(supports: Iterable[AgendaSupportV1]) -> list[list[AgendaSupportV1]]:
    """The supports that count, one group for each source. Findings joined through a third one's sources are one group too."""
    counted = [s for s in supports if s.no_support is None]
    name = one_source([f"finding:{s.finding_id}" for s in counted], [(f"finding:{s.finding_id}", k) for s in counted for k in s.keys])
    groups: dict[str, list[AgendaSupportV1]] = {}
    for s in counted:
        groups.setdefault(name[f"finding:{s.finding_id}"], []).append(s)
    return list(groups.values())


def support_count(supports: Iterable[AgendaSupportV1]) -> int:
    """How many supports share no source."""
    return len(support_groups(supports))


# --- joining the agenda -----------------------------------------------------------------------------------------------------


def _things(f: AgendaFindingV1) -> set[str]:
    return set(f.things) - set(f.hub_things)


def _reach(f: AgendaFindingV1) -> set[str]:
    """Its things and what one stored link joins to them. Never a hub."""
    return (set(f.things) | set(f.linked_refs)) - set(f.hub_things)


def _answers_or_contradicts(f: AgendaFindingV1) -> bool:
    return f.kind in ("deviation", "contradiction") or f.request_id is not None


def _home(threads: Sequence[AgendaThreadV1], f: AgendaFindingV1) -> Optional[AgendaThreadV1]:
    """The open thread whose core it touches: the most shared refs, then the oldest. A full thread takes no more."""
    reach = _reach(f)
    fits = [(-len(reach & set(t.core_refs)), t.opened_at, n, t) for n, t in enumerate(threads)  # n: the order they were opened in
            if t.state != "closed" and len(t.supports) < SUPPORTS_MAX and reach & set(t.core_refs)]
    return min(fits, key=lambda x: x[:3])[3] if fits else None


def admit(agenda: PrimeAgendaV1, findings: Iterable[AgendaFindingV1], *, held: Collection[str], now: datetime,
          ttl: timedelta = ITEM_TTL) -> PrimeAgendaV1:
    """Findings join the agenda and its threads. ``findings``: everything found since the earlier of ``read_up_to`` and ``LOOK_BACK`` ago.
    Only with the older ones can a finding that was left off join when a new one touches the same thing, one that was stored late be
    seen, and a grading record that was missing be read.
    ``held``: the refs Orion holds now. When the working context could not be read, pass Prime's own concerns and questions, not nothing."""
    old, findings = agenda, sorted(findings, key=lambda f: (f.found_at, f.finding_id))
    items, threads, opened = list(agenda.items), list(agenda.threads), agenda.items_opened
    closed_chain = {f.finding_id for f in findings if f.chain_closed}
    items = [_bump(i, prime_answer="none_before_close") if i.finding_id in closed_chain and i.state == "open" and i.prime_answer is None
             else i for i in items]
    graded = {f.finding_id: f for f in findings}
    threads = [t.model_copy(update={"supports": [s.model_copy(update={"no_support": _on_thread(graded[s.finding_id], t.thread_id)})
                                                 if s.no_support == "grading_unknown" and s.finding_id in graded else s for s in t.supports]})
               for t in threads]
    joined, left_off, up_to, held = dict(agenda.joined), dict(agenda.left_off), agenda.read_up_to, set(held)
    known = {i.finding_id for i in items} | set(joined)
    from_ = max((x for x in (now - LOOK_BACK, agenda.forgot_up_to) if x), default=now - LOOK_BACK)
    new = [f for f in findings if f.finding_id not in known and f.finding_id not in left_off
           and (up_to is None or f.found_at > min(up_to, from_))]
    touched = {t for f in new for t in _things(f)}
    again = [f for f in findings if f.finding_id in left_off and touched & _things(f)]
    waiting = sorted(new + again, key=lambda f: (f.found_at, f.finding_id))
    moved = True
    while moved:  # one that joins can be the open finding another one was waiting for
        moved = False
        for f in list(waiting):
            live = {t.thread_id for t in threads if t.state != "closed"}
            on_it = {r for i in items if i.thread_id in live and _answerable(i) for r in i.refs}
            if not (_answers_or_contradicts(f) or _reach(f) & (held | on_it)):
                continue
            waiting.remove(f)
            moved, opened = True, opened + 1
            joined[f.finding_id] = f.found_at
            left_off.pop(f.finding_id, None)
            home = _home(threads, f)
            item = AgendaItemV1(
                item_id=new_id(), epoch=agenda.epoch, n=opened, rev=1, kind="finding", finding_id=f.finding_id, request_id=f.request_id,
                thread_id=home.thread_id if home else new_id(), chain_id=f.chain_id, region_id=f.region_id, owner="prime",
                refs=[r for r in f.things if r not in f.hub_things], linked_refs=[r for r in f.linked_refs if r not in f.hub_things],
                start_ref=f.start_ref, opened_at=now, due_at=now + ttl, label=f.label,
                prime_answer="none_before_close" if f.chain_closed else None)
            support = AgendaSupportV1(finding_id=f.finding_id, kind=f.kind, added_at=now,
                                      no_support=_on_thread(f, home.thread_id if home else None),
                                      keys=list(dict.fromkeys([f.upstream, *f.source_keys, *f.evidence_refs]))[:SUPPORT_KEYS_MAX])
            items.append(item)
            if home is None:
                threads.append(AgendaThreadV1(thread_id=item.thread_id, core_refs=item.refs, item_ids=[item.item_id], supports=[support],
                                              opened_at=now, as_of=now))
            else:
                threads[threads.index(home)] = home.model_copy(update={"item_ids": [*home.item_ids, item.item_id],
                                                                       "supports": [*home.supports, support], "as_of": now})
    left_off |= {f.finding_id: f.found_at for f in waiting}
    if findings:
        up_to = max([f.found_at for f in findings] + ([up_to] if up_to else []))
    return _settle(old, agenda.model_copy(update={"items": items, "threads": threads, "items_opened": opened, "read_up_to": up_to,
                                                 "joined": joined, "left_off": left_off}), now, held)


# --- ripe, taken up, expired --------------------------------------------------------------------------------------------------


def _bump(i: AgendaItemV1, **update: Any) -> AgendaItemV1:
    return i.model_copy(update={**update, "rev": i.rev + 1})


def _judge(t: AgendaThreadV1, items: Mapping[str, AgendaItemV1], held: Collection[str], now: datetime,
           work: Sequence[AgendaWorkV1] = ()) -> AgendaThreadV1:
    """Is it ripe? What a thought has been shown ripens nothing again: only support it has not seen, a contradiction it has not, or the end of an
    investigation it has not. A replicant's review ripens nothing: it is shown to the next thought."""
    if t.state == "closed":
        return t
    mine, supports = {items[x].finding_id: items[x] for x in t.item_ids if x in items}, []
    for s in t.supports:
        i = mine.get(s.finding_id)
        if s.kind == "contradiction" and not s.bears_on and i is not None and _answerable(i):
            s = s.model_copy(update={"bears_on": sorted(set(held) & {*i.refs, *i.linked_refs})[:10]})
        supports.append(s)
    groups = support_groups(supports)
    against = [s for s in supports if s.kind == "contradiction" and s.no_support is None and s.bears_on]
    ready = []
    if len(groups) >= SUPPORTS_TO_RIPEN and any(not any(s.seen for s in g) for g in groups):  # a source Prime has seen nothing of
        ready.append("thread:support")
    if any(not s.seen for s in against):
        ready.append("thread:contradiction")
    if any(w.ask == "investigate" and w.state == "done" and w.seen_at is None and w.thread_id == t.thread_id for w in work):
        ready.append("thread:investigation_closed")
    reason = t.ripe_reason if t.ripe_reason in ready else (ready[0] if ready else None)
    out = t.model_copy(update={
        "supports": supports, "support_count": len(groups), "contradiction": against[-1].finding_id if against else None,
        "ripe_reason": reason, "ripe_at": (t.ripe_at or now) if reason else None,
        "state": "ripe" if reason else "taken_up" if t.taken_up_at else "forming"})
    return out if out == t else out.model_copy(update={"as_of": now})


def ripe_threads(agenda: PrimeAgendaV1) -> list[AgendaThreadV1]:
    """The ones that wait for a thought, the longest wait first."""
    return sorted((t for t in agenda.threads if t.state == "ripe"), key=lambda t: t.ripe_at)


def pick_agenda_wake(state: PrimeStateV1, agenda: PrimeAgendaV1, now: datetime, *, wakes: bool, body: str,
                     budget: int = AGENDA_DAILY_BUDGET) -> Optional[AgendaThreadV1]:
    """The thread that may start a thought now, or None. ``wakes``: the AGENDA_WAKES setting. A strained or unread body holds it. The
    spacing, Juniper's turns, the self-monitor and the body bid are asked by the loop, as for every thought. ``orion.prime.hunger.note_thought``
    with ``agenda=True`` counts it."""
    if wake_held_by(state, agenda, now, wakes=wakes, body=body, budget=budget):
        return None
    return next(iter(ripe_threads(agenda)), None)


def wake_held_by(state: PrimeStateV1, agenda: PrimeAgendaV1, now: datetime, *, wakes: bool, body: str,
                 budget: int = AGENDA_DAILY_BUDGET) -> Optional[str]:
    """What keeps a ripe thread from starting a thought: ``wakes_off``, ``body_strained``, ``body_unknown`` or ``budget``. None when no thread is
    ripe, or nothing here holds it."""
    if not ripe_threads(agenda):
        return None
    if not wakes:
        return "wakes_off"
    if body in BODY_HOLDS_DOWN:
        return f"body_{body}"
    return "budget" if sum(now - t < BUDGET_WINDOW for t in state.agenda_thoughts_at) >= budget else None


def take_up(agenda: PrimeAgendaV1, thread_ids: Collection[str], *, shown_at: datetime, now: datetime, work_ids: Collection[str] = ()) -> PrimeAgendaV1:
    """A thought was shown these threads and answered. What joined one after ``shown_at`` it did not see, so that can still ripen it. ``work_ids``:
    the investigations and reviews whose end it was shown."""
    def taken(t: AgendaThreadV1) -> AgendaThreadV1:
        if t.thread_id not in thread_ids or t.state == "closed":
            return t
        seen = [s.model_copy(update={"seen": s.seen or s.added_at <= shown_at}) for s in t.supports]
        return t.model_copy(update={"supports": seen, "taken_up_at": now})
    work = [w.model_copy(update={"seen_at": now}) if w.request_id in work_ids and w.seen_at is None and w.ended_at and w.ended_at <= shown_at else w
            for w in agenda.work]
    return _settle(agenda, agenda.model_copy(update={"threads": [taken(t) for t in agenda.threads], "work": work}), now)


def refresh(agenda: PrimeAgendaV1, *, regions: Optional[Mapping[str, str]], held: Collection[str], now: datetime,
            ttl: timedelta = ITEM_TTL) -> PrimeAgendaV1:
    """What time alone changes. ``regions``: how each region is now, None when that could not be read. An item about a region that is still
    ``changed``, or that nobody could read, waits past its time."""
    def still(i: AgendaItemV1) -> bool:
        return i.region_id is not None and (regions is None or regions.get(i.region_id) in ("changed", "unread"))

    hours = f"{ttl.total_seconds() / 3600:g} h"
    items, gone = [], set()
    for i in agenda.items:
        if i.state == "open" and i.due_at <= now and not still(i):
            i = _bump(i, state="expired", outcome="expired", closed_at=now,
                      reason=f"no end heard in {hours}" if i.kind != "finding" else
                      f"nothing new in {hours}" if i.direction else f"no answer in {hours}")
            gone.add(i.finding_id if i.kind == "finding" else i.request_id)
        items.append(i)
    looks = [k.model_copy(update={"state": "expired", "ended_at": now, "reason": f"no end heard in {hours}"})
             if k.request_id in gone and k.state in ("asked", "admitted") else k for k in agenda.looks]
    threads = [_out(t, gone, "expired") for t in agenda.threads]
    return _settle(agenda, agenda.model_copy(update={"items": items, "looks": looks, "threads": threads}), now, held, expire=True)


def stop_agenda_clocks(agenda: PrimeAgendaV1, paused_from: datetime, now: datetime) -> PrimeAgendaV1:
    """Every time something expires by moves forward by the pause, as ``orion.prime.presence.stop_clocks`` does for concerns. One that was
    over before the pause stays over."""
    def on(due: Optional[datetime], since: datetime) -> Optional[datetime]:
        begin = max(paused_from, since)
        return due if due is None or due <= begin or now <= begin else due + (now - begin)

    def item(i: AgendaItemV1) -> AgendaItemV1:
        due = on(i.due_at, i.opened_at) if i.state == "open" else i.due_at
        return i if due == i.due_at else _bump(i, due_at=due)

    return _settle(agenda, agenda.model_copy(update={
        "items": [item(i) for i in agenda.items],
        "threads": [t.model_copy(update={"due_at": on(t.due_at, t.kept_at or t.opened_at)}) for t in agenda.threads],
        "looks": [k.model_copy(update={"due_at": on(k.due_at, k.asked_at)}) for k in agenda.looks]}), now, tidy=False)


# --- Prime's answers ------------------------------------------------------------------------------------------------------------


def _out(t: AgendaThreadV1, finding_ids: Collection[str], why: NoSupport) -> AgendaThreadV1:
    if not any(s.finding_id in finding_ids and s.no_support is None for s in t.supports):
        return t
    return t.model_copy(update={"supports": [s.model_copy(update={"no_support": why}) if s.finding_id in finding_ids and s.no_support is None
                                             else s for s in t.supports]})


def _rests_on(t: AgendaThreadV1) -> list[str]:
    return sorted({k for s in t.supports for k in s.keys})


def may_join(a: AgendaThreadV1, b: AgendaThreadV1) -> Optional[str]:
    """Why these two can not be one thread, or None. A pair Prime split stays split until one of them rests on something new."""
    if a.thread_id == b.thread_id:
        return "a thread is not joined to itself"
    for t, other in ((a, b), (b, a)):
        for cut in t.no_join:
            if cut.thread_id == other.thread_id and set(_rests_on(t)) <= set(cut.mine) and set(_rests_on(other)) <= set(cut.theirs):
                return f"split on {cut.at:%Y-%m-%d}, and neither has new evidence since"
    if len(a.supports) + len(b.supports) > SUPPORTS_MAX or len(set(a.core_refs) | set(b.core_refs)) > CORE_MAX:
        return "together they are too long for one thread"
    return None


def _answerable(i: AgendaItemV1) -> bool:
    return i.kind == "finding" and (i.state == "open" or i.outcome == "kept")


def _why_not(a: AgendaAnswerV1, t: Optional[AgendaThreadV1], other: Optional[AgendaThreadV1], targets: Sequence[AgendaItemV1],
             others: Sequence[AgendaItemV1], shown_threads: Optional[Collection[str]], shown_items: Optional[Collection[str]]) -> Optional[str]:
    if shown_threads is not None and not {x for x in (a.thread_id, a.with_thread_id) if x} <= set(shown_threads):
        return "a thread it was not shown"
    if shown_items is not None and not {*a.item_ids, *(i.item_id for i in targets if i.kind == "request")} <= set(shown_items):
        return "an item it was not shown"
    if a.thread_id and (t is None or t.state == "closed"):
        return "that thread is not open any more"
    if not a.thread_id and (a.action not in STEERS or a.with_thread_id or a.item_ids):
        return "it names no thread"
    if not targets or (a.item_ids and {i.item_id for i in targets} != set(a.item_ids)):
        return "it names something that is not open there any more"
    if both := set(a.prefer_refs) & set(a.avoid_refs):
        return f"it both prefers and avoids {sorted(both)[0]}"
    if a.action in ("set_aside", "stop") and not (a.reason or "").strip():
        return f"{a.action} needs a reason"
    if a.action == "narrow" and not (a.avoid_refs or a.prefer_refs or a.domains):
        return "narrow says nothing to leave out"
    if a.action == "accept" and not all(i.region_id for i in targets):
        return "only a region that changed can be accepted as normal"
    if a.action == "join":
        return "the thread to join it with is not open" if other is None or other.state == "closed" else may_join(t, other)
    if a.action == "split" and (not a.item_ids or not others):
        return "a split leaves at least one finding on each side"
    return None


def _direction(a: AgendaAnswerV1, targets: Sequence[AgendaItemV1]) -> AgendaDirectionV1:
    """The answer as explorers read it. A stop is about the work under way, so it never names a start."""
    about: list[str] = []
    for i in targets:
        about += [x for x in (None if a.action == "stop" else i.start_ref, None if a.action == "stop" else i.region_id,
                              CHAIN_REF + i.chain_id if i.chain_id else None, REQUEST_REF + i.request_id if i.request_id else None) if x]
    return AgendaDirectionV1(**{**a.model_dump(include=set(AgendaDirectionV1.model_fields)), "direction_id": new_id(),
                                "applies_to": list(dict.fromkeys(about))[:APPLIES_MAX],
                                "finding_ids": [i.finding_id for i in targets if i.finding_id] if a.action == "set_aside" else []})


def _thread_of(thread_id: str, items: Sequence[AgendaItemV1], supports: Sequence[AgendaSupportV1], core: Sequence[str],
               **rest: Any) -> AgendaThreadV1:
    return AgendaThreadV1(thread_id=thread_id, core_refs=list(core), item_ids=[i.item_id for i in items], supports=list(supports), **rest)


def answer(agenda: PrimeAgendaV1, answers: Iterable[AgendaAnswerV1], *, shown_threads: Optional[Collection[str]],
           shown_items: Optional[Collection[str]], now: datetime, ttl: timedelta = ITEM_TTL) -> tuple[PrimeAgendaV1, list[AgendaRefusalV1]]:
    """The answers of one thought, or of Juniper, one after another. ``shown_*``: what the frame showed. None: the answer may touch
    anything open (Juniper, who sees all of it). Returns the agenda and what was refused; the refused ones are also kept in it."""
    old, refused = agenda, []
    for a in answers:
        threads = {t.thread_id: t for t in agenda.threads}
        items = {i.item_id: i for i in agenda.items}
        t, other = threads.get(a.thread_id or ""), threads.get(a.with_thread_id or "")
        if a.thread_id:
            mine = [i for x in (t.item_ids if t else []) if (i := items.get(x)) and _answerable(i)]
            # Nothing named: what it was shown of the thread. One that joined while Prime was thinking is not answered by that.
            targets = [i for i in mine if (i.item_id in a.item_ids if a.item_ids else shown_items is None or i.item_id in shown_items)]
            if a.action == "accept" and not a.item_ids:
                targets = [i for i in targets if i.region_id]
        else:
            targets = [i for i in items.values() if i.kind == "request" and i.state == "open" and REQUEST_REF + i.request_id in a.applies_to]
        others = [i for i in mine if i not in targets] if a.thread_id else []
        why = _why_not(a, t, other, targets, others, shown_threads, shown_items)
        if why:
            refused.append(AgendaRefusalV1(answer=a, why=why[:REASON_CAP], at=now))
            continue
        if a.action == "join":
            targets = [*targets, *(i for x in other.item_ids if (i := items.get(x)) and _answerable(i)
                                   and (shown_items is None or i.item_id in shown_items))]
        if a.action in STEERS and a.thread_id and not a.item_ids:
            # The looks Prime asked for about this thread are its work too. First, so that a long list never cuts them.
            targets = [*(i for i in items.values() if i.kind == "request" and i.state == "open" and i.thread_id == a.thread_id), *targets]
        said = _direction(a, targets)
        ended = {"keep": ("answered", "kept"), "set_aside": ("answered", "set_aside"), "accept": ("answered", "accepted")}.get(a.action)
        for i in targets:
            upd: dict[str, Any] = {"direction": said}
            if a.by == "prime" and i.prime_answer != "none_before_close":
                upd["prime_answer"] = a.action
            if ended:
                upd |= {"state": ended[0], "outcome": ended[1], "closed_at": now, "reason": a.reason}
            items[i.item_id] = _bump(i, **upd)
        ids = {i.finding_id for i in targets}
        if a.action == "keep":
            threads[t.thread_id] = t.model_copy(update={"kept_at": now, "due_at": now + ttl})
        elif a.action in ("set_aside", "accept"):
            threads[t.thread_id] = _out(t, ids, "set_aside" if a.action == "set_aside" else "accepted")
        elif a.action == "join":
            items = {x: _bump(i, thread_id=t.thread_id) if i.thread_id == other.thread_id else i for x, i in items.items()}
            agenda = agenda.model_copy(update={"looks": [k.model_copy(update={"thread_id": t.thread_id}) if k.thread_id == other.thread_id else k
                                                         for k in agenda.looks],
                                               "work": [w.model_copy(update={"thread_id": t.thread_id}) if w.thread_id == other.thread_id else w
                                                        for w in agenda.work]})
            threads[t.thread_id] = t.model_copy(update={
                "core_refs": list(dict.fromkeys([*t.core_refs, *other.core_refs])), "item_ids": [*t.item_ids, *other.item_ids],
                "supports": sorted([*t.supports, *other.supports], key=lambda s: s.added_at), "opened_at": min(t.opened_at, other.opened_at),
                "taken_up_at": max((x for x in (t.taken_up_at, other.taken_up_at) if x), default=None),
                "kept_at": max((x for x in (t.kept_at, other.kept_at) if x), default=None),
                "due_at": max((x for x in (t.due_at, other.due_at) if x), default=None), "no_join": [*t.no_join, *other.no_join]})
            threads[other.thread_id] = other.model_copy(update={"state": "closed", "closed_at": now, "item_ids": [], "ripe_reason": None,
                                                                "ripe_at": None})
            # What was split from the one that is gone is split from the one that holds its findings now.
            for k, x in threads.items():
                cuts = [c.model_copy(update={"thread_id": t.thread_id}) if c.thread_id == other.thread_id else c for c in x.no_join]
                threads[k] = x.model_copy(update={"no_join": [c for c in cuts if c.thread_id != k]})
        elif a.action == "split":
            away, stay = list(targets), [items[x] for x in t.item_ids if x in items and x not in a.item_ids]
            parts = [[s for s in t.supports if (s.finding_id in ids) == goes] for goes in (True, False)]
            rest = {"taken_up_at": t.taken_up_at, "kept_at": t.kept_at, "due_at": t.due_at, "opened_at": t.opened_at, "as_of": now}
            fresh = new_id()
            for i in away:
                items[i.item_id] = items[i.item_id].model_copy(update={"thread_id": fresh})
            # Each side's core is the things of its own first finding again. What was cut before stays cut for both.
            one = _thread_of(fresh, away, parts[0], min(away, key=lambda i: i.n).refs, no_join=t.no_join, **rest)
            two = _thread_of(t.thread_id, stay, parts[1], min(stay, key=lambda i: i.n).refs, no_join=t.no_join, **rest)
            a_on, b_on = _rests_on(one), _rests_on(two)
            threads[fresh] = one.model_copy(update={"no_join": [*one.no_join, AgendaSplitV1(thread_id=t.thread_id, at=now, mine=a_on, theirs=b_on)]})
            threads[t.thread_id] = two.model_copy(update={"no_join": [*two.no_join, AgendaSplitV1(thread_id=fresh, at=now, mine=b_on, theirs=a_on)]})
        # Explorers read only what changes a look.
        tells = a.action in STEERS or a.action == "set_aside" or said.prefer_refs or said.avoid_refs or said.domains
        agenda = _tidy(agenda.model_copy(update={"items": list(items.values()), "threads": list(threads.values()),
                                                 "directions": [*agenda.directions, said] if tells else agenda.directions}), now, ())
    agenda = agenda.model_copy(update={"refused": [*agenda.refused, *refused]})
    return _settle(old, agenda, now), refused


# --- looks Prime asks for ----------------------------------------------------------------------------------------------------------


def commission(agenda: PrimeAgendaV1, look: CommissionedLookV1, now: datetime, ttl: timedelta = ITEM_TTL) -> tuple[PrimeAgendaV1, Optional[str]]:
    """Put a look Prime asked for on the agenda, where orion-explorer finds it. Returns why not, when it is refused."""
    running = [k for k in agenda.looks if k.state in ("asked", "admitted")]
    if any(k.request_id == look.request_id for k in agenda.looks):
        return agenda, "that request is on the agenda already"
    if both := set(look.prefer_refs) & set(look.avoid_refs):
        return agenda, f"it both prefers and avoids {sorted(both)[0]}"
    if look.thread_id and not any(t.thread_id == look.thread_id and t.state != "closed" for t in agenda.threads):
        return agenda, "that thread is not open any more"
    if any(k.start_ref == look.start_ref for k in running):
        return agenda, "a look from there is asked for already"
    if len(running) >= LOOKS_OPEN_MAX:
        return agenda, f"{LOOKS_OPEN_MAX} looks have not ended yet"
    look = look.model_copy(update={"state": "asked", "due_at": now + ttl, "work_id": None, "chain_id": None, "reason": None, "ended_at": None})
    item = AgendaItemV1(item_id=new_id(), epoch=agenda.epoch, n=agenda.items_opened + 1, rev=1, thread_id=look.thread_id, kind="request",
                        request_id=look.request_id, owner="orion-explorer", refs=[look.start_ref], start_ref=look.start_ref, opened_at=now,
                        due_at=now + ttl, label=look.why)
    # A look for a thread goes by what was said about that thread. The answer that says so is stored before the look exists, often in the same
    # thought, so it can not name it yet. A stop is about the work of that time. Where the look itself says otherwise, the newer one counts.
    directions = [d.model_copy(update={"applies_to": [REQUEST_REF + look.request_id, *d.applies_to][:APPLIES_MAX]})
                  if look.thread_id and d.thread_id == look.thread_id and d.action != "stop" else d for d in agenda.directions]
    return _settle(agenda, agenda.model_copy(update={"looks": [*agenda.looks, look], "items": [*agenda.items, item], "directions": directions,
                                                     "items_opened": item.n}), now), None


def hear_looks(agenda: PrimeAgendaV1, reports: Iterable[CommissionedLookReportV1], now: datetime) -> PrimeAgendaV1:
    """What orion-explorer stored about those looks. A look that has ended stays as it ended."""
    old, looks, items = agenda, {k.request_id: k for k in agenda.looks}, list(agenda.items)
    for r in sorted(reports, key=lambda r: r.at):
        k = looks.get(r.request_id)
        if k is None or k.state not in ("asked", "admitted"):
            continue
        ends = r.state != "admitted"
        looks[r.request_id] = k.model_copy(update={"state": r.state, "work_id": r.work_id or k.work_id, "chain_id": r.chain_id or k.chain_id,
                                                   "reason": r.reason, "ended_at": r.at if ends else None})
        for n, i in enumerate(items):
            if i.kind != "request" or i.request_id != r.request_id or i.state != "open":
                continue
            upd: dict[str, Any] = {"chain_id": r.chain_id or i.chain_id}
            if ends:
                upd |= {"state": "expired" if r.state == "expired" else "closed", "outcome": r.state, "closed_at": now, "reason": r.reason,
                        "prime_answer": i.prime_answer or "none_before_close"}
            if any(getattr(i, key) != v for key, v in upd.items()):
                items[n] = _bump(i, **upd)
    return _settle(old, agenda.model_copy(update={"looks": list(looks.values()), "items": items}), now)


# --- investigations and reviews Prime asks for (issue #5159, step 7b) --------------------------------------------------------------


def ask_work(agenda: PrimeAgendaV1, work: AgendaWorkV1, now: datetime) -> tuple[PrimeAgendaV1, Optional[str]]:
    """Put work Prime asked for on the agenda, before anything is sent. Returns why not, when it is refused. orion-durable-runs also refuses, for what only it
    knows (four investigations a day, switched off); ``end_work`` keeps that."""
    if any(w.request_id == work.request_id for w in agenda.work):
        return agenda, "that request is on the agenda already"
    if not any(t.thread_id == work.thread_id and t.state != "closed" for t in agenda.threads):
        return agenda, "that thread is not open any more"
    under_way = [w for w in agenda.work if w.ask == work.ask and w.state in WORK_OPEN]
    if work.ask == "investigate" and under_way:
        return agenda, "another investigation is under way"
    if any(w.thread_id == work.thread_id for w in under_way):
        return agenda, "a review of that thread is under way"
    if work.ask == "investigate":   # the next one of the same thread goes on from the last one that gave an answer
        before = [w for w in agenda.work if w.ask == "investigate" and w.thread_id == work.thread_id and w.state == "done"]
        work = work.model_copy(update={"parent_request_id": max(before, key=lambda w: w.asked_at).request_id if before else None})
    return _settle(agenda, agenda.model_copy(update={"work": [*agenda.work, work]}), now), None


def end_work(agenda: PrimeAgendaV1, request_id: str, state: str, reason: str, now: datetime, *, seen: bool = False) -> PrimeAgendaV1:
    """It was refused, or it failed. Work that has ended stays as it ended. ``seen``: the thought that asked is told now, so no frame tells it again."""
    work = [w.model_copy(update={"state": state, "reason": reason[:REASON_CAP], "waits_for": None, "ended_at": now, "seen_at": now if seen else None})
            if w.request_id == request_id and w.state in WORK_OPEN else w for w in agenda.work]
    return _settle(agenda, agenda.model_copy(update={"work": work}), now)


def _with_answer(w: AgendaWorkV1, r: CommissionReportV1, now: datetime) -> AgendaWorkV1:
    a, end = r.answer, {"state": "done", "waits_for": None, "ended_at": now}
    if a.kind == "review":
        return w.model_copy(update={**end, "outcome": a.stance, "words": a.reason})
    return w.model_copy(update={**end, "outcome": a.verdict, "words": a.claim, **{k: getattr(a, k) for k in (
        "refs_for", "refs_against", "still_open", "would_be_false_if", "curiosity_question")}})


def hear_work(agenda: PrimeAgendaV1, reports: Iterable[CommissionReportV1], unknown: Collection[str], now: datetime) -> PrimeAgendaV1:
    """What orion-durable-runs said about open work. ``unknown``: ids it has no run for. Only its answer ends work, never time alone: a run ends itself
    after a day, and one nobody could ask about is still under way."""
    said, out = {r.request_id: r for r in reports}, agenda
    for w in agenda.work:
        r = said.get(w.request_id)
        if w.state not in WORK_OPEN:
            continue
        if r is not None and r.ask == w.ask and r.state == "done":
            new = _with_answer(w, r, now)
        elif r is not None and r.ask == w.ask and r.state == "running":
            new = w.model_copy(update={"state": "running", "waits_for": r.waits_for})
        elif r is not None:
            out = end_work(out, w.request_id, "refused" if r.state == "refused" else "failed", r.reason or "it was reported as other work", now)
            continue
        elif w.request_id in unknown and (w.state == "running" or now - w.asked_at >= WORK_STARTS_IN):
            out = end_work(out, w.request_id, "failed", "its run is gone" if w.state == "running" else NEVER_STARTED, now)
            continue
        else:
            continue
        out = out.model_copy(update={"work": [new if x.request_id == w.request_id else x for x in out.work]})
    return _settle(agenda, out, now)


# --- caps ------------------------------------------------------------------------------------------------------------------------


def _tidy(agenda: PrimeAgendaV1, now: datetime, held: Collection[str], expire: bool = False) -> PrimeAgendaV1:
    """Ripeness, threads nothing is left in, and the caps. Everything a cap takes is counted. Only ``refresh`` lets a kept thread run out:
    an answer can come in while presence is OFF, before the clocks have been moved."""
    dropped = dict(agenda.dropped)

    def cut(name: str, rows: list, cap: int) -> list:
        if len(rows) > cap:
            dropped[name] = dropped.get(name, 0) + len(rows) - cap
        return rows[-cap:]

    items, threads = {i.item_id: i for i in agenda.items}, list(agenda.threads)

    def no_room(gone: Sequence[AgendaItemV1], why: str) -> None:
        nonlocal threads
        for i in gone:
            items[i.item_id] = _bump(i, state="closed", outcome="no_room", closed_at=now, reason=why)
        threads = [_out(t, {i.finding_id for i in gone}, "expired") for t in threads]

    threads = [_judge(t, items, held, now, agenda.work) for t in threads]
    over = len(threads) - THREADS_MAX
    if over > 0:  # closed ones go first, then the oldest that is not ripe
        first = sorted(threads, key=lambda t: (t.state != "closed", t.state == "ripe", t.opened_at))[:over]
        dropped["threads"] = dropped.get("threads", 0) + over
        gone_ids = {t.thread_id for t in first}
        no_room([i for i in items.values() if i.state == "open" and i.kind == "finding" and i.thread_id in gone_ids],
                f"the agenda holds {THREADS_MAX} threads")
        threads = [t for t in threads if t.thread_id not in gone_ids]
    waiting = [i for i in items.values() if i.state == "open"]
    if (over := len(waiting) - OPEN_ITEMS_MAX) > 0:  # never a look under way; a ripe thread's findings go last
        ripe = {t.thread_id for t in threads if t.state == "ripe"}
        gone = sorted((i for i in waiting if i.kind == "finding"), key=lambda i: (i.thread_id in ripe, i.due_at, i.n))[:over]
        dropped["open_items"] = dropped.get("open_items", 0) + over
        no_room(gone, f"the agenda holds {OPEN_ITEMS_MAX} open items")

    # Work under way, and an answer no thought has been shown, keep their thread open.
    busy = {w.thread_id for w in agenda.work if w.state in WORK_OPEN or (w.state == "done" and w.seen_at is None)}
    kept = []
    for t in threads:
        mine = [items[x] for x in t.item_ids if x in items]
        alive = t.thread_id in busy or any(i.state == "open" for i in mine) or (
            any(i.outcome == "kept" for i in mine) and not (expire and t.due_at is not None and t.due_at <= now))
        t = _judge(t, items, held, now, agenda.work)
        if t.state != "closed" and not alive:
            t = t.model_copy(update={"state": "closed", "closed_at": now, "ripe_reason": None, "ripe_at": None, "as_of": now})
        if t.state != "closed" or now - t.closed_at < CLOSED_KEPT:
            kept.append(t.model_copy(update={"item_ids": [i.item_id for i in mine], "no_join": cut("splits", list(t.no_join), SPLITS_MAX)}))
    open_threads = {t.thread_id for t in kept if t.state != "closed"}

    rows = [i for i in items.values() if i.state == "open" or i.thread_id in open_threads or now - i.closed_at < CLOSED_KEPT]
    rows = [i if i.state == "open" or i.thread_id in open_threads or not i.linked_refs else i.model_copy(update={"linked_refs": []}) for i in rows]
    done = sorted((i for i in rows if i.state != "open"), key=lambda i: (i.thread_id in open_threads, i.closed_at))
    lost = {i.item_id for i in done[:max(0, len(done) - CLOSED_ITEMS_MAX)]}
    cut("closed_items", done, CLOSED_ITEMS_MAX)
    forgot, looked = agenda.forgot_up_to, {}
    for name in ("joined", "left_off"):  # a finding older than this is not new any more: ``admit`` needs no id for it
        ids = sorted(((at, f) for f, at in getattr(agenda, name).items() if at > now - LOOK_BACK))
        if len(ids) > LOOKED_AT_MAX:
            forgot = max(x for x in (forgot, ids[-LOOKED_AT_MAX - 1][0]) if x)
        looked[name] = {f: at for at, f in cut("looked_at", ids, LOOKED_AT_MAX)}
    looks = sorted(agenda.looks, key=lambda k: (k.state in ("asked", "admitted"), k.asked_at))
    work = sorted(agenda.work, key=lambda w: (w.state in WORK_OPEN, w.asked_at))
    return agenda.model_copy(update={
        "threads": kept, "items": [i for i in rows if i.item_id not in lost], "looks": cut("looks", looks, LOOKS_MAX),
        "work": cut("work", work, WORK_MAX),
        "directions": cut("directions", list(agenda.directions), DIRECTIONS_MAX), "refused": cut("refused", list(agenda.refused), REFUSALS_MAX),
        **looked, "forgot_up_to": forgot, "dropped": dropped})


def _settle(old: PrimeAgendaV1, new: PrimeAgendaV1, now: datetime, held: Collection[str] = (), *, tidy: bool = True,
            expire: bool = False) -> PrimeAgendaV1:
    new = _tidy(new, now, held, expire) if tidy else new
    same = new.model_copy(update={"as_of": old.as_of, "seq": old.seq}) == old
    return new.model_copy(update={"as_of": now, "seq": old.seq + (0 if same else 1)})


__all__ = [
    "AGENDA_DAILY_BUDGET", "CLOSED_KEPT", "ITEM_TTL", "LOOK_BACK", "STEERS", "SUPPORTS_TO_RIPEN", "UNCHECKED_MAY_WAKE_PRIME", "WORK_OPEN", "WORK_STARTS_IN", "admit",
    "answer", "ask_work", "commission", "end_work", "hear_looks", "hear_work", "hunger_grading", "may_join", "new_agenda", "no_support", "pick_agenda_wake", "refresh",
    "ripe_threads", "stop_agenda_clocks", "support_count", "support_groups", "take_up", "wake_held_by",
]
