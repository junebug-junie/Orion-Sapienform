"""What an explorer does with Prime's answer (issue #5158). Pure: no reads, no clock.

Contract: docs/superpowers/plans/2026-12-16-prime-presence-stage-d-build.md. The answers are on the agenda
(``PrimeAgendaV1.directions``, and the commissioned look itself). orion-explorer reads the agenda again before every step, the choice of
the start included, and then asks here:

* ``read_agenda``: take what was read, or keep the last one when the read failed.
* ``preferred_start``, ``allowed_starts``: before the coordinator draws a start.
* ``direction_for``: what the answers say about one look. ``stop`` set: the look ends as ``stopped`` with that reason.
* ``next_step``, ``allowed_options``: in place of ``Trail.next_step`` and ``Trail.options``.
* ``set_aside_findings``: findings that no longer count as a use of what they opened.

The newest answer that names a ref decides about that ref.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Callable, Collection, Iterable, Mapping, Optional, Sequence

from orion.exploration.rules import Start
from orion.exploration.trail import Trail
from orion.schemas.agenda import CHAIN_REF, REQUEST_REF, AgendaDirectionV1, PrimeAgendaV1
from orion.schemas.exploration import ExplorationOptionV1


@dataclass(frozen=True)
class AgendaRead:
    """The last agenda that could be read. ``known`` False: none ever was, so nobody knows whether there is a direction, and no look may
    start. ``error``: why the newest read gave nothing, for health."""

    agenda: Optional[PrimeAgendaV1] = None
    known: bool = False
    read_at: Optional[datetime] = None
    error: Optional[str] = "the agenda has not been read yet"


def read_agenda(last: AgendaRead, raw: Optional[str], now: datetime, *, failed: Optional[str] = None) -> AgendaRead:
    """``raw``: the saved value, None when the key is not there. ``failed``: the read itself did not work. An agenda that is gone, or does not
    parse, is a failed read too. Only a key that was never there means there is no answer yet."""
    if failed is None and raw is None and last.agenda is None:
        return AgendaRead(known=True, read_at=now, error=None)
    if failed is None and raw is None:
        failed = "the saved agenda is gone"
    if failed is None:
        try:
            return AgendaRead(PrimeAgendaV1.model_validate_json(raw), True, now, None)
        except ValueError as exc:
            failed = f"the saved agenda does not parse: {type(exc).__name__}"
    return replace(last, error=failed[:300])


def look_names(start_ref: str, *, chain_id: Optional[str] = None, request_id: Optional[str] = None,
               region_id: Optional[str] = None) -> frozenset[str]:
    """Everything an answer may call this look by. ``region_id``: for a look that follows a sentinel's change, whose start is a new record
    each time."""
    return frozenset(x for x in (start_ref, region_id, CHAIN_REF + chain_id if chain_id else None,
                                 REQUEST_REF + request_id if request_id else None) if x)


@dataclass(frozen=True)
class Direction:
    domains: frozenset[str] = frozenset()                           # only these. Empty: any
    avoid: Mapping[str, datetime] = field(default_factory=dict)     # ref -> when that was said
    prefer: Mapping[str, datetime] = field(default_factory=dict)    # in the order to take them
    stop: Optional[str] = None                                      # the reason

    def allows(self, domain: str) -> bool:
        return not self.domains or domain in self.domains


def _combine(said: Iterable[AgendaDirectionV1]) -> Direction:
    domains, avoid, prefer, stop = frozenset(), {}, {}, None
    for d in sorted(said, key=lambda d: d.at):
        for ref in d.avoid_refs:
            prefer.pop(ref, None)
            avoid[ref] = d.at
        for ref in d.prefer_refs:
            avoid.pop(ref, None)
            prefer.pop(ref, None)
            prefer[ref] = d.at
        if d.domains or d.action == "widen":  # widen with no domains lifts an earlier limit
            domains = frozenset(d.domains)
        if d.action == "stop":
            stop = d.reason
    newest_first = sorted(prefer, key=lambda r: prefer[r], reverse=True)
    return Direction(domains, avoid, {r: prefer[r] for r in newest_first}, stop)


def direction_for(agenda: Optional[PrimeAgendaV1], names: Collection[str]) -> Direction:
    """What Prime and Juniper said about the look that goes by these ``look_names``, a commissioned look's own wishes included."""
    if agenda is None:
        return Direction()
    asked = [AgendaDirectionV1(action="narrow", prefer_refs=k.prefer_refs, avoid_refs=k.avoid_refs, domains=k.domains, at=k.asked_at, by="prime")
             for k in agenda.looks if REQUEST_REF + k.request_id in names]
    return _combine([*asked, *(d for d in agenda.directions if set(d.applies_to) & set(names))])


def _avoided(direction: Direction, named_at: Mapping[str, Optional[datetime]]) -> set[str]:
    """``named_at``: avoided ref -> the newest record that names it. Not known: it stays avoided."""
    return {ref for ref, said in direction.avoid.items() if (at := named_at.get(ref)) is None or at <= said}


def _pending(direction: Direction, opened_at: Mapping[str, datetime]) -> list[str]:
    """Preferred and not opened by any look since that was said: after one look has, it is an ordinary option."""
    return [ref for ref, said in direction.prefer.items() if (at := opened_at.get(ref)) is None or at <= said]


def next_step(trail: Trail, visits: Mapping[str, int], direction: Direction, *, named_at: Mapping[str, Optional[datetime]],
              opened_at: Mapping[str, datetime], domain_of: Callable[[str], str], skip: Iterable[str] = ()) -> Optional[str]:
    """Where this look goes next. ``opened_at``: ref -> when a look last opened it, or tried to. With no direction this is
    ``Trail.next_step``."""
    best = next_tied(trail, visits, direction, named_at=named_at, opened_at=opened_at, domain_of=domain_of, skip=skip)
    return best[0] if best else None


def next_tied(trail: Trail, visits: Mapping[str, int], direction: Direction, *, named_at: Mapping[str, Optional[datetime]],
              opened_at: Mapping[str, datetime], domain_of: Callable[[str], str], skip: Iterable[str] = ()) -> list[str]:
    """What code would take first, then the options only the alphabet puts behind it. A thing an answer says to take first has no rival."""
    skip = set(skip)
    for ref in _pending(direction, opened_at):
        if ref not in trail.opened and ref not in skip and direction.allows(domain_of(ref)):
            return [ref]
    outside = set()
    if direction.domains:
        outside = {r for r in {*(r for x in trail.links for r in (x.a, x.b)), *trail.same_time} if not direction.allows(domain_of(r))}
    return trail.tied(visits, skip=skip | _avoided(direction, named_at) | outside)


def allowed_options(options: Sequence[ExplorationOptionV1], direction: Direction, *, named_at: Mapping[str, Optional[datetime]],
                    domain_of: Callable[[str], str]) -> list[ExplorationOptionV1]:
    """The options a step stores, without what Prime ruled out."""
    gone = _avoided(direction, named_at)
    return [o for o in options if o.ref not in gone and direction.allows(domain_of(o.ref))]


def preferred_start(agenda: Optional[PrimeAgendaV1], starts: Sequence[Start], opened_at: Mapping[str, datetime], *,
                    skip: Collection[str] = ()) -> Optional[Start]:
    """A start an answer says to look at first and no look has opened since, newest answer first. It was not drawn: the caller stores it as a
    request, so the comparison of modes does not count it. ``opened_at`` holds failed openings too, or one that can not be read is chosen for ever.
    Only a newer answer about the same looks, or about looks from that start, takes the wish back."""
    said = sorted(agenda.directions if agenda else (), key=lambda d: d.at, reverse=True)
    by_ref = {s.ref: s for s in starts if s.ref not in skip}
    for n, d in enumerate(said):
        for ref in d.prefer_refs:
            about = {*d.applies_to, ref}
            if (ref in by_ref and ref in _pending(_combine([d]), opened_at) and direction_for(agenda, {ref}).allows(by_ref[ref].domain)
                    and not any(ref in later.avoid_refs and about & set(later.applies_to) for later in said[:n])):
                return by_ref[ref]
    return None


def allowed_starts(agenda: Optional[PrimeAgendaV1], starts: Sequence[Start], *, named_at: Mapping[str, Optional[datetime]]) -> list[Start]:
    """The starts that may be drawn: not one that an answer about looks from that same start avoids, or whose domain it leaves out."""
    if agenda is None:
        return list(starts)
    told = {name for d in agenda.directions for name in d.applies_to}
    out = []
    for s in starts:
        if s.ref in told:
            d = direction_for(agenda, {s.ref})
            if s.ref in _avoided(d, named_at) or not d.allows(s.domain):
                continue
        out.append(s)
    return out


def set_aside_findings(agenda: Optional[PrimeAgendaV1]) -> frozenset[str]:
    """Findings Prime or Juniper set aside: they no longer count as a use of what they opened. The agenda forgets old answers, so the
    caller stores what it has once seen here."""
    return frozenset(f for d in (agenda.directions if agenda else ()) if d.action == "set_aside" for f in d.finding_ids)


__all__ = ["AgendaRead", "Direction", "allowed_options", "allowed_starts", "direction_for", "look_names", "next_step", "next_tied", "preferred_start",
           "read_agenda", "set_aside_findings"]
