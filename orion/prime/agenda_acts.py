"""The larger moves on the agenda as ledger acts (issue #5158, task D6; issue #5159, step 7b): commission_look, steer, investigate and
request_review.

All are verb ``look``: they choose where an explorer looks. They are not ``regulate`` or ``ask``, because the sentinels count every open
``prime`` act of those verbs as something that may have caused a change (services/orion-prediction/app/scouts/reads.py), and a steer names
nothing that could. No share is held back at random: unlike a question or a signal, there is no arm to compare with.

What an act is graded on is read from the agenda, so a restart closes the same acts and nothing extra is saved. An act with no evidence by its
horizon is closed by the ledger itself as a real 0.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Collection, Optional

from orion.grammar.acts import build_act
from orion.grammar.output_used_families import act_signal_for
from orion.prime.agenda import ITEM_TTL, NEVER_STARTED, STEERS, WORK_OPEN
from orion.schemas.agenda import CHAIN_REF, REQUEST_REF, AgendaDirectionV1, AgendaWorkV1, CommissionedLookV1, PrimeAgendaV1
from orion.schemas.grammar import ActV1

ACTOR = "prime"
COMMISSION_COMPONENT = "prime.commission_look"
STEER_COMPONENT = "prime.steer"
WORK_COMPONENT = "prime.commission_work"
WORK_HORIZON = timedelta(hours=30)     # a run ends itself 24 h after it was asked for
SETTLE_AFTER = timedelta(minutes=10)   # a look's last finding can be served a moment after its end
COMMISSION_BASIS = ("artifact_produced = the look ended done and a finding that carries its request_id joined the agenda; 0 when it was refused, "
                    "expired or found nothing. horizon = the agenda's item life (AGENDA_ITEM_TTL_HOURS)")
WORK_BASIS = ("artifact_produced = the work came back with an answer, whatever it says; 0 when it was refused or failed. horizon = the run's own end "
              "(24 h) and room to hear of it")
STEER_BASIS = {
    "stop": "artifact_produced = all the work it named was over after the stop (the chain closed, the look ended); horizon = the agenda's item life",
    "other": "artifact_produced = a finding joined the steered thread, or came back for the steered look, after the steer; horizon = the agenda's "
             "item life",
}


def commission_act(request_id: str, *, thought_act_id: Optional[str], concern_id: Optional[str], ttl: timedelta = ITEM_TTL) -> ActV1:
    return build_act(actor=ACTOR, verb="look", key=request_id,
                     **act_signal_for("look", ACTOR, horizon_sec=ttl.total_seconds(), basis=COMMISSION_BASIS),
                     object_ref=REQUEST_REF + request_id, parent_act_id=thought_act_id,
                     goal_ref=f"prime_concern:{concern_id}" if concern_id else None)


def steer_act(thought_id: str, action: str, target: str, *, thought_act_id: Optional[str], ttl: timedelta = ITEM_TTL) -> ActV1:
    """One steer a thought, so the thought names it."""
    return build_act(actor=ACTOR, verb="look", key=f"steer:{thought_id}",
                     **act_signal_for("look", ACTOR, horizon_sec=ttl.total_seconds(), basis=STEER_BASIS.get(action, STEER_BASIS["other"])),
                     object_ref=f"steer:{action}:{target}", parent_act_id=thought_act_id)


def work_act(work: AgendaWorkV1, *, thought_act_id: Optional[str]) -> ActV1:
    return build_act(actor=ACTOR, verb="look", key=work.request_id,
                     **act_signal_for("look", ACTOR, horizon_sec=WORK_HORIZON.total_seconds(), basis=WORK_BASIS),
                     object_ref=REQUEST_REF + work.request_id, parent_act_id=thought_act_id)


def work_outcome(work: AgendaWorkV1) -> Optional[tuple[bool, str]]:
    """(produced, note), or None while it is under way."""
    what = "the investigation" if work.ask == "investigate" else "the review"
    if work.state in WORK_OPEN:
        return None
    if work.state == "done":
        return True, f"{what} says {str(work.outcome).replace('_', ' ')}: {work.words}"
    return False, f"{what} was refused: {work.reason}" if work.state == "refused" else f"{what} failed: {work.reason}"


def work_ran(note: str) -> Optional[bool]:
    """From the close note ``work_outcome`` wrote: whether orion-durable-runs ever had this work. None: the note does not say (the ledger closed the act)."""
    end = next((note[len(what):] for what in ("the investigation ", "the review ") if note.startswith(what)), "")
    if end.startswith("was refused:") or end == f"failed: {NEVER_STARTED}":
        return False
    return True if end.startswith(("says ", "failed: ")) else None


def look_outcome(agenda: PrimeAgendaV1, look: CommissionedLookV1, now: datetime) -> Optional[tuple[bool, str]]:
    """(produced, note), or None while it can still change."""
    if look.state in ("asked", "admitted"):
        return None
    found = [i for i in agenda.items if i.kind == "finding" and i.request_id == look.request_id]
    if look.state == "done" and found:
        return True, f"the look from {look.start_ref} found {len(found)}: {found[0].label}"
    if look.state == "done" and look.ended_at and now - look.ended_at < SETTLE_AFTER:
        return None
    return False, f"the look from {look.start_ref} " + ("found nothing" if look.state == "done" else f"was {look.state}: {look.reason or 'no reason given'}")


def steers(agenda: PrimeAgendaV1, now: datetime, ttl: timedelta = ITEM_TTL) -> list[AgendaDirectionV1]:
    """Prime's own steers whose act may still be open."""
    return [d for d in agenda.directions if d.by == "prime" and d.action in STEERS and d.thought_id and now - d.at < ttl]


def steer_outcome(agenda: PrimeAgendaV1, d: AgendaDirectionV1, closed_chains: Collection[str]) -> Optional[tuple[bool, str]]:
    """Closes only as a success. What has not come by the horizon is a 0 the ledger gives."""
    requests = {r[len(REQUEST_REF):] for r in d.applies_to if r.startswith(REQUEST_REF)}
    if d.action == "stop":
        chains = {r[len(CHAIN_REF):] for r in d.applies_to if r.startswith(CHAIN_REF)}
        over = {k.request_id for k in agenda.looks if k.state not in ("asked", "admitted")}
        if (chains or requests) and chains <= set(closed_chains) and requests <= over:
            return True, f"the work it named is over ({len(chains)} chain(s), {len(requests)} look(s))"
        return None
    new = [i for i in agenda.items if i.kind == "finding" and i.opened_at > d.at
           and (i.request_id in requests or (d.thread_id is not None and i.thread_id == d.thread_id))]
    return (True, f"after the {d.action}: {new[0].label}") if new else None


__all__ = ["COMMISSION_COMPONENT", "SETTLE_AFTER", "STEER_COMPONENT", "WORK_COMPONENT", "commission_act", "look_outcome", "steer_act", "steer_outcome", "steers",
           "work_act", "work_outcome", "work_ran"]
