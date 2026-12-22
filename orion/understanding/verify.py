"""The citation verifier: which candidate claims become part of Orion's standing picture. Pure.

The model proposes; this decides, from stored rows only. ``verify`` never raises on what a model wrote: a bad claim is
refused and counted under one ``UnderstandingRefusalReason``.

* A citation that was never a stored event, or is of a kind outside ALLOWED_KINDS, refuses the whole claim. A stored one
  that has expired or cannot be read is only left out; the claim is refused when none is left.
* A previous claim that is not carried is always listed as dropped, with a reason.
* A picture whose only change is wording is ``nothing_changed``. A run with no claim left is ``no_valid_claims``.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Collection, Literal, Mapping, Optional, Sequence

from orion.schemas.understanding import (
    CITATION_LABEL_MAX, CLAIM_TEXT_MAX, CLAIM_TEXT_MIN, UnderstandingCitationV1, UnderstandingClaimV1,
    UnderstandingDroppedClaimV1,
)
from orion.understanding.evidence import ALLOWED_KINDS, evidence_text

EVIDENCE_MAX_AGE = timedelta(days=180)
RESTATEMENT_MIN = 0.85
UNKNOWN_KIND = "unknown"  # refused_citations_by_kind key for an id that is no stored event
MODEL_DROP_REASONS = frozenset({"superseded", "contradicted", "resolved"})  # the evidence_* reasons are code's to give

_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class CandidateClaim:
    """One claim as the model proposed it, with the prompt's short handles already mapped back to stored ids."""

    text: str
    event_ids: tuple[str, ...] = ()
    concern_id: Optional[str] = None
    open_thread_ref: Optional[str] = None
    carried_from_claim_id: Optional[str] = None


@dataclass(frozen=True)
class ModelDrop:
    claim_id: str
    reason: str
    detail: Optional[str] = None


@dataclass(frozen=True)
class Verified:
    outcome: Literal["version", "nothing_changed", "no_valid_claims"]
    claims: tuple[UnderstandingClaimV1, ...] = ()
    dropped: tuple[UnderstandingDroppedClaimV1, ...] = ()
    refused_claims_by_reason: dict[str, int] = field(default_factory=dict)
    refused_citations_by_kind: dict[str, int] = field(default_factory=dict)


def as_candidate(claim: UnderstandingClaimV1) -> CandidateClaim:
    """A stored claim carried unchanged: what "nothing changed" means for each previous claim."""
    return CandidateClaim(claim.claim_text, tuple(c.event_id for c in claim.citations), claim.concern_id,
                          claim.open_thread_ref, claim.claim_id)


def claim_id_for(version_id: str, index: int) -> str:
    """Stable for one version, so a step that runs twice after a restart writes the same ids."""
    return "uc_" + hashlib.sha256(f"{version_id}|{index}".encode()).hexdigest()[:24]


def restates(claim_text: str, evidence: str) -> bool:
    """Whether the claim's words are (almost) all in one event's text. Jaccard can never exceed this containment, so
    the design's "containment / Jaccard" needs only the one test."""
    words = set(_WORD.findall(claim_text.lower()))
    return bool(words) and len(words & set(_WORD.findall(evidence.lower()))) / len(words) >= RESTATEMENT_MIN


def _links(claim: UnderstandingClaimV1) -> tuple[frozenset[str], Optional[str], Optional[str]]:
    return frozenset(c.event_id for c in claim.citations), claim.concern_id, claim.open_thread_ref


def verify(
    candidates: Optional[Sequence[CandidateClaim]],
    *,
    version_id: str,
    events: Mapping[str, Mapping[str, Any]],
    bodies: Mapping[str, Mapping[str, Any]],
    concern_ids: Collection[str],
    previous: Sequence[UnderstandingClaimV1] = (),
    model_drops: Sequence[ModelDrop] = (),
    as_of: datetime,
) -> Verified:
    """``candidates`` None: the model said nothing changed. The previous claims are then checked again, so one whose
    evidence is gone still leaves the picture.

    ``events``: the rows that exist now for every id cited by a candidate or a previous claim, by event_id. The caller
    reads them again by id; the list the model was shown is not proof. ``bodies``: event_id -> body row (evidence.py)."""
    if candidates is None:
        candidates = [as_candidate(c) for c in previous]
        if not candidates:
            return Verified("nothing_changed")
    before = {c.claim_id: c for c in previous}
    once_cited = {cite.event_id for c in previous for cite in c.citations}
    refused: Counter[str] = Counter()
    bad_cites: Counter[str] = Counter()
    refused_carry: dict[str, str] = {}
    kept: list[UnderstandingClaimV1] = []
    carried: set[str] = set()

    def standing(event_id: str) -> tuple[Optional[str], Optional[str]]:
        """(what is wrong with this citation or None, its evidence text)."""
        event = events.get(event_id)
        if event is None:
            return ("evidence_expired" if event_id in once_cited else "unresolved_ref"), None
        if str(event["source_kind"]) not in ALLOWED_KINDS:
            return "disallowed_kind", None
        if as_of - event["occurred_at"] > EVIDENCE_MAX_AGE:
            return "evidence_expired", None
        evidence = evidence_text(event, bodies.get(event_id))
        return (None, evidence.text) if evidence.readable else ("unreadable_evidence", None)

    def check(cand: CandidateClaim, parent: Optional[UnderstandingClaimV1]) -> UnderstandingClaimV1 | str:
        text = " ".join(str(cand.text or "").split())
        # The contract has no reason of its own for a claim that is too long; both ends count as empty_claim.
        if not CLAIM_TEXT_MIN <= len(text) <= CLAIM_TEXT_MAX:
            return "empty_claim"
        cites: list[UnderstandingCitationV1] = []
        texts: list[str] = []
        problems: list[str] = []
        for event_id in dict.fromkeys(cand.event_ids):
            problem, words = standing(event_id)
            if problem is None:
                event = events[event_id]
                texts.append(words)
                cites.append(UnderstandingCitationV1(event_id=event_id, source_kind=str(event["source_kind"]),
                                                     occurred_at=event["occurred_at"], label=words[:CITATION_LABEL_MAX]))
                continue
            problems.append(problem)
            bad_cites[str(events[event_id]["source_kind"]) if event_id in events else UNKNOWN_KIND] += 1
        for fatal in ("unresolved_ref", "disallowed_kind"):
            if fatal in problems:
                return fatal
        if not cites:
            return ("unreadable_evidence" if "unreadable_evidence" in problems
                    else "evidence_expired" if problems else "unresolved_ref")
        concern = cand.concern_id or None
        if concern is not None and concern not in concern_ids:
            # Prime let go of the concern since: the claim stands without the link. A concern nobody held is invented.
            if parent is None or parent.concern_id != concern:
                return "unknown_concern"
            concern = None
        if len(cites) == 1 and concern is None and restates(text, texts[0]):
            return "restatement_only"
        return UnderstandingClaimV1(
            claim_id=claim_id_for(version_id, len(kept)), claim_text=text, citations=cites, concern_id=concern,
            open_thread_ref=cand.open_thread_ref or None, carried_from_claim_id=parent.claim_id if parent else None)

    declared = {c.carried_from_claim_id for c in candidates}
    for cand in candidates:
        parent = before.get(cand.carried_from_claim_id or "")
        if parent is not None and parent.claim_id in carried:
            parent = None  # two claims cannot both be the same earlier one
        got = check(cand, parent)
        if isinstance(got, str):
            refused[got] += 1
            if parent is not None:
                refused_carry.setdefault(parent.claim_id, got)
            continue
        if got.carried_from_claim_id is None:
            # The model often forgets to say it carried a claim. The same evidence and links means it did.
            same = [c for c in previous if c.claim_id not in carried and c.claim_id not in declared
                    and _links(c) == _links(got)]
            if len(same) == 1:
                got = got.model_copy(update={"carried_from_claim_id": same[0].claim_id})
        if got.carried_from_claim_id is not None:
            carried.add(got.carried_from_claim_id)
        kept.append(got)

    counts = dict(refused_claims_by_reason=dict(refused), refused_citations_by_kind=dict(bad_cites))
    if not kept:
        return Verified("no_valid_claims", **counts)
    if previous and len(kept) == len(previous) == len(carried) and all(
            _links(c) == _links(before[c.carried_from_claim_id]) for c in kept):
        return Verified("nothing_changed", **counts)

    said = {d.claim_id: d for d in model_drops}
    dropped: list[UnderstandingDroppedClaimV1] = []
    for old in previous:
        if old.claim_id in carried:
            continue
        problems = {standing(c.event_id)[0] for c in old.citations}
        drop = said.get(old.claim_id)
        detail: Optional[str]
        if problems == {"evidence_expired"}:
            reason, detail = "evidence_expired", None
        elif None not in problems:
            reason, detail = "evidence_unreadable", None
        elif old.claim_id in refused_carry:
            reason, detail = "superseded", f"its new version was refused: {refused_carry[old.claim_id]}"
        elif drop is not None and drop.reason in MODEL_DROP_REASONS:
            reason, detail = drop.reason, (" ".join(str(drop.detail or "").split())[:200] or None)
        else:
            reason, detail = "superseded", "the model did not return it"
        dropped.append(UnderstandingDroppedClaimV1(claim_id=old.claim_id, reason=reason, detail=detail))
    return Verified("version", tuple(kept), tuple(dropped), **counts)
