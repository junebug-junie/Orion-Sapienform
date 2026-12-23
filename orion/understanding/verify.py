"""The citation verifier: which candidate claims become part of Orion's standing picture. Pure.

The model proposes; this decides, from stored rows only. ``verify`` never raises on what a model wrote: a bad claim is
refused and counted under one ``UnderstandingRefusalReason``.

* A citation that was never a stored event, or is of a kind outside ALLOWED_KINDS, refuses the whole claim. A stored one
  that has expired or cannot be read is only left out; the claim is refused when none is left.
* One claim per set of links (events, concern, thread). A second claim on the same links is the first in other words, and
  is refused as ``duplicate_claim``.
* A refused claim changes nothing: every claim it was to replace stands as it was, while its own evidence does.
* A new claim may replace several. It carries the first, and the others are dropped as "superseded".
* A drop needs one of the model's own reasons. Without one it is refused and counted, and the claim stands.
* A previous claim carried as it stood is admitted before anything else, so no other claim can take its place.
* In a new version, a previous claim that is not carried is always listed as dropped, with a reason.
* A picture whose only change is wording is ``nothing_changed``. A run with no claim left is ``no_valid_claims``. Such a
  miss still drops the previous claims code can stand behind dropping: evidence gone, the claim itself no longer passes,
  or the model dropped it by name with a reason. It never drops one only because the model left it out.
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
NOT_RETURNED = "not_returned"  # the drop reason of a claim the model left out
NOT_A_HANDLE = "not_a_handle:"  # prompt.py puts it before a citation that is no handle; no stored event has such an id
MERGED = "merged into another claim"

_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class CandidateClaim:
    """One claim as the model proposed it, with the prompt's short handles already mapped back to stored ids."""

    text: str
    event_ids: tuple[str, ...] = ()
    concern_id: Optional[str] = None
    open_thread_ref: Optional[str] = None
    carried_from_claim_id: Optional[str] = None
    also_replaces: tuple[str, ...] = ()  # the other earlier claims it takes the place of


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
    # The part of refused_claims_by_reason that hit a previous claim as it stood, not something the model wrote.
    refused_carried_by_reason: dict[str, int] = field(default_factory=dict)
    refused_drops_by_reason: dict[str, int] = field(default_factory=dict)
    refused_citations_by_kind: dict[str, int] = field(default_factory=dict)
    concern_restatements: int = 0  # new claims that only restate one event and pass because they name a concern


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


def _standing(event_id: str, *, events: Mapping[str, Mapping[str, Any]], bodies: Mapping[str, Mapping[str, Any]],
              as_of: datetime, once_cited: Collection[str]) -> tuple[Optional[str], Optional[str]]:
    """(what is wrong with this citation or None, its evidence text as it reads now)."""
    event = events.get(event_id)
    if event is None and event_id.startswith(NOT_A_HANDLE):
        return "bad_handle", None
    if event is None:
        return ("evidence_expired" if event_id in once_cited else "unresolved_ref"), None
    if str(event["source_kind"]) not in ALLOWED_KINDS:
        # A kind that left the allowlist after the picture cited it is a lost citation, not an invention.
        return ("unreadable_evidence" if event_id in once_cited else "disallowed_kind"), None
    if as_of - event["occurred_at"] > EVIDENCE_MAX_AGE:
        return "evidence_expired", None
    evidence = evidence_text(event, bodies.get(event_id))
    return (None, evidence.text) if evidence.readable else ("unreadable_evidence", None)


def standing_text(previous: Sequence[UnderstandingClaimV1], *, events: Mapping[str, Mapping[str, Any]],
                  bodies: Mapping[str, Mapping[str, Any]], as_of: datetime) -> dict[str, str]:
    """event_id -> today's words of each event the previous claims cite that can still be cited.

    For the prompt (prompt.build_prompt). The label stored with a citation is what the event said then: a memory
    invalidated since would keep being shown. ``events`` and ``bodies`` as for ``verify``."""
    cited = {cite.event_id for c in previous for cite in c.citations}
    out: dict[str, str] = {}
    for event_id in cited:
        problem, words = _standing(event_id, events=events, bodies=bodies, as_of=as_of, once_cited=cited)
        if problem is None and words:
            out[event_id] = words
    return out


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
    candidates = list(candidates)
    replaced = {i for c in candidates for i in (c.carried_from_claim_id, *c.also_replaces)}
    said: dict[str, ModelDrop] = {}
    refused_drops: Counter[str] = Counter()
    for drop in model_drops:
        if drop.claim_id not in before:
            continue
        if drop.reason in MODEL_DROP_REASONS:
            said[drop.claim_id] = drop
            continue
        refused_drops["bad_reason" if drop.reason else "no_reason"] += 1
        if drop.claim_id not in replaced:
            candidates.append(as_candidate(before[drop.claim_id]))
            replaced.add(drop.claim_id)
    once_cited = {cite.event_id for c in previous for cite in c.citations}
    refused: Counter[str] = Counter()
    refused_carried: Counter[str] = Counter()
    bad_cites: Counter[str] = Counter()
    rewrites: dict[str, str] = {}  # previous claim -> why the claim written to replace it was refused
    failed: dict[str, str] = {}  # previous claim -> why it no longer passes as it stood
    merged: set[str] = set()  # previous claims that a stored claim took the place of
    concern_restatements = 0
    kept: list[UnderstandingClaimV1] = []
    carried: set[str] = set()

    def standing(event_id: str) -> tuple[Optional[str], Optional[str]]:
        return _standing(event_id, events=events, bodies=bodies, as_of=as_of, once_cited=once_cited)

    def check(cand: CandidateClaim, parent: Optional[UnderstandingClaimV1]) -> UnderstandingClaimV1 | str:
        text = " ".join(str(cand.text or "").split())
        if len(text) < CLAIM_TEXT_MIN:
            return "empty_claim"
        if len(text) > CLAIM_TEXT_MAX:
            return "too_long"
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
        for fatal in ("bad_handle", "unresolved_ref", "disallowed_kind"):
            if fatal in problems:
                return fatal
        if not cites:
            return ("unreadable_evidence" if "unreadable_evidence" in problems
                    else "evidence_expired" if problems else "unresolved_ref")
        concern = cand.concern_id or None
        released = parent.released_concern_id if parent is not None and concern is None else None
        if concern is not None and concern not in concern_ids:
            # Prime let go of the concern since: the claim stands without the link. A concern nobody held is invented.
            if parent is None or parent.concern_id != concern:
                return "unknown_concern"
            concern, released = None, concern
        if len(cites) == 1 and concern is None and restates(text, texts[0]):
            return "restatement_only"
        return UnderstandingClaimV1(
            claim_id=claim_id_for(version_id, len(kept)), claim_text=text, citations=cites, concern_id=concern,
            open_thread_ref=cand.open_thread_ref or None, carried_from_claim_id=parent.claim_id if parent else None,
            released_concern_id=released)

    def admit(cand: CandidateClaim, parent: Optional[UnderstandingClaimV1]) -> Optional[str]:
        """Puts the claim in the picture, or says why not."""
        nonlocal concern_restatements
        got = check(cand, parent)
        if isinstance(got, str):
            return got
        if any(_links(k) == _links(got) for k in kept):
            return "duplicate_claim"
        if got.carried_from_claim_id is None:
            # The model often forgets to say it carried a claim. The same evidence and links means it did.
            same = [c for c in previous if c.claim_id not in carried and c.claim_id not in replaced
                    and _links(c) == _links(got)]
            if len(same) == 1:
                got = got.model_copy(update={"carried_from_claim_id": same[0].claim_id,
                                              "released_concern_id": same[0].released_concern_id})
        if got.carried_from_claim_id is not None:
            carried.add(got.carried_from_claim_id)
        if (got.concern_id is not None and len(got.citations) == 1 and (parent is None or cand != as_candidate(parent))
                and restates(got.claim_text, standing(got.citations[0].event_id)[1] or "")):
            concern_restatements += 1
        kept.append(got)
        return None

    def stands(cand: CandidateClaim) -> bool:
        """A previous claim carried as it stood, whose links cannot change in this run."""
        parent = before.get(cand.carried_from_claim_id or "")
        return (parent is not None and cand == as_candidate(parent)
                and (parent.concern_id is None or parent.concern_id in concern_ids))

    # Those go first. Otherwise a claim that loses its concern, or a rewrite, could land on the links of an untouched
    # claim that comes after it and push it out as a duplicate.
    for cand in sorted(candidates, key=lambda c: not stands(c)):
        olds = [before[i] for i in (cand.carried_from_claim_id, *cand.also_replaces) if i in before]
        # Two claims cannot both be the same earlier one.
        parent = next((old for old in olds if old.claim_id not in carried), None)
        why = admit(cand, parent)
        if why is None:
            merged.update(old.claim_id for old in olds)
            continue
        refused[why] += 1
        if parent is not None and cand == as_candidate(parent):
            refused_carried[why] += 1
            failed.setdefault(parent.claim_id, why)
        else:
            for old in olds:
                rewrites.setdefault(old.claim_id, why)
    for claim_id in rewrites:
        if claim_id in carried or claim_id in failed or claim_id in merged:
            continue
        why = admit(as_candidate(before[claim_id]), before[claim_id])
        if why is not None:
            refused[why] += 1
            refused_carried[why] += 1
            failed[claim_id] = why

    counts = dict(refused_claims_by_reason=dict(refused), refused_carried_by_reason=dict(refused_carried),
                  refused_drops_by_reason=dict(refused_drops), refused_citations_by_kind=dict(bad_cites),
                  concern_restatements=concern_restatements)

    def gone(old: UnderstandingClaimV1) -> tuple[UnderstandingDroppedClaimV1, bool]:
        """(why a previous claim leaves the picture, whether code stands behind that when no new version is stored)."""
        problems = {standing(c.event_id)[0] for c in old.citations}
        lost = problems - {None}
        drop = said.get(old.claim_id)
        detail: Optional[str] = None
        proven = True
        if None not in problems:
            reason = "evidence_expired" if lost == {"evidence_expired"} else "evidence_unreadable"
        elif drop is not None:
            reason, detail = drop.reason, " ".join(str(drop.detail or "").split())[:200] or None
        elif old.claim_id in merged:
            reason, detail = "superseded", MERGED
        elif old.claim_id in failed:
            reason = "superseded" if not lost else "evidence_expired" if lost == {"evidence_expired"} else "evidence_unreadable"
            detail = f"what is left of it did not pass: {failed[old.claim_id]}"
        else:
            reason, proven = NOT_RETURNED, False
        return UnderstandingDroppedClaimV1(claim_id=old.claim_id, reason=reason, detail=detail), proven

    if not kept:
        proven_gone = tuple(drop for drop, proven in map(gone, previous) if proven)
        return Verified("no_valid_claims", dropped=proven_gone, **counts)
    if previous and len(kept) == len(previous) == len(carried) and all(
            _links(c) == _links(before[c.carried_from_claim_id]) for c in kept):
        return Verified("nothing_changed", **counts)
    return Verified("version", tuple(kept), tuple(gone(old)[0] for old in previous if old.claim_id not in carried), **counts)
