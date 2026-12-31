"""The citation verifier: which candidate claims become part of Orion's standing picture. Pure.

The model proposes; this decides, from stored rows only. ``verify`` never raises on what a model wrote: a bad claim is
refused and counted under one ``UnderstandingRefusalReason``.

* A citation that was never a stored event, or is of a kind outside ALLOWED_KINDS, refuses the whole claim. A stored one
  that has expired or cannot be read is only left out; the claim is refused when none is left.
* One claim per set of links (events, concern, thread). A second claim on the same links is the first in other words, and
  is refused as ``duplicate_claim``.
* A refused claim changes nothing: every claim it was to replace stands as it was, while its own evidence does. Only
  a rewrite can take its place: of two on the same links the first is stored (one in the earlier claim's own words before
  any other), and an earlier claim that waited there
  for its own rewrite is then "superseded".
* A claim dropped as contradicted or resolved does not come back when its rewrite is refused: the model said that it no
  longer holds, whatever became of the new claim.
* A new claim may replace several. It carries the first, and the others are dropped as "superseded".
* A concern that was let go stays on the claim, and on a claim that replaces it, as ``released_concern_id``. Of several,
  the first one named wins.
* A drop needs one of the model's own reasons. Without one it is refused and counted, and the claim stands.
* When the model was shown Orion's own words (``self_texts``), a drop also needs an event that shows it: a stored one that the claim did
  not rest on already (also when it stands on the claim that takes its place), or the guess that went wrong. Without one it is refused as ``no_event``, and the claim stands. Code sees that
  there is such an event, not that it proves the drop.
* A previous claim carried as it stood, with all its evidence and its concern, is admitted before anything else, so no
  other claim can take its place. One that lost some of them comes after the rewrites.
* A claim that replaces another must be linked to it: a shared event, the result of one of its guesses, or an event of the same
  kind about the same subject. Without a link it is refused as ``unlinked_replacement`` and the earlier claim stands.
* Then code tidies the picture, whatever the model said: a claim that expects nothing and has had no new evidence for 72 h is
  "finished", one whose time was up twice is "time_up", one whose guesses lost their record is "record_lost", and over
  MAX_CLAIMS the ones that expect nothing leave first, then the oldest by newest evidence ("over_limit").
* In a new version, a previous claim that is not carried is always listed as dropped, with a reason.
* A picture whose only change is wording, with no claim dropped as contradicted or resolved, is ``nothing_changed``.
  So is a changed look ahead (expects, expect_by, ends_when) on a claim that already had one and whose time is not up.
  A run with no claim left is ``no_valid_claims``. Such a miss still drops the previous claims code can stand behind
  dropping: evidence gone, the claim itself no longer passes, or the model dropped it by name with a reason. It never drops one only because the model left it out.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any, Collection, Iterable, Literal, Mapping, Optional, Sequence

from orion.schemas.understanding import (
    CITATION_LABEL_MAX, CLAIM_TEXT_MAX, CLAIM_TEXT_MIN, MAX_CLAIMS, UnderstandingCitationV1, UnderstandingClaimV1,
    UnderstandingDroppedClaimV1,
)
from orion.understanding.evidence import ALLOWED_KINDS, event_payload, evidence_text, said_first
from orion.understanding.self_context import borrowed, unsaid_names

EVIDENCE_MAX_AGE = timedelta(days=180)
FINISHED_AFTER = timedelta(hours=72)
RESTATEMENT_MIN = 0.85
UNKNOWN_KIND = "unknown"  # refused_citations_by_kind key for an id that is no stored event
# The other reasons are code's to give. "superseded" was the model's too: it then dropped claims that still held because newer
# events were about something else (22 of 33 drops, 2026-12-23). A claim that replaces another says so in ``replaces``.
MODEL_DROP_REASONS = frozenset({"contradicted", "resolved"})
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
    expects: Optional[str] = None
    expect_by: Optional[datetime] = None
    ends_when: Optional[str] = None


@dataclass(frozen=True)
class ModelDrop:
    claim_id: str
    reason: str
    detail: Optional[str] = None
    event_ids: tuple[str, ...] = ()  # what shows it
    answered: bool = False  # it is Orion's answer to a guess that went wrong, so that result shows it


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
    became: dict[str, str] = field(default_factory=dict)  # earlier claim id -> the stored claim it is now, for "version" only


def as_candidate(claim: UnderstandingClaimV1) -> CandidateClaim:
    """A stored claim carried unchanged: what "nothing changed" means for each previous claim."""
    return CandidateClaim(claim.claim_text, tuple(c.event_id for c in claim.citations), claim.concern_id,
                          claim.open_thread_ref, claim.claim_id, (), claim.expects, claim.expect_by, claim.ends_when)


def claim_id_for(version_id: str, index: int) -> str:
    """Stable for one version, so a step that runs twice after a restart writes the same ids."""
    return "uc_" + hashlib.sha256(f"{version_id}|{index}".encode()).hexdigest()[:24]


def restates(claim_text: str, evidence: str) -> bool:
    """Whether the claim's words are (almost) all in one event's text. Jaccard can never exceed this containment, so
    the design's "containment / Jaccard" needs only the one test."""
    words = set(_WORD.findall(claim_text.lower()))
    return bool(words) and len(words & set(_WORD.findall(evidence.lower()))) / len(words) >= RESTATEMENT_MIN


def _released(claim: UnderstandingClaimV1, concern_ids: Collection[str]) -> Optional[str]:
    """The concern an earlier claim was about and that Prime no longer holds: let go since the last run, or before it."""
    if claim.concern_id is None:
        return claim.released_concern_id
    return None if claim.concern_id in concern_ids else claim.concern_id


def _links(claim: UnderstandingClaimV1) -> tuple[frozenset[str], Optional[str], Optional[str]]:
    return frozenset(c.event_id for c in claim.citations), claim.concern_id, claim.open_thread_ref


def _subject(event: Mapping[str, Any]) -> Optional[tuple[str, str]]:
    """(kind, what the event is about), or None when it does not say. A chat turn's subject_ref is who spoke, not what was said,
    so two turns of Juniper's are not about the same thing."""
    kind = str(event["source_kind"])
    about = event_payload(event).get("series_id") or (event.get("subject_ref") if kind != "chat_turn" else None)
    return (kind, str(about)) if about else None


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
    time_up: Collection[str] = (),
    results_of: Optional[Mapping[str, Collection[str]]] = None,
    lost_texts: Collection[str] = (),
    self_texts: Collection[str] = (),
    concern_texts: Optional[Mapping[str, str]] = None,
) -> Verified:
    """``candidates`` None: the model said nothing changed. The previous claims are then checked again, so one whose
    evidence is gone still leaves the picture.

    ``events``: the rows that exist now for every id cited by a candidate or a previous claim, by event_id. The caller
    reads them again by id; the list the model was shown is not proof. ``bodies``: event_id -> body row (evidence.py).

    ``time_up``: previous claims whose passed expect_by the model was already shown once before; they leave unless it now
    changed, dropped or gave them a new time. ``results_of``: previous claim -> the ids of its guesses that the model was
    asked about. A new wording of such a claim is an answer, so it is never "nothing changed". ``lost_texts``: the exact
    words of claims whose record is lost. ``self_texts``: Orion's words about themself that the model was shown; a new claim
    may not copy them (self_context.borrowed) or take a name from them (unsaid_names), and a drop needs an event.
    ``concern_texts``: concern id -> its words, which a claim about that concern may name too."""
    results_of = results_of or {}
    if candidates is None:
        candidates = [as_candidate(c) for c in previous]
        if not candidates:
            return Verified("nothing_changed")
    before = {c.claim_id: c for c in previous}
    candidates = list(candidates)
    replaced = {i for c in candidates for i in (c.carried_from_claim_id, *c.also_replaces)}
    said: dict[str, ModelDrop] = {}
    refused_drops: Counter[str] = Counter()
    once_cited = {cite.event_id for c in previous for cite in c.citations}
    for drop in model_drops:
        if drop.claim_id not in before:
            continue
        known = {c.event_id for c in before[drop.claim_id].citations}
        # The model often puts the event on the claim that takes the place of this one.
        named = (*drop.event_ids, *(i for c in candidates if drop.claim_id in (c.carried_from_claim_id, *c.also_replaces) for i in c.event_ids))
        shows = tuple(i for i in dict.fromkeys(named) if i not in known and _standing(
            i, events=events, bodies=bodies, as_of=as_of, once_cited=once_cited)[0] is None)
        if drop.reason in MODEL_DROP_REASONS and (shows or drop.answered or not self_texts):
            said[drop.claim_id] = replace(drop, event_ids=shows)
            continue
        refused_drops["no_event" if drop.reason in MODEL_DROP_REASONS else "bad_reason" if drop.reason else "no_reason"] += 1
        if drop.claim_id not in replaced:
            candidates.append(as_candidate(before[drop.claim_id]))
            replaced.add(drop.claim_id)
    refused: Counter[str] = Counter()
    refused_carried: Counter[str] = Counter()
    bad_cites: Counter[str] = Counter()
    ended = set(said)
    failed: dict[str, str] = {}  # previous claim -> why it no longer passes as it stood
    merged: set[str] = set()  # previous claims that a stored claim took the place of
    concern_restatements = 0
    kept: list[UnderstandingClaimV1] = []
    carried: set[str] = set()
    into: dict[str, set[str]] = {}  # a kept claim's id -> the previous claims it now stands for

    def standing(event_id: str) -> tuple[Optional[str], Optional[str]]:
        return _standing(event_id, events=events, bodies=bodies, as_of=as_of, once_cited=once_cited)

    def replaces(cand: CandidateClaim) -> list[UnderstandingClaimV1]:
        return [before[i] for i in dict.fromkeys((cand.carried_from_claim_id, *cand.also_replaces)) if i in before]

    def check(cand: CandidateClaim) -> UnderstandingClaimV1 | str:
        """The claim as it would be stored, or why not. Looks at nothing else in the picture; admit() sets its ids."""
        olds = replaces(cand)
        text = " ".join(str(cand.text or "").split())
        if len(text) < CLAIM_TEXT_MIN:
            return "empty_claim"
        if len(text) > CLAIM_TEXT_MAX:
            return "too_long"
        if text in lost_texts and not (olds and olds[0].claim_text == text):
            return "record_lost"  # before it can take the place of a good claim, on the same events or by name
        cites: list[UnderstandingCitationV1] = []
        texts: list[str] = []
        firsts: list[str] = []
        problems: list[str] = []
        for event_id in dict.fromkeys(cand.event_ids):
            problem, words = standing(event_id)
            if problem is None:
                event = events[event_id]
                texts.append(words)
                firsts.append(said_first(event, bodies.get(event_id), words))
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
        released = None
        if concern is None:
            released = next((gone_id for old in olds if (gone_id := _released(old, concern_ids))), None)
        elif concern not in concern_ids:
            # Prime let go of the concern since: the claim stands without the link. A concern nobody held is invented.
            if all(old.concern_id != concern for old in olds):
                return "unknown_concern"
            concern, released = None, concern
        if len(cites) == 1 and concern is None and restates(text, texts[0]):
            return "restatement_only"
        kept_words = {w for old in olds for w in (old.claim_text, old.expects, old.ends_when)}
        if self_texts and any(said and said not in kept_words and borrowed(said, self_texts, firsts)
                              for said in (text, cand.expects, cand.ends_when)):
            return "from_self"
        heard = [*texts, *filter(None, kept_words), (concern_texts or {}).get(cand.concern_id or "", "")]
        if self_texts and any(said and said not in kept_words and unsaid_names(said, self_texts, heard)
                              for said in (text, cand.expects, cand.ends_when)):
            return "unsaid_name"
        return UnderstandingClaimV1(
            claim_id=version_id, claim_text=text, citations=cites, concern_id=concern,
            expects=cand.expects, expect_by=cand.expect_by, ends_when=cand.ends_when,
            open_thread_ref=cand.open_thread_ref or None, released_concern_id=released)

    def links_now(old: UnderstandingClaimV1) -> tuple[frozenset[str], Optional[str], Optional[str]]:
        cites, concern, thread = _links(old)
        return cites, concern if concern in concern_ids else None, thread

    def admit(got: UnderstandingClaimV1, parent: Optional[UnderstandingClaimV1], *, written: bool) -> bool:
        """Puts a checked claim in the picture. False: a claim on the same links is there already."""
        nonlocal concern_restatements
        if any(_links(k) == _links(got) for k in kept):
            return False
        if parent is None:
            # The model often forgets to say it carried a claim. The same evidence and links means it did, unless it
            # also said that the earlier claim no longer holds.
            free = [c for c in previous if c.claim_id not in carried | replaced | ended]
            same = ([c for c in free if _links(c) == _links(got)] or [c for c in free if links_now(c) == _links(got)])
            if len(same) == 1:
                parent = same[0]
                got = got.model_copy(update={"released_concern_id": got.released_concern_id or _released(parent, concern_ids)})
        if parent is not None:
            carried.add(parent.claim_id)
        if (written and got.concern_id is not None and len(got.citations) == 1
                and restates(got.claim_text, standing(got.citations[0].event_id)[1] or "")):
            concern_restatements += 1
        kept.append(got.model_copy(update={"claim_id": claim_id_for(version_id, len(kept)),
                                           "carried_from_claim_id": parent.claim_id if parent else None}))
        into[kept[-1].claim_id] = {parent.claim_id} if parent else set()
        return True

    def linked(old: UnderstandingClaimV1, cand: CandidateClaim) -> bool:
        mine = {c.event_id for c in old.citations}
        new = [events[i] for i in cand.event_ids if i in events]
        return (bool(mine & set(cand.event_ids))
                or bool({_subject(events[i]) for i in mine if i in events} & {_subject(e) for e in new} - {None})
                or any(e["source_kind"] == "expectation_result" and e.get("source_ref") in results_of.get(old.claim_id, ()) for e in new))

    def untouched(old: UnderstandingClaimV1) -> bool:
        """It lost neither its concern nor any of its evidence, so its links are what they were."""
        return (old.concern_id is None or old.concern_id in concern_ids) and all(
            standing(c.event_id)[0] is None for c in old.citations)

    def carry(old: UnderstandingClaimV1) -> None:
        """An earlier claim as it stood."""
        got = check(as_candidate(old))
        why = got if isinstance(got, str) else None if admit(got, old, written=False) else "duplicate_claim"
        if why == "duplicate_claim" and untouched(old):
            merged.add(old.claim_id)  # a rewrite on its links took its place; its own evidence is not what failed
        elif why is not None:
            refused[why] += 1
            refused_carried[why] += 1
            failed[old.claim_id] = why

    # The order: 1. the untouched earlier claims that stand, those whose rewrite cannot pass included; 2. the rewrites;
    # 3. the untouched ones whose rewrite was refused as a duplicate; 4. the earlier claims that lost their concern or
    # some evidence; 5. the claims that replace nothing. In any other order a claim could land on the links of an
    # untouched one and push it out as a duplicate.
    stand: set[str] = set()
    rewrites: list[tuple[list[UnderstandingClaimV1], UnderstandingClaimV1]] = []
    fresh: list[UnderstandingClaimV1] = []
    spare: list[UnderstandingClaimV1] = []  # what the claims that cannot pass were to replace
    unlinked: list[tuple[list[UnderstandingClaimV1], UnderstandingClaimV1 | str]] = []
    for cand in candidates:
        olds = replaces(cand)
        if olds and cand == as_candidate(olds[0]):
            if olds[0].claim_id not in ended:  # the model dropped it and wrote it again word for word: the drop wins
                stand.add(olds[0].claim_id)
            continue
        got = check(cand)
        if isinstance(got, str):
            refused[got] += 1
            spare += olds
        elif olds:
            ties = [old for old in olds if linked(old, cand)]
            if len(ties) < len(olds):
                got = check(replace(cand, carried_from_claim_id=ties[0].claim_id if ties else None,
                                    also_replaces=tuple(old.claim_id for old in ties[1:])))
            if ties and isinstance(got, str):
                refused[got] += 1
                spare += olds
            elif ties:
                spare += [old for old in olds if old not in ties]
                rewrites.append((ties, got))
            else:
                unlinked.append((olds, got))
        else:
            fresh.append(got)
    taken = {old.claim_id for olds, _ in rewrites for old in olds}
    for olds, got in unlinked:
        if not isinstance(got, str) and all(old.claim_id in stand | ended | taken for old in olds):
            fresh.append(got)  # the reply itself keeps, rewrites or ends each of them, so this claim takes no one's place
        else:
            refused[got if isinstance(got, str) else "unlinked_replacement"] += 1
            spare += olds
    stand |= {old.claim_id for old in spare} - taken - ended
    for old in previous:  # in the picture's own order, whatever order the model named them in
        if old.claim_id in stand and untouched(old):
            carry(old)
    # An earlier claim in its own words comes first: another rewrite of it cannot take its identity.
    rewrites.sort(key=lambda r: r[1].claim_text != r[0][0].claim_text)
    for olds, got in rewrites:
        # Two claims cannot both be the same earlier one.
        parent = next((old for old in olds if old.claim_id not in carried), None)
        if admit(got, parent, written=True):
            merged.update(old.claim_id for old in olds)
            into[kept[-1].claim_id].update(old.claim_id for old in olds)
        else:
            refused["duplicate_claim"] += 1
            stand |= {old.claim_id for old in olds} - ended
    for old in sorted(previous, key=lambda c: not untouched(c)):
        if old.claim_id in stand and old.claim_id not in carried | merged | failed.keys():
            carry(old)
    for got in fresh:
        if not admit(got, None, written=True):
            refused["duplicate_claim"] += 1

    leaving: dict[str, str] = {}  # previous claim -> why code takes it out

    def newest(claim: UnderstandingClaimV1) -> datetime:
        return max(c.occurred_at for c in claim.citations)

    def tidy(claim: UnderstandingClaimV1) -> Optional[str]:
        """Why code takes this claim out of the picture, whatever the model said."""
        if claim.claim_text in lost_texts:
            return "record_lost"
        old = before.get(claim.carried_from_claim_id or "")
        if old is None:
            return None
        if old.claim_id in time_up and claim.claim_text == old.claim_text and claim.expect_by == old.expect_by:
            return "time_up"
        new_evidence = {c.event_id for c in claim.citations} - {c.event_id for i in into[claim.claim_id] for c in before[i].citations}
        if (claim.expects is None and claim.concern_id is None and not new_evidence and as_of - newest(claim) > FINISHED_AFTER):
            return "finished"
        return None

    def take_out(claim: UnderstandingClaimV1, why: str) -> None:
        kept.remove(claim)
        for old_id in into[claim.claim_id]:
            leaving[old_id] = why
        if not into[claim.claim_id]:
            refused[why] += 1  # it was never stored, so there is no claim to list as dropped

    for claim in list(kept):
        if (why := tidy(claim)) is not None:
            take_out(claim, why)
    for claim in sorted(kept, key=lambda c: (c.expects is not None, newest(c)))[:max(0, len(kept) - MAX_CLAIMS)]:
        take_out(claim, "over_limit")
    carried -= leaving.keys()
    merged -= leaving.keys()
    # A claim's id is made from its place, and the store reads the order back from the ids.
    became: dict[str, str] = {}
    for place, claim in enumerate(kept):
        new_id = claim_id_for(version_id, place)
        became.update({old_id: new_id for old_id in into[claim.claim_id]})
        kept[place] = claim.model_copy(update={"claim_id": new_id})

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
        if old.claim_id in leaving:
            reason = leaving[old.claim_id]
        elif None not in problems:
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
        return UnderstandingDroppedClaimV1(claim_id=old.claim_id, reason=reason, detail=detail,
                                           merged=old.claim_id in merged - ended,
                                           event_ids=list(drop.event_ids) if drop is not None and reason == drop.reason else []), proven

    if not kept:
        proven_gone = tuple(drop for drop, proven in map(gone, previous) if proven)
        return Verified("no_valid_claims", dropped=proven_gone, **counts)
    def same_picture(claim: UnderstandingClaimV1) -> bool:
        old = before[claim.carried_from_claim_id]
        reworded = claim.claim_text != old.claim_text
        # A first look ahead, or a new time after the old one passed. Other words for the same look ahead change nothing.
        looks_ahead = (claim.expects is not None and old.expects is None) or (
            old.expect_by is not None and old.expect_by <= as_of and claim.expect_by != old.expect_by)
        return _links(claim) == _links(old) and not looks_ahead and not (reworded and old.claim_id in results_of)

    if previous and len(kept) == len(previous) == len(carried) and not ended & carried and all(map(same_picture, kept)):
        return Verified("nothing_changed", **counts)
    return Verified("version", tuple(kept), tuple(gone(old)[0] for old in previous if old.claim_id not in carried), became=became, **counts)
