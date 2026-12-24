"""One Understanding run's end: its reply and today's evidence become one version or one miss. Pure.

The ids come from the run id, so a step that runs twice after a restart names the same row."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any, Mapping, Optional, Sequence, Union

from orion.schemas.understanding import (
    UnderstandingClaimV1, UnderstandingMissV1, UnderstandingRunBriefV1, UnderstandingVersionV1,
)
from orion.understanding.prompt import ParsedReply, PromptInputs, UnderstandingReplyError, judge_reply, parse_reply

UnderstandingRecord = Union[UnderstandingVersionV1, UnderstandingMissV1]
NO_NEW_EVENTS = "no new readable events"
WORDING_ONLY = "wording only"


def _id(prefix: str, of: str) -> str:
    return prefix + hashlib.sha256(of.encode()).hexdigest()[:24]


def version_id_for(run_id: str) -> str:
    return _id("uv_", run_id)


def miss_id_for(run_id: str) -> str:
    return _id("um_", run_id)


def skip_id_for(outcome: str, trigger_ref: str) -> str:
    """A trigger that got no run is recorded once per reason, however often the poller looks at it."""
    return _id("um_", f"{outcome}|{trigger_ref}")


def read_reply(reply: Optional[str], shown: PromptInputs) -> ParsedReply:
    """``None``: the model was not asked, because nothing new happened. The earlier claims are still checked again."""
    return ParsedReply(candidates=None) if reply is None else parse_reply(reply, shown)


def cited_ids(parsed: ParsedReply, previous: Sequence[UnderstandingClaimV1]) -> list[str]:
    """The events that must be read again before anything is stored."""
    return sorted({i for c in parsed.candidates or () for i in c.event_ids}
                  | {cite.event_id for c in previous for cite in c.citations})


def error_miss(run_id: str, brief: UnderstandingRunBriefV1, *, as_of: datetime, detail: str,
               counts: Mapping[str, Any]) -> UnderstandingMissV1:
    return UnderstandingMissV1(miss_id=miss_id_for(run_id), created_at=as_of, trigger_kind=brief.trigger_kind,
                               trigger_ref=brief.trigger_ref, outcome="model_error", detail=detail[:500], **counts)


def with_concern_text(claims: Sequence[UnderstandingClaimV1], concerns: Mapping[str, str],
                      previous: Sequence[UnderstandingClaimV1]) -> list[UnderstandingClaimV1]:
    """Each claim with the words of its concern: as Prime holds it now, or, once let go, as the earlier claim kept them."""
    words = {(c.concern_id or c.released_concern_id): c.concern_text for c in previous if c.concern_text} | dict(concerns)
    return [c.model_copy(update={"concern_text": words.get(c.concern_id or c.released_concern_id or "")}) for c in claims]


def build_record(
    run_id: str,
    brief: UnderstandingRunBriefV1,
    parsed: ParsedReply,
    *,
    asked: bool,
    as_of: datetime,
    previous: Sequence[UnderstandingClaimV1],
    parent_version_id: Optional[str],
    prime_state_ref: Optional[str],
    concerns: Mapping[str, str],
    events: Mapping[str, Mapping[str, Any]],
    bodies: Mapping[str, Mapping[str, Any]],
    model_id: Optional[str],
    elapsed_ms: float,
    counts: Mapping[str, Any],
    linked_only: bool = False,
    settled_by: Mapping[str, Sequence[str]] = {},
) -> UnderstandingRecord:
    """``concerns``: the ones Prime holds, id -> words. ``as_of`` is when the run read the world. It is stored as ``created_at``: the next run's window starts there, so
    an event that arrived while the model was thinking is never lost, and "my picture as of" is true."""
    version_id = version_id_for(run_id)
    outcome, verified, _, _ = judge_reply(parsed, version_id=version_id, events=events, bodies=bodies,
                                          concern_ids=set(concerns), previous=tuple(previous), as_of=as_of,
                                          linked_only=linked_only, settled_by=settled_by)
    common = dict(
        created_at=as_of, trigger_kind=brief.trigger_kind, trigger_ref=brief.trigger_ref,
        dropped_claims=list(verified.dropped),
        refused_claims_by_reason=verified.refused_claims_by_reason,
        refused_carried_by_reason=verified.refused_carried_by_reason,
        refused_drops_by_reason=verified.refused_drops_by_reason,
        refused_citations_by_kind=verified.refused_citations_by_kind,
        concern_restatements=verified.concern_restatements, **counts)
    if verified.outcome == "version":
        return UnderstandingVersionV1(
            version_id=version_id, parent_version_id=parent_version_id, prime_state_ref=prime_state_ref,
            model_id=str(model_id or ""), route=brief.llm_route, elapsed_ms=elapsed_ms, claims=with_concern_text(verified.claims, concerns, previous), **common)
    detail = NO_NEW_EVENTS if not asked else WORDING_ONLY if outcome == "wording_only" else None
    return UnderstandingMissV1(miss_id=miss_id_for(run_id), outcome=verified.outcome, detail=detail, **common)


__all__ = ["NO_NEW_EVENTS", "WORDING_ONLY", "UnderstandingRecord", "UnderstandingReplyError", "build_record", "cited_ids",
           "error_miss", "miss_id_for", "read_reply", "skip_id_for", "version_id_for"]
