"""The words a reader gets of Orion's standing picture (Understanding Steps 1b and 2), and when it gets none.

Pure. orion-durable-runs builds the text (app/understanding_picture.py); Prime (Step 1b) and the chat turn's Intent (Step 2) show it.

* It always carries its date and its age. Old is said, never hidden: only Intent stops leaning on it past its own limit.
* A claim the second model did not find support for says so, and an unchecked picture says that too.
* It is never empty. With nothing to hand over there is a reason instead, one of ``PictureAbsent``.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Mapping, Optional, Sequence

PictureAbsent = Literal[
    "attention_test_open",  # config/attention_win_test.json is open: no reader may see the picture until it closes
    "no_version",
    "emptied",  # every claim of the newest version was dropped since
    "refused_share_high",  # the model writes too many claims the code has to refuse
    "read_failed",
]
NotForPrime = Literal[
    "switch_off",
    "group_not_stored",  # its group could not be written, so it would be in neither
    "already_asked",  # one answer per thought: a second one would tell anyone who asks which group it was in
]
# The section Prime reads in place of YOUR LAST READING (orion/prime/thought.py).
PICTURE_HEADER = "WHAT IS GOING ON, AS YOU LAST UNDERSTOOD IT"
LAST_READING_HEADER = "YOUR LAST READING"  # the section it replaces

CLAIMS_SHOWN = 12
STALE_AFTER = timedelta(hours=24)
# The breaker. Under this many claims the share says nothing.
BREAKER_RECORDS = 20
BREAKER_MIN_CLAIMS = 20
# Refused, and nothing is wrong with what they say: the picture was full, or the same words had lost their record (Expecting).
NOT_A_BAD_CLAIM = frozenset({"over_limit", "record_lost"})

_CHECKED = {
    "graded": "another model checked it against the events it cites",
    "not_checked_yet": "not checked yet",
    "never_checked": "never checked",
    "thrown_out": "its check was thrown out, because that judge also passed claims that were wrong on purpose",
}
_VERDICT = {"not_supported": "the check did not find this in its evidence", "restatement": "the check says this only repeats its evidence"}


def shown_claims(claims: Sequence[Mapping[str, Any]]) -> Sequence[Mapping[str, Any]]:
    """The claims ``picture_text`` has room for."""
    return claims[:CLAIMS_SHOWN]


def ago(then: datetime, now: datetime) -> str:
    minutes = max(0, int((now - then).total_seconds() // 60))
    if minutes < 60:
        return f"{minutes} min ago"
    return f"{minutes // 60} h ago" if minutes < 48 * 60 else f"{minutes // 1440} days ago"


def refused_share(records: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """Of the claims the model wrote or changed in the newest runs, the share the code refused. A carried claim refused
    because its evidence aged is not the model failing, so it is left out, and so is NOT_A_BAD_CLAIM. None: too few claims to say.

    ``records``: refused_claims_by_reason, refused_carried_by_reason, new_claims."""
    refused = sum(max(0, n - r["refused_carried_by_reason"].get(why, 0)) for r in records
                  for why, n in r["refused_claims_by_reason"].items() if why not in NOT_A_BAD_CLAIM)
    whole = refused + sum(int(r["new_claims"] or 0) for r in records)
    return refused / whole if whole >= BREAKER_MIN_CLAIMS else None


def _claim_line(claim: Mapping[str, Any], verdict: Optional[str], now: datetime, note: str = "") -> str:
    cited = claim["citations"]
    newest = max(datetime.fromisoformat(str(c["occurred_at"]).replace("Z", "+00:00")) for c in cited)
    about = f"about {claim['concern_id']}; " if claim.get("concern_id") else ""
    events = "1 event" if len(cited) == 1 else f"{len(cited)} events, the newest"
    doubt = f"; {_VERDICT[verdict]}" if verdict in _VERDICT else ""
    return f"- {claim['claim_text']} ({about}{events} from {ago(newest, now)}{doubt})" + (f" | {note}" if note else "")


def picture_text(*, created_at: datetime, claims: Sequence[Mapping[str, Any]], grade_status: str,
                 verdicts: Mapping[str, str], now: datetime, notes: Optional[Mapping[str, str]] = None) -> str:
    """``claims``: ``UnderstandingClaimV1`` as JSON, in stored order. ``verdicts``: claim id -> what the judge said; empty
    unless the version is graded, so a thrown-out judge marks nothing. ``notes``: claim id -> what it expects and how its guesses
    went (orion/expecting/view.py)."""
    if not claims:
        raise ValueError("a picture with no claims is not shown: give the reason instead")
    head = (f"Your picture as of {created_at.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC, {ago(created_at, now)} "
            f"({_CHECKED[grade_status]}).")
    if now - created_at > STALE_AFTER:
        head += " It is more than a day old: what happened since is not in it."
    lines = [_claim_line(c, verdicts.get(c["claim_id"]) if grade_status == "graded" else None, now,
                         (notes or {}).get(c["claim_id"], "")) for c in shown_claims(claims)]
    if len(claims) > CLAIMS_SHOWN:
        lines.append(f"({len(claims) - CLAIMS_SHOWN} more claims are not shown here)")
    return "\n".join([head, *lines])


def version_label(*, claims: int, claims_before: int, dropped: int, first: bool) -> str:
    """The version as one experience: how the picture moved, never what a claim says. Prime reads events too, so a claim in
    the label would hand the picture to a thought it is held back from."""
    if first:
        return f"the first standing picture was formed: {claims} claim{'s' if claims != 1 else ''}"
    return (f"the standing picture changed: {claims} claim{'s' if claims != 1 else ''} now, {claims_before} before, "
            f"{dropped} let go")
