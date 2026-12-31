"""Pure decisions for one fix picked from a written daily letter. No Redis, HTTP, SQL or clock.

A written letter may be offered to Prime once, as a concern with ``event_ref letter_fix:<letter date>``. Prime
chooses. A no is a no: the day is kept in ``refused_days`` and never offered again. A yes is one durable run of
at most two hours that reads the whole letter and fixes at most one thing it names in this repo.

Hub keeps what happened in one Redis string (``PROGRESS_KEY``) and writes one ``temporal_self_event`` a moment
(kind ``letter_chore``). Nothing here holds the letter's own words: a reason passes the personal-terms check
before Hub stores it, and labels are written by code.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime, timedelta
from typing import Any, Iterable, Mapping, Optional

from orion.chores.turn import (DEFAULT_REPO, denver_day, dropped_without_take_on, last_line, merged_when, pull_in_repo,
                               pull_url_at_end)
from orion.dig.day_letter import part_lengths
from orion.prime.state import CONCERN_TEXT_CAP, PrimeConcernV1

PREFIX = "letter_fix:"
SOURCE = "letter_chore"
ROUTE = "letter_chore_pr"
HORIZON_SEC = 24 * 3600
TIMEOUT_SEC = 2 * 3600
CHECK_SEC = 900
PROGRESS_KEY = "orion:chores:letter:progress"
# A letter may be offered this many days after its own day: 48 hours, on Denver days. Never today's.
OFFER_DAYS = 2
KEEP_DAYS = 60  # letters remembered: a pull request may wait weeks for its merge, and is then checked for up to 14 days
CARRY_FORWARD_CAP = 4000
REASON_CAP = 300
NOW_ITEMS = 3
# The GitHub user Orion's turns push and open pull requests as (orion/fcc/claude_spawn.py).
ORION_GITHUB_LOGIN = "orion-sapienform"

VERDICTS = ("offered", "refused", "taken", "review", "nothing_to_fix", "blocked", "unclear", "never_ran", "done")
# The check after the merge (orion/chores/letter_verify.py): the same kind of row, never the letter's own state. Each one
# but the last belongs to one attempt, and its id says which.
VERIFY_PREFIX = "letter_verify:"
VERIFY_SOURCE = "letter_verify"
VERIFY_VERDICTS = ("verify_offered", "verify_refused", "verify_taken", "verified_fixed", "still_broken", "not_deployed",
                   "verify_unclear", "verify_never_ran", "unverified_expired")
SOURCES = (SOURCE, VERIFY_SOURCE)
# An answer Hub did not store is sent again this many days after the letter may no longer be offered. A letter offered on
# its last day can be taken on a day later, and its run ends a day after that.
ANSWER_DAYS = 3
# Why a fix or its check ended "unclear" or "never ran", for a reader that must not parse the reason's words. A "not_deployed"
# has one when Hub decided it against a FIXED_CONFIRMED, and none when the reply said it. A "review" has one only when the letter was not read whole: the pull request stands, and the row says so.
CAUSES = (
    "reply_malformed", "reply_empty",
    "reply_cut_short",    # the harness stopped the turn before its last line, so its ending says nothing about the reader
    "receipts_missing",   # the turn's record holds no list of receipts at all: nothing is known about what it read
    "parts_no_receipt",   # a part has no receipt: never run, its command failed, or it was run in a form the task forbids (a loop)
    "parts_not_whole",    # every part ran, and one came back cut, shared a call, or may have gone to a sub-agent
    "parts_no_length",    # every part ran, and no receipt of the whole run holds a length: a service older than the length
                          # (governor, sql-writer), or no command of the run counted as its own. Not known which
    "pull_not_found", "pull_not_orions", "pull_not_in_run", "pull_not_tied",
    "run_failed", "run_cancelled",
    "reply_not_delivered",  # it had a GPU, no failure is on record, and no reply was delivered
    "let_go", "no_gpu", "no_record",
    # The check only: why its FIXED_CONFIRMED did not count.
    "evidence_none", "evidence_no_receipt",
    "evidence_not_whole",  # its command ran, but shared a call, may be a sub-agent's, or gave a line that reads as an error
    "evidence_no_length",  # its command ran, and as with parts_no_length no receipt of the whole run holds a length
    "evidence_own_record", "evidence_no_table", "evidence_not_stored", "evidence_before_merge", "evidence_not_looked_up",
    "other_machine",
    "no_known_service",  # it changed shared code or config, and no service is known to run it
    "build_not_running", "evidence_before_deploy")  # these two end as "not_deployed"
NO_RECORD = "no record of the run"
# What a delivered reply can end as. ``never_ran`` is not one: no reply exists.
DELIVERED = ("review", "nothing_to_fix", "blocked", "unclear")
SUBJECT_REF = "orion:letter_chore"
EVENT_PREFIX = "letter_chore:"
_LABELS = {
    "offered": "offered a fix from the daily letter of {day}",
    "refused": "said no to a fix from the daily letter of {day}",
    "taken": "took on a fix from the daily letter of {day}",
    "review": "opened a pull request from the daily letter of {day}",
    "nothing_to_fix": "read the daily letter of {day} and found nothing to fix",
    "blocked": "was blocked on a fix from the daily letter of {day}",
    "unclear": "a fix from the daily letter of {day} ended unclear",
    "never_ran": "a fix from the daily letter of {day} never ran",
    "done": "a fix from the daily letter of {day} was merged",
    "verify_offered": "offered a live check of the merged fix from the daily letter of {day}",
    "verify_refused": "said no to a live check of the merged fix from the daily letter of {day}",
    "verify_taken": "took on a live check of the merged fix from the daily letter of {day}",
    "verified_fixed": "checked the running system: the fix from the daily letter of {day} works",
    "still_broken": "checked the running system: the fix from the daily letter of {day} did not fix it",
    "not_deployed": "the merged fix from the daily letter of {day} is not running yet",
    "verify_unclear": "a live check of the fix from the daily letter of {day} ended unclear",
    "verify_never_ran": "a live check of the fix from the daily letter of {day} never ran",
    "unverified_expired": "the fix from the daily letter of {day} was never confirmed on the running system",
}

_BLOCKED = re.compile(r"^BLOCKED:\s*(\S.*)$")
_NOTHING = re.compile(r"^NOTHING_TO_FIX:\s*(\S.*)$")
_CITE = re.compile(r"\[experience:([^\]\s]+)\]")


# --- the concern --------------------------------------------------------------------------------


def _day(value: Any) -> Optional[str]:
    if not isinstance(value, str) or len(value) != 10:
        return None
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        return None


def event_ref(day: str) -> str:
    return f"{PREFIX}{day}"


def letter_day(ref: Optional[str]) -> Optional[str]:
    text = ref or ""
    return _day(text[len(PREFIX):]) if text.startswith(PREFIX) else None


def concern_id_for(day: str) -> str:
    return hashlib.sha256(event_ref(day).encode()).hexdigest()[:16]


def concern_text(day: str) -> str:
    return (f"The daily letter of {day} may name something in this repo worth fixing. Taking it on means reading the "
            "whole letter and fixing one thing, or finding that nothing needs it. Prime chooses; a no is a no."
            )[:CONCERN_TEXT_CAP]


def concern_for(day: str, now: datetime) -> PrimeConcernV1:
    return PrimeConcernV1(concern_id=concern_id_for(day), text=concern_text(day), event_ref=event_ref(day),
                          opened_at=now, last_evidence_at=now)


def letter_is_open(state: Any, intentions: Any, now: datetime) -> bool:
    """Prime holds a fix or a check of one, has one waiting, has one running, or ended one whose run is not known to have
    stopped: the two share one slot."""
    held = list(getattr(state, "concerns", None) or []) + list(getattr(state, "waiting", None) or [])
    return (any((getattr(c, "event_ref", None) or "").startswith((PREFIX, VERIFY_PREFIX)) for c in held)
            or any(intentions.counts_as_open(source, now) for source in SOURCES))


def offer_window(now: datetime) -> tuple[date, date]:
    """(first, last) letter date that may be offered now."""
    today = date.fromisoformat(denver_day(now))
    return today - timedelta(days=OFFER_DAYS), today - timedelta(days=1)


def in_offer_window(day: str, now: datetime) -> bool:
    first, last = offer_window(now)
    return _day(day) is not None and first <= date.fromisoformat(day) <= last


def worth_storing(verb: str, day: str, now: datetime) -> bool:
    """A moment Hub did not store is sent again: an offer while it may be made, an answer for ANSWER_DAYS longer."""
    first, last = offer_window(now)
    first -= timedelta(days=0 if verb == "offered" else ANSWER_DAYS)
    return _day(day) is not None and first <= date.fromisoformat(day) <= last


def decide(status: Any, *, letter_open: bool, known_ids: Iterable[str]) -> Optional[str]:
    """The letter date to offer, or None. Any answer that is not a clean read offers nothing."""
    if letter_open or not isinstance(status, dict) or status.get("error"):
        return None
    day = _day(status.get("day"))
    if day is None or concern_id_for(day) in set(known_ids):
        return None
    for key in ("offered_days", "refused_days", "taken_days"):
        days = status.get(key)
        if not isinstance(days, list) or day in days:
            return None
    return day


def unstored_offer(status: Any, state: Any) -> Optional[str]:
    """A letter Prime already holds whose offer Hub has not stored."""
    if not isinstance(status, dict) or status.get("error") or not isinstance(status.get("offered_days"), list):
        return None
    for concern in list(getattr(state, "concerns", None) or []) + list(getattr(state, "waiting", None) or []):
        day = letter_day(getattr(concern, "event_ref", None))
        if day is not None and day not in status["offered_days"]:
            return day
    return None


def placed(state: Any, day: str) -> Optional[tuple[str, bool]]:
    """(concern id, holds a slot) for this letter in Prime's lists now, else None."""
    return placed_ref(state, event_ref(day))


def placed_ref(state: Any, ref: str) -> Optional[tuple[str, bool]]:
    for seated, group in ((True, "concerns"), (False, "waiting")):
        for concern in getattr(state, group, None) or []:
            if getattr(concern, "event_ref", None) == ref:
                return str(concern.concern_id), seated
    return None


def refusal_from_answer(state: Any, intentions: Any, answer: Any) -> Optional[str]:
    """The letter date of a seated concern this answer drops without taking it on. That is a no."""
    return next((day for c in dropped_without_take_on(state, intentions, answer)
                 if (day := letter_day(getattr(c, "event_ref", None))) is not None), None)


# --- what Hub remembers -------------------------------------------------------------------------

_DAY_LISTS = ("offered_days", "refused_days", "taken_days")
_CARD_TEXT = {"act_id": 200, "run_id": 80, "correlation_id": 200, "pr": 500, "reason": REASON_CAP, "now_shown_id": 200}

# The check's own small facts: the chat it reports to, the attempt whose start was announced, whether Curiosity was told.
_VERIFY_TEXT = {"title": 200, "route_target": 200, "rearm_at": 40}
_VERIFY_COUNTS = ("route_attempt", "start_notified_attempt", "start_told_attempt", "curiosity_notified", "rearm_attempt")


def empty_progress() -> dict[str, Any]:
    return {**{key: [] for key in _DAY_LISTS}, "letters": {}}


def progress_from_raw(raw: Any) -> dict[str, Any]:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    base = empty_progress()
    try:
        data = json.loads(raw) if isinstance(raw, str) and raw else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):
        return base
    for key in _DAY_LISTS:
        days = data.get(key) if isinstance(data.get(key), list) else []
        base[key] = sorted({d for d in map(_day, days) if d})[-KEEP_DAYS:]
    letters = data.get("letters") if isinstance(data.get("letters"), dict) else {}
    kept: dict[str, dict[str, Any]] = {}
    for key, value in letters.items():
        day = _day(key)
        if day is None or not isinstance(value, dict):
            continue
        card: dict[str, Any] = {k: value[k][:cap] for k, cap in _CARD_TEXT.items()
                                if isinstance(value.get(k), str) and value[k]}
        if value.get("state") in VERDICTS:
            card["state"] = value["state"]
        for name in ("shown_event_ids", "shown_labels"):
            if isinstance(value.get(name), list):
                card[name] = [str(x)[:400] for x in value[name]][:NOW_ITEMS]
        if value.get("now_closed") is True:
            card["now_closed"] = True
        check = value.get("verify")
        if isinstance(check, dict):
            # Only what no stored row says. The state of the check is worked out from the rows (letter_verify.state_of).
            kept_check: dict[str, Any] = {k: check[k][:cap] for k, cap in _VERIFY_TEXT.items() if isinstance(check.get(k), str)}
            kept_check.update({k: check[k] for k in _VERIFY_COUNTS if type(check.get(k)) is int})
            if isinstance(check.get("services"), list):
                kept_check["services"] = [str(s)[:80] for s in check["services"]][:100]
            card["verify"] = kept_check
        kept[day] = card
    # A pull request may wait longer than KEEP_DAYS for its merge. Its card holds the chat and the notices of its check, and
    # no row says those, so newer letters do not push it out. Past the limit a merged one goes before one that waits.
    days = sorted(kept)
    older = [d for d in days[:-KEEP_DAYS] if kept[d].get("state") in ("review", "done")]
    waiting = sorted(older, key=lambda d: (kept[d]["state"] == "review", d))[-KEEP_DAYS:]
    base["letters"] = {d: kept[d] for d in [*sorted(waiting), *days[-KEEP_DAYS:]]}
    return base


def dump_progress(progress: dict[str, Any]) -> str:
    return json.dumps(progress_from_raw(json.dumps(progress)), separators=(",", ":"))


def card_of(progress: Mapping[str, Any], day: str) -> dict[str, Any]:
    return dict((progress.get("letters") or {}).get(day) or {})


def note(progress: dict[str, Any], day: str, *, verdict: Optional[str] = None, **facts: Any) -> dict[str, Any]:
    """Record a moment of one letter. ``verdict`` None keeps the state and only adds facts."""
    nxt = progress_from_raw(json.dumps(progress))
    key = {"offered": "offered_days", "refused": "refused_days", "taken": "taken_days"}.get(verdict or "")
    if key and day not in nxt[key]:
        nxt[key] = [*nxt[key], day]
    card = card_of(nxt, day)
    if isinstance(facts.get("verify"), dict):
        facts["verify"] = {**(card.get("verify") or {}), **facts["verify"]}
    card.update({k: v for k, v in facts.items() if v is not None})
    # A late or repeated early moment never takes an ended letter back, and nothing takes back a merge.
    if verdict and card.get("state") != "done" and not (verdict in ("offered", "taken") and VERDICTS.index(card.get("state", "offered")) > VERDICTS.index(verdict)):
        card["state"] = verdict
    nxt["letters"] = {**nxt["letters"], day: card}
    return progress_from_raw(json.dumps(nxt))


# --- the experience row -------------------------------------------------------------------------


def event_id(day: str, verdict: str, attempt: Optional[int] = None) -> str:
    """One row a verdict, and one an attempt for a check: a later attempt may end the same way."""
    tail = f":a{int(attempt)}" if attempt and verdict in VERIFY_VERDICTS else ""
    return f"{EVENT_PREFIX}{day}:{verdict}{tail}"


def label(verdict: str, day: str) -> str:
    return _LABELS[verdict].format(day=day)


_PAYLOAD_TEXT = {"concern_id": 64, "act_id": 200, "run_id": 80, "pr_url": 500, "reason": REASON_CAP, "cause": 40,
                 "named_pr_url": 500, "merged_at": 40, "merge_commit_sha": 64, "evidence": 600, "looked_at": 40}
_PAYLOAD_COUNTS = ("note_md_chars", "carry_forward_chars", "letter_parts", "letter_parts_ran", "letter_parts_read", "attempt",
                   "pr_number", "result_chars")


def payload(*, day: str, verdict: str, facts: Mapping[str, Any]) -> dict[str, Any]:
    """The stored body: ids, counts, and a reason the caller has already checked for private names."""
    body: dict[str, Any] = {"day": day, "verdict": verdict}
    body.update({k: str(facts[k])[:cap] for k, cap in _PAYLOAD_TEXT.items() if facts.get(k)})
    body.update({k: int(facts[k]) for k in _PAYLOAD_COUNTS if isinstance(facts.get(k), int)})
    if isinstance(facts.get("seated"), bool):
        body["seated"] = facts["seated"]
    return body


def settled_kind(card: Mapping[str, Any]) -> Optional[str]:
    """How a delivered letter ended, or None. A merged one was delivered as a pull request."""
    state = card.get("state")
    return "review" if state == "done" else state if state in DELIVERED else None


# --- the turn -----------------------------------------------------------------------------------


def branch_name(day: str) -> str:
    """The worktree name the turn is given. Its id ties the pull request to this letter.

    The name is public. The id is a plain hash of the letter's date, so somebody could work out which day's letter it was,
    and nothing about what the letter says."""
    return f"letter-{concern_id_for(day)}"


def dig_command(day: str, part: int) -> str:
    return f"python -P -m orion.dig day-letter {day} {part}"


def carry_instructions(day: str, *, why: str, repo: str, run_id: str, note_md: str, carry_forward_md: str, mark: str = "") -> str:
    """``mark``: the letter's outside-content mark (orion/dig/day_letter.py mark_of_row), or ""."""
    from orion.dig.day_letter import split_letter, under_mark, whole_letter

    parts = len(split_letter(whole_letter(note_md, carry_forward_md)))
    why_s = " ".join(str(why or "").split()) or "(no why)"
    carried = carry_forward_md.strip()[:CARRY_FORWARD_CAP] or "(nothing)"
    reads = "\n".join(f"  {dig_command(day, k)}" for k in range(1, parts + 1))
    return (
        f"You took this on: the daily letter of {day} may name something in {repo} that needs a fix.\n"
        f"Why you took it on: {why_s}\n\n"
        f"The letter: letter_date {day}, run_id {run_id or '-'}, note_md_chars {len(note_md)}, "
        f"carry_forward_chars {len(carry_forward_md)}, {parts} part(s).\n"
        f"What it carried forward:\n{under_mark(carried, mark)}\n\n"
        "First read the whole letter yourself, not through a sub-agent. Run each line below as its own Bash call, "
        "exactly as written: no pipe, no redirect, no second command, not in the background. Hub checks the receipts, and a part that was not received whole does not count.\n"
        f"{reads}\n\n"
        "Then pick AT MOST ONE concrete defect in this repo that the letter points at, and fix it. If nothing in it "
        "is a repo defect you can fix, that is a real answer: end with NOTHING_TO_FIX.\n"
        f"- Work in a new worktree: scripts/new_worktree.sh fix {branch_name(day)}. Never in the primary checkout. Keep that "
        f"branch name: Hub knows this run's pull request by it. If it is taken, add -2 at the end. If the branch must have another name, put {concern_id_for(day)} in "
        "the text of the pull request.\n"
        "- Spend at most two hours. Run the tests for what you touched, and have a sub-agent review the change.\n"
        "- The repo is public. Commits, the pull request title and its body hold technical facts about the repo only: "
        "never a line of the letter, a name, or anything personal. Run scripts/check_personal_terms.py before you push.\n"
        "- When the tests and the review pass, open a pull request that is ready for review, with the plain-language "
        "brief (.agents/wiki/pull-request-brief.md) and a report file. If the work is partial, open it as a draft.\n"
        "- Never merge. Juniper merges.\n"
        "- If you wrote a fix but could not push it or open the pull request, that is BLOCKED: say why.\n\n"
        "The last line of your reply is exactly one of:\n"
        f"https://github.com/{repo}/pull/<number>  (one you opened in this run; Hub checks that)\n"
        "NOTHING_TO_FIX: <reason>\n"
        "BLOCKED: <reason>"
    )


def now_block(event_ids: list[str], labels: list[str]) -> str:
    """Up to three experiences of the day, each with the tag that cites it."""
    lines = [f"- {' '.join(str(text).split())[:300]} [experience:{eid}]" for eid, text in zip(event_ids, labels)][:NOW_ITEMS]
    if not lines:
        return ""
    return ("\n\nWhat else you lived lately. If one of these shaped what you did, keep its tag in your reply (not in "
            "the last line):\n" + "\n".join(lines))


def cited(text: str, shown: Iterable[str]) -> list[str]:
    """Shown experiences the reply tags, in order, once each."""
    allowed = set(shown)
    return list(dict.fromkeys(eid for eid in _CITE.findall(text or "") if eid in allowed))


# --- the evidence gate --------------------------------------------------------------------------


def _part_receipts(receipts: Iterable[Any], day: str) -> Iterable[tuple[str, Any]]:
    """(part as written, result_chars) of every receipt for a part of this day's letter."""
    from orion.dig.invocation import is_direct_dig_argv, shell_tokens

    for row in receipts:
        if not isinstance(row, Mapping) or row.get("kind") != "dig":
            continue
        argv = shell_tokens(str(row.get("url") or "")) or []
        if not is_direct_dig_argv(argv):
            continue
        args = argv[argv.index("orion.dig") + 1:]
        if len(args) == 3 and args[:2] == ["day-letter", day]:
            yield args[2], row.get("result_chars")


def parts_ran(receipts: Iterable[Any], day: str, lengths: list[int]) -> list[int]:
    """Which parts have a receipt, whoever received them. A command that failed leaves none. More than ``parts_read``
    means: run, not proven whole."""
    asked = {part for part, _ in _part_receipts(receipts, day)}
    return [number for number in range(1, len(lengths) + 1) if str(number) in asked]


def parts_read(receipts: Iterable[Any], day: str, lengths: list[int]) -> list[int]:
    """Which parts of the letter the turn received whole, from the harness's own record of its commands.

    A length is the header line and the part together, on both sides, so a part cut by one character is not whole.
    ``result_error_lines`` is not asked: a letter about bugs can hold a line that starts with "Error:". A dig that
    fails exits non-zero and leaves no receipt.
    """
    found: set[int] = set()
    for part, chars in _part_receipts(receipts, day):
        if not isinstance(chars, int) or isinstance(chars, bool):
            continue  # an older governor, a call that ran something else as well, or maybe a sub-agent's
        for number, need in enumerate(lengths, start=1):
            if part == str(number) and chars >= need:
                found.add(number)
    return sorted(found)


def read_reply(text: str, *, repo: str = DEFAULT_REPO) -> dict[str, Any]:
    """Only the last non-empty line counts. BLOCKED wins over a pull request on the same line."""
    last = last_line(text)
    for kind, pattern in (("blocked", _BLOCKED), ("nothing_to_fix", _NOTHING)):
        found = pattern.match(last)
        if found:
            return {"kind": kind, "reason": " ".join(found.group(1).split())}  # cut only after the name check: a cut name is not found
    if not last:
        return {"kind": "unclear", "cause": "reply_empty", "reason": "the reply was empty"}
    url = pull_url_at_end(last)
    if url and pull_in_repo(url, repo):
        return {"kind": "review", "url": url}
    return {"kind": "unclear", "cause": "reply_malformed", "reason": "the reply did not end with a pull request in this repo, NOTHING_TO_FIX or BLOCKED"}


def pull_not_from_run(pull: Optional[Mapping[str, Any]], *, day: str, ordered_at: Optional[datetime]) -> Optional[tuple[str, str]]:
    """(cause, reason) when GitHub's record of the pull request a reply names is not this run's work. None when it is.

    Two of Orion's runs can overlap, so the login and the time are not enough: the branch name or the body must hold the
    id this run was given (``branch_name``).

    ``pull`` None means GitHub has no such pull request. Whether the change is a good answer to the letter is for the
    review on the pull request; this only stops a link to somebody else's, or to an older one, counting as a fix.
    """
    if pull is None:
        return "pull_not_found", "GitHub has no pull request at the link the reply ended with"
    user = pull.get("user")
    if not isinstance(user, Mapping) or user.get("login") != ORION_GITHUB_LOGIN:
        return "pull_not_orions", "the pull request the reply ended with was not opened by Orion"
    opened = merged_when(str(pull.get("created_at") or ""))
    if opened is None or ordered_at is None or opened < ordered_at:
        return "pull_not_in_run", "the pull request the reply ended with was not opened during this run"
    head = pull.get("head")
    ref = head.get("ref") if isinstance(head, Mapping) else None
    if not any(concern_id_for(day) in str(text or "") for text in (ref, pull.get("body"))):
        return "pull_not_tied", "neither the branch nor the text of the pull request names this run"
    return None


def has_lengths(receipts: Iterable[Any]) -> bool:
    """Some receipt of the run holds a length, so the services that write and store receipts know the field."""
    return any(isinstance(row, Mapping) and type(row.get("result_chars")) is int for row in receipts)


def unread_cause(*, parts: int, read: list[int], ran: Optional[list[int]], sized: bool) -> Optional[str]:
    """Why the letter does not count as read whole, or None when it does. ``ran`` None: the turn's record holds no receipts
    at all. ``sized``: ``has_lengths``. Without it a missing length may be the services' doing, not the reader's."""
    if parts >= 1 and len(read) >= parts:
        return None
    if ran is None:
        return "receipts_missing"
    if parts < 1 or len(ran) < parts:
        return "parts_no_receipt"
    return "parts_not_whole" if sized else "parts_no_length"


def judge(reply: Mapping[str, Any], *, parts: int, read: list[int], ran: Optional[list[int]], sized: bool) -> dict[str, Any]:
    """The verdict. "Nothing to fix" is a claim about the whole letter, so it needs every part received whole. A pull request
    stands without that, because its own review judges the work, and it carries the cause so nobody counts it as a fix that
    came from reading the letter."""
    cause = unread_cause(parts=parts, read=read, ran=ran, sized=sized)
    if cause and reply.get("kind") == "review":
        return {**reply, "cause": cause}
    if cause and reply.get("kind") == "nothing_to_fix":
        what = {"receipts_missing": "the turn's record does not say what it read",
                "parts_no_length": f"no receipt says how much of the {parts} letter parts came back"}.get(
            cause, f"{len(read)} of {parts} letter parts were read whole ({len(ran or [])} have a receipt)")
        return {"kind": "unclear", "cause": cause, "reason": f"it said nothing to fix, but {what}"}
    return dict(reply)


def delivery_detail(verdict: Mapping[str, Any]) -> str:
    """Hub's answer, and the note on Prime's act. Each verdict starts with its own words."""
    kind = verdict.get("kind")
    if kind == "review":
        return f"pull request {verdict.get('url')}"
    words = {"nothing_to_fix": "nothing to fix", "blocked": "blocked"}.get(str(kind), "unclear")
    return f"{words}: {verdict.get('reason') or 'no reason given'}"


def close_from_detail(detail: Optional[str]) -> dict[str, Any]:
    """How Prime's act closes. Only a pull request or a whole-letter "nothing to fix" produced something."""
    text = str(detail or "")
    if text.startswith(("pull request ", "nothing to fix: ")):
        return {"outcome": "carried", "produced": True}
    return {"outcome": "carried" if text.startswith("blocked: ") else "not_carried", "produced": False}


def never_ran_reason(events: Iterable[Mapping[str, Any]]) -> Optional[str]:
    """Why a run that ended never got a GPU, from its events oldest first. None when it did get one."""
    events, reason = list(events), NO_RECORD
    for row in events:
        event = row.get("event")
        if event == "run.resource_granted":
            return None
        if event == "run.economy_held":
            detail = row.get("detail") if isinstance(row.get("detail"), Mapping) else {}
            held = str(detail.get("reason") or detail.get("binding_constraint") or "").strip()
            reason = f"held by the body economy{f' ({held})' if held else ''}"
        elif event == "run.waiting_resource":
            reason = "queued at the pool"
    if reason == NO_RECORD and ended_cause(events) != "reply_not_delivered":
        reason = "the run ended before it was queued for a GPU"
    return reason[:200]


def ended_cause(events: Iterable[Mapping[str, Any]]) -> str:
    """Why a run that did get a GPU left no reply."""
    seen = {row.get("event") for row in events}
    return "run_failed" if "run.failed" in seen else "run_cancelled" if "run.cancelled" in seen else "reply_not_delivered"


def no_reply_cause(events: Iterable[Mapping[str, Any]], *, let_go: bool) -> str:
    """Why a run ended with no reply, whether or not it got a GPU."""
    events = list(events)
    if let_go:
        return "let_go"
    if never_ran_reason(events) is not None:
        if {row.get("event") for row in events} & {"run.economy_held", "run.waiting_resource"}:
            return "no_gpu"
        if ended_cause(events) == "reply_not_delivered":
            return "no_record"
    return ended_cause(events)


def with_cut_short(reply: Mapping[str, Any], step: Mapping[str, Any]) -> dict[str, Any]:
    """A reply with no answer at its end, from a turn the harness stopped, was not badly written."""
    if step.get("cut_short") and reply.get("cause") in ("reply_malformed", "reply_empty"):
        return {**reply, "cause": "reply_cut_short", "reason": "the turn was stopped before it could answer"}
    return dict(reply)


__all__ = [
    "CARRY_FORWARD_CAP", "CAUSES", "CHECK_SEC", "DELIVERED", "EVENT_PREFIX", "HORIZON_SEC", "NOW_ITEMS", "NO_RECORD",
    "ORION_GITHUB_LOGIN", "PREFIX", "PROGRESS_KEY", "ROUTE", "SOURCE", "SOURCES", "SUBJECT_REF", "TIMEOUT_SEC",
    "VERDICTS", "VERIFY_PREFIX", "VERIFY_SOURCE", "VERIFY_VERDICTS", "branch_name", "card_of", "carry_instructions",
    "cited", "close_from_detail", "concern_for", "concern_id_for", "decide", "delivery_detail", "dig_command",
    "dump_progress", "empty_progress", "ended_cause", "event_id", "event_ref", "has_lengths", "in_offer_window", "judge", "label",
    "letter_day", "letter_is_open", "never_ran_reason", "no_reply_cause", "note", "now_block", "offer_window", "part_lengths",
    "parts_ran", "parts_read", "payload", "placed", "placed_ref", "progress_from_raw", "pull_not_from_run",
    "read_reply", "refusal_from_answer", "settled_kind", "unread_cause", "unstored_offer", "with_cut_short",
    "worth_storing",
]
