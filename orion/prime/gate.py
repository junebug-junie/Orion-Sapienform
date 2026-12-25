"""The rules of the gate every act of Prime's passes (design docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md).

Pure: no database, no HTTP. Hub (services/orion-hub/scripts/prime_gate.py) decides and records with these; orion-mind uses the
line, the ids and the frame lines.

* An act is told as it starts. The email never blocks it.
* An email is sent again only when the mail server cannot have taken it (``safe_to_retry``). Everything else is ``unknown``.
* Every start gets an end (``end_of_run``), read from the run itself and never guessed.
* Orion says when they need Juniper, with one line at the end of the reply (``needs_juniper``). No word list decides it.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from orion.chores.turn import last_line, read_carry_reply
from orion.prime.found import FOUND_MARK, finding
from orion.schemas.intention import INTENTION_CARRY_STEP_KEY
from orion.schemas.prime_gate import GateState, PrimeGateRequestV1, PrimeGateTodayV1, PrimeGateWordsV1, storable

DENVER = ZoneInfo("America/Denver")
# Curiosity runs Prime may start now in one Denver day (Juniper, 2026-12-23). Their other rules: orion/prime/run_now.py.
CURIOSITY_NOW_PER_DAY = 2
# More gate emails than this in one hour is a fault, not a talkative Prime: the rest of that hour goes in one email.
# A run can send three: queued, starting, done.
EMAILS_PER_HOUR = 40
HOUR = timedelta(hours=1)
# How long an email that surely did not go out is tried again, and how long the record of an unclear one is looked for.
TRY_FOR = timedelta(hours=24)
RETRY_AFTER = (timedelta(minutes=1), timedelta(minutes=5), timedelta(minutes=30))
# A row still "sending" after this means Hub died in between.
STUCK_AFTER = timedelta(minutes=10)
# "Hub could not confirm that this earlier notice reached you" waits this long, so a late record can settle it first.
DOUBT_AFTER = timedelta(hours=1)
# One "needs you" email for one thing in this time.
SAME_NEED = timedelta(hours=24)
# Past the run's own deadline by this much with no record of the run: lost. As long as Prime itself waits for it.
LOST_AFTER = timedelta(hours=1)
# orion-durable-runs still calls it live. A pause of the body moves a run's deadline later, so it gets a day.
LIVE_LOST_AFTER = timedelta(hours=24)

FAILED = frozenset({"failed", "abandoned"})
TERMINAL = frozenset({"completed", "failed", "cancelled", "abandoned"})

NEEDS_MARK = "NEEDS_JUNIPER:"
_NEEDS = re.compile(r"^[\s>*_`#-]*NEEDS[_ ]JUNIPER\s*:[\s*_`]*(.*?)[\s*_`]*$")
_NO_NEED = re.compile(r"^(?:none|nothing|no|n/?a|-+)[.!]?$", re.IGNORECASE)
# The gate's own note in ``delivery``: the chore's email about its block was accepted, whatever happens to the rest of that delivery.
BLOCK_TOLD = "block_told"
# These end their reply with a line of their own (a pull request, BLOCKED, a verdict), which one more last line would hide.
OWN_LAST_LINE = frozenset({"chore", "letter_chore", "letter_verify"})
# An error text of these runs is not checked for private names (services/orion-hub/scripts/intention_order.py).
_UNCHECKED_ERROR = frozenset({"letter_chore", "letter_verify"})
NEEDS_INSTRUCTION = (
    "If this cannot be finished without something only Juniper can do (a deploy, a merge, a production write, a secret, "
    f"spending, something the Docker door refused), the reply ends with one line: {NEEDS_MARK} what is needed and why. That "
    "line is emailed to her. A reply without it says that nothing is needed from her.")

# How the reply of a run ends. The finding comes first: only the reply's last line is read as a need.
ENDING_INSTRUCTION = (
    f"The reply ends with one line: {FOUND_MARK} in one or two sentences, what this was about and what came of it, in your own "
    "words. Not that it is done, but what you know now or what is different. That line is what comes back to you: Prime sees it, "
    "it stays in your event history, and Juniper reads it in an email. Nothing found, or it did not work, is a finding too.\n\n"
    + NEEDS_INSTRUCTION.replace("the reply ends with one line:", "one more line comes after it:"))


# --- ids and words ------------------------------------------------------------------------------------------------


def _id(kind: str, thought_id: str) -> str:
    return f"{kind}_{hashlib.sha256(thought_id.encode()).hexdigest()[:24]}"


def tell_id(thought_id: str) -> str:
    """The id of a message with no act. One a thought, so a second send finds the first."""
    return _id("tell", thought_id)


def refused_id(thought_id: str) -> str:
    """Not the act id a take-on of that concern would get: the same concern can be taken on later."""
    return _id("refused", thought_id)


def undecided_id(concern_id: str, opened_at: datetime) -> str:
    """One row for each time a concern was held."""
    return _id("undecided", f"{concern_id}@{opened_at.isoformat()}")


def promise_id(concern_id: str) -> str:
    """The one email about a promise that left what Orion holds. From the concern alone, so a second send finds the first."""
    return _id("promise", concern_id)


def clean(text: Any) -> str:
    """What every store takes (``storable``), without the space around it."""
    return storable(str(text or "")).strip()


def needs_juniper(text: str) -> Optional[str]:
    """What the reply says it needs from Juniper, or None. Only the last line that is not empty counts, and it must say something."""
    found = _NEEDS.match(last_line(text))
    ask = found.group(1).strip() if found else ""
    return ask if ask and not _NO_NEED.match(ask) else None


def denver(at: datetime) -> str:
    local = at.astimezone(DENVER)
    return f"{local:%a} {local:%b} {local.day}, {local:%I:%M %p} Denver time".replace(", 0", ", ")


def denver_day(at: datetime) -> str:
    return at.astimezone(DENVER).date().isoformat()


def day_start(now: datetime) -> datetime:
    local = now.astimezone(DENVER)
    return datetime(local.year, local.month, local.day, tzinfo=DENVER)


# --- the budget ----------------------------------------------------------------------------------------------------


def curiosity_now_wait(started_today: int) -> Optional[str]:
    """Why a curiosity run Prime wants now must wait, or None. The only count that stops one; Orion can read it in
    prime_gate_event."""
    if started_today < CURIOSITY_NOW_PER_DAY:
        return None
    return f"{started_today} of {CURIOSITY_NOW_PER_DAY} curiosity runs used today"


# --- the email's life -----------------------------------------------------------------------------------------------

# How orion-notify names a failed send: "<class>: <text>" (services/orion-notify/app/main.py). All of these are raised before the
# message is handed over, or are the mail server's plain no to it. Python's mail client also raises after the hand-over, when only
# the goodbye fails, so every other class is unclear.
_BEFORE_HAND_OVER = frozenset({
    "ConnectionRefusedError", "gaierror", "SMTPConnectError", "SMTPAuthenticationError", "SMTPSenderRefused",
    "SMTPRecipientsRefused", "SMTPDataError"})
_UNREACHABLE = re.compile(r"^OSError: \[Errno (?:101|113)\]")   # network is unreachable, no route to host


def safe_to_retry(detail: Optional[str]) -> bool:
    text = (detail or "").strip()
    return text.split(":", 1)[0] in _BEFORE_HAND_OVER or bool(_UNREACHABLE.match(text))


def status_after(email_status: Optional[str], detail: Optional[str]) -> str:
    """The row's next status, from notify's answer to one send or from notify's own record of it."""
    if email_status == "sent":
        return "sent"
    if email_status == "failed":
        return "pending" if safe_to_retry(detail) else "unknown"
    if email_status in ("skipped", "deferred", "no_email"):
        return "skipped"
    return "unknown"


def status_from_record(tries: Sequence[str], records: Mapping[str, tuple[str, Optional[str]]]) -> str:
    """A stuck or unclear row's status. ``tries``: every try's id, oldest first. ``records``: id -> (status, why) in
    notify_requests. Any try that is recorded as sent means it was sent; else the last one decides."""
    if any(records.get(t, ("", None))[0] == "sent" for t in tries):
        return "sent"
    status, why = records.get(tries[-1], (None, None)) if tries else (None, None)
    return status_after(status, why)


def next_try(tries: int, now: datetime) -> datetime:
    return now + RETRY_AFTER[min(max(tries, 1), len(RETRY_AFTER)) - 1]


# --- how a run ended -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class End:
    state: GateState
    reason: str
    ask: Optional[str] = None
    # Something else already emails Juniper about this same end.
    told_by: Optional[str] = None
    # What the run found, in Orion's words (orion/prime/found.py).
    found: Optional[str] = None


def carry_text(run: Mapping[str, Any]) -> str:
    step = (run.get("harness_steps") or {}).get(INTENTION_CARRY_STEP_KEY) or {}
    return clean(step.get("text"))


def asked_for_found(source: Optional[str]) -> bool:
    """Whether a run of this source is asked for a FOUND line. The prompt and the close both ask this, so nobody is shown the start
    of a reply as what a run found when the run was never asked."""
    return source is not None and source not in OWN_LAST_LINE


def run_found(source: Optional[str], run: Optional[Mapping[str, Any]]) -> Optional[str]:
    """What a finished take-on run found, or None. A chore, a letter fix and its check end with a line of their own, which their
    record already carries."""
    if not run or run.get("status") != "completed" or not asked_for_found(source):
        return None
    return finding(carry_text(run))


GRANT_EVENT = "run.resource_granted"


def gpu_at(run: Optional[Mapping[str, Any]]) -> Optional[datetime]:
    """When the run first got the GPU, from its own history, or None while it has not."""
    for event in (run or {}).get("history") or ():
        if isinstance(event, Mapping) and event.get("event") == GRANT_EVENT:
            try:
                at = datetime.fromisoformat(str(event.get("generated_at")).replace("Z", "+00:00"))
            except ValueError:
                continue
            return at if at.tzinfo is not None else None
    return None


# The run did its work; only the saving of its reply is not known. It has a state of its own, so the email and the page
# do not depend on these words.
UNCONFIRMED = "the reply was sent to the chat, and it was never confirmed that it was saved there"


def end_of_run(source: Optional[str], run: Optional[Mapping[str, Any]], *, now: datetime, deadline_at: Optional[datetime],
               delivered: Optional[tuple[str, str]] = None) -> Optional[End]:
    """How an act's run ended, or None while it has not. ``run``: GET /runs/<id>, None when orion-durable-runs knows none.
    ``delivered``: (status, detail) of the deliver route's answer for it, when that has come."""
    late = deadline_at is not None and now >= deadline_at + LOST_AFTER
    status = str((run or {}).get("status") or "")
    if status not in TERMINAL:
        late = late and (run is None or now >= deadline_at + LIVE_LOST_AFTER)
        said = "orion-durable-runs has no record of it" if run is None else f"its last recorded state is {status or 'unknown'}"
        return End("lost", f"the run is past its deadline and has no recorded end; {said}") if late else None
    if status == "cancelled":
        return End("stopped", "the run was cancelled")
    if status in FAILED:
        error = "" if source in _UNCHECKED_ERROR else clean(run.get("error"))
        return End("did_not_work", f"the run ended {status}" + (f": {error}" if error else ""))
    text = carry_text(run)
    if not text:
        return End("did_not_work", "the run finished with no reply")
    found = run_found(source, run)
    if source not in OWN_LAST_LINE:
        ask = needs_juniper(text)
        if ask:
            return End("needs_juniper", "the reply says it needs something from Juniper", ask=ask, found=found)
    answer, detail = delivered or ("", "")
    if source == "chore":
        said = read_carry_reply(text)
        if said["kind"] == "blocked":
            # The chore's own email goes out as its reply is delivered. With no delivery there was none, and this one goes.
            told = answer in ("already_delivered", BLOCK_TOLD)
            if not (told or late or answer in ("failed", "refused")):
                return None
            return End("did_not_work", f"the chore is blocked: {said['reason'] or 'no reason given'}",
                       told_by="the chore's own email about the block" if told else None)
        if said["kind"] == "unclear":
            return End("did_not_work", "the turn ended without a pull request or a block")
    if answer in ("failed", "refused"):
        return End("did_not_work", f"the reply could not be used: {detail or answer}")
    if source == "letter_chore" and answer and detail.startswith(("blocked:", "unclear:")):
        return End("did_not_work", detail)
    if answer == "already_delivered":
        return End("done", detail or "the reply is where it belongs", found=found)
    if answer == "published":
        # On its way, and not proof (IntentionDeliverResultV1). Prime asks again until the row is there, and gives up at its deadline.
        return End("not_confirmed", UNCONFIRMED, found=found) if late else None
    # Finished, and Prime has not asked Hub to put the reply anywhere yet.
    # Never told as a failure: a delivery whose record was lost looks the same.
    return End("done", "the run finished; there is no record of where its reply went", found=found) if late else None


# --- what Prime still has to tell Hub ------------------------------------------------------------------------------------

STATE_KEY = "orion:prime:gate"
MAX_PENDING = 200


class PrimeGateStateV1(BaseModel):
    """Saved in Redis before anything is sent, in a key of its own, so an older image still loads Prime's other records."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["prime.gate_state.v1"] = "prime.gate_state.v1"
    pending: list[PrimeGateRequestV1] = Field(default_factory=list)
    # act id -> what Orion wrote to Juniper about that take-on, until Hub says it is stored.
    words: dict[str, PrimeGateWordsV1] = Field(default_factory=dict)


def queue(st: PrimeGateStateV1, req: PrimeGateRequestV1) -> tuple[PrimeGateStateV1, list[PrimeGateRequestV1]]:
    """(the state with it, what had to go). Past MAX_PENDING the refused moves go first: they are a record, not a message."""
    pending = [*(p for p in st.pending if (p.gate_id, p.what) != (req.gate_id, req.what)), req]
    gone = []
    while len(pending) > MAX_PENDING:
        out = next((p for p in pending if p.what == "refused"), pending[0])
        pending.remove(out)
        gone.append(out)
    return st.model_copy(update={"pending": pending}), gone


# --- the frame --------------------------------------------------------------------------------------------------------

FRAME_HEADER = "WHAT YOU TOLD JUNIPER TODAY (Denver day)"


def frame_lines(today: Optional[PrimeGateTodayV1], error: Optional[str]) -> list[str]:
    """Both counts, side by side: gate emails do not move the number that paces Orion's messages, so they are said here."""
    if today is None:
        return [f"(unavailable: {error or 'not read'})"]
    return [f"emails about your acts and from you: {today.emails_sent} (no limit, and they do not count on the chat limit)",
            *([f"emails to Juniper in the last 14 days that Hub can not say arrived: {today.emails_unclear}, of which today and yesterday: {today.emails_unclear_recent}"] if today.emails_unclear else []),
            f"chat messages that count on the daily limit: {today.chat_sends_on_the_cap}"]


__all__ = ["BLOCK_TOLD", "CURIOSITY_NOW_PER_DAY", "DENVER", "DOUBT_AFTER", "EMAILS_PER_HOUR", "End", "ENDING_INSTRUCTION", "FRAME_HEADER", "GRANT_EVENT", "HOUR", "NEEDS_INSTRUCTION",
           "NEEDS_MARK", "OWN_LAST_LINE", "PrimeGateStateV1", "STATE_KEY", "queue", "SAME_NEED", "STUCK_AFTER", "TERMINAL", "TRY_FOR", "UNCONFIRMED", "asked_for_found", "carry_text", "clean", "curiosity_now_wait",
           "day_start", "denver", "end_of_run", "frame_lines", "gpu_at", "needs_juniper", "next_try", "refused_id", "run_found", "safe_to_retry",
           "status_after", "status_from_record", "tell_id"]
