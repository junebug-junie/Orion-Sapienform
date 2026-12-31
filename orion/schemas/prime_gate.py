"""What passes between Prime (orion-mind) and the gate in Hub (design
docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md).

    a take-on       Prime --IntentionOrderV1.gate (PrimeGateNoticeV1)--> Hub, answered in IntentionOrderResultV1.gate
    everything else Prime --PrimeGateRequestV1 (POST PRIME_GATE_PATH)--> Hub --PrimeGateResultV1-->

Both sides refuse unknown fields, so words that nobody reads cannot vanish quietly. The answer says how many characters of
Orion's words Hub stored, and Prime compares. HTTP only, no bus channel. Deploy orion-hub before orion-mind: an older Hub
answers 404 (or 422 to an order with ``gate``), and Prime keeps the request and sends it again.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from orion.refs import MAX_REFS, RefV1
from orion.schemas.curiosity_focus import FOCUS_QUESTION_MAX_CHARS

PRIME_GATE_PATH = "/api/prime/gate"
PRIME_GATE_TODAY_PATH = "/api/prime/gate/today"
# Whether a curiosity run can start now, and what became of the ones Prime asked for. An older Hub answers 404: nothing is offered.
PRIME_GATE_CURIOSITY_PATH = "/api/prime/gate/curiosity"

GateState = Literal["waiting", "starting", "needs_juniper", "refused", "done", "did_not_work", "lost", "stopped",
                    "undecided", "promise_left", "not_confirmed"]
# starting: accepted, and waits for the GPU. working: it has the GPU.
GateStep = Literal["starting", "waiting", "working", "needs_juniper", "did_not_work", "done", "message"]
TAKE_ON, CURIOSITY_NOW, TELL_JUNIPER = "take_on", "curiosity_now", "tell_juniper"
# Not acts: a promise to Juniper that left what Orion holds (one email), and a concern that left with no decision (a row, no email).
PROMISE, UNDECIDED = "promise", "undecided"
# A held concern that left with its time run out although Orion had decided: what was chosen could not go. The kind says it, for any
# reader of the rows; ``reason`` is only for people.
CHOICE_REFUSED = "choice_refused"
# Not acts of Prime's: Orion opened a pursuit, or asked Juniper something on its trail. Hub writes both from what is stored already
# (services/orion-hub/scripts/prime_gate_pursuits.py), so nobody asks the gate for one and neither is in GATE_KINDS.
PURSUIT, PURSUIT_ASK = "pursuit", "pursuit_ask"
# What the gate can answer for.
GATE_KINDS = (TAKE_ON, CURIOSITY_NOW, TELL_JUNIPER)
GATE_ID_PATTERN = r"^[A-Za-z0-9_.:-]{6,200}$"


def storable(text: str) -> str:
    """Text that Redis, JSON and Postgres all take. A NUL goes, two halves of one emoji are joined, and a half on its own becomes
    U+FFFD. Nothing else is changed."""
    return text.replace("\x00", "").encode("utf-16", "surrogatepass").decode("utf-16", "replace")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("*", mode="before")
    @classmethod
    def _storable(cls, value: object) -> object:
        """What cannot be saved would be sent again for ever, and nobody would be told."""
        return storable(value) if isinstance(value, str) else value


class PrimeGateWordsV1(_Model):
    """What Orion wrote to Juniper, whole."""

    subject: Optional[str] = Field(default=None, max_length=300)
    text: str = ""


class PrimeGateNoticeV1(_Model):
    """What Hub needs to tell Juniper about a take-on, beside the order itself."""

    thought_id: str = Field(min_length=1, max_length=200)
    # The concern's own words, for the subject line when Orion gave none.
    concern_name: Optional[str] = Field(default=None, max_length=300)
    to_juniper: Optional[PrimeGateWordsV1] = None
    # Why this order must not start now, from Prime's own record of what is running (orion/prime/intention.py
    # ``general_wait``), in the third person because Juniper reads it. None: it may start.
    waits_for: Optional[str] = Field(default=None, max_length=300)


class PrimeGateAnswerV1(_Model):
    """What the gate did with an order. ``stored`` False: the act went on without a record, and ``detail`` says why."""

    stored: bool
    state: Optional[GateState] = None
    to_juniper_chars: int = Field(default=0, ge=0)
    detail: Optional[str] = Field(default=None, max_length=300)


class PrimeGateQuestionV1(_Model):
    """The one question a curiosity run is asked for, whole. The same bounds as a queued one (orion/curiosity/focus.py)."""

    question: str = Field(min_length=1, max_length=FOCUS_QUESTION_MAX_CHARS)
    why: str = Field(min_length=1, max_length=FOCUS_QUESTION_MAX_CHARS)
    refs: list[RefV1] = Field(default_factory=list, max_length=MAX_REFS)


class PrimeGateRequestV1(_Model):
    """``what``: ``start`` an act (``tell_juniper`` and ``curiosity_now``: a take-on is ordered at INTENTION_ORDER_PATH), or say that one
    was ``refused``, is ``waiting`` by Prime's own choice, has ``started`` while Hub could not record it (its order was answered with
    ``stored`` False), or ``ended`` before a run could say so. ``promise_left``: a promise Orion made to Juniper in a chat left what Orion holds
    and was not kept, by whatever road (orion/prime/decide.py)."""

    schema_version: Literal["prime.gate.v1"] = "prime.gate.v1"
    gate_id: str = Field(pattern=GATE_ID_PATTERN)
    what: Literal["start", "refused", "waiting", "started", "ended", "promise_left"]
    # Free text: an act Hub does not know is refused with a row, not lost in a parse error.
    kind: str = Field(min_length=1, max_length=40)
    actor: str = Field(default="prime", min_length=1, max_length=40)
    thought_id: str = Field(min_length=1, max_length=200)
    act_id: Optional[str] = Field(default=None, max_length=200)
    concern_id: Optional[str] = Field(default=None, max_length=64)
    concern_name: Optional[str] = Field(default=None, max_length=300)
    event_ref: Optional[str] = Field(default=None, max_length=500)
    beside_move: bool = False
    why: Optional[str] = Field(default=None, max_length=600)
    reason: Optional[str] = Field(default=None, max_length=1000)
    to_juniper: Optional[PrimeGateWordsV1] = None
    # ``started``: the run, as the order named it.
    source: Optional[str] = Field(default=None, max_length=40)
    run_id: Optional[str] = Field(default=None, max_length=80)
    deadline_at: Optional[AwareDatetime] = None
    # ``ended``: Orion let it go (no email), or it could not be carried out (one email).
    let_go: bool = False
    # ``start`` of ``curiosity_now`` only. Left out of every other request, so an older Hub still reads those.
    curiosity: Optional[PrimeGateQuestionV1] = None
    # When Prime decided it. A request can be sent again much later.
    at: AwareDatetime


class PrimeGateResultV1(_Model):
    gate_id: str
    # stored: the row is there (now, or from an earlier send). unavailable: send it again.
    status: Literal["stored", "unavailable"]
    state: Optional[GateState] = None
    to_juniper_chars: int = Field(default=0, ge=0)
    detail: Optional[str] = Field(default=None, max_length=300)


class PrimeGateRunNowAskV1(_Model):
    """One run Prime asked for, as Hub has it now."""

    gate_id: str
    # The question's id in curiosity_focus_request. None: it was taken back before Hub had it.
    focus_id: Optional[str] = None
    state: GateState
    reason: Optional[str] = None
    run_id: Optional[str] = None


class PrimeGateCuriosityV1(_Model):
    """Whether a curiosity run can start now. ``why_not``: it cannot be asked for at all. ``hold``: one asked for now would wait, in plain
    words, as far as the quick checks can say. ``asks``: the ones of the last days, newest first."""

    enabled: bool
    why_not: Optional[str] = Field(default=None, max_length=300)
    per_day: int = Field(ge=0)
    started_today: int = Field(ge=0)
    hold: Optional[str] = Field(default=None, max_length=300)
    asks: list[PrimeGateRunNowAskV1] = Field(default_factory=list)


class PrimeGateTodayV1(_Model):
    """Today's two counts for Prime's frame, side by side."""

    day: str
    emails_sent: int = Field(ge=0)
    # Of the last 14 days, as on Juniper's page: no clear answer, never sent in 24 hours, or held by orion-notify's rules. Not the ones
    # that were not sent because gate emails are switched off.
    emails_unclear: int = Field(default=0, ge=0)
    emails_unclear_recent: int = Field(default=0, ge=0)   # of these, today's and yesterday's
    chat_sends_on_the_cap: int = Field(ge=0)


__all__ = ["CHOICE_REFUSED", "CURIOSITY_NOW", "GATE_ID_PATTERN", "GATE_KINDS", "GateState", "GateStep", "PRIME_GATE_CURIOSITY_PATH", "PRIME_GATE_PATH",
           "PRIME_GATE_TODAY_PATH", "PrimeGateAnswerV1", "PrimeGateCuriosityV1", "PrimeGateNoticeV1", "PrimeGateQuestionV1", "PrimeGateRequestV1",
           "PrimeGateResultV1", "PrimeGateRunNowAskV1", "PrimeGateTodayV1", "PrimeGateWordsV1", "PURSUIT", "PURSUIT_ASK", "TAKE_ON", "TELL_JUNIPER",
           "storable"]
