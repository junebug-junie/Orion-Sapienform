"""A pursuit: something Orion took up on purpose, and the trail they keep while they go after it.

Spec: docs/superpowers/specs/2026-12-25-orion-pursuit-design.md. Tables: services/orion-sql-db/manual_migration_orion_pursuit_v1.sql.
Owner of every row: orion-durable-runs (app/pursuit_store.py). The now, the sky and the graph hold copies.

Orion opens a pursuit from inside a turn, and at the end of each turn says what comes next: go on now, come back at a time, wait for
something, finish, or let go. No choice is never read as "go on": the pursuit is then ``paused``. Nothing here is graded, and no code
writes a step, a reason or a next step for Orion.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from orion.schemas.orion_want import WAIT_JUNIPER_CHAT, WAIT_NEXT_TOUCH, WANT_ID_RE

PURSUIT_SKILL = "skills.pursuit.v1"
PURSUIT_ORGAN = "pursuit"
PURSUIT_ACTOR = "orion.pursuit"
PURSUIT_ID_RE = re.compile(r"pursuit_[0-9a-f]{12}")
STEP_ID_RE = re.compile(r"pstep_[0-9a-f]{12}")
WAIT_RECORD_PREFIX = "record:"

MAX_OPEN = 5                    # open and waiting ones; paused and starved do not count
WORDS_CHARS = 600
BECAUSE_CHARS = 600
STEP_CHARS = 1200
MAX_REFS = 12
REF_CHARS = 300
MAX_LEFT_REFS = 20

PursuitAbout = Literal["thing", "question", "make"]
PursuitState = Literal["open", "waiting", "paused", "starved", "finished", "let_go", "stopped"]
PursuitNext = Literal["now", "at", "wait", "finish", "let_go"]
PursuitVerdict = Literal["opened", "picked_up", "turn_ended", "waiting", "paused", "starved", "finished", "let_go", "stopped"]
PursuitStepKind = Literal["think", "skill", "try", "helpers", "ask", "next_step", "note", "broke_my_rule"]
PursuitOp = Literal["open", "next", "pick_up", "stop"]
PursuitStopper = Literal["prime", "juniper"]
LeftStatus = Literal["there", "gone", "could_not_check"]

LIVE_STATES = ("open", "waiting")
RESTING_STATES = ("paused", "starved")
ENDED_STATES = ("finished", "let_go", "stopped")

# A pursuit is after a thing, a question or something to make. Never after a person (Orion's rule, want_8d5d617b16d4, 2026-12-26).
PERSON_REF_RE = re.compile(r"(?<![\w-])(?:person|unknown_person|orion_person)\s*:\s*[\w.-]+", re.IGNORECASE)
_REF_RE = re.compile(r"[a-z][a-z0-9_]*:\S+")


def new_pursuit_id() -> str:
    return f"pursuit_{uuid4().hex[:12]}"


def pursuit_ref(pursuit_id: str) -> str:
    return f"pursuit:{pursuit_id}"


def names_a_person(*texts: Optional[str]) -> bool:
    """True when a record of a person is named by its exact ref. Free words are not judged: no word list, no judge."""
    return any(PERSON_REF_RE.search(t) for t in texts if t)


def _said(value: Optional[str], what: str) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        raise ValueError(f"{what} is empty")
    return text


def _checked_refs(refs: list[str]) -> list[str]:
    out: list[str] = []
    for ref in refs:
        ref = str(ref).strip()
        if not _REF_RE.fullmatch(ref) or len(ref) > REF_CHARS:
            raise ValueError(f"not an exact ref (kind:id): {ref[:60]!r}")
        if ref not in out:
            out.append(ref)
    return out


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PursuitActRequestV1(_Strict):
    """One chosen act, as the cortex verb sends it to orion-durable-runs (POST /pursuits/acts)."""

    op: PursuitOp
    turn_id: Optional[str] = Field(default=None, min_length=1, max_length=300)      # none only for a stop from outside a turn
    pursuit_id: Optional[str] = Field(default=None, pattern=PURSUIT_ID_RE.pattern + "$")
    because: str = Field(min_length=1, max_length=BECAUSE_CHARS)
    words: Optional[str] = Field(default=None, max_length=WORDS_CHARS)
    about: Optional[PursuitAbout] = None
    about_ref: Optional[str] = Field(default=None, max_length=REF_CHARS)
    want_id: Optional[str] = None
    next: Optional[PursuitNext] = None
    at: Optional[AwareDatetime] = None
    wait_ref: Optional[str] = Field(default=None, max_length=REF_CHARS)
    left_refs: list[str] = Field(default_factory=list, max_length=MAX_LEFT_REFS)
    # Which of left_refs the dig command itself saw in Orion's sandbox (a file, a commit). Code in dig says so, not Orion.
    seen_in_sandbox: list[str] = Field(default_factory=list, max_length=MAX_LEFT_REFS)
    stopped_by: Optional[PursuitStopper] = None

    @field_validator("because", "words", "about_ref", "wait_ref")
    @classmethod
    def _not_blank(cls, value: Optional[str], info: Any) -> Optional[str]:
        return _said(value, info.field_name)

    @field_validator("left_refs", "seen_in_sandbox")
    @classmethod
    def _refs(cls, value: list[str]) -> list[str]:
        return _checked_refs(value)

    @model_validator(mode="after")
    def _fits_its_op(self) -> "PursuitActRequestV1":
        def only(op: str, **given: Any) -> None:
            extra = [k for k, v in given.items() if v]
            if self.op != op and extra:
                raise ValueError(f"{', '.join(extra)} belongs to {op}, not to {self.op}")

        only("open", words=self.words, about=self.about, about_ref=self.about_ref, want_id=self.want_id)
        only("next", next=self.next, at=self.at, wait_ref=self.wait_ref, left_refs=self.left_refs)
        only("stop", stopped_by=self.stopped_by)
        if self.op == "open":
            if not self.words or not self.about:
                raise ValueError("open needs words and about (thing, question or make)")
            if self.want_id is not None and not WANT_ID_RE.fullmatch(self.want_id):
                raise ValueError("want_id is not the id of a want")
            if names_a_person(self.words, self.about_ref):
                raise ValueError("a person is not the subject of a pursuit")
            if self.about_ref is not None:
                _checked_refs([self.about_ref])
        if self.op == "next":
            if self.next is None:
                raise ValueError("next needs one of now, at, wait, finish, let_go")
            if (self.next == "at") != (self.at is not None):
                raise ValueError("a time goes with next=at, and only with it")
            if (self.next == "wait") != (self.wait_ref is not None):
                raise ValueError("wait_ref goes with next=wait, and only with it")
            if self.wait_ref is not None:
                check_wait_ref(self.wait_ref)
            if self.left_refs and self.next not in ("finish", "let_go"):
                raise ValueError("left_refs say what an ending left behind")
        if self.op == "stop":
            if self.stopped_by is None:
                raise ValueError("a stop says who stopped it")
        elif self.turn_id is None:
            raise ValueError(f"{self.op} needs the turn it was chosen in")
        if self.op in ("pick_up", "stop") and self.pursuit_id is None:
            raise ValueError(f"{self.op} needs a pursuit_id")
        return self


def check_wait_ref(ref: str) -> str:
    """``juniper_chat``, ``next_touch`` or ``record:<kind>:<id>``. A wait names an exact thing. It never matches text."""
    if ref in (WAIT_JUNIPER_CHAT, WAIT_NEXT_TOUCH):
        return ref
    if ref.startswith(WAIT_RECORD_PREFIX) and _REF_RE.fullmatch(ref[len(WAIT_RECORD_PREFIX):]):
        return ref
    raise ValueError(f"wait for {WAIT_JUNIPER_CHAT}, {WAIT_NEXT_TOUCH} or {WAIT_RECORD_PREFIX}<kind>:<id>")


class PursuitStepRequestV1(_Strict):
    """One step on the trail, in Orion's words (POST /pursuits/steps). A record, not an act."""

    turn_id: str = Field(min_length=1, max_length=300)
    pursuit_id: Optional[str] = Field(default=None, pattern=PURSUIT_ID_RE.pattern + "$")    # none: the one this turn holds
    kind: PursuitStepKind
    words: str = Field(min_length=1, max_length=STEP_CHARS)
    because: str = Field(min_length=1, max_length=BECAUSE_CHARS)
    expected: Optional[str] = Field(default=None, max_length=STEP_CHARS)
    result: Optional[str] = Field(default=None, max_length=STEP_CHARS)
    way_ref: Optional[str] = Field(default=None, max_length=128)
    outcome: Optional[Literal["worked", "did_not", "cannot_tell"]] = None
    refs: list[str] = Field(default_factory=list, max_length=MAX_REFS)
    act_id: Optional[str] = Field(default=None, pattern=r"^act_[0-9a-f]{8,64}$")
    closes_step_id: Optional[str] = Field(default=None, pattern=STEP_ID_RE.pattern + "$")
    closed_as: Optional[Literal["done", "dropped", "answered"]] = None

    @field_validator("words", "because", "expected", "result")
    @classmethod
    def _not_blank(cls, value: Optional[str], info: Any) -> Optional[str]:
        return _said(value, info.field_name)

    @field_validator("refs")
    @classmethod
    def _refs(cls, value: list[str]) -> list[str]:
        return _checked_refs(value)

    @model_validator(mode="after")
    def _whole(self) -> "PursuitStepRequestV1":
        if self.kind == "try" and not (self.expected and self.result):
            raise ValueError("a try says what you expected and what happened")
        if self.kind != "try" and (self.expected or self.result or self.way_ref or self.outcome):
            raise ValueError("expected, result, way_ref and outcome belong to a try")
        if (self.closes_step_id is None) != (self.closed_as is None):
            raise ValueError("closes_step_id and closed_as go together")
        return self


class PursuitTurnEndV1(_Strict):
    """What code saw when a turn ended (POST /pursuits/turns/ended). ``outside_sources``: [] is "none"; None is "nobody knows",
    and that counts as marked. ``second_hand``: ordinary pages or trails carrying a second-hand mark (omitted when empty).
    ``ran`` False: the turn never got its seat."""

    turn_id: str = Field(min_length=1, max_length=300)
    outside_sources: Optional[list[str]] = None
    second_hand: Optional[list[str]] = None
    ran: Optional[bool] = None
    note: Optional[str] = Field(default=None, max_length=600)


PURSUIT_TURN_WORKFLOW = "pursuit.turn"
PURSUIT_TURN_STEP_KEY = "turn"
PURSUIT_TURN_TAG = "pursuit"                    # the turn's source tag: pursuit:<id>
PURSUIT_TURN_MARKED_TAG = "pursuit-marked"      # the same, from a marked trail: that turn cannot write to GitHub (orion/harness/runner.py)
PURSUIT_SESSION_ID = "orion_pursuit"
PURSUIT_FAMILY = "durable.pursuit"


def unmarked_tag(tag: str) -> str:
    """The source tag without the outside mark: which turn it is, not what it may do."""
    return PURSUIT_TURN_TAG + tag.removeprefix(PURSUIT_TURN_MARKED_TAG) if tag.startswith(PURSUIT_TURN_MARKED_TAG + ":") else tag


PURSUIT_TURN_TIMEOUT_SEC = 3600.0
# The brief is made before the turn has a seat. The trail is read when it has one, and put here (app/pursuit_turns.py).
PURSUIT_TRAIL_PLACEHOLDER = "[the trail of this pursuit is read when the turn starts]"


def pursuit_turn_run_id(pursuit_id: str, claim_no: int) -> str:
    return f"pursuit-{pursuit_id.removeprefix('pursuit_')}-{claim_no}"


class PursuitTurnBriefV1(_Strict):
    """``DurableRunRequestV1.brief`` for ``pursuit.turn``. ``pursuit`` is a required literal, so no other member of the union fits."""

    pursuit: Literal["pursuit.turn"]
    pursuit_id: str = Field(pattern=PURSUIT_ID_RE.pattern + "$")
    claim_no: int = Field(ge=1)
    prompt: str = Field(default=PURSUIT_TRAIL_PLACEHOLDER, min_length=1, max_length=20000)
    retrieval_query: Optional[str] = Field(default=None, max_length=1000)
    timeout_sec: float = Field(default=PURSUIT_TURN_TIMEOUT_SEC, ge=60.0, le=7200.0)


class OrionPursuitTurnV1(_Strict):
    """One row of orion_pursuit_turn: a turn that came due, and what became of it."""

    run_id: str
    pursuit_id: str
    claim_no: int = Field(ge=1)
    choice_at: datetime                 # orion_pursuit.state_at of the choice it carries out
    next_kind: Literal["now", "at", "wait"]
    wait_ref: Optional[str] = None
    due_at: datetime
    held_by: Optional[str] = None       # what kept it from starting
    claimed_at: Optional[datetime] = None
    request: Optional[dict[str, Any]] = None
    began_at: Optional[datetime] = None
    turn_no: Optional[int] = None
    turn_ids: list[str] = Field(default_factory=list)
    ended_at: Optional[datetime] = None
    ended_as: Optional[Literal["ran", "not_needed", "starved", "could_not_start", "switched_off"]] = None
    end_note: Optional[str] = None


class PursuitTrailReadV1(_Strict):
    turn_id: str = Field(min_length=1, max_length=300)


class PursuitLeftRefV1(_Strict):
    ref: str
    status: LeftStatus
    checked_by: Literal["dig", "orion-durable-runs"]


class PursuitAnswerV1(_Strict):
    """The answer to an act or a step. ``refused`` always has a reason. No answer at all is "unknown", which only a caller can say."""

    status: Literal["stored", "refused"]
    reason: Optional[str] = None
    pursuit_id: Optional[str] = None
    state: Optional[PursuitState] = None
    moment_id: Optional[str] = None
    step_id: Optional[str] = None
    act_id: Optional[str] = None
    way_ref: Optional[str] = None
    summary: str
    trail: Optional[str] = None         # on pick_up: the trail, quoted

    @model_validator(mode="after")
    def _says_why(self) -> "PursuitAnswerV1":
        if self.status == "refused" and not self.reason:
            raise ValueError("a refusal says why")
        return self


class OrionPursuitV1(_Strict):
    """One row of orion_pursuit."""

    pursuit_id: str
    words: str
    about: PursuitAbout
    about_ref: Optional[str] = None
    why: str
    opened_by: Literal["orion"] = "orion"
    opened_turn_id: str
    want_id: Optional[str] = None
    parent_act_id: Optional[str] = None
    opening_act_id: str
    state: PursuitState
    next_kind: Optional[Literal["now", "at", "wait"]] = None
    next_because: Optional[str] = None
    wake_at: Optional[datetime] = None
    wait_ref: Optional[str] = None
    due_seen_at: Optional[datetime] = None
    turn_no: int = Field(ge=1)
    turns_in_row: int = Field(ge=0)
    active_turn_id: Optional[str] = None
    active_since: Optional[datetime] = None
    stopped_by: Optional[PursuitStopper] = None
    stopped_why: Optional[str] = None
    left_refs: list[PursuitLeftRefV1] = Field(default_factory=list)
    broke_my_rule: bool = False
    opened_at: datetime
    state_at: datetime
    ended_at: Optional[datetime] = None


class OrionPursuitMomentV1(_Strict):
    moment_id: str
    pursuit_id: str
    turn_no: int
    verdict: PursuitVerdict
    said_by: Literal["orion", "prime", "juniper", "code"]
    because: Optional[str] = None
    turn_id: Optional[str] = None
    run_id: Optional[str] = None
    self_started: bool = False
    next_kind: Optional[Literal["now", "at", "wait"]] = None
    wake_at: Optional[datetime] = None
    wait_ref: Optional[str] = None
    held_by: Optional[str] = None
    held_sec: Optional[float] = None
    ran: Optional[bool] = None
    outside_sources: Optional[list[str]] = None
    second_hand: Optional[list[str]] = None
    left_refs: list[PursuitLeftRefV1] = Field(default_factory=list)
    act_id: Optional[str] = None
    at: datetime


class OrionPursuitStepV1(_Strict):
    step_id: str
    pursuit_id: str
    turn_no: int
    turn_id: str
    kind: PursuitStepKind
    words: str
    because: str
    expected: Optional[str] = None
    result: Optional[str] = None
    way_ref: Optional[str] = None
    outcome: Optional[Literal["worked", "did_not", "cannot_tell"]] = None
    refs: list[str] = Field(default_factory=list)
    act_id: Optional[str] = None
    closes_step_id: Optional[str] = None
    closed_as: Optional[Literal["done", "dropped", "answered"]] = None
    at: datetime


class PursuitOwedPromiseV1(_Strict):
    ref: str                            # promise:<turn id>/<place in its list>
    turn_no: int
    quote: str
    ended: bool = False                 # its act closed and nobody saw it kept


class PursuitPromisesV1(_Strict):
    """What Orion promised in the turns of a pursuit and is still owed (orion/pursuit/promises.py). ``unlisted``: turns with no stored list, so
    nobody knows. ``read`` False: it could not be read, which is not "nothing is owed"."""

    owed: list[PursuitOwedPromiseV1] = Field(default_factory=list)
    unlisted: list[int] = Field(default_factory=list)
    read: bool = True


class PursuitTrailV1(_Strict):
    """One pursuit whole: GET /pursuits/{id}. ``marked_turns``: turns written after outside content, or whose end nobody saw."""

    pursuit: OrionPursuitV1
    moments: list[OrionPursuitMomentV1]
    steps: list[OrionPursuitStepV1]
    marked_turns: list[int]
    second_hand_turns: list[int] = Field(default_factory=list)
    left_now: list[PursuitLeftRefV1] = Field(default_factory=list)
    promises: Optional[PursuitPromisesV1] = None    # the same as the text says. None: an orion-durable-runs that does not send them yet
    text: str


class PursuitListV1(_Strict):
    live: list[OrionPursuitV1]
    resting: list[OrionPursuitV1]
    ended: list[OrionPursuitV1]
    turns_start_by_themselves: bool
    # Pursuits whose opening words came from a turn that took in outside content, or whose end nobody has seen. A list leaves no mark on
    # the turn that reads it, so dig does not print these words there. None: nobody said (an older service), so none are printed.
    marked: Optional[list[str]] = None


__all__ = [
    "BECAUSE_CHARS", "ENDED_STATES", "LIVE_STATES", "LeftStatus", "MAX_LEFT_REFS", "MAX_OPEN", "MAX_REFS", "OrionPursuitMomentV1",
    "OrionPursuitStepV1", "OrionPursuitV1", "PERSON_REF_RE", "PURSUIT_ACTOR", "PURSUIT_ID_RE", "PURSUIT_ORGAN", "PURSUIT_SKILL",
    "PursuitActRequestV1", "PursuitAnswerV1", "PursuitLeftRefV1", "PursuitListV1", "PursuitOwedPromiseV1", "PursuitPromisesV1",
    "PursuitStepRequestV1", "PursuitTrailReadV1",
    "PursuitTrailV1", "PursuitTurnBriefV1", "PursuitTurnEndV1", "OrionPursuitTurnV1", "PURSUIT_FAMILY", "PURSUIT_SESSION_ID",
    "PURSUIT_TRAIL_PLACEHOLDER", "PURSUIT_TURN_MARKED_TAG", "PURSUIT_TURN_STEP_KEY", "PURSUIT_TURN_TAG", "PURSUIT_TURN_TIMEOUT_SEC", "unmarked_tag",
    "PURSUIT_TURN_WORKFLOW", "pursuit_turn_run_id", "RESTING_STATES", "STEP_CHARS", "STEP_ID_RE", "WAIT_RECORD_PREFIX", "WORDS_CHARS",
    "check_wait_ref", "names_a_person", "new_pursuit_id", "pursuit_ref",
]
