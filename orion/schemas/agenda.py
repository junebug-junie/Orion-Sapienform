"""The work agenda: what the processes found, the threads it forms, and what Prime answered (issue #5158, Stage D).

Contract: docs/superpowers/plans/2026-12-16-prime-presence-stage-d-build.md. Design:
docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, sections 7 to 9. The rules are in orion/prime/agenda.py and
orion/exploration/direction.py.

orion-mind is the only writer of the key ``PRIME_AGENDA_KEY`` (one ``PrimeAgendaV1``). orion-explorer reads it before every step.
orion-durable-runs copies each changed item to the table ``prime_agenda_item``. A finding's content stays in ``exploration_finding``:
an item holds its id, and the refs the thread rules compare.

Every shape ignores fields it does not know, so a newer writer never blanks an older reader. A field whose absence would read as "nothing
there" has no default: the writer must say it. Every ref is the one ``kind:id`` form of ``orion.refs.canonical_ref``.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_serializer, model_validator

from orion.schemas.exploration import Domain, FindingKind
from orion.schemas.exploration_commission import CLAIM_CAP, FINDINGS_MAX, QUESTION_CAP, RECORDS_MAX, CommissionAsk, Line

PRIME_AGENDA_KEY = "orion:prime:agenda"
PRIME_AGENDA_CHANNEL = "orion:prime:agenda"
PRIME_AGENDA_KIND = "prime.agenda.changed.v1"
EXPLORATION_FINDING_CHANNEL = "orion:exploration:finding"
EXPLORATION_FINDING_KIND = "exploration.finding.stored.v1"

# How the answers name the things they are about, beside a plain start ref.
THREAD_REF = "thread:"                  # thread:<thread_id>
CHAIN_REF = "work_chain:"               # work_chain:<chain_id>
REQUEST_REF = "prime_request:"          # prime_request:<request_id>, also exploration_work.asked_by of a commissioned look

# Caps. What a cap drops is counted in ``PrimeAgendaV1.dropped`` under the name in brackets.
OPEN_ITEMS_MAX = 100        # [open_items] open findings and requests
CLOSED_ITEMS_MAX = 400      # [closed_items] kept for the recorder and so that an answered finding does not come back
THREADS_MAX = 150           # [threads]
SUPPORTS_MAX = 60           # findings on one thread. A full thread takes no more; the next finding starts its own
LOOKS_MAX = 60              # [looks]
LOOKS_OPEN_MAX = 5          # looks Prime asked for that have not ended
WORK_MAX = 40               # [work] investigations and reviews Prime asked for
DIRECTIONS_MAX = 100        # [directions]
REFUSALS_MAX = 50           # [refused]
SPLITS_MAX = 20             # [splits] splits one thread remembers
LOOKED_AT_MAX = 2000        # [looked_at] ids each of ``joined`` and ``left_off`` remembers
FINDINGS_PAGE_MAX = 500     # entries of one GET /exploration/findings
THINGS_MAX = 20
LINKED_MAX = 60             # refs one stored link away
SOURCE_KEYS_MAX = 200
SUPPORT_KEYS_MAX = SOURCE_KEYS_MAX + 41     # a finding's source keys, its evidence (40) and its upstream
CORE_MAX = 60
TARGETS_MAX = SUPPORTS_MAX  # items or findings one answer may name
APPLIES_MAX = 4 * SUPPORTS_MAX  # each item has at most a start, a region, a chain and a request
REASON_CAP = 300
LABEL_CAP = 300

Ref = Annotated[str, Field(min_length=1, max_length=500)]
Id = Annotated[str, Field(min_length=1, max_length=80)]

AnswerAction = Literal["keep", "set_aside", "join", "split", "accept", "narrow", "widen", "stop"]
ItemKind = Literal["finding", "request", "delegation", "follow_up"]
ItemState = Literal["open", "answered", "expired", "closed"]
ThreadState = Literal["forming", "ripe", "taken_up", "closed"]
RipeReason = Literal["thread:support", "thread:contradiction", "thread:investigation_closed"]
LookState = Literal["asked", "admitted", "refused", "done", "expired"]
# ``changed``, ``stable``: the newest look at the region that could be graded. ``unread``: it could not be read, so nobody knows.
RegionStatus = Literal["changed", "stable", "unread"]
# Why a finding adds no support to its thread.
# ``grading_unknown``: its record was not read, or does not say. Judged again when the record is there.
# ``own_echo``: it was found from this very thread, by a reverie that started there. Only with ORION_REVERIE_AGENDA_THREADS_ENABLED.
NoSupport = Literal["started_by_prime", "names_prime_act", "grading_unknown", "not_independent", "nothing_checked", "set_aside",
                    "accepted", "expired", "own_echo"]


class _Row(BaseModel):
    model_config = ConfigDict(extra="ignore")


# --- what orion-explorer serves ---------------------------------------------------------------------------------------------


# A finding of this name is a guess of Orion's own that went wrong (orion/expecting/unexplained.py). It comes from orion-durable-runs, and orion-explorer
# has no row of it.
MISS_ID = "miss-"


class AgendaFindingV1(_Row):
    """One finding as the agenda reads it. When one of the things below can not be read, the route fails: it never leaves a list
    empty for that."""

    finding_id: Id
    kind: FindingKind
    things: list[Ref] = Field(min_length=1, max_length=THINGS_MAX)
    evidence_refs: list[Ref] = Field(min_length=1, max_length=40)
    upstream: Ref
    source_keys: list[Ref] = Field(min_length=1, max_length=SOURCE_KEYS_MAX)  # orion/exploration/findings.py ``source_keys``
    linked_refs: list[Ref] = Field(max_length=LINKED_MAX)   # one stored link away from its things, hubs left out; never by name
    hub_things: list[Ref] = Field(max_length=THINGS_MAX)    # its things joined to more than HUB_OVER others
    chain_id: Id
    started_by_prime: bool
    request_id: Optional[Id] = None                         # the look Prime commissioned that found it
    names_prime_act: Optional[bool]                         # a deviation's grading record names an act of Prime's. null: no record read
    region_id: Optional[str] = Field(default=None, max_length=200)
    region_status: Optional[RegionStatus] = None
    surprise_kind: Optional[str] = Field(default=None, max_length=40)
    surprise_nats: Optional[float] = None
    independent: Optional[bool] = None                      # null: unknown, or not a deviation
    acts_checked: Optional[int] = Field(default=None, ge=0)
    measure: float
    measure_json: dict[str, Any] = Field(default_factory=dict)
    shares_with: list[Id] = Field(default_factory=list, max_length=THINGS_MAX)
    replaces: Optional[Id] = None
    found_at: AwareDatetime
    label: str = Field(min_length=1, max_length=LABEL_CAP)  # one line code wrote from the finding. Never evidence
    start_ref: Ref                                          # where the work that found it started
    domain: Domain
    chain_closed: Optional[bool] = None                     # no work of its chain is open any more. null: not known

    @model_validator(mode="after")
    def _a_deviation_says_what_changed(self) -> "AgendaFindingV1":
        if self.kind == "deviation" and not (self.region_id and self.region_status and self.surprise_kind
                                             and self.surprise_nats is not None):
            raise ValueError("a deviation names its region, how that region is now, and its surprise")
        return self


class CommissionedLookReportV1(_Row):
    """What became of a look Prime asked for, as orion-explorer stored it."""

    request_id: Id
    state: Literal["admitted", "refused", "done", "expired"]
    work_id: Optional[Id] = None
    chain_id: Optional[Id] = None
    reason: Optional[str] = Field(default=None, max_length=REASON_CAP)
    at: AwareDatetime

    @model_validator(mode="after")
    def _no_silent_end(self) -> "CommissionedLookReportV1":
        if self.state in ("refused", "expired") and not self.reason:
            raise ValueError(f"a look that was {self.state} says why")
        return self


class AgendaFindingsPageV1(_Row):
    """``GET /exploration/findings?since=<iso>&limit=<n>``, oldest first. ``regions``: how every region that ever made a deviation is now, so
    an item older than the page can still be judged. ``looks``: the commissioned looks that moved since ``since``. null for either: it could
    not be read."""

    findings: list[AgendaFindingV1] = Field(max_length=FINDINGS_PAGE_MAX)
    more: bool
    regions: Optional[dict[str, RegionStatus]]
    looks: Optional[list[CommissionedLookReportV1]]


class ExplorationFindingStoredV1(_Row):
    """Findings were stored. Ids only: the rows are the truth, and a lost message costs the wait for the next read."""

    schema_version: Literal["exploration.finding.stored.v1"] = EXPLORATION_FINDING_KIND
    finding_ids: list[Id] = Field(min_length=1, max_length=20)
    stored_at: AwareDatetime


# --- what Prime or Juniper answered -----------------------------------------------------------------------------------------


class AgendaDirectionV1(_Row):
    """One answer, as data an explorer can act on. ``applies_to``: the starts, regions, chains and commissioned looks it is about, as refs
    (``CHAIN_REF``, ``REQUEST_REF``, or the plain ref of a start or region)."""

    direction_id: Optional[Id] = None       # given when the answer is stored
    action: AnswerAction
    prefer_refs: list[Ref] = Field(default_factory=list, max_length=THINGS_MAX)     # look here first, once
    avoid_refs: list[Ref] = Field(default_factory=list, max_length=THINGS_MAX)      # not here
    domains: list[Domain] = Field(default_factory=list, max_length=5)               # only these. Empty: any
    reason: Optional[str] = Field(default=None, max_length=REASON_CAP)
    at: AwareDatetime
    by: Literal["prime", "juniper"]
    thought_id: Optional[Id] = None
    thread_id: Optional[Id] = None
    applies_to: list[Ref] = Field(default_factory=list, max_length=APPLIES_MAX)
    finding_ids: list[Id] = Field(default_factory=list, max_length=TARGETS_MAX)     # set_aside: these no longer count as a use


class AgendaAnswerV1(AgendaDirectionV1):
    """An answer as it comes in, with what it is aimed at: a thread, or (narrow, widen, stop) a look Prime commissioned, named in
    ``applies_to`` as ``REQUEST_REF``. ``item_ids`` empty: every item of the thread."""

    item_ids: list[Id] = Field(default_factory=list, max_length=TARGETS_MAX)        # split: the ones that leave the thread
    with_thread_id: Optional[Id] = None                                             # join


class AgendaRefusalV1(_Row):
    """An answer that changed nothing, and why. Kept apart from the directions, so nothing can obey it."""

    answer: AgendaAnswerV1
    why: str = Field(min_length=1, max_length=REASON_CAP)
    at: AwareDatetime


# --- the agenda itself --------------------------------------------------------------------------------------------------------


class AgendaItemV1(_Row):
    """One row of ``prime_agenda_item``. ``rev`` counts up by one with every change of the item. ``n`` counts the items of an epoch, so one that
    was never stored can be counted."""

    item_id: Id
    epoch: str = Field(min_length=1, max_length=40)
    n: int = Field(ge=1)
    rev: int = Field(ge=1)
    thread_id: Optional[Id] = None
    kind: ItemKind
    finding_id: Optional[Id] = None
    request_id: Optional[Id] = None
    chain_id: Optional[Id] = None
    region_id: Optional[str] = Field(default=None, max_length=200)
    state: ItemState = "open"
    owner: Literal["prime", "orion-explorer"]                       # who has to act on it
    refs: list[Ref] = Field(default_factory=list, max_length=THINGS_MAX)         # its things, hubs left out
    linked_refs: list[Ref] = Field(default_factory=list, max_length=LINKED_MAX)  # emptied, with no new rev, once nothing reads them
    start_ref: Optional[Ref] = None
    direction: Optional[AgendaDirectionV1] = None                   # the last answer it got
    opened_at: AwareDatetime
    due_at: AwareDatetime
    closed_at: Optional[AwareDatetime] = None                       # it waits on nobody since
    outcome: Optional[Literal["kept", "set_aside", "accepted", "expired", "no_room", "done", "refused"]] = None
    reason: Optional[str] = Field(default=None, max_length=REASON_CAP)
    label: str = Field(min_length=1, max_length=LABEL_CAP)
    # What had been answered when its work closed. ``none_before_close``: nothing, and a later answer does not change that.
    prime_answer: Optional[Literal["keep", "set_aside", "join", "split", "accept", "narrow", "widen", "stop", "none_before_close"]] = None

    @model_validator(mode="after")
    def _an_end_says_how(self) -> "AgendaItemV1":
        if self.state != "open" and (self.closed_at is None or self.outcome is None):
            raise ValueError(f"an item that is {self.state} says when and how")
        if self.kind == "finding" and not self.finding_id:
            raise ValueError("a finding item names its finding")
        if self.kind == "request" and not self.request_id:
            raise ValueError("a request item names its request")
        return self


class AgendaSupportV1(_Row):
    """One finding on a thread: what fed it, and whether it counts."""

    finding_id: Id
    kind: FindingKind
    keys: list[Ref] = Field(min_length=1, max_length=SUPPORT_KEYS_MAX)  # upstream, source_keys and evidence
    added_at: AwareDatetime
    no_support: Optional[NoSupport] = None                  # null: it counts
    seen: bool = False                                      # a thought has been shown it
    bears_on: list[Ref] = Field(default_factory=list, max_length=10)  # a contradiction: what Orion holds that it bears on


class AgendaSplitV1(_Row):
    """Prime split this thread from another one. What each side rested on then: until one of them has more, code does not join them."""

    thread_id: Id
    at: AwareDatetime
    mine: list[Ref]
    theirs: list[Ref]


class AgendaThreadV1(_Row):
    thread_id: Id
    core_refs: list[Ref] = Field(default_factory=list, max_length=CORE_MAX)  # the things of its first finding. Code never adds to it
    item_ids: list[Id] = Field(default_factory=list)
    supports: list[AgendaSupportV1] = Field(default_factory=list, max_length=SUPPORTS_MAX)
    support_count: int = Field(default=0, ge=0)             # supports that share no source
    contradiction: Optional[Id] = None                      # the newest contradiction on it, by finding id
    ripe_reason: Optional[RipeReason] = None
    ripe_at: Optional[AwareDatetime] = None
    taken_up_at: Optional[AwareDatetime] = None             # when the last thought was shown it
    kept_at: Optional[AwareDatetime] = None                 # when Prime or Juniper last kept it
    due_at: Optional[AwareDatetime] = None                  # kept: it stays this long with no open item
    state: ThreadState = "forming"
    no_join: list[AgendaSplitV1] = Field(default_factory=list, max_length=SPLITS_MAX)
    opened_at: AwareDatetime
    as_of: AwareDatetime
    closed_at: Optional[AwareDatetime] = None


class CommissionedLookV1(_Row):
    """A look Prime asked for. Its chain is ``started_by_prime`` and what it finds carries the ``request_id``."""

    request_id: Id
    start_ref: Ref
    domain: Domain
    why: str = Field(min_length=1, max_length=REASON_CAP)
    prefer_refs: list[Ref] = Field(default_factory=list, max_length=THINGS_MAX)
    avoid_refs: list[Ref] = Field(default_factory=list, max_length=THINGS_MAX)
    domains: list[Domain] = Field(default_factory=list, max_length=5)
    asked_at: AwareDatetime
    due_at: Optional[AwareDatetime] = None                  # given when it is stored
    thought_id: Id
    thread_id: Optional[Id] = None
    concern_id: Optional[Id] = None
    state: LookState = "asked"
    work_id: Optional[Id] = None
    chain_id: Optional[Id] = None
    reason: Optional[str] = Field(default=None, max_length=REASON_CAP)
    ended_at: Optional[AwareDatetime] = None


class AgendaWorkV1(_Row):
    """An investigation or a replicant's review Prime asked for on a thread (issue #5159, step 7b), and how it ended. The run itself is in
    orion-durable-runs, under orion.schemas.exploration_commission.commission_run_id(request_id). The end is flat, so that a newer kind of answer never makes the agenda unreadable for an
    older reader."""

    request_id: Id
    ask: CommissionAsk
    thread_id: Id
    question: Line
    finding_ids: list[Id] = Field(min_length=1, max_length=FINDINGS_MAX)
    thought_id: Id
    asked_at: AwareDatetime
    parent_request_id: Optional[Id] = None                  # the earlier investigation of the thread it goes on from
    state: Literal["asked", "running", "done", "refused", "failed"] = "asked"   # asked: nobody has said yet that the run exists
    waits_for: Optional[str] = Field(default=None, max_length=QUESTION_CAP)
    reason: Optional[str] = Field(default=None, max_length=QUESTION_CAP)        # refused, failed: why
    ended_at: Optional[AwareDatetime] = None                # when the agenda heard the end
    seen_at: Optional[AwareDatetime] = None                 # when a thought was shown the end. Until then a finished investigation makes its thread ripe
    outcome: Optional[str] = Field(default=None, max_length=40)     # connected | not_connected | unclear, or support | challenge | refuse
    words: Optional[str] = Field(default=None, max_length=CLAIM_CAP)            # the claim, or the replicant's reason
    refs_for: list[Ref] = Field(default_factory=list, max_length=RECORDS_MAX)
    refs_against: list[Ref] = Field(default_factory=list, max_length=RECORDS_MAX)
    still_open: list[Line] = Field(default_factory=list, max_length=4)
    would_be_false_if: Optional[Line] = None
    curiosity_question: Optional[Line] = None               # a proposal. Nothing sends it

    @model_validator(mode="after")
    def _no_silent_end(self) -> "AgendaWorkV1":
        if self.state in ("refused", "failed") and not self.reason:
            raise ValueError(f"work that {self.state} says why")
        if self.state == "done" and not (self.outcome and self.words):
            raise ValueError("work that is done says what came of it")
        return self


class PrimeAgendaV1(_Row):
    """The saved value of ``PRIME_AGENDA_KEY``. ``seq`` grows with every change in one ``epoch``; a new epoch starts when the saved value was lost."""

    schema_version: Literal["prime.agenda.v1"] = "prime.agenda.v1"
    epoch: str = Field(min_length=1, max_length=40)
    seq: int = Field(default=0, ge=0)
    items_opened: int = Field(default=0, ge=0)
    as_of: AwareDatetime
    items: list[AgendaItemV1] = Field(default_factory=list, max_length=OPEN_ITEMS_MAX + CLOSED_ITEMS_MAX)
    threads: list[AgendaThreadV1] = Field(default_factory=list, max_length=THREADS_MAX)
    looks: list[CommissionedLookV1] = Field(default_factory=list, max_length=LOOKS_MAX)
    work: list[AgendaWorkV1] = Field(default_factory=list, max_length=WORK_MAX)      # left out of the saved text while there is none
    directions: list[AgendaDirectionV1] = Field(default_factory=list, max_length=DIRECTIONS_MAX)
    refused: list[AgendaRefusalV1] = Field(default_factory=list, max_length=REFUSALS_MAX)
    read_up_to: Optional[AwareDatetime] = None              # the newest finding looked at
    # Findings of the last 72 h that were looked at, by id, with when they were found. ``joined``: on the agenda once, so never new
    # again, also when a cap took the item. ``left_off``: may join later. ``forgot_up_to``: the cap dropped ids found up to then.
    joined: dict[str, AwareDatetime] = Field(default_factory=dict)
    left_off: dict[str, AwareDatetime] = Field(default_factory=dict)
    forgot_up_to: Optional[AwareDatetime] = None
    dropped: dict[str, int] = Field(default_factory=dict)   # cap -> how many it dropped, ever

    @model_serializer(mode="wrap")
    def _no_work_no_key(self, handler: Any) -> dict[str, Any]:
        out = handler(self)
        if not self.work:
            out.pop("work", None)
        return out


class PrimeAgendaChangedV1(_Row):
    """The saved agenda changed: an answer, a commissioned look, or an item. "Look now", and nothing else: the key holds it all."""

    schema_version: Literal["prime.agenda.changed.v1"] = PRIME_AGENDA_KIND
    epoch: str = Field(min_length=1, max_length=40)
    seq: int = Field(ge=0)
    at: AwareDatetime


__all__ = [
    "AgendaAnswerV1", "AgendaDirectionV1", "AgendaFindingV1", "AgendaFindingsPageV1", "AgendaItemV1", "AgendaRefusalV1",
    "AgendaSplitV1", "AgendaSupportV1", "AgendaThreadV1", "AgendaWorkV1", "APPLIES_MAX", "AnswerAction", "CHAIN_REF", "CLOSED_ITEMS_MAX", "CORE_MAX",
    "CommissionedLookReportV1", "CommissionedLookV1", "DIRECTIONS_MAX", "EXPLORATION_FINDING_CHANNEL", "EXPLORATION_FINDING_KIND",
    "ExplorationFindingStoredV1", "FINDINGS_PAGE_MAX", "LABEL_CAP", "LINKED_MAX", "LOOKED_AT_MAX", "LOOKS_MAX", "LOOKS_OPEN_MAX", "MISS_ID", "NoSupport", "OPEN_ITEMS_MAX",
    "PRIME_AGENDA_CHANNEL", "PRIME_AGENDA_KEY", "PRIME_AGENDA_KIND", "PrimeAgendaChangedV1", "PrimeAgendaV1", "REASON_CAP",
    "REFUSALS_MAX", "REQUEST_REF", "RegionStatus", "RipeReason", "SOURCE_KEYS_MAX", "SPLITS_MAX", "SUPPORTS_MAX", "SUPPORT_KEYS_MAX", "TARGETS_MAX", "THINGS_MAX",
    "THREADS_MAX", "THREAD_REF", "WORK_MAX",
]
