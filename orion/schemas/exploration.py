"""What orion-explorer stores: one piece of work, its chain, a finding, and a possible link (issue #5157, tasks C7, C10, C11).

Design: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, sections 3 to 7. orion-explorer is the only writer of
the four tables (services/orion-sql-db/manual_migration_exploration_v1.sql). Every ref is the one ``kind:id`` form of
``orion.refs.canonical_ref``.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

Domain = Literal["memory", "graph", "body", "organ", "intention"]
# How the start was chosen. ``due``: the domain had waited 24 h. ``request``: earlier work or a sentinel asked. ``check``: a
# possible link. The other three are drawn. Hidden from Orion while the comparison of modes runs (window exploration_mode).
Mode = Literal["context_led", "coverage", "wandering", "due", "request", "check"]
WorkState = Literal["requested", "admitted", "refused", "running", "done", "failed", "stopped"]
StepStatus = Literal["opened", "not_found", "unavailable"]
FindingKind = Literal["deviation", "connection", "bridge", "convergence", "contradiction", "gap"]
CandidateState = Literal["open", "confirmed", "rejected"]

# Columns of exploration_work hidden while the comparison of modes runs. ``start_ref`` stays open: it is Orion's own mind.
HIDDEN_WORK_FIELDS = ("mode",)


class _Row(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ExplorationOptionV1(_Row):
    """Something an opened record points at. ``links``: how many separate stored links join it to the start; 0 when it only
    happened at the same time."""

    ref: str = Field(min_length=3, max_length=500)
    links: int = Field(ge=0)
    visits: int = Field(ge=0)
    via: Literal["link", "time"] = "link"
    opened: bool = False  # already opened by this work, so not an option


PickOutcome = Literal["picked", "stopped", "refused"]
PICK_OPTIONS_MAX = 8


class PickThingV1(_Row):
    """A stored thing as the model sees it: what kind it is and its own label. The model is never shown a ref."""

    ref: str = Field(min_length=3, max_length=500)
    kind: str = Field(min_length=1, max_length=120)
    label: str = Field(min_length=1, max_length=300)


class ExplorationPickRequestV1(_Row):
    """orion-explorer asks which of a few tied options a look takes next (POST /exploration/pick on orion-durable-runs)."""

    pick_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    start: PickThingV1
    options: list[PickThingV1] = Field(min_length=2, max_length=PICK_OPTIONS_MAX)

    @model_validator(mode="after")
    def _each_option_once(self) -> "ExplorationPickRequestV1":
        if len({o.ref for o in self.options}) != len(self.options):
            raise ValueError("an option is listed twice")
        return self


class ExplorationPickAnswerV1(_Row):
    """``refused``: no usable answer, and ``reason`` says why; the caller keeps its own step. Never an empty pick."""

    pick_id: str
    outcome: PickOutcome
    ref: Optional[str] = None
    reason: Optional[str] = Field(default=None, max_length=300)
    served_by: Optional[str] = None

    @model_validator(mode="after")
    def _says_what_happened(self) -> "ExplorationPickAnswerV1":
        if (self.outcome == "picked") != bool(self.ref):
            raise ValueError("only a pick names an option, and it always does")
        if self.outcome == "refused" and not self.reason:
            raise ValueError("a refusal says why")
        return self


class StepPickV1(_Row):
    """What the model was asked at one step. ``code_took`` is what code would have taken: without it nobody can tell whether the
    model helps."""

    pick_id: str
    options: list[str]
    code_took: str
    outcome: PickOutcome
    model_took: Optional[str] = None
    reason: Optional[str] = Field(default=None, max_length=300)
    served_by: Optional[str] = None
    overridden: Optional[str] = Field(default=None, max_length=300)     # why the look did not do what the model answered
    # With EXPLORER_WORDS_ENABLED: each ref of the question (the start too) that had no words -> why, never any text. A tied option in
    # neither list had words, and came after the first PICK_OPTIONS_MAX.
    withheld: dict[str, str] = Field(default_factory=dict)


class ExplorationStepV1(_Row):
    n: int = Field(ge=1)
    at: AwareDatetime
    ref: str
    status: StepStatus
    reason: Optional[str] = Field(default=None, max_length=300)
    options: list[ExplorationOptionV1] = Field(default_factory=list)
    hubs_left_out: int = 0
    more: bool = False              # the record points at more than was read
    took: Optional[str] = None      # the next step, null at the end
    db_seconds: float = Field(ge=0)
    pick: Optional[StepPickV1] = None   # set when the next step was a tie that a model was asked about

    @model_validator(mode="after")
    def _a_step_takes_what_it_saw(self) -> "ExplorationStepV1":
        if self.status != "opened" and (self.options or not self.reason):
            raise ValueError(f"a step that is {self.status} says why and saw no options")
        return self


class ExplorationRequestV1(_Row):
    start_ref: str
    kind: Literal["explorer", "investigator"] = "explorer"
    why: str = Field(min_length=1, max_length=300)
    finding_id: Optional[str] = None


class ExplorationLimitsV1(_Row):
    steps: int = 6
    db_seconds: float = 30.0
    wall_seconds: float = 300.0
    scouts_shadow: Optional[bool] = None    # SCOUTS_SHADOW when the look was asked for: the first false row is when shadow ended


class ExplorationWorkV1(_Row):
    """One row of ``exploration_work``."""

    work_id: str
    kind: Literal["explorer", "investigator"] = "explorer"
    chain_id: str
    parent_id: Optional[str] = None
    domain: Domain
    start_ref: str
    mode: Mode
    depth: int = Field(ge=1)                    # the first work of a chain is 1
    why: str = Field(min_length=1, max_length=300)
    asked_by: Optional[str] = None              # finding:<id>, scout_look:<id>, link_candidate:<id>, prime_request:<id>, agenda_direction:<id> or graph_debt:<start>
    limits_json: dict[str, Any]
    state: WorkState
    reason: Optional[str] = Field(default=None, max_length=300)  # why it was refused, failed or stopped
    waiting_on: Optional[str] = None            # the limit that holds admitted work back
    waited_seconds: float = 0.0                 # in line, counted only while Prime is present
    db_seconds: float = 0.0                     # reading, summed over its steps
    pick_seconds: float = 0.0                   # choosing: the coordinator's own reads since the work before
    wall_seconds: float = 0.0
    steps_json: list[ExplorationStepV1] = Field(default_factory=list)
    opened_refs: list[str] = Field(default_factory=list)
    result_json: Optional[dict[str, Any]] = None  # {"findings": [ids], "requests": [...], "domains": [...], "set_aside": [ids]}
    requested_at: AwareDatetime
    admitted_at: Optional[AwareDatetime] = None
    started_at: Optional[AwareDatetime] = None
    finished_at: Optional[AwareDatetime] = None

    @model_validator(mode="after")
    def _silence_is_never_a_result(self) -> "ExplorationWorkV1":
        if self.state in ("refused", "failed", "stopped") and not self.reason:
            raise ValueError(f"work that was {self.state} must say why")
        return self


class WorkChainV1(_Row):
    """The tree of looks, findings and requests that grew from one start. It is not a thought_episode: that id is only
    filled in when a real ignition followed."""

    chain_id: str
    root_ref: str
    root_kind: Literal["thing", "scout_look", "prime_request", "link_candidate"]
    started_by_prime: bool = False
    limits_json: dict[str, Any]
    state: Literal["open", "closed"]
    thought_episode_id: Optional[str] = None
    opened_at: AwareDatetime
    closed_at: Optional[AwareDatetime] = None


class ExplorationFindingV1(_Row):
    """Written once, never edited. ``measure`` is in the unit of its own kind and compared only with that kind."""

    finding_id: str
    kind: FindingKind
    things: list[str] = Field(min_length=1, max_length=20)
    evidence_refs: list[str] = Field(min_length=1, max_length=40)
    measure: float
    measure_json: dict[str, Any]
    work_id: Optional[str] = None
    look_id: Optional[str] = None
    chain_id: str
    upstream: str                               # two findings with the same one are one support
    shares_with: list[str] = Field(default_factory=list)
    replaces: Optional[str] = None
    found_at: AwareDatetime

    @model_validator(mode="after")
    def _made_by_something(self) -> "ExplorationFindingV1":
        if not (self.work_id or self.look_id):
            raise ValueError("a finding names the look or the work that made it")
        return self


class LinkCandidateV1(_Row):
    """Two things that may belong together. It carries no strength and the working context never reads it."""

    candidate_id: str
    a_ref: str
    b_ref: str
    proposed_by: Literal["name", "vector"]
    proposed_from: str                          # the record that named both, or the search that found them
    proposed_at: AwareDatetime
    state: CandidateState = "open"
    work_id: Optional[str] = None
    opened_refs: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    checked_at: Optional[AwareDatetime] = None

    @model_validator(mode="after")
    def _checked_means_opened(self) -> "LinkCandidateV1":
        if self.a_ref == self.b_ref:
            raise ValueError("a candidate joins two things")
        if self.state == "confirmed" and (not self.evidence_refs or not {self.a_ref, self.b_ref} <= set(self.opened_refs)):
            raise ValueError("confirmed needs evidence, and both records opened")
        if self.state != "open" and (not self.work_id or self.checked_at is None):
            raise ValueError("a checked candidate names the work that checked it")
        return self


__all__ = [
    "CandidateState", "Domain", "ExplorationFindingV1", "ExplorationLimitsV1", "ExplorationOptionV1", "ExplorationPickAnswerV1",
    "ExplorationPickRequestV1", "ExplorationRequestV1", "ExplorationStepV1", "ExplorationWorkV1", "FindingKind", "HIDDEN_WORK_FIELDS",
    "LinkCandidateV1", "Mode", "PICK_OPTIONS_MAX", "PickThingV1", "StepPickV1", "WorkChainV1", "WorkState",
]
