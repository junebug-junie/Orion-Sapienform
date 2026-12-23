"""Event graph contracts (spec 2026-12-22-event-graph-memory-design.md, Patch 1 "The test").

An event is something that happened. Existing memories ("details") are part of it, and links say how
things relate. Nothing here is stored in Orion's memory yet: these contracts carry the test stories,
the graphs Juniper corrects, and the graphs the builder makes, all in private files on the host.

Three families, on purpose kept apart:

* ``Story*V1``: what the builder may read. No correct answer is in it. ``extra="forbid"`` means a
  corrected graph can never load as a story.
* ``EventGraphV1``: a finished graph, corrected or built. Strict, and structurally valid or refused.
* ``EventAnswer*V1``: the model's own answer. Lenient (``extra="ignore"``), every field re-checked by
  ``orion.memory.events.checks``.

None of these travels on the bus or over HTTP, so none is in orion/schemas/registry.py (like
``EpisodeDistillationV1``). Patch 2 stores them, and registers what it stores.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Relation = Literal["part_of", "led_to", "involved", "at", "meant"]
InvolvedRole = Literal["did", "received", "affected", "present"]
Basis = Literal["juniper_words", "orion_reading"]
HappenedPrecision = Literal["minute", "hour", "day", "unknown"]
ThingRole = Literal["juniper", "orion", "other"]

EVENT_PREFIX = "memory_event:"
DETAIL_PREFIX = "memory_episode:"
THING_PREFIX = "referent:"
MAX_ACCOUNT_SENTENCES = 6
MAX_CANDIDATES = 8


def is_event(ref: str) -> bool:
    return str(ref).startswith(EVENT_PREFIX)


def is_detail(ref: str) -> bool:
    return str(ref).startswith(DETAIL_PREFIX)


def is_thing(ref: str) -> bool:
    return str(ref).startswith(THING_PREFIX)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- what the builder may read ---------------------------------------------------------------


class StoryTurnV1(_Strict):
    """One chat turn with its full text. ``prompt`` is Juniper's message, empty when Orion wrote first."""

    turn_id: str = Field(min_length=1)
    prompt: str = ""
    response: str = ""
    created_at: datetime
    is_command: bool = False

    @field_validator("created_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("created_at needs a timezone")
        return value


class StoryDetailV1(_Strict):
    """One existing memory. Its id is ``memory_episode:<uuid>``."""

    ref: str
    statement: str = Field(min_length=1)
    voice: str
    things: List[str] = Field(default_factory=list)

    @field_validator("ref")
    @classmethod
    def _detail_ref(cls, value: str) -> str:
        if not is_detail(value):
            raise ValueError(f"a detail id starts with {DETAIL_PREFIX}")
        return value


class StoryThingV1(_Strict):
    """A person, place or thing the builder may link to. Pronouns are stated ones only; None means
    use the name and never guess."""

    ref: str
    name: str = Field(min_length=1)
    aliases: List[str] = Field(default_factory=list)
    kind: str = "person"
    role: ThingRole = "other"
    pronouns: Optional[str] = None

    @field_validator("ref")
    @classmethod
    def _thing_ref(cls, value: str) -> str:
        if not is_thing(value):
            raise ValueError(f"a person or place id starts with {THING_PREFIX}")
        return value


class StoryConversationV1(_Strict):
    conversation_id: str = Field(min_length=1)
    turns: List[StoryTurnV1] = Field(min_length=1)
    details: List[StoryDetailV1] = Field(min_length=1)

    @property
    def started_at(self) -> datetime:
        return min(t.created_at for t in self.turns)


class StoryInputV1(_Strict):
    """A test story exactly as the builder sees it. It says nothing about the right answer, not even
    which kind of story it is or whether it is held out."""

    story_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")
    conversations: List[StoryConversationV1] = Field(min_length=1)
    things: List[StoryThingV1]

    @model_validator(mode="after")
    def _unique(self) -> "StoryInputV1":
        for name, ids in (
            ("detail", [d.ref for c in self.conversations for d in c.details]),
            ("turn", [t.turn_id for c in self.conversations for t in c.turns]),
            ("conversation", [c.conversation_id for c in self.conversations]),
            ("person or place", [t.ref for t in self.things]),
        ):
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate {name} id")
        if sum(1 for t in self.things if t.role == "juniper") != 1:
            raise ValueError("a story names Juniper exactly once")
        self.conversations.sort(key=lambda c: c.started_at)
        return self

    @property
    def details(self) -> List[StoryDetailV1]:
        return [d for c in self.conversations for d in c.details]

    @property
    def turns(self) -> List[StoryTurnV1]:
        return [t for c in self.conversations for t in c.turns]

    @property
    def juniper(self) -> StoryThingV1:
        return next(t for t in self.things if t.role == "juniper")


# --- a finished graph ------------------------------------------------------------------------


class EventLinkV1(_Strict):
    link_id: str = Field(min_length=1)
    from_ref: str
    relation: Relation
    to_ref: str
    role: Optional[InvolvedRole] = None
    held_by: Optional[str] = None
    basis: Basis
    turn_id: Optional[str] = None
    quote: Optional[str] = None
    happened_at: Optional[datetime] = None
    happened_precision: Optional[HappenedPrecision] = None
    time_quote: Optional[str] = None

    @model_validator(mode="after")
    def _shape(self) -> "EventLinkV1":
        rel, a, b = self.relation, self.from_ref, self.to_ref
        if a == b:
            raise ValueError("a link needs two different ends")
        ends_ok = {
            "part_of": (is_detail(a) or is_event(a)) and is_event(b),
            "led_to": (is_detail(a) or is_event(a)) and (is_detail(b) or is_event(b)),
            "involved": is_thing(a) and is_event(b),
            "at": is_event(a) and is_thing(b),
            # An event cannot mean something by itself: a person has to have said so.
            "meant": is_detail(a) and (is_detail(b) or is_event(b)),
        }[rel]
        if not ends_ok:
            raise ValueError(f"{rel} cannot join these two kinds of thing")
        if (self.role is not None) != (rel == "involved"):
            raise ValueError("role belongs to involved, and involved needs one")
        if (self.held_by is not None) != (rel == "meant"):
            raise ValueError("held_by belongs to meant, and meant needs one")
        if self.basis == "juniper_words" and not (self.quote and self.turn_id):
            raise ValueError("juniper_words needs her quote and the message it is in")
        if bool(self.quote) != bool(self.turn_id):
            raise ValueError("a quote and its message come together")
        timed = self.happened_precision not in (None, "unknown")
        if rel != "part_of" and (self.happened_precision or self.happened_at or self.time_quote):
            raise ValueError("only part_of carries a time")
        if timed != (self.happened_at is not None) or timed != bool(self.time_quote):
            raise ValueError("a known time needs the time, how exact it is, and the words it came from")
        if self.happened_at is not None and self.happened_at.tzinfo is None:
            raise ValueError("happened_at needs a timezone")
        return self


class AccountSentenceV1(_Strict):
    text: str = Field(min_length=1)
    cites: List[str] = Field(min_length=1)
    links: List[str] = Field(default_factory=list)


class MemoryEventV1(_Strict):
    event_id: str
    title: str = Field(min_length=1)
    account: List[AccountSentenceV1] = Field(default_factory=list, max_length=MAX_ACCOUNT_SENTENCES)

    @field_validator("event_id")
    @classmethod
    def _event_ref(cls, value: str) -> str:
        if not is_event(value):
            raise ValueError(f"an event id starts with {EVENT_PREFIX}")
        return value


class EventGraphV1(_Strict):
    """Events, links, and the details that are on purpose part of no event. A detail in neither place
    was not answered for, and the score counts it as wrong."""

    events: List[MemoryEventV1] = Field(default_factory=list)
    links: List[EventLinkV1] = Field(default_factory=list)
    not_in_event: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _structure(self) -> "EventGraphV1":
        ids = [e.event_id for e in self.events]
        link_ids = [link.link_id for link in self.links]
        if len(ids) != len(set(ids)) or len(link_ids) != len(set(link_ids)):
            raise ValueError("duplicate event or link id")
        known = set(ids)
        for link in self.links:
            for ref in (link.from_ref, link.to_ref):
                if is_event(ref) and ref not in known:
                    raise ValueError("a link points at an event that is not in the graph")
        part_of = [link for link in self.links if link.relation == "part_of"]
        members = [link.from_ref for link in part_of]
        if len(members) != len(set(members)):
            raise ValueError("something is part of two events")
        parents = {link.to_ref for link in part_of if is_event(link.from_ref)}
        if parents & {link.from_ref for link in part_of}:
            raise ValueError("a small event can be part of a larger one, one level deep only")
        placed = {ref for ref in members if is_detail(ref)}
        if placed & set(self.not_in_event) or len(self.not_in_event) != len(set(self.not_in_event)):
            raise ValueError("a detail is both in an event and in none")
        if not all(is_detail(ref) for ref in self.not_in_event):
            raise ValueError("only a detail can be in no event")
        for event in self.events:
            for sentence in event.account:
                if set(sentence.links) - set(link_ids):
                    raise ValueError("an account sentence rests on a link that is not in the graph")
        return self

    def event_of(self) -> dict[str, str]:
        """detail id -> the event it is directly part of."""
        return {link.from_ref: link.to_ref for link in self.links
                if link.relation == "part_of" and is_detail(link.from_ref)}

    def parent_of(self) -> dict[str, str]:
        """small event id -> the larger event it is part of."""
        return {link.from_ref: link.to_ref for link in self.links
                if link.relation == "part_of" and is_event(link.from_ref)}

    def root_of(self) -> dict[str, str]:
        """detail id -> the outermost event that holds it."""
        parent = self.parent_of()
        return {d: parent.get(e, e) for d, e in self.event_of().items()}

    def members(self, event_id: str) -> set[str]:
        """Details of an event, including those of the small events inside it."""
        parent = self.parent_of()
        return {d for d, e in self.event_of().items() if event_id in (e, parent.get(e))}


# --- the model's answer ----------------------------------------------------------------------


class _Lenient(BaseModel):
    model_config = ConfigDict(extra="ignore", coerce_numbers_to_str=True)


class AnswerDetailV1(_Lenient):
    id: str
    happened_at: Optional[str] = None
    precision: Optional[str] = None
    time_quote: Optional[str] = None


class AnswerSentenceV1(_Lenient):
    text: str
    cites: List[str] = Field(default_factory=list)
    links: List[str] = Field(default_factory=list)

    @field_validator("cites", "links", mode="before")
    @classmethod
    def _none_is_empty(cls, value: Any) -> Any:
        return value or []


class AnswerEventV1(_Lenient):
    key: str
    title: str = ""
    inside: Optional[str] = None
    details: List[AnswerDetailV1] = Field(default_factory=list)
    account: List[AnswerSentenceV1] = Field(default_factory=list)

    @field_validator("details", mode="before")
    @classmethod
    def _bare_ids(cls, value: Any) -> Any:
        return [{"id": v} if isinstance(v, (str, int)) else v for v in (value or [])]


class AnswerLinkV1(_Lenient):
    key: str
    from_: str = Field(alias="from")
    relation: str
    to: str
    role: Optional[str] = None
    held_by: Optional[str] = None
    basis: str
    turn: Optional[str] = None
    quote: Optional[str] = None


class EventAnswerV1(_Lenient):
    events: List[AnswerEventV1] = Field(default_factory=list)
    links: List[AnswerLinkV1] = Field(default_factory=list)
    not_in_event: List[str] = Field(default_factory=list)
    malformed: int = 0
