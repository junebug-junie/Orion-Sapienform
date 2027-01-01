"""Someone Orion opened: a being Orion can hold before knowing their name.

Design: docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, sections 2, 3 and 5.

Orion authors every act with ``python -P -m orion.dig someone ...``. The one exception is ``looked``: code writes it when the day to
look again came, Orion was shown it, and said nothing. Each act is one ``OrionSomeoneEventV1`` on ``orion:dig:someone``;
orion-sql-writer appends it to ``orion_someone_event`` (insert-only) and keeps ``person`` and ``person_link`` in step
(services/orion-sql-writer/app/someone_record.py).

There is no score here and no field that ranks anybody. ``known_through`` says that Orion knows someone only from another person's
words. It is for reading back, and attention and wants never read it (orion/someone/tests/test_known_through_is_not_a_rank.py).
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from orion.schemas.said import SPEAKER_JUNIPER, SPEAKER_ORION, SPEAKER_UNKNOWN

ORION_SOMEONE_KIND = "orion.someone.v1"
SOMEONE_ACTOR = "orion.someone"      # of its act on the ledger
SOMEONE_EVENT_REF = "orion_someone_event:"
ORION_SOMEONE_CHANNEL = "orion:dig:someone"

EVENT_ID_RE = re.compile(r"someoneev_[0-9a-f]{12}")
PERSON_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,55}")  # "someone:<id>" fits in a want's wait_for (64)
# <platform>:<handle>, as a chat row's speaker has it, or as Juniper named somebody whose words she brought ("in_person:the poet's sister"). One line,
# no space at either end, and no backslash: dig's reader refuses every statement with one.
HANDLE_RE = re.compile(r"[a-z][a-z0-9_]{0,31}:(?! )(?:[^\s\\]| ){1,200}(?<! )")
SOMEONE_REF = "someone:"
SOMEONE_REF_RE = re.compile(r"someone:([A-Za-z0-9][A-Za-z0-9_-]{0,55})")
MAX_TEXT_CHARS = 1000
MAX_CITES = 8
LOOK_AGAIN = timedelta(days=28)  # when Orion picks no day

SomeoneAction = Literal["open", "same", "apart", "matters", "changed", "let_go", "still", "looked", "did_not_survive", "asked", "answered"]
PersonKind = Literal["human", "ai", "not_known"]
CiteKind = Literal["exchange", "carried", "told_about", "sighting"]
RoadKind = Literal["handle", "login", "referent"]
Owes = Literal["them", "orion"]
OpenKind = Literal["question", "promise", "correction"]

# Which stored rows each kind of cite may point at: <table>:<id>. A camera row is only ever a sighting.
CITE_TABLES: dict[str, tuple[str, ...]] = {
    "exchange": ("chat_history_log",),
    "carried": ("carried_part",),
    "told_about": ("chat_history_log", "episode_memory", "carried_part"),
    "sighting": ("vision_visit_belief", "vision_office_session"),
}
HOLDS = frozenset({"matters", "changed", "still"})  # after one of these, the someone matters
ENDS = frozenset({"let_go", "did_not_survive"})
ROAD_KINDS = ("handle", "login", "referent")
# What a chat row's speaker says when it names nobody, or a role. As a road it would give one person all the rows of everybody it stands for.
NO_ROAD = frozenset({SPEAKER_UNKNOWN, SPEAKER_JUNIPER, SPEAKER_ORION, "several"})


def new_event_id() -> str:
    return f"someoneev_{uuid4().hex[:12]}"


def someone_ref(person_id: str) -> str:
    return f"{SOMEONE_REF}{person_id}"


def person_of_ref(ref: Optional[str]) -> Optional[str]:
    """The person id in ``someone:<person_id>``, or None."""
    m = SOMEONE_REF_RE.fullmatch(str(ref or ""))
    return m.group(1) if m else None


class SomeoneCiteV1(BaseModel):
    """One stored row an act rests on, and what kind of knowing it is."""

    model_config = ConfigDict(extra="forbid")

    kind: CiteKind
    ref: str = Field(min_length=3, max_length=256)
    # sighting only: who the camera said it was, when it said a name. Whether that holds is never stored here: it is looked up at each
    # read (orion/someone/sightings.py), so a ruling of Juniper's, or one she takes back, is always the current one.
    camera_said: Optional[str] = Field(default=None, max_length=200)
    # exchange and carried only: the speaker that row has. It never changes there, and who it is, is looked up at each read. So an act that
    # rested on somebody's own words is seen when those turn out to be another's.
    speaker: Optional[str] = Field(default=None, max_length=256)

    @model_validator(mode="after")
    def _shape(self) -> "SomeoneCiteV1":
        table, _, row_id = self.ref.partition(":")
        if table not in CITE_TABLES[self.kind] or not row_id.strip() or row_id != row_id.strip():
            raise ValueError(f"a cite of kind {self.kind} points at one of {', '.join(CITE_TABLES[self.kind])}, as <table>:<id>; got {self.ref!r}")
        if self.camera_said is not None and self.kind != "sighting":
            raise ValueError("only a sighting says who a camera took somebody for")
        if self.speaker is not None and self.kind not in ("exchange", "carried"):
            raise ValueError("only somebody's own words have a speaker")
        return self


class OrionSomeoneEventV1(BaseModel):
    """One act on one someone. ``person_id`` is the ``person.person_id`` that Orion named, also while that one is joined to another: who is
    one with whom is looked up at each read, so two that are taken apart have their own acts back."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["orion.someone.v1"] = "orion.someone.v1"
    event_id: str = Field(default_factory=new_event_id)
    person_id: str
    action: SomeoneAction
    because: str = Field(default="", max_length=MAX_TEXT_CHARS)
    cites: list[SomeoneCiteV1] = Field(default_factory=list, max_length=MAX_CITES)
    at: datetime
    turn_corr: str = Field(default="", max_length=128)
    # open: what they are. open, or same with nothing else: what they are called, from the cited words and never from a camera. apart: a
    # name that is not theirs after all.
    person_kind: Optional[PersonKind] = None
    said_name: Optional[str] = Field(default=None, max_length=200)
    # open: Orion knows them only from this person's words (a person id, or "juniper").
    known_through: Optional[str] = Field(default=None, max_length=128)
    # open, same, apart: a road to them. The kinds have no camera and no voice in them on purpose.
    road_kind: Optional[RoadKind] = None
    road_ref: Optional[str] = Field(default=None, max_length=240)
    # same, apart: the other someone.
    other_person_id: Optional[str] = None
    # same, apart, and a road at open: whose words said so ("orion", "juniper", or a speaker as the cited row has it).
    said_by: Optional[str] = Field(default=None, max_length=240)
    # matters, changed, still, looked: the day to look again.
    look_on: Optional[datetime] = None
    # asked: what is open between them, who owes it, and the words. answered: the asked event it closes.
    owes: Optional[Owes] = None
    open_kind: Optional[OpenKind] = None
    words: Optional[str] = Field(default=None, max_length=MAX_TEXT_CHARS)
    closes_event_id: Optional[str] = None

    @field_validator("event_id")
    @classmethod
    def _event_id(cls, v: str) -> str:
        if not EVENT_ID_RE.fullmatch(v or ""):
            raise ValueError(f"event_id must match someoneev_<12 hex>, got {v!r}")
        return v

    @field_validator("person_id", "other_person_id")
    @classmethod
    def _person_id(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not PERSON_ID_RE.fullmatch(v):
            raise ValueError(f"not a person id: {v!r}")
        return v

    @model_validator(mode="after")
    def _shape(self) -> "OrionSomeoneEventV1":
        a = self.action
        if self.at.tzinfo is None or (self.look_on is not None and self.look_on.tzinfo is None):
            raise ValueError("at and look_on must be timezone-aware")
        if a == "looked":
            if self.because or self.cites or self.turn_corr:
                raise ValueError("looked means nothing was said: it has no reason, no cite and no turn")
        elif not self.turn_corr:
            raise ValueError("an act of Orion's names the turn it was done in")
        if a not in ("looked", "asked", "answered") and not self.because.strip():
            raise ValueError(f"{a} needs a reason")
        if a in ("open", "same", "apart", "matters", "asked", "answered") and not self.cites:
            raise ValueError(f"{a} needs at least one cite")
        if len({(c.kind, c.ref) for c in self.cites}) != len(self.cites):
            raise ValueError("each cite once")
        said = [c for c in self.cites if c.kind != "sighting"]
        if a in ("open", "same") and not said:
            raise ValueError(f"a camera alone is no reason for {a}: cite the words")
        if a in ("asked", "answered") and any(c.kind not in ("exchange", "carried") for c in self.cites):
            raise ValueError(f"{a} cites the words it was said in: an exchange, or carried words")
        if (self.person_kind is not None) != (a == "open"):
            raise ValueError("open, and only that, says what they are")
        if self.known_through is not None and (a != "open" or any(c.kind != "told_about" for c in self.cites)):
            raise ValueError("known_through is for somebody opened from another person's words only")
        if a == "open" and self.known_through is None and all(c.kind == "told_about" for c in said):
            raise ValueError("somebody opened from another person's words only says through whom")
        if (self.road_kind is None) != (self.road_ref is None):
            raise ValueError("a road has a kind and a ref")
        if self.road_kind == "handle" and not HANDLE_RE.fullmatch(self.road_ref or ""):
            raise ValueError("a handle is <platform>:<handle>, such as reddit:name")
        if (self.road_ref or "").strip().lower() in NO_ROAD:
            raise ValueError(f"{self.road_ref!r} is no road to one person: it stands for everybody nobody named, or for Juniper or Orion")
        if self.road_ref is not None and (a not in ("open", "same", "apart") or not self.road_ref.strip()):
            raise ValueError("only open, same and apart name a road")
        if self.said_name is not None and (a not in ("open", "same", "apart") or not self.said_name.strip()):
            raise ValueError("only open, same and apart say a name")
        if a in ("same", "apart"):
            named = sum(x is not None for x in (self.other_person_id, self.road_ref, self.said_name))
            if named != 1:
                raise ValueError(f"{a} names one thing: another someone, a road, or a name")
            if not self.said_by:
                raise ValueError(f"{a} keeps who said so")
            if self.other_person_id == self.person_id:
                raise ValueError("somebody is always the same as themselves")
        elif self.other_person_id is not None:
            raise ValueError("only same and apart name another someone")
        if (self.look_on is not None) != (a in HOLDS or a == "looked"):
            raise ValueError("matters, changed, still and looked, and only those, have a day to look again")
        if self.look_on is not None and self.look_on <= self.at:
            raise ValueError("the day to look again is after today")
        asked = (self.owes is not None, self.open_kind is not None, bool((self.words or "").strip()))
        if (a == "asked") != all(asked) or (a != "asked" and any(asked)):
            raise ValueError("asked, and only that, says who owes what, in words")
        if a == "asked" and self.open_kind == "correction" and self.owes != "orion":
            raise ValueError("a correction is something Orion owes")
        if (self.closes_event_id is not None) != (a == "answered") or (
                self.closes_event_id is not None and not EVENT_ID_RE.fullmatch(self.closes_event_id)):
            raise ValueError("answered, and only that, names the asked event it closes")
        return self


__all__ = ["CITE_TABLES", "ENDS", "NO_ROAD", "EVENT_ID_RE", "HANDLE_RE", "HOLDS", "LOOK_AGAIN", "MAX_CITES", "MAX_TEXT_CHARS", "ORION_SOMEONE_CHANNEL",
           "ORION_SOMEONE_KIND", "OrionSomeoneEventV1", "PERSON_ID_RE", "ROAD_KINDS", "SOMEONE_REF", "SomeoneCiteV1", "new_event_id",
           "person_of_ref", "someone_ref"]
