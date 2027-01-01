"""Orion's wants: a want Orion said, in Orion's own words (issue #4693).

Spec: docs/superpowers/specs/2026-12-09-orions-wants-design.md.

Orion authors every row with ``python -P -m orion.dig want ...``. Nothing extracts a want from
chat text for Orion. Each command publishes one ``OrionWantEventV1`` on ``orion:dig:want``;
orion-sql-writer appends it to ``orion_want_event`` (insert-only). A want's current words and
status are its newest event; the older events are its history.

``turn_corr`` is the correlation id of the turn the command ran in (the harness sets
``ORION_TURN_CORRELATION_ID`` for the turn's Bash). For a chat turn it equals
``chat_history_log.correlation_id``, so a later turn can open what was said when the want was spoken.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, field_validator, model_serializer, model_validator

from orion.schemas.orion_someone import person_of_ref

ORION_WANT_KIND = "orion.want.v1"
ORION_WANT_CHANNEL = "orion:dig:want"

WANT_ID_RE = re.compile(r"want_[0-9a-f]{12}")
EVENT_ID_RE = re.compile(r"wantev_[0-9a-f]{12}")
MAX_WORDS_CHARS = 1000
MAX_BECAUSE_CHARS = 1000
MAX_ALSO_SUPERSEDES = 8

WantAction = Literal["spoke", "changed", "dropped", "held", "rested", "waiting", "met", "trying", "still_open"]
WantStatus = Literal["active", "dropped", "met"]

# The life of a want (design 2026-12-24-life-of-a-want). Orion holds a few wants; new records that point at an anchor touch them.
ORION_WANT_TOUCH_MARK_KIND = "orion.want.touch_mark.v1"
ORION_WANT_TOUCH_MARK_CHANNEL = "orion:dig:want:touch"
MAX_HELD = 5
MAX_ABOUT = 8
HUB_REFS = frozenset({"person:juniper", "person:orion"})  # in most memories, so a link to one says nothing
UNKNOWN_PERSON_REF = "person:unknown"
WAIT_NEXT_TOUCH = "next_touch"
WAIT_JUNIPER_CHAT = "juniper_chat"
WAIT_AT_PREFIX = "at:"
TOUCH_ID_RE = re.compile(r"wanttouch_[0-9a-f]{12}")
ABOUT_REF_RE = re.compile(r"(?:prior|want|understanding_claim|pursuit):\S(?:.*\S)?")  # orion/way_round/seats.py ABOUT_PREFIXES

# A need reaches for a want (design 2026-12-25-need-reaches-want). The needs a want can be for: orion/prime/hunger.py decides when each rises.
WANT_NEEDS = ("connection", "surprise", "learning")
REACH_ID_RE = re.compile(r"needreach_[0-9a-f]{12}")


def need_reach_id(need: str, need_ref: str, want_id: Optional[str] = None) -> str:
    """The id of one reach (a row of ``orion_need_reach``): the same rise of a need for the same want, or for none, is the same reach."""
    return "needreach_" + hashlib.sha256(f"{need}|{need_ref}|{want_id or ''}".encode()).hexdigest()[:12]


def check_wait_for(value: str) -> str:
    """``next_touch``, ``juniper_chat``, ``someone:<person id>`` (words from somebody who matters to Orion), or ``at:<ISO time with a zone>``."""
    if value in (WAIT_NEXT_TOUCH, WAIT_JUNIPER_CHAT) or person_of_ref(value) is not None:
        return value
    if value.startswith(WAIT_AT_PREFIX):
        when = datetime.fromisoformat(value[len(WAIT_AT_PREFIX):].replace("Z", "+00:00"))
        if when.tzinfo is not None:
            return value
    raise ValueError(f"wait_for is next_touch, juniper_chat, someone:<person id> or at:<time with a zone>, got {value!r}")


def new_want_id() -> str:
    return f"want_{uuid4().hex[:12]}"


def new_event_id() -> str:
    return f"wantev_{uuid4().hex[:12]}"


class OrionWantEventV1(BaseModel):
    """One act on one want: spoke (a new want), changed (new words, same want), dropped (no longer wanted), held (carried
    for now, with what it is about), rested (put back), waiting (held, with a plan), trying (an act
    begins, with what Orion expects), still_open (it ended and the want is not met yet), met (Orion says it came true)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["orion.want.v1"] = "orion.want.v1"
    event_id: str = Field(default_factory=new_event_id)
    want_id: str
    action: WantAction
    # Orion's exact words for the want after this event (a drop repeats the words it drops).
    words: str = Field(min_length=1, max_length=MAX_WORDS_CHARS)
    because: str = Field(min_length=1, max_length=MAX_BECAUSE_CHARS)
    status: WantStatus
    at: datetime
    # The turn this command ran in; "" when it ran outside a turn (no ORION_TURN_CORRELATION_ID).
    turn_corr: str = Field(default="", max_length=128)
    # The event this one replaces (changed / dropped); None for spoke.
    supersedes_event_id: Optional[str] = None
    # Other heads this event also ends. Only when two turns answered the same version at once (a raced want):
    # one change or drop then supersedes every head, so the want has one head again and keeps all its history.
    also_supersedes: list[str] = Field(default_factory=list, max_length=MAX_ALSO_SUPERSEDES)
    # held only: exact refs of what the want is about. Empty is allowed, and then nothing can touch it.
    about: list[str] = Field(default_factory=list, max_length=MAX_ABOUT)
    # trying only: what Orion expects to come of it, stored before the act so the result can be compared with it.
    expect: Optional[str] = Field(default=None, max_length=MAX_BECAUSE_CHARS)
    # waiting only: what brings the want back to Prime.
    wait_for: Optional[str] = Field(default=None, max_length=64)
    # spoke and held only: the needs Orion says this want is for. Never guessed by code. The newest held event's count; if that names
    # none, the spoke's (orion.wants.story.serves_in_force).
    serves: list[str] = Field(default_factory=list, max_length=len(WANT_NEEDS))
    # spoke and held only: the open need (a reach with no want) that this was said or held in answer to.
    from_need: Optional[str] = Field(default=None, max_length=64)

    @field_validator("want_id")
    @classmethod
    def _want_id(cls, v: str) -> str:
        if not WANT_ID_RE.fullmatch(v or ""):
            raise ValueError(f"want_id must match want_<12 hex>, got {v!r}")
        return v

    @field_validator("event_id")
    @classmethod
    def _event_id(cls, v: str) -> str:
        if not EVENT_ID_RE.fullmatch(v or ""):
            raise ValueError(f"event_id must match wantev_<12 hex>, got {v!r}")
        return v

    @field_validator("words", "because")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not str(v).strip():
            raise ValueError("must not be blank")
        return v

    @field_validator("at")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("at must be timezone-aware")
        return v

    @model_validator(mode="after")
    def _shape(self) -> "OrionWantEventV1":
        if self.action == "spoke" and self.supersedes_event_id is not None:
            raise ValueError("a spoke event starts a want; it supersedes nothing")
        if self.action != "spoke" and not self.supersedes_event_id:
            raise ValueError(f"a {self.action} event names the event it supersedes")
        if self.supersedes_event_id is not None and not EVENT_ID_RE.fullmatch(self.supersedes_event_id):
            raise ValueError("supersedes_event_id must match wantev_<12 hex>")
        if self.also_supersedes:
            if self.action == "spoke":
                raise ValueError("a spoke event starts a want; it supersedes nothing")
            if any(not EVENT_ID_RE.fullmatch(x or "") for x in self.also_supersedes):
                raise ValueError("also_supersedes ids must match wantev_<12 hex>")
            if len(set(self.also_supersedes)) != len(self.also_supersedes) or \
                    self.supersedes_event_id in self.also_supersedes:
                raise ValueError("also_supersedes names each other head once, never supersedes_event_id again")
        if self.event_id == self.supersedes_event_id or self.event_id in self.also_supersedes:
            raise ValueError("an event never supersedes itself (the want would have no head)")
        want_status = {"dropped": "dropped", "met": "met"}.get(self.action, "active")
        if self.status != want_status:
            raise ValueError(f"a {self.action} event leaves the want {want_status}, not {self.status}")
        if self.about and self.action != "held":
            raise ValueError("only a held event says what the want is about")
        if len(set(self.about)) != len(self.about) or any(":" not in r or not r.strip() == r for r in self.about):
            raise ValueError("about names each exact ref once, as <kind>:<id>")
        if HUB_REFS & set(self.about):
            raise ValueError("Juniper and Orion are in most memories, so a want can not be anchored to either")
        if (self.expect is not None) != (self.action == "trying") or (self.expect is not None and not self.expect.strip()):
            raise ValueError("a trying event, and only that, says what Orion expects")
        if (self.wait_for is not None) != (self.action == "waiting"):
            raise ValueError("a waiting event, and only that, names what it waits for")
        if self.wait_for is not None:
            check_wait_for(self.wait_for)
        if (self.serves or self.from_need is not None) and self.action not in ("spoke", "held"):
            raise ValueError("only a spoke or held event names the needs a want is for, or the need it came from")
        if len(set(self.serves)) != len(self.serves) or not set(self.serves) <= set(WANT_NEEDS):
            raise ValueError(f"serves names each need once, from {', '.join(WANT_NEEDS)}")
        if self.from_need is not None and not REACH_ID_RE.fullmatch(self.from_need):
            raise ValueError("from_need must match needreach_<12 hex>")
        return self


class OrionWantTouchMarkV1(BaseModel):
    """Orion's own word on one touch: it is about this want, or it is not. The newest mark counts. With ``want_id`` and
    ``record_ref`` Orion links a record nothing had linked, such as an act of their own. With ``about_ref`` and ``record_ref`` the
    mark is on a seat in the now (The way round, part 6b): this record is, or is not, about that belief, want, claim or pursuit."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["orion.want.touch_mark.v1"] = "orion.want.touch_mark.v1"
    mark_id: str = Field(default_factory=lambda: f"wantmark_{uuid4().hex[:12]}")
    touch_id: str
    about_this: bool
    want_id: Optional[str] = Field(default=None, max_length=64)
    record_ref: Optional[str] = Field(default=None, max_length=256)
    about_ref: Optional[str] = Field(default=None, max_length=300)
    at: datetime
    turn_corr: str = Field(min_length=1, max_length=128)

    @model_serializer(mode="wrap")
    def _omit_no_about(self, handler: SerializerFunctionWrapHandler) -> Any:
        """A mark without the field is the message it was before the field existed, so an older sql-writer still accepts it."""
        out = handler(self)
        if isinstance(out, dict) and out.get("about_ref") is None:
            out.pop("about_ref", None)
        return out

    @model_validator(mode="after")
    def _shape(self) -> "OrionWantTouchMarkV1":
        if not TOUCH_ID_RE.fullmatch(self.touch_id):
            raise ValueError("touch_id must match wanttouch_<12 hex>")
        if self.about_ref is not None:
            if not ABOUT_REF_RE.fullmatch(self.about_ref):
                raise ValueError("about_ref must be prior:, want:, understanding_claim: or pursuit: and an id")
            if self.want_id is not None or ":" not in (self.record_ref or ""):
                raise ValueError("a mark on a seat names about_ref and an exact <kind>:<id> record, and no want_id")
        elif (self.want_id is None) != (self.record_ref is None):
            raise ValueError("a link names both the want and the record")
        if self.want_id is not None and not (WANT_ID_RE.fullmatch(self.want_id) and ":" in (self.record_ref or "") and self.about_this):
            raise ValueError("a link is about_this, with a want id and an exact <kind>:<id> record")
        if self.at.tzinfo is None:
            raise ValueError("at must be timezone-aware")
        return self
