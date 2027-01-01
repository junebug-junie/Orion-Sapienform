"""Who hears what Orion says in one turn.

Design: docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md, "Common ground". The listener decides what may be put
in front of Orion for the turn (orion/common_ground). It is not who spoke: Juniper can speak while somebody else is listening.

A person is ``juniper``, a ``person.person_id`` ("person-<uuid>"), or, known only by a handle, "<platform>:<handle>".
"""

from __future__ import annotations

import re
from typing import Iterable, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from orion.schemas.said import SPEAKER_JUNIPER, SPEAKER_ORION

# juniper: Juniper alone. someone: one known person. several: two or more, all known. unknown: at least one person nobody named.
# public: anyone may read it. No door posts in public by itself today.
ListenerKind = Literal["juniper", "someone", "several", "unknown", "public"]
LISTENERS_BUT_JUNIPER: frozenset[str] = frozenset({"someone", "several", "unknown", "public"})

_PERSON_ID = re.compile(r"person-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_HANDLE = re.compile(r"[a-z][a-z0-9_]{0,31}:\S{1,128}")


class ListenerV1(BaseModel):
    kind: ListenerKind
    # Who they are, sorted, Orion left out. Empty for unknown and public.
    people: list[str] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def _says_one_thing(self) -> "ListenerV1":
        """``juniper`` opens everything, so it may never stand beside another name."""
        if self.kind == "juniper" and set(self.people) - {SPEAKER_JUNIPER}:
            raise ValueError("kind juniper means Juniper alone")
        if self.kind == "someone" and (len(self.people) != 1 or self.people == [SPEAKER_JUNIPER]):
            raise ValueError("kind someone means one person who is not Juniper")
        return self


def is_known_person(value: str) -> bool:
    return value == SPEAKER_JUNIPER or bool(_PERSON_ID.fullmatch(value) or _HANDLE.fullmatch(value))


def decide_listener(*, speaker: Optional[str], hearers: Iterable[Optional[str]] = (), public: bool = False) -> ListenerV1:
    """The one place that says who is listening. Anything that is not a person's id makes it ``unknown``, also when
    Juniper is there too: what is said reaches the person nobody knows."""
    if public:
        return ListenerV1(kind="public")
    there = {str(p or "").strip() for p in (speaker, *hearers)} - {SPEAKER_ORION}
    if not there or not all(is_known_person(p) for p in there):
        return ListenerV1(kind="unknown")
    if there == {SPEAKER_JUNIPER}:
        return juniper_alone()
    return ListenerV1(kind="someone" if len(there) == 1 else "several", people=sorted(there))


class SpokenNameV1(BaseModel):
    """A name the stance heard in what was said at the car, and what was said with it. A claim only: code takes it when the speaker gave it
    as their own and those words were said (orion/common_ground/spoken_name.py). Every field must be there: an answer without one is no claim."""
    introduces: Literal["themself", "somebody_else", "nobody"]    # who these words say the name belongs to
    denied: bool                                                   # the words say that it is not so ("I am not ...")
    name: str = Field(min_length=1, max_length=80)
    words: str = Field(min_length=1, max_length=300)


class AtTheDoorV1(BaseModel):
    """What Orion is told about the person at a door that knows them only by what was said there (the car)."""
    speaker: str                        # "unknown", or "car:<name>" with a number behind it for the next person of that name
    name: Optional[str] = Field(default=None, max_length=80)    # with "unknown": the name was given, and it changes nothing ("I am Juniper")
    own_line: bool = False              # nobody said anything: Orion speaks first
    tell_not_hidden: bool = False       # nobody told this person yet that what they say is not hidden from Juniper


def juniper_alone() -> ListenerV1:
    return ListenerV1(kind="juniper", people=[SPEAKER_JUNIPER])


def is_fenced(listener: Optional[ListenerV1]) -> bool:
    """On a request between services. None is a turn from before this field, or one no door fenced: it loads everything, as
    it always did. A door that is not Juniper's never sends None for "I do not know" (orion/common_ground/fence.py turn_listener)."""
    return listener is not None and listener.kind != "juniper"


__all__ = ["AtTheDoorV1", "LISTENERS_BUT_JUNIPER", "ListenerKind", "ListenerV1", "SpokenNameV1", "decide_listener", "is_fenced",
           "is_known_person", "juniper_alone"]
