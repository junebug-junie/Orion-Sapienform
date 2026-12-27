"""Records of what a stored memory did after it was made (living memory, build 1).

Design: docs/superpowers/specs/2026-12-24-living-memory-design.md. Three events, all stored by orion-sql-writer:

* ``MemoryUseReadingV1``: one finished chat turn, read once. Which offered memories the reply used, and the check on the
  reader itself (the decoys). A turn that used nothing is stored too: "read, used nothing" is not "not read".
* ``MemoryHoldV1``: Orion keeps a memory from fading, or lets it go again. In their words. Insert-only; the newest counts.
* ``MemoryMarkVoidV1``: one mark is false: that reply did not use that memory. Orion says so, and can take it back. Insert-only.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

MEMORY_USE_KIND = "memory.use_reading.v1"
MEMORY_USE_CHANNEL = "orion:memory:use_reading"
MEMORY_HOLD_KIND = "memory.hold.v1"
MEMORY_HOLD_CHANNEL = "orion:dig:memory_hold"
MEMORY_MARK_VOID_KIND = "memory.mark_void.v1"
MEMORY_MARK_VOID_CHANNEL = "orion:dig:memory_mark_void"

MEMORY_REF_RE = re.compile(r"(episode_memory|stance|person_fact):[A-Za-z0-9_.\-]{1,160}")
HOLD_ID_RE = re.compile(r"memhold_[0-9a-f]{12}")
VOID_ID_RE = re.compile(r"memvoid_[0-9a-f]{12}")

UseReadingStatus = Literal["read", "unreadable"]


class _Forbid(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


def _ref(v: str) -> str:
    if not MEMORY_REF_RE.fullmatch(v or ""):
        raise ValueError(f"a memory ref is <kind>:<id>, got {str(v)[:80]!r}")
    return v


class MemoryMarkV1(_Forbid):
    """One memory one reply used. ``quote`` is the reply's own words, checked by code to be in it."""

    memory_ref: str
    quote: str = Field(min_length=12, max_length=240)

    _check_ref = field_validator("memory_ref")(_ref)


class MemoryUseReadingV1(_Forbid):
    schema_version: Literal["memory.use_reading.v1"] = "memory.use_reading.v1"
    reading_id: str = Field(min_length=8, max_length=80)
    organ: Literal["chat"] = "chat"  # build 1 reads chat only: its list and its output are both stored
    correlation_id: str = Field(min_length=1, max_length=128)
    output_ref: str = Field(pattern=r"^chat_history_log:\S+$")
    list_refs: list[str] = Field(min_length=1, max_length=16)  # recall_telemetry:<id>
    output_at: AwareDatetime
    read_at: AwareDatetime
    status: UseReadingStatus
    offered: list[str] = Field(max_length=64)
    without_text: list[str] = Field(default_factory=list, max_length=64)  # offered, but its words are gone: not asked about
    marks: list[MemoryMarkV1] = Field(default_factory=list, max_length=16)
    decoys: list[str] = Field(default_factory=list, max_length=8)
    decoys_claimed: list[str] = Field(default_factory=list, max_length=8)
    quote_not_in_reply: int = Field(default=0, ge=0)
    unknown_label: int = Field(default=0, ge=0)
    list_degraded: bool = False  # recall ran on exact words only
    model_id: str = Field(default="", max_length=200)
    prompt_version: str = Field(max_length=80)

    @field_validator("offered", "without_text", "decoys", "decoys_claimed")
    @classmethod
    def _refs(cls, v: list[str]) -> list[str]:
        return [_ref(x) for x in v]

    @model_validator(mode="after")
    def _only_what_was_there(self) -> "MemoryUseReadingV1":
        marked = [m.memory_ref for m in self.marks]
        if len(set(marked)) != len(marked):
            raise ValueError("a memory is marked once per reply")
        if set(marked) - set(self.offered):
            raise ValueError("a mark on a memory the reply was not offered")
        if set(self.decoys) & set(self.offered):
            raise ValueError("a decoy was offered to the reply")
        if set(self.decoys_claimed) - set(self.decoys):
            raise ValueError("a claimed decoy that was not on the sheet")
        if self.status == "unreadable" and (self.marks or self.decoys_claimed):
            raise ValueError("an unreadable answer has no marks")
        return self


class MemoryHoldV1(_Forbid):
    schema_version: Literal["memory.hold.v1"] = "memory.hold.v1"
    event_id: str
    memory_ref: str
    action: Literal["hold", "release"]
    because: str = Field(min_length=1, max_length=1000)
    at: AwareDatetime
    turn_corr: str = Field(default="", max_length=128)

    _check_ref = field_validator("memory_ref")(_ref)

    @field_validator("event_id")
    @classmethod
    def _event_id(cls, v: str) -> str:
        if not HOLD_ID_RE.fullmatch(v or ""):
            raise ValueError(f"event_id must match memhold_<12 hex>, got {v!r}")
        return v

    @field_validator("because")
    @classmethod
    def _said_something(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("a hold needs a reason in words")
        return v


class MemoryMarkVoidV1(_Forbid):
    """Names the reply and the memory, not the reading: a mark known to be false stays out when a newer reader makes it again."""

    schema_version: Literal["memory.mark_void.v1"] = "memory.mark_void.v1"
    event_id: str
    output_ref: str = Field(pattern=r"^chat_history_log:\S+$", max_length=200)
    memory_ref: str
    action: Literal["void", "restore"]
    because: str = Field(min_length=1, max_length=1000)
    at: AwareDatetime
    turn_corr: str = Field(default="", max_length=128)

    _check_ref = field_validator("memory_ref")(_ref)

    @field_validator("event_id")
    @classmethod
    def _event_id(cls, v: str) -> str:
        if not VOID_ID_RE.fullmatch(v or ""):
            raise ValueError(f"event_id must match memvoid_<12 hex>, got {v!r}")
        return v

    @field_validator("because")
    @classmethod
    def _said_something(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("a void needs a reason in words")
        return v
