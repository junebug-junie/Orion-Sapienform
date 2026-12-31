"""The experience graph's one link and Orion's working context (issue #5155; design 2026-12-15-prime-presence-mesh).

``experience_edge`` rows join two stored things by id, with the record that proves it. ``working_context_snapshot`` rows
say what was within reach at one moment. Computed and stored; nothing is steered by them yet. No bus channel."""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

# caused: the first led to the second being made. cites: the first names the second as used. about: the first touches
# the second. same_entity, same_concept and followed are the design's other kinds; no writer makes them yet, so they
# are not in the contract (a checked candidate will need the first two, issue #5113).
EdgeKind = Literal["cites", "caused", "about"]
ORIGIN_EARNED = "earned"          # the source record was stored after the link writers were switched on
ORIGIN_BACKFILL = "backfill:"     # + the writer: the record is older than the writers


class ExperienceEdgeV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    from_ref: str = Field(min_length=3, max_length=470)
    to_ref: str = Field(min_length=3, max_length=470)
    kind: EdgeKind
    weight: float = Field(gt=0.0)
    evidence_ref: str = Field(min_length=3, max_length=600)  # the stored record that proves the link
    written_by: str
    origin: str
    observed_at: AwareDatetime  # when the source record was stored, never when the link was written


class HolderV1(BaseModel):
    """One thing Orion is holding: it sends attention along its links."""

    model_config = ConfigDict(extra="ignore")
    ref: str
    why: Literal["turn", "concern", "question", "want"]


class FedByV1(BaseModel):
    model_config = ConfigDict(extra="ignore")
    holder: str
    via: str       # the last thing on the path before this one ("" when this is the holder)
    share: float   # how much of that holder's attention arrives here, 0..1


class ContextThingV1(BaseModel):
    model_config = ConfigDict(extra="ignore")
    ref: str
    own: float
    context: float
    total: float
    periods: list[str] = Field(default_factory=list)  # which clocks its uses were timed by (PERIOD_*)
    fed_by: list[FedByV1] = Field(default_factory=list)


class WorkingContextV1(BaseModel):
    model_config = ConfigDict(extra="ignore")
    at: AwareDatetime
    reason: str
    held: list[HolderV1] = Field(default_factory=list)
    things: list[ContextThingV1] = Field(default_factory=list)
    things_total: int = 0
    links: int = 0
    concerns_read: bool = True  # False: Prime's concerns at this moment are not known; the rest still counts
    steers: bool = False


__all__ = ["ORIGIN_BACKFILL", "ORIGIN_EARNED", "ContextThingV1", "EdgeKind", "ExperienceEdgeV1", "FedByV1",
           "HolderV1", "WorkingContextV1"]
