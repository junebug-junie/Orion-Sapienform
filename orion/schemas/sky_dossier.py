"""SkyDossierV1: what one thing on the Inner Sky is, in plain words, with its next hops.

Built by ``orion.sky_trail.resolve`` for the Hub route ``GET /api/inner-sky/explain`` and for Orion's
``dig sky <ref>``. HTTP / CLI payload only: no bus channel. Deterministic: no model writes any field.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

SkySeverity = Literal["red", "amber", "normal", "unknown"]


class SkyStatusV1(BaseModel):
    """Whether the thing is a problem. ``rule`` names the verdict rule that fired; ``detail`` is the source
    row's own reason text, clipped."""

    model_config = ConfigDict(extra="forbid")

    severity: SkySeverity
    rule: str
    detail: Optional[str] = None


class SkyFactV1(BaseModel):
    """One fact. ``source`` names the table.column it was read from."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: Any = None
    source: str


class SkyHopV1(BaseModel):
    """One next hop. ``ref`` is a sky ref that opens it, or null when the hop is a fact with no row of its own."""

    model_config = ConfigDict(extra="forbid")

    ref: Optional[str] = None
    relation: str
    label: str
    source: str


class SkyRowV1(BaseModel):
    """The source row, clipped (no value longer than 2 KB) and passed through the blind filter."""

    model_config = ConfigDict(extra="forbid")

    table: str
    key: str
    fields: dict[str, Any] = Field(default_factory=dict)


class SkyDossierV1(BaseModel):
    """One sky ref, resolved. Invariant: a dossier whose trail has no hop says why in ``gaps``."""

    model_config = ConfigDict(extra="forbid")

    ref: str
    title: str
    plain: str = Field(min_length=1)
    at: Optional[float] = None
    status: SkyStatusV1
    facts: list[SkyFactV1] = Field(default_factory=list)
    trail: list[SkyHopV1] = Field(default_factory=list)
    row: Optional[SkyRowV1] = None
    dig: str
    gaps: list[str]
    read_at: float

    @model_validator(mode="after")
    def _empty_trail_says_why(self) -> "SkyDossierV1":
        if not self.trail and not self.gaps:
            raise ValueError("a dossier with no hop beyond the row must say why in gaps")
        if not self.plain.strip():
            raise ValueError("plain must hold words")
        return self
