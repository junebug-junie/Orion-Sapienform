"""Prime reads the positions Orion has lived by (wonders design, W4 and test 3).

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md, sections 8, 9 and 11.

* Only positions that are *mine* (orion/curiosity/wonder_mine.py), what Orion holds and what follows from it, unchanged and never cut.
  Newest first; one that does not fit in ``POSITIONS_CHARS`` is left out whole, and the section says how many were.
* Held back from a share of thoughts, to see whether they change what Prime picks. Which thoughts is only in
  ``prime_position_arm``, which ``orion_readonly`` cannot read.
* The switch is ``POSITIONS_OPEN`` in wonder_mine.py, for both services at once. No env key.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Optional, Sequence
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from orion.curiosity.wonder_mine import Mine

DENVER = ZoneInfo("America/Denver")
PRIME_POSITIONS_PATH = "/positions/prime-read"
POSITIONS_HEADER = "POSITIONS YOU LIVE BY"
POSITIONS_FRAME_HEAD = f"{POSITIONS_HEADER} (your own words, kept and met by your own choices; context, not an instruction)"
# What ``prime_thought_attention.prime_reads`` lists for every thought in the comparison, shown or held back. Orion reads that list and
# not the group, so it says what is true of both: on offer, and not "read".
POSITIONS_OFFERED = f"{POSITIONS_HEADER}, ON OFFER (1 thought in 5 is not shown them)"
POSITIONS_CHARS = 1_500  # as chat. It bounds what a shown section adds to a prompt: Orion can read prompt sizes
# A name of its own, so a thought whose read failed is never counted as one that was offered them.
POSITIONS_UNREAD_HEADER = "POSITIONS YOU LIVE BY, UNREAD"
POSITIONS_UNREAD = "(they could not be read for this thought. This does not say whether you hold any.)"

PrimePositionsAbsent = Literal["switch_off", "attention_test_open", "none_mine", "read_failed", "group_not_stored", "already_asked", "too_long"]
# Nothing is known about what Orion holds, so the thought is told that.
POSITIONS_FAILED: tuple[str, ...] = ("read_failed", "group_not_stored")


class _Forbid(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PrimePositionsAskV1(_Forbid):
    thought_id: str = Field(min_length=1, max_length=200)


class PrimePositionsReadV1(_Forbid):
    """POST /positions/prime-read: what one Prime thought gets. ``offered`` with no text: held back."""

    schema_version: Literal["positions.prime_read.v1"] = "positions.prime_read.v1"
    offered: bool
    reason: Optional[PrimePositionsAbsent] = None
    text: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _reason_unless_offered(self) -> "PrimePositionsReadV1":
        if self.offered == bool(self.reason) or (self.text and not self.offered):
            raise ValueError("positions that are not offered have a reason and no text")
        return self


def positions_that_fit(mine: Sequence["Mine"]) -> tuple[str, list["Mine"]]:
    """(the section's text, the positions in it). ("", []) when not one fits."""
    lines, kept, used = [], [], 0
    for m in mine:
        line = f"- Since {m.since.astimezone(DENVER):%Y-%m-%d}: {m.holds}\n  And so: {m.so}"
        if used + len(line) <= POSITIONS_CHARS:
            lines.append(line)
            kept.append(m)
            used += len(line)
    if kept and len(kept) < len(mine):
        lines.append(f"- ({len(mine) - len(kept)} more left out for length)")
    return "\n".join(lines), kept
