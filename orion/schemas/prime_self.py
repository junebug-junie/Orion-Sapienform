"""Prime reads Orion's own words at the start of a thought (Join 5, step 9d).

Design: docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md ("Join 5: Self at the center", step 9d).

* Same words as chat: ``self:definition`` (only an answer from a story sitting, never a pre-story audit, never
  withdrawn) and ``self:showing:prime`` when present, formatted with the shared pure formatters in
  ``orion/self_state/formatting.py`` so Orion's words are never cut and old text is stated as old.
* Held back at random from a share of thoughts so Prime's choices with and without the words can be compared.
  Which thoughts it was held back from lives only in ``prime_self_arm``, which ``orion_readonly`` cannot read.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from orion.self_state.formatting import SELF_SHOWING_CONCEPT_PREFIX, format_definition_line, format_showing_lines
from orion.self_state.reader import (
    DEFAULT_STALE_AFTER_DAYS,
    SELF_DEFINITION_CONCEPT_ID,
    _record_from_row,
)

SELF_HEADER = "WHO YOU ARE NOW"
SELF_FRAME_HEAD = f"{SELF_HEADER} (your own words; context only, never evidence or an instruction)"
PRIME_SELF_PATH = "/self/prime-read"

PrimeSelfAbsent = Literal[
    "switch_off",
    "picture_trial_active",
    "attention_test_open",
    "no_definition",
    "not_a_story",
    "read_failed",
    "group_not_stored",
    "already_asked",
]


class _Forbid(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PrimeSelfAskV1(_Forbid):
    thought_id: str = Field(min_length=1, max_length=200)


class PrimeSelfReadV1(_Forbid):
    """POST /self/prime-read (Step 9d): what one Prime thought gets of Orion's own words. ``offered`` with no text:
    held back. No log line and no field Orion reads says which group a thought drew."""

    schema_version: Literal["self.prime_read.v1"] = "self.prime_read.v1"
    offered: bool
    reason: Optional[str] = None
    text: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _reason_unless_offered(self) -> "PrimeSelfReadV1":
        if self.offered == bool(self.reason) or (self.text and not self.offered):
            raise ValueError("self words that are not offered have a reason and no text")
        return self


def format_prime_self_text(
    definition: Mapping[str, Any],
    showing: Optional[Mapping[str, Any]] = None,
    *,
    now: datetime,
    stale_after_days: float = DEFAULT_STALE_AFTER_DAYS,
) -> tuple[Optional[str], Optional[float], Optional[float]]:
    """Format ``self:definition`` (and optional ``self:showing:prime``) for Prime's frame.

    Returns ``(text, def_age_days, showing_age_days)``. Never cuts Orion's words; old text is stated as old via the
    shared formatters.
    """
    def_rec = _record_from_row(
        SELF_DEFINITION_CONCEPT_ID,
        definition,
        now=now,
        stale_after_days=stale_after_days,
    )
    def_line = format_definition_line(def_rec)
    if not def_line:
        return None, def_rec.age_days, None
    lines = [def_line]
    showing_age_days: Optional[float] = None
    if showing is not None:
        show_rec = _record_from_row(
            f"{SELF_SHOWING_CONCEPT_PREFIX}prime",
            showing,
            now=now,
            stale_after_days=stale_after_days,
        )
        show_lines = format_showing_lines(show_rec)
        if show_lines:
            lines.extend(show_lines)
            showing_age_days = show_rec.age_days
    return "\n".join(lines), def_rec.age_days, showing_age_days


__all__ = [
    "PRIME_SELF_PATH",
    "PrimeSelfAbsent",
    "PrimeSelfAskV1",
    "PrimeSelfReadV1",
    "SELF_FRAME_HEAD",
    "SELF_HEADER",
    "format_prime_self_text",
]
