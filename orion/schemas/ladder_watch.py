"""One row per run of the substrate ladder watch, so Orion can read what the watch said.

The watch (``scripts/check_substrate_ladder_liveness.py``, host cron, every 10 minutes) printed its
verdict to a log file only. From cron it now publishes one ``LadderWatchRunV1`` on
``orion:record:ladder_watch_run``; orion-sql-writer appends it to ``orion_ladder_watch_run``
(insert-only). Orion reads the table as orion_readonly.

The row answers three questions: did the watch run, what did the organ acts check say, and which
organs still owe acts. A read that failed is ``cannot_check``. The shape rules below refuse a row
that would make a failed read look like ``ok``.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

LADDER_WATCH_RUN_KIND = "ladder.watch.run.v1"
LADDER_WATCH_RUN_CHANNEL = "orion:record:ladder_watch_run"

MAX_ITEMS = 64
MAX_ITEM_CHARS = 600
MAX_LINE_CHARS = 4000

WatchResult = Literal["green", "red", "cannot_check"]
OrganActsVerdict = Literal["ok", "problem", "cannot_check"]


class LadderWatchRunV1(BaseModel):
    schema_version: Literal["ladder.watch.run.v1"] = "ladder.watch.run.v1"
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    # Counted on the host, one per cron run, before the row is sent. It says why a row is missing:
    # a skipped number is a run whose row was lost; no skipped number across a hole in time means
    # no run got as far as being counted (cron down, or the watch died in its checks). None when the
    # counter could not be used.
    run_seq: Optional[int] = Field(default=None, ge=1)
    # Which counter: host and the time it was made. A lost counter starts again at 1 under a new name, so
    # numbers are only compared inside one name.
    run_counter: Optional[str] = Field(default=None, min_length=1, max_length=200)
    checked_at: datetime
    # The whole watch's last line: GREEN, RED or CANNOT CHECK.
    watch_result: WatchResult
    # Which checks are red, over the whole watch, by the same keys as the Hub card. Empty unless red.
    # Real keys only: when more than MAX_ITEMS are red, every kind keeps at least one,
    # and the total says how many there are.
    red_checks: list[str] = Field(default_factory=list, max_length=MAX_ITEMS)
    red_checks_total: int = Field(default=0, ge=0)
    # The organ acts check alone.
    organ_acts_verdict: OrganActsVerdict
    # What the check printed, word for word; for cannot_check, why it could not run.
    organ_acts_line: str = Field(min_length=1, max_length=MAX_LINE_CHARS)
    # Distinct actors in grammar_acts. None when the check could not read them.
    live_actors: Optional[int] = Field(default=None, ge=0)
    problems: list[str] = Field(default_factory=list, max_length=MAX_ITEMS)
    # "actor (until YYYY-MM-DD)": claimed by an organ, no act yet, still inside its date.
    waiting: list[str] = Field(default_factory=list, max_length=MAX_ITEMS)
    # Actors listed as unproven that have a first act now.
    first_seen: list[str] = Field(default_factory=list, max_length=MAX_ITEMS)
    # Organs that choose and file no act yet.
    owing: list[str] = Field(default_factory=list, max_length=MAX_ITEMS)
    # Every check of the whole watch that could not run this tick.
    could_not_check: list[str] = Field(default_factory=list, max_length=MAX_ITEMS)

    @field_validator("checked_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("checked_at needs a timezone")
        return value

    @field_validator("organ_acts_line")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("organ_acts_line is blank")
        return value

    @field_validator("red_checks", "problems", "waiting", "first_seen", "owing", "could_not_check")
    @classmethod
    def _items(cls, value: list[str]) -> list[str]:
        for item in value:
            if not item.strip() or len(item) > MAX_ITEM_CHARS:
                raise ValueError(f"each item is 1..{MAX_ITEM_CHARS} characters")
        return value

    @model_validator(mode="after")
    def _a_failed_read_is_never_ok(self) -> "LadderWatchRunV1":
        v = self.organ_acts_verdict
        if (self.watch_result == "red") != bool(self.red_checks):
            raise ValueError("a red watch names its red checks, and no other result has any")
        named, total = len(self.red_checks), self.red_checks_total
        if total < named or (total > named and named < MAX_ITEMS):
            raise ValueError("red_checks_total counts every red check, and only a full list leaves some out")
        if (self.run_seq is None) != (self.run_counter is None):
            raise ValueError("a run number belongs to a named counter")
        if v == "cannot_check":
            if self.live_actors is not None or self.problems or self.waiting or self.first_seen or self.owing:
                raise ValueError("cannot_check carries no reading")
            if self.watch_result == "green":
                raise ValueError("the watch is not green when organ acts could not be checked")
        else:
            if self.live_actors is None:
                raise ValueError(f"{v} needs live_actors")
            if (v == "problem") != bool(self.problems):
                raise ValueError("problem needs problems, and ok has none")
            if v == "problem" and self.watch_result != "red":
                raise ValueError("an organ acts problem makes the watch red")
        if self.watch_result == "green" and self.could_not_check:
            raise ValueError("the watch is not green when a check could not run")
        return self
