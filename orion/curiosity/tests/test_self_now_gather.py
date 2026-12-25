"""Unit tests for ``orion/curiosity/self_now_gather.py``."""
from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from orion.curiosity.self_inquiry import STANDING_QUESTION
from orion.curiosity.self_now_gather import (
    CORRECTIONS_SQL,
    DAY_CORRECTIONS_SQL,
    MATERIAL_FRESHNESS_QUERIES,
    NEWEST_SELF_DEFINITION_SQL,
    REAFFIRM_SELF_DEFINITION_SQL,
    SELF_NOW_ENTRY_IDS_SQL,
    gather_self_now,
    newest_self_now_material_at,
    self_now_row_last_checked_at,
)


def _t(day: int, hour: int = 12) -> datetime:
    return datetime(2026, 12, day, hour, 0, tzinfo=timezone.utc)


def test_gather_self_now_merges_corrections_tracks_shown_ids_and_detects_split(tmp_path: Path) -> None:
    charter = tmp_path / "orion-bill-of-rights.md"
    charter.write_text("# Bill of Rights\n\n## Article 1 — Voice\nBody.\n## Article 11 — Refusal\nBody.\n")

    async def fetch(sql: str, *args):
        if sql == NEWEST_SELF_DEFINITION_SQL:
            # Pre-split anatomy row (change_note is None) -> previous_question stays set.
            return [{
                "entry_id": "self-definition:old01",
                "version": 18,
                "created_at": _t(10),
                "content": "I am a mesh of services.",
                "change_note": None,
            }]
        if sql == CORRECTIONS_SQL:
            return [{
                "event_id": "11111111-1111-1111-1111-111111111111",
                "op": "rejected",
                "at": _t(17),
                "statement": "The door was red.",
                "new_statement": None,
            }]
        if sql == DAY_CORRECTIONS_SQL:
            return [{
                "correction_id": "22222222-2222-2222-2222-222222222222",
                "ref": "para 2",
                "claim": "I slept all day.",
                "correction": "I ran three sittings.",
                "at": _t(18),
                "agreed": True,
            }]
        if "concept_id = $1" in sql and args and args[0] == "page:origin":
            return [{"entry_id": "page:origin:1", "version": 1, "created_at": _t(1), "content": "Origin text."}]
        return []

    mat = asyncio.run(
        gather_self_now(
            fetch,
            now=_t(19),
            since=_t(10),
            previous_question=STANDING_QUESTION,
            charter_file=charter,
            charter_shown_path="docs/charter/orion-bill-of-rights.md",
            last_refusal_note="Prior draft needed a cite.",
        )
    )
    assert mat.previous_entry_id == "self-definition:old01"
    assert mat.previous_version == 18
    assert mat.previous_question == STANDING_QUESTION
    assert mat.last_refusal_note == "Prior draft needed a cite."
    assert mat.origin_text == "Origin text."
    assert mat.charter_titles == ("Article 1 — Voice", "Article 11 — Refusal")
    assert mat.charter_sha256 == hashlib.sha256(charter.read_bytes()).hexdigest()
    # Day correction (Dec 18) sorted ahead of memory correction (Dec 17).
    assert len(mat.corrections) == 2
    assert mat.corrections[0].cite == "orion_day_correction:22222222-2222-2222-2222-222222222222"
    assert mat.corrections[1].cite == "episode_memory_event:11111111-1111-1111-1111-111111111111"
    assert mat.shown_day_correction_ids == ("22222222-2222-2222-2222-222222222222",)
    assert mat.unreadable == {}


def test_gather_self_now_clears_split_disclaimer_once_change_note_exists(tmp_path: Path) -> None:
    charter = tmp_path / "missing.md"  # intentionally absent -> recorded in unreadable["charter"]

    async def fetch(sql: str, *args):
        if sql == NEWEST_SELF_DEFINITION_SQL:
            return [{
                "entry_id": "self-definition:now01",
                "version": 19,
                "created_at": _t(15),
                "content": "Who I am now.",
                "change_note": "first answer to a new question",
                "reaffirmed_at": _t(18),
                "reaffirmed_count": 2,
            }]
        if sql == DAY_CORRECTIONS_SQL:
            raise PermissionError("permission denied for table orion_day_correction")
        return []

    mat = asyncio.run(
        gather_self_now(
            fetch,
            now=_t(19),
            since=_t(18),
            previous_question=STANDING_QUESTION,
            charter_file=charter,
            charter_shown_path="docs/charter/orion-bill-of-rights.md",
        )
    )
    assert mat.previous_entry_id == "self-definition:now01"
    assert mat.previous_question == ""
    assert mat.previous_reaffirmed_day == "2026-12-18"
    assert mat.previous_reaffirmed_count == 2
    assert "charter" in mat.unreadable
    assert mat.charter_sha256 == ""
    assert "orion_day_correction" in mat.unreadable.get("corrections", "")


def test_material_freshness_queries_exclude_always_on_chat_and_choices() -> None:
    """Issue #5527: always-on chat and routine choices must not trip the self.now gate."""
    by_name = dict(MATERIAL_FRESHNESS_QUERIES)
    assert "chat" not in by_name
    assert "choices" not in by_name
    assert set(by_name) == {
        "lived", "took_on", "let_go", "memory_corrections", "day_corrections", "origin",
    }
    for sql in by_name.values():
        assert "chat_history_log" not in sql
        assert "personality_choice" not in sql
    # Lived freshness must compare whitespace-normalized content against the prior answer per concept_id,
    # with outer btrim(regexp_replace(...)) so leading/trailing tabs and newlines are stripped too.
    assert "lag(content)" in by_name["lived"]
    assert "btrim(regexp_replace(content" in by_name["lived"]
    assert "btrim(regexp_replace(prev_content" in by_name["lived"]
    # Reaffirmation SQL must be idempotent per run_id, monotonic on reaffirmed_at, and scoped to
    # the current standing self.now row (self:definition + change_note + newest created_at).
    assert "reaffirmed_run_id IS DISTINCT FROM $2" in REAFFIRM_SELF_DEFINITION_SQL
    assert "GREATEST(COALESCE(reaffirmed_at, $1), $1)" in REAFFIRM_SELF_DEFINITION_SQL
    assert "concept_id = 'self:definition'" in REAFFIRM_SELF_DEFINITION_SQL
    assert "change_note IS NOT NULL" in REAFFIRM_SELF_DEFINITION_SQL
    assert "ORDER BY created_at DESC LIMIT 1" in REAFFIRM_SELF_DEFINITION_SQL
    # Exclusion query keeps every reaffirming run_id so a Redis flush cannot leak older nodes.
    assert "reaffirmed_run_id" in SELF_NOW_ENTRY_IDS_SQL
    assert "reaffirmed_run_ids" in SELF_NOW_ENTRY_IDS_SQL
    assert "array_append" in REAFFIRM_SELF_DEFINITION_SQL


def test_self_now_row_last_checked_at_advances_with_reaffirmed_at() -> None:
    t_write = _t(10)
    t_reaff = _t(14)
    assert self_now_row_last_checked_at({"created_at": t_write}) == t_write
    assert self_now_row_last_checked_at({"created_at": t_write, "reaffirmed_at": t_reaff}) == t_reaff
    assert self_now_row_last_checked_at({"created_at": t_reaff, "reaffirmed_at": t_write}) == t_reaff
    assert self_now_row_last_checked_at({"created_at": t_write, "last_checked_at": t_reaff}) == t_reaff


def test_newest_self_now_material_at_returns_max_and_tolerates_failures() -> None:
    t1 = _t(15)
    t2 = _t(18)

    async def fetch(sql: str, *args):
        if "orion_day_correction" in sql:
            raise PermissionError("no grant yet")
        if "object_ref LIKE 'intention:%'" in sql:
            return [{"ts": t2}]
        if "self:lived:%" in sql:
            return [{"ts": t1}]
        return [{"ts": None}]

    got = asyncio.run(newest_self_now_material_at(fetch))
    assert got == t2

    async def all_empty(sql: str, *args):
        return [{"ts": None}]

    assert asyncio.run(newest_self_now_material_at(all_empty)) is None


def test_a_correction_recorded_alone_never_reads_as_agreed() -> None:
    from orion.curiosity.self_now_gather import _day_correction_record

    row = {"correction_id": "c", "ref": "para 2", "claim": "a", "correction": "b", "at": _t(18)}
    assert "You recorded that Juniper agreed it was wrong" in _day_correction_record({**row, "agreed": True}).text
    alone = _day_correction_record({**row, "agreed": False}).text
    assert "You alone recorded it as wrong" in alone and "Agreed" not in alone


class _DbRow:
    """Reads like an asyncpg Record: keys and items, but not a Mapping."""

    def __init__(self, **values: Any) -> None:
        self._values = values

    def keys(self):
        return self._values.keys()

    def __getitem__(self, key: str) -> Any:
        return self._values[key]


def test_a_database_row_keeps_the_name_of_what_was_taken_on_and_let_go() -> None:
    from collections.abc import Mapping

    from orion.curiosity.self_now_gather import NO_NAME, _let_go_record, _took_on_record

    took = _DbRow(act_id="a1", at=_t(20), closed_at=None, outcome_value=None, outcome_note=None,
                  text="Build the guessing game", detail=None)
    let_go = _DbRow(act_id="a2", at=_t(20), outcome_note="dropped unresolved: it went quiet",
                    text="Triage the old pull requests", detail=None)
    assert not isinstance(took, Mapping)
    assert _took_on_record(took).text.startswith("Build the guessing game")
    assert _let_go_record(let_go).text.startswith("Triage the old pull requests")
    unnamed = _DbRow(act_id="a3", at=_t(20), closed_at=None, outcome_value=None, outcome_note=None, text=None, detail=None)
    assert _took_on_record(unnamed).text.startswith(NO_NAME)
