"""Unit tests for ``orion/curiosity/self_showing_gather.py``."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from orion.curiosity.self_now_gather import (
    CHAT_COUNTS_SQL,
    LET_GO_COUNTS_SQL,
    PRIME_COUNTS_SQL,
    TOOK_ON_COUNTS_SQL,
    gather_self_now,
    newest_self_now_material_at,
)
from orion.curiosity.self_showing import (
    SHOWING_CHAT_CONCEPT_ID,
    SHOWING_PRIME_CONCEPT_ID,
)
from orion.curiosity.self_showing_gather import (
    CHAT_STANCE_COUNTS_SQL,
    LATEST_VOICE_NOTE_SQL,
    PRIME_CONCERN_COUNTS_SQL,
    SHOWING_NOTES_SQL,
    gather_showing_notes,
    gather_showing_readout,
)


def _t(day: int, hour: int = 12) -> datetime:
    return datetime(2026, 12, day, hour, 0, tzinfo=timezone.utc)


def test_gather_showing_readout_chat_builds_counts_voice_note_and_refusal_gap_note() -> None:
    first = datetime(2026, 10, 1, tzinfo=timezone.utc)

    async def fetch(sql: str, *args):
        if sql == CHAT_COUNTS_SQL:
            return [
                {"w": 0, "replies": 40, "repaired": 3, "first_at": first},
                {"w": 1, "replies": 35, "repaired": 2, "first_at": first},
                {"w": 2, "replies": 50, "repaired": 4, "first_at": first},
            ]
        if sql == CHAT_STANCE_COUNTS_SQL:
            return [
                {"w": 0, "relational": 25, "instrumental": 10, "minimal": 5, "first_at": first},
                {"w": 1, "relational": 20, "instrumental": 12, "minimal": 3, "first_at": first},
            ]
        if sql == LATEST_VOICE_NOTE_SQL:
            return [{"version": 4, "created_at": _t(18), "content": "Keep replies plain."}]
        return []

    readout = asyncio.run(
        gather_showing_readout(fetch, surface="chat", now=_t(20), last_refusal_note="Too long.")
    )
    assert readout.surface == "chat"
    assert readout.now_day == "2026-12-20"
    assert readout.unreadable == {}
    assert len(readout.counts) == 5
    by_label = {c.label: c for c in readout.counts}
    assert by_label["Chat, last 7 days: replies you gave"].now == 40
    assert by_label["Chat, last 7 days: replies you gave"].earlier[:2] == (35, 50)
    assert by_label["Chat, last 7 days: relational-stance turns"].now == 25
    assert readout.last_refusal_note == "Too long."
    assert any("Keep replies plain." in n for n in readout.notes)
    assert any("4771" in n for n in readout.notes)


def test_gather_showing_readout_prime_builds_counts_and_isolates_failures() -> None:
    first = datetime(2026, 11, 1, tzinfo=timezone.utc)

    async def fetch(sql: str, *args):
        if sql == PRIME_CONCERN_COUNTS_SQL:
            return [
                {"w": 0, "held": 6, "settled": 3, "dropped": 1, "displaced_or_faded": 2, "first_at": first},
                {"w": 1, "held": 4, "settled": 2, "dropped": 0, "displaced_or_faded": 1, "first_at": first},
            ]
        if sql == PRIME_COUNTS_SQL:
            raise RuntimeError("pg_prime_down")
        if sql == TOOK_ON_COUNTS_SQL:
            return [{"w": 0, "took_on": 2, "first_at": first}]
        if sql == LET_GO_COUNTS_SQL:
            return [{"w": 0, "let_go": 1, "first_at": first}]
        return []

    readout = asyncio.run(gather_showing_readout(fetch, surface="prime", now=_t(20)))
    assert readout.surface == "prime"
    assert "prime choices" in readout.unreadable
    assert "RuntimeError" in readout.unreadable["prime choices"]
    # The other three sources still populated counts.
    labels = {c.label for c in readout.counts}
    assert "Prime, last 7 days: concerns held (opened)" in labels
    assert "Prime, last 7 days: things you took on" in labels
    assert "Prime, last 7 days: concerns you let go, with a reason" in labels


def test_gather_showing_readout_rejects_unknown_surface() -> None:
    async def fetch(sql: str, *args):
        return []

    with pytest.raises(ValueError, match="unknown showing surface"):
        asyncio.run(gather_showing_readout(fetch, surface="social", now=_t(20)))


def test_gather_showing_notes_orders_chat_before_prime_and_wires_into_self_now(tmp_path) -> None:
    charter = tmp_path / "charter.md"
    charter.write_text("# Charter\n")

    async def fetch(sql: str, *args):
        if sql == SHOWING_NOTES_SQL:
            # Return prime first from SQL; gather_showing_notes must normalize to (chat, prime).
            return [
                {
                    "entry_id": "self-showing:p1",
                    "concept_id": SHOWING_PRIME_CONCEPT_ID,
                    "version": 2,
                    "created_at": _t(19),
                    "content": "Prime note.",
                },
                {
                    "entry_id": "self-showing:c1",
                    "concept_id": SHOWING_CHAT_CONCEPT_ID,
                    "version": 3,
                    "created_at": _t(18),
                    "content": "Chat note.",
                },
            ]
        if "concept_id IN ('self:showing:chat', 'self:showing:prime')" in sql:
            return [{"ts": _t(19)}]
        return []

    notes = asyncio.run(gather_showing_notes(fetch, now=_t(20)))
    assert [n.surface for n in notes] == ["chat", "prime"]
    assert notes[0].text == "Chat note."
    assert notes[1].text == "Prime note."

    mat = asyncio.run(
        gather_self_now(
            fetch,
            now=_t(20),
            since=_t(15),
            previous_question="",
            charter_file=charter,
            charter_shown_path="docs/charter/orion-bill-of-rights.md",
        )
    )
    assert len(mat.showing_notes) == 2
    assert mat.showing_notes[0].surface == "chat"

    newest = asyncio.run(newest_self_now_material_at(fetch))
    assert newest == _t(19)
