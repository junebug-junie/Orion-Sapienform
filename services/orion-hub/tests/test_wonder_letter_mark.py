"""A daily letter written from a marked pursuit keeps its outside-content mark when a wonder sitting shows it (orion/dig/day_letter.py under_mark)."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from orion.dig.day_letter import MARKED_SQL
from orion.dig.days import CORRECTED_SQL
from orion.harness.working_notes import _MARKED_TRAIL
from orion.schemas.wonder import WonderHandRequestV1
from orion.wonder.hands import WonderHands
from scripts import wonder_hands_backend as backend
from scripts.wonder_run import gather_live_surprises

T0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
PID = "pursuit_aaaaaaaaaaaa"


class _Pool:
    def __init__(self, marked):
        self.marked = marked

    def _letters(self, sql, **row):
        if "FROM orion_day_letter" not in sql:
            return None
        assert MARKED_SQL in sql, "a reader that does not ask for the mark cannot show it"
        return {**row, "marked": self.marked}

    async def fetch(self, sql, *_args):
        row = self._letters(sql, doc_id="day_letter:2026-12-20", text="I went after the small picture. " * 60, created_at=T0)
        return [row] if row else []

    async def fetchrow(self, sql, *_args):
        return self._letters(sql, src="day_letter:2026-12-20", at=T0, body="I went after the small picture. " * 200)

    async def fetchval(self, *_args):
        return "[]"

    async def execute(self, *_args):
        return "UPDATE 1"


@pytest.mark.parametrize("marked", [PID, None])
def test_an_old_letter_offered_as_a_surprise_keeps_its_mark(marked):
    got = asyncio.run(gather_live_surprises(_Pool(marked), recent_refs=[]))
    assert "small picture" in got["words"] and _MARKED_TRAIL.findall(got["words"]) == ([PID] if marked else [])


@pytest.mark.parametrize("marked", [PID, None])
def test_a_reread_letter_keeps_its_mark_all_the_way_to_the_sitting(marked, monkeypatch):
    async def free(*_a, **_k):
        return True, None

    monkeypatch.setattr(backend, "_reserve_hand_slot", free)
    req = WonderHandRequestV1(sitting_id="s1", turn_id="t1", token="t", hand="reread", args={"what": "picture"})
    reply = asyncio.run(backend.execute_wonder_hand(req, pool=_Pool(marked), now=T0))
    seen = WonderHands(lambda *_a: reply.model_dump(), sitting_id="s1", turn_id="t1").reread("picture")
    assert "small picture" in seen and _MARKED_TRAIL.findall(seen) == ([PID] if marked else [])


@pytest.mark.parametrize("corrected", [True, False])
def test_a_reread_journal_entry_says_when_a_later_entry_corrects_it(corrected, monkeypatch):
    async def free(*_a, **_k):
        return True, None

    class Pool(_Pool):
        async def fetchrow(self, sql, *_args):
            if "FROM journal_entries" not in sql:
                return None
            assert CORRECTED_SQL in sql, "a reader that does not ask cannot say it"
            return {"src": "journal:j1", "at": T0, "body": "The day's grade arrived. " * 200, "corrected": corrected}

    monkeypatch.setattr(backend, "_reserve_hand_slot", free)
    req = WonderHandRequestV1(sitting_id="s1", turn_id="t1", token="t", hand="reread", args={"what": "grade"})
    reply = asyncio.run(backend.execute_wonder_hand(req, pool=Pool(None), now=T0))
    seen = WonderHands(lambda *_a: reply.model_dump(), sitting_id="s1", turn_id="t1").reread("grade")
    assert "grade arrived" in seen and ("corrected by a later entry" in seen) is corrected
