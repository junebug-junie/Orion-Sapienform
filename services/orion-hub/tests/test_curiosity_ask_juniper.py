"""Which finished runs may leave Juniper a card, and that a failure never touches the run
(scripts/curiosity_ask_juniper.py; the SQL is proven in test_curiosity_ask_juniper_pg.py)."""

from __future__ import annotations

import asyncio
import importlib
from types import SimpleNamespace

import pytest

from scripts import curiosity_ask_juniper as caj
from scripts import curiosity_investigation as ci

RUN = "a1b2c3d4e5f6"


def _live_module():
    """The module the loop imports when it runs: other tests drop scripts.* from sys.modules and load it again."""
    return importlib.import_module("scripts.curiosity_ask_juniper")


def _loop(monkeypatch, *, enabled=True, chat="reverie:q9", rows=None, boom=False):
    opened = []

    async def focuses(pool, run_ids):
        return {RUN: SimpleNamespace(chat_correlation_id=chat)} if chat else {}

    async def open_card(pool, *, run_id, ask, focus_ref):
        if boom:
            raise RuntimeError("db down")
        opened.append((run_id, ask.question, focus_ref))

    monkeypatch.setattr(ci, "read_focus_for_runs", focuses)
    monkeypatch.setattr(_live_module(), "open_card", open_card)
    loop = ci.CuriosityInvestigation.__new__(ci.CuriosityInvestigation)
    loop.ask_juniper_enabled = enabled
    loop._pool_provider = lambda: object()
    loop._reader = SimpleNamespace(query=lambda cypher: rows if rows is not None else [{"ask_juniper": "What was it like?"}])
    return loop, opened


@pytest.mark.parametrize("kw, want", [
    ({}, [(RUN, "What was it like?", "reverie_question:q9")]),
    ({"enabled": False}, []),
    ({"chat": "prime:t1"}, []),   # Prime's own runs have NEEDS_JUNIPER
    ({"chat": "chat-1"}, []),
    ({"chat": None}, []),
    ({"boom": True}, []),
])
def test_only_a_run_from_a_reverie_leaves_a_card(monkeypatch, kw, want):
    loop, opened = _loop(monkeypatch, **kw)
    asyncio.run(loop._ask_juniper(RUN))
    assert opened == want


def test_a_run_that_never_started_gives_the_answers_back(monkeypatch):
    released = []

    async def release(pool, *, run_id):
        released.append(run_id)

    monkeypatch.setattr(_live_module(), "release_answers", release)
    for started, want in ((False, [RUN]), (True, []), (None, [])):
        released.clear()
        loop, _ = _loop(monkeypatch)
        loop.orion_day_corrections_enabled = False

        async def run_started(run_id, value=started):
            return value

        async def nothing(*a, **k):
            return None

        loop._run_started, loop._release_consult_outcomes, loop._stamp_consult_beliefs = run_started, nothing, nothing
        asyncio.run(loop._release_offers_after_failed_run(RUN))
        assert released == want


def test_the_reason_order_is_want_then_repeat_then_open_then_today():
    row = {"question": "What was it like?", "source_kind": "curiosity_question", "is_open": True, "is_recent": True}
    assert caj.why_not_asked("What was it like?", [row], has_want=True) == caj.HAS_A_WANT
    assert caj.why_not_asked("What was it like?", [row], has_want=False) == caj.ASKED_BEFORE
    assert caj.why_not_asked("Where did the red coat go?", [row], has_want=False) == caj.ALREADY_OPEN
    assert caj.why_not_asked("Where did the red coat go?", [{**row, "is_open": False}], has_want=False) == caj.ONE_TODAY
    assert caj.why_not_asked("Where did the red coat go?", [], has_want=False) is None
