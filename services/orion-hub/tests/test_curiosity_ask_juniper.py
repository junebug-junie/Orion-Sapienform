"""Which finished runs may leave Juniper a card, and that a failure never touches the run
(scripts/curiosity_ask_juniper.py; the SQL is proven in test_curiosity_ask_juniper_pg.py)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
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
        return {RUN: SimpleNamespace(chat_correlation_id=chat, focus_id="f7")} if chat else {}

    async def open_card(pool, *, run_id, ask, refs):
        if boom:
            raise RuntimeError("db down")
        opened.append((run_id, ask.question, refs))

    monkeypatch.setattr(ci, "read_focus_for_runs", focuses)
    monkeypatch.setattr(_live_module(), "open_card", open_card)
    loop = ci.CuriosityInvestigation.__new__(ci.CuriosityInvestigation)
    loop.ask_juniper_enabled = enabled
    loop._pool_provider = lambda: object()
    loop._reader = SimpleNamespace(query=lambda cypher: rows if rows is not None else [{"ask_juniper": "What was it like?"}])
    return loop, opened


@pytest.mark.parametrize("kw, want", [
    ({}, [(RUN, "What was it like?", ["reverie_question:q9", "curiosity_focus:f7"])]),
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


def test_a_graph_with_no_note_is_recorded_and_a_graph_that_fails_is_tried_again(monkeypatch):
    noted = []

    async def note(pool, *, run_id):
        noted.append(run_id)

    monkeypatch.setattr(_live_module(), "note_missing_outcome", note)
    loop, opened = _loop(monkeypatch, rows=[])
    asyncio.run(loop._ask_juniper(RUN))
    assert (noted, opened) == ([RUN], [])
    loop, opened = _loop(monkeypatch, rows=[{"ask_juniper": ""}])  # a note with no question: Orion chose not to ask
    asyncio.run(loop._ask_juniper(RUN))
    assert noted == [RUN] and opened[0][1] == ""

    def down(cypher):
        raise ConnectionError("loading")

    loop._reader = SimpleNamespace(query=down)
    asyncio.run(loop._ask_juniper(RUN))
    assert noted == [RUN]  # no row, so the next kickoff's sweep reads it again


@pytest.mark.parametrize("a, b, same", [
    ("What did the garden smell like that morning?", "what did the garden smell like, that morning", True),
    ("Why did I stop painting in the second week of December?", "Why did I stop painting in the first week of November?", False),
    ("Does she want me to keep the game lane?", "Does she want me to keep the town project?", False),
    ("What did it feel like when I sang?", "What did it feel like when I slept?", False),
    ("", "", False),
])
def test_alike_is_not_the_same(a, b, same):
    assert caj.is_same_question(a, b) is same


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


def _recorded(monkeypatch, *, answers=(), missed=()):
    """The module's database half replaced by a record of what the loop asked of it."""
    calls, mod = [], _live_module()

    async def take(pool, *, run_id):
        calls.append(("take", run_id))
        return [dict(a) for a in answers]

    async def missing(pool):
        return list(missed)

    def note(name):
        async def call(pool, *, run_id, **kw):
            calls.append((name, run_id, *([kw["ask"].question] if "ask" in kw else [])))
        return call

    async def cards(pool, *, but=()):
        calls.append(("cards", list(but)))
        return [{"ask_id": "c-old", "status": "dismissed", "created_at": datetime(2026, 12, 20, tzinfo=timezone.utc)}]

    monkeypatch.setattr(mod, "take_answers", take)
    monkeypatch.setattr(mod, "recent_cards", cards)
    monkeypatch.setattr(mod, "runs_without_a_card", missing)
    for name in ("open_card", "confirm_answers", "release_answers"):
        monkeypatch.setattr(mod, name, note(name))
    return calls


def test_a_real_tick_shows_the_answer_confirms_it_and_asks(monkeypatch):
    from test_curiosity_carried_question import _focus_loop

    answer = {"ask_id": "a1", "question": "What did it smell like?", "status": "answered", "answer": "Wet soil.", "created_at": 1}
    calls = _recorded(monkeypatch, answers=[answer], missed=["b2b2b2b2b2b2"])
    loop, _table, _pool = _focus_loop(monkeypatch)
    loop.ask_juniper_enabled = True
    prompts, asked = [], []
    real = loop._generate

    async def generate(prompt, *a, **k):
        prompts.append(prompt)
        return await real(prompt, *a, **k)

    async def ask(run_id):
        asked.append(run_id)

    loop._generate, loop._ask_juniper = generate, ask
    asyncio.run(loop.tick())
    assert len(prompts) == 1 and "Wet soil." in prompts[0]
    assert "c-old  2026-12-20  she passed" in prompts[0] and ("cards", ["a1"]) in calls
    run_id = next(c[1] for c in calls if c[0] == "take")
    assert ("confirm_answers", run_id) in calls and asked == ["b2b2b2b2b2b2", run_id]


def test_the_end_of_a_durable_run_confirms_and_asks(monkeypatch):
    from test_curiosity_investigation import _CortexBus, _loop as _real_loop, SOURCE

    from orion.core.bus.bus_schemas import BaseEnvelope

    calls = _recorded(monkeypatch)
    bus = _CortexBus()
    loop = _real_loop(bus, kickoff_via_cortex=True)
    asked = []

    async def ask(run_id):
        asked.append(run_id)

    loop._ask_juniper = ask
    loop._pool_provider = lambda: object()
    for status, want in (("running", []), ("completed", [RUN])):
        state = {"run_id": RUN, "workflow": "curiosity.investigate", "thread_id": RUN, "node": "finish", "status": status,
                 "correlation_id": "c", "detail": {"reach_out": False}}
        env = BaseEnvelope(kind="durable.run.state.v1", source=SOURCE, payload=state)
        asyncio.run(loop._handle_run_state({"data": bus.codec.encode(env)}))
        assert asked == want
    assert ("confirm_answers", RUN) in calls


def test_the_reason_order_is_want_then_repeat_then_open_then_today():
    row = {"question": "What was it like?", "source_kind": "curiosity_question", "is_open": True, "is_recent": True}
    assert caj.why_not_asked("What was it like?", [row], has_want=True) == caj.HAS_A_WANT
    assert caj.why_not_asked("What was it like?", [row], has_want=False) == caj.ASKED_BEFORE
    assert caj.why_not_asked("Where did the red coat go?", [row], has_want=False) == caj.ALREADY_OPEN
    assert caj.why_not_asked("Where did the red coat go?", [{**row, "is_open": False}], has_want=False) == caj.ONE_TODAY
    assert caj.why_not_asked("Where did the red coat go?", [], has_want=False) is None
