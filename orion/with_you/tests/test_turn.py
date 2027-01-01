"""Untold with-you events enter a full turn, and are marked told only after a stored reply."""
from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path

from orion.with_you import turn as T

HUB_SCRIPTS = Path(__file__).resolve().parents[3] / "services" / "orion-hub" / "scripts"


class FakeStore:
    def __init__(self, pool):
        self.pool = pool

    async def untold(self):
        return list(self.pool.get("events") or [])

    async def mark_told(self, event_ids, *, corr):
        self.pool.setdefault("told", []).append((list(event_ids), corr))


def _install_store(monkeypatch, pool):
    sys.path.insert(0, str(HUB_SCRIPTS))
    mod = types.ModuleType("scripts.with_you_store")
    mod.PostgresStore = FakeStore
    monkeypatch.setitem(sys.modules, "scripts.with_you_store", mod)
    T.set_pool_provider(lambda: pool)


def test_no_pool_leaves_the_fragment_alone():
    T.set_pool_provider(lambda: None)
    got = asyncio.run(T.situation_with_with_you("sit", correlation_id="c1"))
    assert got == "sit"


def test_a_failed_read_fails_open(monkeypatch):
    T.set_pool_provider(lambda: {"events": []})

    class Boom:
        def __init__(self, pool):
            pass

        async def untold(self):
            raise RuntimeError("tables missing")

    sys.path.insert(0, str(HUB_SCRIPTS))
    mod = types.ModuleType("scripts.with_you_store")
    mod.PostgresStore = Boom
    monkeypatch.setitem(sys.modules, "scripts.with_you_store", mod)
    got = asyncio.run(T.situation_with_with_you("sit", correlation_id="c1"))
    assert got == "sit"


def test_untold_words_are_appended_whole(monkeypatch):
    pool = {"events": [{
        "event_id": "withev_aaaaaaaaaaaa",
        "ask_id": "with_bbbbbbbbbbbb",
        "act": "replied",
        "words": "after dinner, and I want the hard mode",
        "want_id": "want_9b6f1ddff16a",
        "try_event_id": "wantev_cccccccccccc",
    }]}
    _install_store(monkeypatch, pool)
    got = asyncio.run(T.situation_with_with_you("sit", correlation_id="c1"))
    assert got.startswith("sit\n")
    assert "after dinner, and I want the hard mode" in got
    assert "with_bbbbbbbbbbbb" in got and "withev_aaaaaaaaaaaa" in got


def test_a_failed_turn_does_not_mark_told(monkeypatch):
    pool = {"events": [{"event_id": "withev_aaaaaaaaaaaa", "ask_id": "with_bbbbbbbbbbbb",
                        "act": "replied", "words": "after dinner"}]}
    _install_store(monkeypatch, pool)

    async def go():
        await T.situation_with_with_you("sit", correlation_id="c1")
        await T.mark_told_after_reply(correlation_id="c1", saved_now=False)

    asyncio.run(go())
    assert pool.get("told") is None


def test_a_stored_reply_marks_the_events_told(monkeypatch):
    pool = {"events": [{"event_id": "withev_aaaaaaaaaaaa", "ask_id": "with_bbbbbbbbbbbb",
                        "act": "replied", "words": "after dinner"}]}
    _install_store(monkeypatch, pool)

    async def go():
        await T.situation_with_with_you("sit", correlation_id="c1")
        await T.mark_told_after_reply(correlation_id="turn-next", saved_now=True)

    asyncio.run(go())
    assert pool["told"] == [(["withev_aaaaaaaaaaaa"], "turn-next")]
