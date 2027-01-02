"""The real untold inject and told mark, not stubs of those two functions."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from orion.with_you.store import MemoryStore
from orion.with_you import turn as with_you_turn

T = datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc)
WANT = "want_9b6f1ddff16a"


def _store() -> MemoryStore:
    s = MemoryStore(
        sources={("want", f"want:{WANT}"): WANT},
        clock=lambda: T,
    )
    s.open(
        words="play the guessing game with you",
        why_juniper="it needs you to guess",
        source_kind="want",
        source_ref=f"want:{WANT}",
        opened_corr="turn-open",
    )
    return s


class _FakePostgres:
    store: MemoryStore

    def __init__(self, pool):
        self.pool = pool

    async def untold(self):
        return self.store.untold()

    async def mark_told(self, event_ids, *, corr):
        self.store.mark_told(event_ids, corr=corr)


def _use_memory(monkeypatch, store: MemoryStore) -> None:
    _FakePostgres.store = store
    with_you_turn.set_pool_provider(lambda: object())
    monkeypatch.setattr(with_you_turn, "_postgres_store", lambda pool: _FakePostgres(pool))


@pytest.mark.asyncio
async def test_real_inject_sets_untold_ids_and_a_stored_reply_marks_them(monkeypatch):
    store = _store()
    _use_memory(monkeypatch, store)
    opened = store.untold()
    assert opened
    fragment = await with_you_turn.situation_with_with_you("situation", correlation_id="turn-next")
    assert "play the guessing game with you" in (fragment or "")
    assert with_you_turn._UNTOLD_IDS.get() == tuple(e["event_id"] for e in opened)
    await with_you_turn.mark_told_after_reply(correlation_id="turn-next", saved_now=True)
    assert store.untold() == []
    assert all(e["told_corr"] == "turn-next" for e in store.events)


@pytest.mark.asyncio
async def test_a_turn_that_stores_no_reply_leaves_the_events_untold(monkeypatch):
    store = _store()
    _use_memory(monkeypatch, store)
    await with_you_turn.situation_with_with_you("situation", correlation_id="turn-fail")
    await with_you_turn.mark_told_after_reply(correlation_id="turn-fail", saved_now=False)
    assert store.untold()
    fragment = await with_you_turn.situation_with_with_you("situation", correlation_id="turn-retry")
    ids = with_you_turn._UNTOLD_IDS.get()
    assert ids
    assert "With-you asks" in (fragment or "")
    await with_you_turn.mark_told_after_reply(correlation_id="turn-retry", saved_now=True)
    assert store.untold() == []
    assert all(e["told_corr"] == "turn-retry" for e in store.events)


@pytest.mark.asyncio
async def test_a_full_turn_runs_the_real_inject_and_marks_after_the_stored_reply(monkeypatch):
    from test_listener_fence_hub import turn

    store = _store()
    _use_memory(monkeypatch, store)
    out = await turn(monkeypatch)
    fragment = out.run.situation_prompt_fragment or ""
    assert "play the guessing game with you" in fragment
    assert store.untold() == []
    assert all(e["told_corr"] for e in store.events)


@pytest.mark.asyncio
async def test_a_look_back_full_turn_leaves_the_real_untold_events(monkeypatch):
    from test_listener_fence_hub import turn

    store = _store()
    _use_memory(monkeypatch, store)
    out = await turn(
        monkeypatch,
        utterance_origin="orion",
        payload={"mode": "orion", "source": "look_back_1"},
    )
    fragment = out.run.situation_prompt_fragment or ""
    assert "play the guessing game with you" not in fragment
    assert store.untold()


@pytest.mark.asyncio
async def test_recovery_after_a_stored_reply_marks_the_shown_events_told(monkeypatch):
    """Hub died after the reply was in history and before told_at. Recovery must set told_corr."""
    from unittest.mock import AsyncMock

    from orion.hub import turn_orchestrator as orch
    from test_durable_chat_turn_patch1 import _FakeBus, _FakeRedis, _make_run

    store = _store()
    _use_memory(monkeypatch, store)
    bus = _FakeBus(redis=_FakeRedis())
    chat_id = "11111111-1111-4111-8111-111111111111"
    await with_you_turn.situation_with_with_you(
        "situation", correlation_id="attempt-1", bus=bus, persist_id=chat_id,
    )
    shown = [e["event_id"] for e in store.untold()]
    assert shown
    with_you_turn._UNTOLD_IDS.set(())
    store.sources[("chat", "chat:later")] = None
    store.open(
        words="a walk", why_juniper="together",
        source_kind="chat", source_ref="chat:later", opened_corr="later",
    )
    later = [e["event_id"] for e in store.untold() if e["event_id"] not in shown]
    assert later
    monkeypatch.setattr(orch, "_publish_reply_say_act", AsyncMock())
    await orch.settle_saved_reply(
        bus=bus, run=_make_run("a reply"), turn_id="attempt-1", persist_correlation_id=chat_id,
        in_history=True, session_id="sess-1", user_message="hello", payload={"mode": "orion"},
        utterance_origin="juniper", client_meta=None, turn_origin=None, persist_attempt=1,
        user_sent_at=None, open_acts=True,
    )
    told = {e["event_id"]: e for e in store.events if e.get("told_at") is not None}
    assert set(told) == set(shown)
    assert all(told[i]["told_corr"] == chat_id for i in shown)
    assert all(e["event_id"] not in told for e in store.untold())
    assert set(later) <= {e["event_id"] for e in store.untold()}
