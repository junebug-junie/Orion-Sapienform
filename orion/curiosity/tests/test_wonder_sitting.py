"""A sitting saves each turn before the next is asked, and a retry does not ask twice."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from orion.curiosity.wonder_sitting import MemoryWonderStore, WonderSittings

T0 = datetime(2026, 12, 26, tzinfo=timezone.utc)


def test_retry_does_not_ask_a_saved_turn_again():
    store = MemoryWonderStore()
    asked = []

    async def ask(step: str, prompt: str) -> str:
        asked.append(step)
        if step == "turn1":
            return "PICK: 1\nI will sit with being alive."
        if step == "turn2":
            return "It still feels unfinished."
        return "Where I am with this.\n"

    sittings = WonderSittings(store=store, ask=ask, clock=lambda: T0)
    asyncio.run(sittings.sit("run-1", offered=[
        {"thread_id": "being-alive", "words": "What is it to be alive?", "tension": "A promise.", "day": "2026-12-24"},
    ]))
    assert asked == ["turn1", "turn2", "turn3"]
    asked.clear()
    asyncio.run(sittings.sit("run-1", offered=[
        {"thread_id": "being-alive", "words": "What is it to be alive?", "tension": "A promise.", "day": "2026-12-24"},
    ]))
    assert asked == []
    assert store.pages and store.sittings["run-1"]["outcome"] == "page"


def test_pick_none_ends_cleanly():
    store = MemoryWonderStore()

    async def ask(step: str, prompt: str) -> str:
        return "PICK: none\nNot now."

    sittings = WonderSittings(store=store, ask=ask, clock=lambda: T0)
    asyncio.run(sittings.sit("run-2", offered=[
        {"thread_id": "infinity", "words": "Hold infinity.", "tension": "Rain.", "day": "2026-12-24"},
    ]))
    assert store.sittings["run-2"]["outcome"] == "declined"
    assert store.pages == []
