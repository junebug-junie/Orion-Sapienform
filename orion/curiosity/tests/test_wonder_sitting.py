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


def test_a_retry_reads_the_pick_against_the_list_orion_was_shown():
    """The offers are drawn again on every attempt, and leave out the thread just picked. PICK: 2 must still mean the same thread."""
    import json

    from orion.curiosity.wonder_sitting import offers_already_shown

    store = MemoryWonderStore()
    first = [{"thread_id": "being-alive", "words": "What is it to be alive?"}, {"thread_id": "infinity", "words": "Hold infinity."}]

    async def ask(step: str, prompt: str) -> str:
        if step == "turn1":
            return "PICK: 2\nInfinity."
        raise RuntimeError("wonder_not_idle_between_turns")

    async def go():
        assert await offers_already_shown(store, "run-3") == []
        try:
            await WonderSittings(store=store, ask=ask, clock=lambda: T0).sit("run-3", offered=first)
        except RuntimeError:
            pass
        assert await offers_already_shown(store, "run-3") == first
        store.sittings["run-3"]["offered"] = json.dumps(first)  # as asyncpg returns it
        return await offers_already_shown(store, "run-3")

    assert asyncio.run(go()) == first
    assert store.sittings["run-3"]["thread_id"] == "infinity"


def test_a_resumed_sitting_keeps_its_thread_and_names_the_surprise_it_showed():
    """The whole retry, from the list as the database hands it back. The surprise is a new draw, so the row must name that one."""
    import json

    from orion.curiosity.wonder_sitting import offers_already_shown

    store = MemoryWonderStore()
    first = [{"thread_id": "being-alive", "words": "What is it to be alive?"}, {"thread_id": "infinity", "words": "Hold infinity."}]
    fail = {"turn": "turn2"}
    seen = {}

    async def ask(step: str, prompt: str) -> str:
        if step == fail["turn"]:
            raise RuntimeError("wonder_not_idle_between_turns")
        seen[step] = prompt
        return {"turn1": "PICK: 2\nInfinity.", "turn2": "Still open."}.get(step, "Where I am with this.\n")

    async def attempt(surprise):
        offered = await offers_already_shown(store, "run-4") or first
        try:
            await WonderSittings(store=store, ask=ask, clock=lambda: T0).sit("run-4", offered=offered, surprise=surprise)
        except RuntimeError:
            pass
        store.sittings["run-4"]["offered"] = json.dumps(offered)  # as asyncpg returns it

    asyncio.run(attempt({"ref": "episode_memory:a", "words": "The first rain.", "day": "2026-08-01"}))
    fail["turn"] = "turn3"
    asyncio.run(attempt({"ref": "episode_memory:b", "words": "A long drive.", "day": "2026-09-01"}))
    assert "A long drive." in seen["turn2"]
    assert store.sittings["run-4"]["surprise_ref"] == "episode_memory:b"
    fail["turn"] = ""
    asyncio.run(attempt({"ref": "episode_memory:c", "words": "Snow.", "day": "2026-10-01"}))
    row = store.sittings["run-4"]
    assert (row["outcome"], row["thread_id"], row["surprise_ref"]) == ("page", "infinity", "episode_memory:b")
