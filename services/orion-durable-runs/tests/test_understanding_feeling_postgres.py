"""FEELING_UNDERSTANDING_ENABLED through the real store on a throwaway Postgres (ORION_ADMISSION_TEST_DSN)."""
from __future__ import annotations

import asyncio
import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, with_database
from understanding_world import MINUTE, add_event, add_turn, bus, make_tables, now_utc

from app import understanding_store as store_mod
from orion.feeling.shift import understanding_arm
from orion.schemas.understanding import UnderstandingRunBriefV1

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
SHOWN = next(f"chat_turn:{i}" for i in range(50) if understanding_arm(f"chat_turn:{i}") == "shown")
HELD = next(f"chat_turn:{i}" for i in range(50) if understanding_arm(f"chat_turn:{i}") == "held_back")


async def world(pool, now):
    """25 strained spells of ten minutes, and one that began 30 minutes ago, goes on, and crossed its line 20 minutes ago."""
    await make_tables(pool)
    at = now - timedelta(days=5)
    for i in range(25):
        await add_event(pool, f"arousal_transition:s{i}", "arousal_transition", "strained", at=at, payload_json={"to": "strained"})
        await add_event(pool, f"arousal_transition:i{i}", "arousal_transition", "idle", at=at + 10 * MINUTE, payload_json={"to": "idle"})
        at += 60 * MINUTE
    await add_event(pool, "arousal_transition:open", "arousal_transition", "strained", at=now - 30 * MINUTE, payload_json={"to": "strained"})
    await add_turn(pool, "t", at=now - 5 * MINUTE)


async def gathered(pool, trigger, now):
    brief = UnderstandingRunBriefV1.model_validate({"understanding": "mind.understanding", "trigger_kind": "chat_turn",
                                                    "trigger_ref": trigger, "trigger_at": now.isoformat(), "timeout_sec": 60})
    return await store_mod.gather_run(pool, bus().redis.get, brief, "run", now=now)


def switch(monkeypatch, on):
    monkeypatch.setattr(store_mod, "FEELING_ON", on)


def test_the_runtime_hands_the_switch_to_every_reader_and_it_ships_off(monkeypatch):
    from types import SimpleNamespace

    from app.admission_runtime import AdmissionRuntime
    from app.settings import Settings

    monkeypatch.delenv("FEELING_UNDERSTANDING_ENABLED", raising=False)
    monkeypatch.setattr(store_mod, "FEELING_ON", False)
    assert Settings(_env_file=None, POSTGRES_URI="x").feeling_understanding_enabled is False
    for on in (True, False):
        AdmissionRuntime._understanding_deps(SimpleNamespace(settings=SimpleNamespace(feeling_understanding_enabled=on)), None)
        assert store_mod.feeling_on() is on


def test_off_reads_no_spell_and_the_prompt_is_the_same_as_without_the_switch(monkeypatch):
    async def scenario(pool, saver, store):
        now = now_utc()
        await world(pool, now)

        async def never(*a, **k):
            raise AssertionError("a spell was read with the switch off")

        switch(monkeypatch, False)
        monkeypatch.setattr(store_mod, "read_shifts", never)
        off = await gathered(pool, SHOWN, now)
        assert "feeling" not in off and "went on for more than" not in off["shown"]["prompt"]
        monkeypatch.undo()
        switch(monkeypatch, True)
        held = await gathered(pool, HELD, now)  # the arm that is held back is today's prompt, byte for byte
        assert held["shown"]["prompt"].encode() == off["shown"]["prompt"].encode()
        assert held["feeling"] == {"arm": "held_back", "event_id": "arousal_transition:open", "seated": True}
    asyncio.run(with_database(scenario))


def test_on_the_event_says_it_and_the_grader_reads_the_same_words_later(monkeypatch):
    async def scenario(pool, saver, store):
        now = now_utc()
        await world(pool, now)
        switch(monkeypatch, True)
        shown = await gathered(pool, SHOWN, now)
        words = "strained | strained went on for more than 10 min; nine in ten of the 25 earlier strained spells"
        assert words in shown["shown"]["prompt"] and shown["feeling"]["seated"]
        await add_event(pool, "arousal_transition:end", "arousal_transition", "idle", at=now, payload_json={"to": "idle"})
        async with pool.connection() as conn:
            rows, bodies = await store_mod.read_events(conn, ["arousal_transition:open", "arousal_transition:s3"])
        assert bodies["arousal_transition:open"]["shift"] in shown["shown"]["prompt"] and "arousal_transition:s3" not in bodies
    asyncio.run(with_database(scenario))


def test_a_spell_older_than_the_window_is_brought_in_once_it_crosses(monkeypatch):
    async def scenario(pool, saver, store):
        now = now_utc()
        await world(pool, now)
        switch(monkeypatch, True)
        async with pool.connection() as conn:
            late = await store_mod.feeling_part(conn, SHOWN, since=now - 25 * MINUTE, as_of=now)
            after = await store_mod.feeling_part(conn, SHOWN, since=now - 15 * MINUTE, as_of=now)
        rows, bodies, _ = store_mod.with_feeling(late, [], {}, {})
        assert [r["event_id"] for r in rows] == ["arousal_transition:open"] and "shift" in bodies["arousal_transition:open"]
        assert after["event_id"] is None and after["rows"] == []
    asyncio.run(with_database(scenario))
