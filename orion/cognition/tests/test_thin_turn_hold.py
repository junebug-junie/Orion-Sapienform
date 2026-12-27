"""A thin turn's writes wait for Hub's word (orion/cognition/thin_turn_hold.py)."""
from __future__ import annotations

import asyncio

import pytest

from orion.cognition import thin_turn_hold as h
from orion.schemas.thin_turn import ThinTurnKeptV1

THIN, CHAT = "00000000-0000-4000-8000-0000000000a1", "00000000-0000-4000-8000-0000000000c1"
KEPT = ThinTurnKeptV1(correlation_id=CHAT, thin_correlation_id=THIN)


@pytest.fixture(autouse=True)
def _clean():
    h.reset_for_tests()
    yield
    h.reset_for_tests()


@pytest.mark.asyncio
async def test_a_kept_turn_is_written_once_and_one_bad_write_does_not_stop_the_rest():
    done: list = []

    async def later(kept, bus):
        done.append((kept.correlation_id, bus))

    def bad(_kept, _bus):
        raise RuntimeError("no database")

    ctx = {"llm_route": "quick_turn", "correlation_id": THIN}
    assert h.held_for_thin_turn(ctx, "a", later) and h.held_for_thin_turn(ctx, "bad", bad)
    assert h.held_for_thin_turn(ctx, "b", lambda kept, _bus: done.append(kept.thin_correlation_id))
    assert done == []
    assert await h.keep(KEPT, "bus") == 2 and done == [(CHAT, "bus"), THIN]
    assert await h.keep(KEPT, "bus") == 0 and len(done) == 2


@pytest.mark.parametrize("route", [None, "", "chat", "agent"])
def test_any_other_turn_writes_at_once(route):
    assert h.held_for_thin_turn({"llm_route": route, "correlation_id": THIN}, "a", lambda *_: None) is False


@pytest.mark.asyncio
async def test_a_turn_nobody_answered_with_is_dropped(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(h.time, "monotonic", lambda: clock[0])
    done: list = []
    h.hold(THIN, "a", lambda *_: done.append(1))
    clock[0] += h.HOLD_SEC + 1
    h.hold("another", "b", lambda *_: None)
    assert list(h._held) == ["another"]
    assert await h.keep(KEPT, None) == 0 and done == []


def test_the_hold_can_not_grow_without_end():
    for i in range(h.MAX_TURNS + 5):
        h.hold(f"t{i}", "a", lambda *_: None)
    assert len(h._held) == h.MAX_TURNS and "t0" not in h._held


@pytest.mark.asyncio
async def test_a_write_that_comes_after_hubs_word_is_done_and_not_held(caplog):
    done: list = []

    async def later(kept, bus):
        done.append((kept.correlation_id, bus))

    assert await h.keep(KEPT, "bus") == 0
    h.hold(THIN, "a", lambda kept, _bus: done.append(kept.correlation_id))
    h.hold(THIN, "b", later)
    h.hold("another", "c", lambda *_: done.append("never"))

    async def breaks(_kept, _bus):
        raise RuntimeError("no database")

    h.hold(THIN, "late-one", breaks)
    await asyncio.sleep(0.01)
    [failed] = [r.getMessage() for r in caplog.records if "thin_turn_kept_write_failed" in r.getMessage()]
    assert CHAT in failed and "late-one" in failed
    assert done == [CHAT, (CHAT, "bus")] and list(h._held) == ["another"]
