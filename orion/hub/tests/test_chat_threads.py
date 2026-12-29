"""The Hub's read of the threads: who gets a block, and what a broken read looks like."""

from __future__ import annotations

import asyncio
import logging
import time
from types import SimpleNamespace

import pytest

from orion.hub import chat_threads
from orion.hub.chat_threads import load_block, threads_for_turn, wants_threads
from orion.memory.threads.source import is_juniper_chat

DESK = {"surface": "hub_desktop", "input_modality": "typed"}


# One invented turn each: what the Hub has when it starts, and the row that is saved for it afterwards.
@pytest.mark.parametrize(("name", "request_side", "row", "hers"), [
    ("typed", dict(payload={"surface_context": DESK}, utterance_origin="juniper", session_id="s"), dict(source="hub_orion"), True),
    ("spoken", dict(payload={"surface_context": {**DESK, "input_modality": "spoken"}}, utterance_origin="juniper", session_id="s"), dict(source="hub_ws"), True),
    ("game page, a guest", dict(payload={"surface_context": {"surface": "retro"}, "chat_history_source": "retro_guest"}, utterance_origin=None, session_id="s"),
     dict(source="retro_guest"), False),
    ("game page, session of a guest", dict(payload={"surface_context": {"surface": "retro"}}, utterance_origin="juniper", session_id="retro-guest-1"),
     dict(source="hub_ws", session_id="retro-guest-1"), False),
    ("relayed room", dict(payload={"external_room": {"platform": "x"}, "surface_context": DESK}, utterance_origin="juniper", session_id="s"),
     dict(source="hub_ws", client_meta={"external_room": {"platform": "x"}}), False),
    ("the car", dict(payload={"surface_context": DESK, "audio_origin": "car"}, utterance_origin="juniper", turn_origin="car_voice", session_id="s"),
     dict(source="hub_ws", turn_origin="car_voice"), False),
    ("the car, named only by where the turn began", dict(payload={"surface_context": DESK}, utterance_origin="juniper", turn_origin="car_voice", session_id="s"),
     dict(source="hub_ws", turn_origin="car_voice"), False),
    ("a consult", dict(payload={"source": "consult"}, utterance_origin="orion", session_id="consult-1"), dict(source="consult", session_id="consult-1"), False),
    ("a curiosity turn", dict(payload={"source": "curiosity"}, utterance_origin="orion", session_id="x"), dict(source="curiosity"), False),
    ("a session note over the API", dict(payload={}, utterance_origin="juniper", session_id="s"), None, False),
    ("nobody said who", dict(payload={"surface_context": DESK}, utterance_origin=None, session_id="s"), dict(source="unknown"), False),
])
def test_the_rule_on_the_request_agrees_with_the_rule_on_the_saved_row(name, request_side, row, hers):
    assert wants_threads(request_side.pop("payload"), **request_side) is hers
    if row is not None:
        assert is_juniper_chat({"prompt": "hello", "response": "hi", "session_id": "s", "client_meta": {}, "turn_origin": None, **row}) is hers


class _Pool:
    def __init__(self, fetch):
        self._fetch = fetch

    def acquire(self):
        return self

    async def __aenter__(self):
        return SimpleNamespace(fetch=self._fetch)

    async def __aexit__(self, *exc):
        return False


@pytest.mark.asyncio
async def test_a_read_that_hangs_holds_the_turn_for_a_second_and_says_it_is_broken(caplog):
    async def hang(*_):
        await asyncio.sleep(30)

    started = time.monotonic()
    with caplog.at_level(logging.ERROR):
        block = await load_block("c-1", pool=_Pool(hang))
    assert time.monotonic() - started < 1.5
    assert block.health == "unread" and "could not be read" in block.text and block.thread_ids == ()
    assert "chat_threads_unread corr=c-1 reason=TimeoutError" in caplog.text


@pytest.mark.asyncio
async def test_a_read_that_can_not_even_be_cancelled_does_not_hold_the_turn():
    """A frozen database: the clean-up after a cancel waits for an answer that does not come."""
    thawed = asyncio.Event()

    async def frozen(*_):
        try:
            await asyncio.sleep(30)
        finally:
            await thawed.wait()

    started = time.monotonic()
    assert (await load_block("c-1", pool=_Pool(frozen), timeout_sec=0.1)).health == "unread"
    assert time.monotonic() - started < 1
    assert len(chat_threads._late) == 1
    thawed.set()
    await asyncio.sleep(0.01)
    assert not chat_threads._late


@pytest.mark.asyncio
async def test_a_read_that_fails_and_a_hub_with_no_pool_say_so_without_the_words(caplog):
    async def fail(*_):
        raise ValueError("a row said: her private words")

    assert (await load_block("c-1", pool=_Pool(fail))).health == "unread"
    chat_threads.use_pool(lambda: None)
    assert (await load_block("c-2")).health == "unread"
    assert "private" not in caplog.text


@pytest.mark.asyncio
async def test_nothing_is_read_when_it_is_off_or_not_her_chat():
    def no_pool():
        raise AssertionError("it was read")

    chat_threads.use_pool(no_pool)
    try:
        hers = dict(correlation_id="c", utterance_origin="juniper", session_id="s")
        assert await threads_for_turn({"surface_context": DESK}, settings=SimpleNamespace(CHAT_THREADS_BLOCK_ENABLED=False), **hers) is None
        assert await threads_for_turn({}, settings=SimpleNamespace(CHAT_THREADS_BLOCK_ENABLED=True), **hers) is None
        # hers, and on: the broken pool shows as a block that says so
        assert (await threads_for_turn({"surface_context": DESK}, settings=SimpleNamespace(CHAT_THREADS_BLOCK_ENABLED=True), **hers)).health == "unread"
    finally:
        chat_threads.use_pool(lambda: None)
