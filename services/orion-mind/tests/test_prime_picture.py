"""Prime reads the standing picture in place of its last reading (Understanding Step 1b, UNDERSTANDING_REACHES_PRIME_ENABLED)."""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from app.settings import Settings
from orion.mindloop.turns import JuniperTurns
from orion.understanding.picture import LAST_READING_HEADER, PICTURE_HEADER
from test_prime_loop import MOVE, runtime

PICTURE = "Your picture as of 2026-12-24 14:20 UTC, 3 h ago (not checked yet).\n- The fan still rattles. (1 event from 3 h ago)"
ASK = "http://dr:8121/understanding/prime-read"


def think(answer, *, on=True):
    """One thought. ``answer``: what orion-durable-runs says, or an exception. Returns (frame, stored record, asks)."""
    rt = runtime(answer=MOVE)
    if on is not None:
        rt.s = SimpleNamespace(**{**vars(rt.s), "UNDERSTANDING_REACHES_PRIME_ENABLED": on})
    rt.state = rt.state.model_copy(update={"last_reading": "the cabinet was quiet"})
    asks, records = [], []

    def post(url, body):
        if url != ASK:
            records.append(dict(body))
            return {"stored": True}
        asks.append(dict(body))
        if isinstance(answer, BaseException):
            raise answer
        return answer

    rt._post_record = post
    asyncio.run(rt.tick())
    [call], [record] = rt.llm.calls, records
    return call["user_prompt"], record, asks


def said(offered=True, text=None, reason=None):
    return {"schema_version": "understanding.prime_read.v1", "offered": offered, "text": text, "reason": reason}


def test_prime_yields_to_a_turn_that_runs_no_mind(monkeypatch):
    """Step 2: her turn starts from the picture, so orion-mind only knows of it by the mark."""
    from fastapi.testclient import TestClient

    from app import main

    turns = JuniperTurns()
    monkeypatch.setattr(main, "JUNIPER_TURNS", turns)
    client = TestClient(main.app)  # no lifespan: no loop, no bus
    assert client.post("/turns/live", json={"correlation_id": "t1", "seconds": 60}).json() == {"live": True}
    waiting = runtime(answer=MOVE, turns=turns)
    asyncio.run(waiting.tick())
    assert waiting.bids == [] and waiting.llm.calls == []
    client.post("/turns/live", json={"correlation_id": "t1", "seconds": 0})
    assert not turns.active()
    asyncio.run(waiting.tick())
    assert len(waiting.llm.calls) == 1
    assert client.post("/turns/live", json={"correlation_id": "t1", "seconds": 9999}).status_code == 422


def test_a_mark_whose_end_was_lost_runs_out(monkeypatch):
    clock = {"t": 100.0}
    monkeypatch.setattr("orion.mindloop.turns.time", SimpleNamespace(monotonic=lambda: clock["t"]))
    turns = JuniperTurns()
    turns.mark("a", 60)
    turns.mark("b", 90)
    clock["t"] = 170.0
    assert turns.active() and turns.started_since(99.0)
    clock["t"] = 191.0
    assert not turns.active() and turns.started_since(100.0) and not turns.started_since(100.5)


def test_it_ships_off():
    assert Settings.model_fields["UNDERSTANDING_REACHES_PRIME_ENABLED"].default is False


def test_off_asks_nothing_and_the_frame_is_the_one_before_the_switch_existed():
    before, record, asks = think(RuntimeError("never asked"), on=None)  # settings from before the key
    off, off_record, off_asks = think(RuntimeError("never asked"), on=False)
    assert asks == off_asks == [] and off == before and off_record["prime_reads"] == record["prime_reads"]
    assert "\n\nYOUR LAST READING:\nthe cabinet was quiet\n\nWHAT HAPPENED TO YOUR EARLIER MOVES:\n" in off
    assert PICTURE_HEADER not in off and PICTURE_HEADER not in off_record["prime_reads"]


def test_the_picture_takes_the_place_of_the_last_reading():
    off, _, _ = think(None, on=False)
    frame, record, [ask] = think(said(text=PICTURE))
    assert ask == {"thought_id": record["thought_id"]}
    assert frame == off.replace("YOUR LAST READING:\nthe cabinet was quiet", f"{PICTURE_HEADER}:\n{PICTURE}")


def test_a_thought_it_is_held_back_from_is_as_before_and_no_stored_field_or_log_says_so(caplog):
    with caplog.at_level(logging.DEBUG):
        off, _, _ = think(None, on=False)
        shown, shown_record, _ = think(said(text=PICTURE))
        held_from = len(caplog.records)
        held, held_record, _ = think(said())
    assert held == off
    assert held_record["prime_reads"] == shown_record["prime_reads"], "the stored list is the same in both groups"
    assert {PICTURE_HEADER, LAST_READING_HEADER} <= set(held_record["prime_reads"])
    assert not [r for r in caplog.records[held_from:] if "picture" in r.getMessage()]


@pytest.mark.parametrize("answer, why", [
    (said(offered=False, reason="attention_test_open"), "attention_test_open"),
    (said(offered=False, reason="no_version"), "no_version"),
    (OSError("refused"), "unread (OSError)"),
    ({"schema_version": "understanding.prime_read.v9", "offered": True}, "unread (ValidationError)"),
])
def test_with_no_picture_the_thought_goes_on_as_before_and_the_reason_is_logged(answer, why, caplog):
    off, off_record, _ = think(None, on=False)
    with caplog.at_level(logging.INFO):
        frame, record, _ = think(answer)
    assert frame == off and record["prime_reads"] == off_record["prime_reads"], "a switch turned on early does not end the attention test"
    assert f"reason={why}" in caplog.text
