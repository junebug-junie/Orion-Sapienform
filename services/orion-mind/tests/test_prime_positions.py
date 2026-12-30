"""Prime reads the positions Orion has lived by (wonders test 3). Closed today: nothing may differ."""
from __future__ import annotations

import asyncio
import logging

import pytest

from orion.curiosity import wonder_mine
from orion.prime.reads import expected_reads
from orion.schemas.prime_positions import (
    POSITIONS_FRAME_HEAD, POSITIONS_HEADER, POSITIONS_OFFERED, POSITIONS_UNREAD, POSITIONS_UNREAD_HEADER, PRIME_POSITIONS_PATH,
)
from test_prime_loop import MOVE, runtime

TEXT = "- Since 2027-01-01: A planted position.\n  And so: A planted act."
ASK = f"http://dr:8121{PRIME_POSITIONS_PATH}"


def think(answer):
    """One thought. (the frame, the whole model call, the stored record, what was asked)."""
    rt = runtime(answer=MOVE)
    asks, records = [], []

    def positions(url, body):
        asks.append((url, dict(body)))
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def store(url, body):
        assert url != ASK, "the positions have a timeout of their own (_ask_positions)"
        records.append(dict(body))
        return {"stored": True}

    rt._post_record, rt._ask_positions = store, positions
    asyncio.run(rt.tick())
    [call], [record] = rt.llm.calls, records
    return call["user_prompt"], call, record, asks


def said(offered=True, text=None, reason=None):
    return {"schema_version": "positions.prime_read.v1", "offered": offered, "text": text, "reason": reason}


@pytest.fixture
def before():
    """The same thought with the switch closed."""
    return think(RuntimeError("never asked"))


@pytest.fixture
def opened(before, monkeypatch):
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", True)


def test_closed_it_asks_nothing_and_leaves_no_mark(before):
    frame, call, record, asks = before
    assert wonder_mine.POSITIONS_OPEN is False and asks == []
    assert "POSITIONS YOU LIVE BY" not in str(call) and not any("POSITIONS" in r for r in [*record["prime_reads"], *expected_reads()])


def test_it_is_asked_for_with_its_own_timeout():
    from app import prime_loop as pl

    rt = pl.PrimeRuntime(settings=runtime(answer=MOVE).s, bus=None, llm=None)
    assert rt._ask_positions.keywords == {"timeout": pl.POSITIONS_TIMEOUT_SEC}


def test_open_they_are_one_section_and_nothing_else_changes(before, opened):
    frame, call, record, [(url, body)] = think(said(text=TEXT))
    assert url == ASK and body == {"thought_id": record["thought_id"]}
    section = f"{POSITIONS_FRAME_HEAD}:\n{TEXT}\n\n"
    assert frame.count(section) == 1 and frame.replace(section, "") == before[0]
    assert call["system_prompt"] == before[1]["system_prompt"]
    # Its header in the list would tell a shown thought from a held-back one, and "read" would be untrue of the second.
    assert set(record["prime_reads"]) - set(before[2]["prime_reads"]) == {POSITIONS_OFFERED}


def test_a_held_back_thought_is_as_before_and_no_stored_field_or_log_says_so(before, opened, caplog):
    with caplog.at_level(logging.DEBUG):
        _, _, shown, _ = think(said(text=TEXT))
        mark = len(caplog.records)
        frame, _, held, _ = think(said())
    assert frame == before[0]
    assert set(held) == set(shown) and held["prime_reads"] == shown["prime_reads"]
    a, b = ([r.getMessage() for r in part if "position" in r.getMessage()] for part in (caplog.records[:mark], caplog.records[mark:]))
    assert a == b == []


@pytest.mark.parametrize("why", ["switch_off", "attention_test_open", "none_mine", "already_asked"])
def test_with_none_to_offer_the_thought_is_as_before(before, opened, caplog, why):
    with caplog.at_level(logging.INFO):
        frame, _, record, _ = think(said(offered=False, reason=why))
    assert frame == before[0] and record["prime_reads"] == before[2]["prime_reads"] and f"reason={why}" in caplog.text


@pytest.mark.parametrize("answer", [
    said(offered=False, reason="read_failed"), said(offered=False, reason="group_not_stored"), OSError("planted detail"), {"offered": True, "x": 1}])
def test_a_failed_read_says_so_and_the_thought_goes_on(before, opened, caplog, answer):
    with caplog.at_level(logging.INFO):
        frame, _, record, _ = think(answer)
    section = f"{POSITIONS_UNREAD_HEADER}:\n{POSITIONS_UNREAD}\n\n"
    assert frame.replace(section, "") == before[0] and section in frame
    assert POSITIONS_UNREAD_HEADER in record["prime_reads"] and not {POSITIONS_HEADER, POSITIONS_OFFERED} & set(record["prime_reads"])
    assert "prime_positions_not_offered" in caplog.text and "planted detail" not in caplog.text
