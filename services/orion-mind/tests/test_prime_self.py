"""Prime starts from Orion's own words (Join 5, step 9d, PRIME_READS_SELF_ENABLED)."""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from app.settings import Settings
from orion.schemas.prime_self import PRIME_SELF_PATH, SELF_FRAME_HEAD, SELF_HEADER
from test_prime_loop import MOVE, runtime

SELF_TEXT = "In my own words, written during my own self-inquiry (v151, 2026-12-26, 3 evidence refs): I am a body that waits."
ASK = f"http://dr:8121{PRIME_SELF_PATH}"


def think(answer, *, on=True):
    """One thought. ``answer``: what orion-durable-runs says, or an exception. Returns (frame, stored record, asks)."""
    rt = runtime(answer=MOVE)
    if on is not None:
        rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_READS_SELF_ENABLED": on})
    asks, records = [], []

    def post(url, body):
        if url != ASK:
            records.append(dict(body))
            return {"stored": True}
        asks.append(dict(body))
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def store(url, body):
        assert url != ASK, "self words have a timeout of their own (_ask_self)"
        return post(url, body)

    rt._post_record, rt._ask_self = store, post
    asyncio.run(rt.tick())
    [call], [record] = rt.llm.calls, records
    return call["user_prompt"], record, asks


def said(offered=True, text=None, reason=None):
    return {"schema_version": "self.prime_read.v1", "offered": offered, "text": text, "reason": reason}


def test_it_ships_off():
    assert Settings.model_fields["PRIME_READS_SELF_ENABLED"].default is False


def test_off_asks_nothing_and_the_frame_is_unchanged():
    before, record, asks = think(RuntimeError("never asked"), on=None)
    off, off_record, off_asks = think(RuntimeError("never asked"), on=False)
    assert asks == off_asks == [] and off == before and off_record["prime_reads"] == record["prime_reads"]
    assert SELF_HEADER not in off and SELF_HEADER not in off_record["prime_reads"]


def test_self_is_asked_for_with_its_own_timeout():
    from app import prime_loop as pl

    rt = pl.PrimeRuntime(settings=runtime(answer=MOVE).s, bus=None, llm=None)
    assert rt._ask_self.keywords == {"timeout": pl.SELF_TIMEOUT_SEC} and pl.SELF_TIMEOUT_SEC > pl.THOUGHT_ATTENTION_TIMEOUT_SEC


def test_self_words_start_the_frame():
    off, _, _ = think(None, on=False)
    frame, record, [ask] = think(said(text=SELF_TEXT))
    assert ask == {"thought_id": record["thought_id"]}
    prefix = f"{SELF_FRAME_HEAD}:\n{SELF_TEXT}\n\n"
    assert f"\n\n{prefix}" in frame
    assert frame.replace(prefix, "", 1) == off
    assert SELF_HEADER in record["prime_reads"]


def test_a_held_back_thought_is_as_before_and_no_stored_field_or_log_says_so(caplog):
    with caplog.at_level(logging.DEBUG):
        off, _, _ = think(None, on=False)
        shown, shown_record, _ = think(said(text=SELF_TEXT))
        held_from = len(caplog.records)
        held, held_record, _ = think(said())
    assert held == off
    assert held_record["prime_reads"] == shown_record["prime_reads"], "the stored list is the same in both groups"
    assert SELF_HEADER in held_record["prime_reads"]
    assert not [r for r in caplog.records[held_from:] if "prime_self" in r.getMessage()]


@pytest.mark.parametrize("answer, why", [
    (said(offered=False, reason="switch_off"), "switch_off"),
    (said(offered=False, reason="attention_test_open"), "attention_test_open"),
    (said(offered=False, reason="no_definition"), "no_definition"),
    (said(offered=False, reason="not_a_story"), "not_a_story"),
    (OSError("refused"), "unread (OSError)"),
    ({"schema_version": "self.prime_read.v9", "offered": True}, "unread (ValidationError)"),
])
def test_with_no_self_words_the_thought_goes_on_as_before_and_the_reason_is_logged(answer, why, caplog):
    off, off_record, _ = think(None, on=False)
    with caplog.at_level(logging.INFO):
        frame, record, _ = think(answer)
    assert frame == off and record["prime_reads"] == off_record["prime_reads"]
    assert f"reason={why}" in caplog.text
