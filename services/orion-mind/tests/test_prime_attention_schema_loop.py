"""Prime reads the attention schema once per thought (choice-as-EFE Step 2a, S2.1 and S2.3's frame half)."""
from __future__ import annotations

import pytest

import asyncio
from datetime import timedelta
from types import SimpleNamespace

from orion.mindloop.runtime import ModelReply
from orion.prime.attention_line import HEADER, PrimeThoughtAttentionV1
from orion.prime.state import PrimeConcernV1, PrimeStateV1
from test_prime_event_intake import EVENTS, _event_runtime
from test_prime_loop import MOVE, T0, runtime

LIVE_MODEL = {
    "attention_reason": "bottom_up_salience", "confidence": 0.6,
    "confidence_basis": "broadcast.coalition_stability_score (fresh, bottom-up)",
    "prediction_error_confidence": None,
    "broadcast_selected_description": "Orion is reading (2 accepted links in the last 15 min)",
    "broadcast_selected_open_loop_id": "open-loop-f24f69eaa370",
}


def _rt(*, on=True, dsn="postgresql://x/y", read=None):
    rt = runtime(answer=MOVE)
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_ATTENTION_SCHEMA_LINE_ENABLED": on,
                              "PRIME_ATTENTION_SCHEMA_PG_DSN": dsn})
    reads = []

    def default_read():
        reads.append(1)
        return {"generated_at": T0 - timedelta(minutes=2), "self_model_json": LIVE_MODEL}

    rt.read_attention_schema_row = read or default_read
    rt.schema_reads = reads
    return rt


def _prompt(rt) -> str:
    [call] = rt.llm.calls
    return call["user_prompt"]


def test_the_frame_shows_the_schema_line_from_the_latest_row():
    rt = _rt()
    asyncio.run(rt.tick())
    prompt = _prompt(rt)
    assert f'{HEADER}\nread 2 min ago: most salient: "Orion is reading' in prompt
    assert "bottom-up: salience alone chose it" in prompt and "confidence 0.60" in prompt
    assert rt.schema_reads == [1]  # once per thought


def test_a_stale_row_shows_absent():
    rt = _rt(read=lambda: {"generated_at": T0 - timedelta(minutes=11), "self_model_json": LIVE_MODEL})
    asyncio.run(rt.tick())
    assert f"{HEADER}\n(absent: the latest schema reading is 11 min old" in _prompt(rt)


def test_a_failed_read_shows_absent_and_the_thought_goes_on():
    def boom():
        raise ConnectionError("db down")

    rt = _rt(read=boom)
    asyncio.run(rt.tick())
    assert f"{HEADER}\n(absent: the schema could not be read: ConnectionError: db down)" in _prompt(rt)
    assert any(a["verb"] == "infer" for _, a in rt.bus.acts())


def test_an_empty_dsn_says_so_without_reading():
    rt = _rt(dsn="")
    asyncio.run(rt.tick())
    assert "PRIME_ATTENTION_SCHEMA_PG_DSN is empty" in _prompt(rt) and rt.schema_reads == []


def test_rollback_flag_off_removes_the_section_and_the_read():
    rt = _rt(on=False)
    asyncio.run(rt.tick())
    assert HEADER not in _prompt(rt) and rt.schema_reads == []


def test_the_shipped_default_is_on():
    from app.settings import Settings

    field = Settings.model_fields["PRIME_ATTENTION_SCHEMA_LINE_ENABLED"]
    assert field.default is True


# --- what each thought was woken by and what its line named (attention winner design, patch 3) ---------------------

IDLE = {"reading": "nothing needs me", "concerns": {}}


def _recorded(rt, answer=None):
    if answer is not None:
        rt.llm.answer = answer
    asyncio.run(rt.tick())
    for url, body in rt.thought_records:
        assert url == "http://dr:8121/prime/thought-attention"
        PrimeThoughtAttentionV1.model_validate(body)
    return [b for _, b in rt.thought_records]


def test_each_thought_stores_the_winner_its_line_named_and_that_it_acted():
    [rec] = _recorded(_rt())
    assert rec["line_loop_id"] == "open-loop-f24f69eaa370" and rec["line_absent"] is None
    assert rec["thought_at"] == T0.isoformat() and rec["woke_ref"] is None  # a pending change woke it
    assert rec["did_something"] is True


def test_a_thought_that_changes_nothing_is_stored_as_nothing_and_the_line_says_why_it_is_absent():
    rt = _rt(read=lambda: {"generated_at": T0 - timedelta(minutes=11), "self_model_json": LIVE_MODEL})
    [rec] = _recorded(rt, IDLE)
    assert rec["did_something"] is False and rec["line_loop_id"] is None and "11 min old" in rec["line_absent"]


def test_an_offer_that_wakes_a_thought_is_its_woke_ref_and_is_in_its_list():
    rt = _event_runtime(IDLE, events={**EVENTS, "wants": [*EVENTS["wants"], {
        "want_id": "w9", "family": "attention.win", "event_ref": "orion_ask:k9", "salience": 0.95, "value_rank": 0.9, "net": 0.9,
        "decided_at": (T0 - timedelta(hours=9)).isoformat(), "expires_at": (T0 + timedelta(hours=3)).isoformat(),
        "label": "x"}]})
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_HUNGER_NEEDS_ENABLED": True})
    rt.state = PrimeStateV1(last_thought_at=T0 - timedelta(hours=1), seen_binding=[])
    [rec] = _recorded(rt)
    assert rec["woke_ref"] == "orion_ask:k9"
    assert rec["event_refs"] == ["orion_ask:k1", "world_pulse_read_seed:s1", "orion_ask:k9"]
    assert rec["did_something"] is False and rec["line_absent"] == "the line is off"


@pytest.mark.usefixtures("three_slots")
def test_only_a_concern_is_still_something_and_so_is_one_that_waits_for_a_slot():
    add = {"reading": "r", "concerns": {"add": [{"text": "afternoon heat", "arc_id": "arc1"}]}, "move": None}
    assert _recorded(_rt(), add)[0]["did_something"] is True
    rt = _rt()
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_CONCERN_CONTEST_ENABLED": True})
    rt.state = PrimeStateV1(concerns=[PrimeConcernV1(concern_id=f"{i:016x}", text=f"c{i}", opened_at=T0, last_evidence_at=T0)
                                      for i in range(3)])
    [rec] = _recorded(rt, add)
    assert len(rt.state.waiting) == 1 and rec["did_something"] is True


def test_a_refused_move_is_something():
    rt = _rt()  # taking a concern on is switched off here, so the move is refused
    [rec] = _recorded(rt, {"reading": "r", "concerns": {}, "move": {"kind": "take_on", "concern_id": "0" * 16, "why": "w"}})
    assert rec["did_something"] is True


def test_a_thought_that_never_concluded_is_unknown_and_one_that_never_ran_is_not_stored():
    rt = _rt()
    rt._parse_answer = lambda parsed: (None, "not an answer")
    assert _recorded(rt)[0]["did_something"] is None
    rt = _rt()

    async def no_model(*a, **k):
        return ModelReply(route="chat", parsed=None, err="down", gateway_error=None, kind="no_seat")

    rt._ask_model = no_model
    assert _recorded(rt) == []
    assert rt.state.no_model_tries_total == 1 and len(rt.schema_reads) == 1  # it built the frame, asked, and got no model


def test_a_line_switched_off_between_thoughts_does_not_store_the_last_thought_s_winner():
    rt = _rt()
    [first] = _recorded(rt)
    assert first["line_loop_id"]
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_ATTENTION_SCHEMA_LINE_ENABLED": False})
    asyncio.run(rt.think(asyncio.run(rt._upkeep())[0]))
    asyncio.run(rt._after_think())
    second = rt.thought_records[-1][1]
    assert len(rt.thought_records) == 2 and second["line_loop_id"] is None and second["line_absent"] == "the line is off"


def test_one_record_per_thought_a_failed_post_never_fails_it_and_the_line_off_still_records_the_wake():
    rt = _rt()

    def down(url, body):
        raise ConnectionError("durable-runs down")

    rt._post_record = down
    asyncio.run(rt.tick())
    assert rt.state.last_thought_at == T0 and rt._thought_attention is None
    [rec] = _recorded(_rt(on=False))
    assert rec["line_absent"] == "the line is off" and rec["did_something"] is True


def test_an_event_list_that_was_off_or_unread_is_unknown_and_not_empty():
    assert _recorded(_rt())[0]["event_refs"] is None                                            # event mode is off
    assert _recorded(_event_runtime(IDLE, events={**EVENTS, "wants": []}))[0]["event_refs"] == []   # read, and empty


def test_a_hung_store_costs_one_short_wait_and_neither_the_thought_nor_its_state(monkeypatch, caplog):
    """The real post against a server that accepts and never answers."""
    import functools
    import socket
    import time

    from app import prime_loop as pl

    assert pl.THOUGHT_ATTENTION_TIMEOUT_SEC == 3.0
    with socket.create_server(("127.0.0.1", 0)) as srv:
        rt = _rt()
        rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_DURABLE_RUNS_URL": f"http://127.0.0.1:{srv.getsockname()[1]}"})
        real, took = functools.partial(pl._post_json, timeout=0.3), []

        def post(url, body):
            began = time.monotonic()
            try:
                return real(url, body)
            finally:
                took.append(time.monotonic() - began)

        rt._post_record = post
        saves, save = [], rt.save

        async def saved():
            saves.append(rt.state.thoughts_total)
            await save()

        rt.save = saved
        asyncio.run(rt.tick())
    assert len(took) == 1 and 0.2 < took[0] < 2.0
    assert "prime_thought_attention_unstored" in caplog.text
    assert rt.state.thoughts_total == 1 and saves[-1] == 1


# --- what Prime could read, so the attention winner test knows which Prime it measured (issue #5334) ----------------

def test_each_thought_records_what_it_could_read_and_a_switch_shows():
    rt = _rt()
    [rec] = _recorded(rt, IDLE)
    assert {"YOUR CONCERNS", "BODY"} <= set(rec["prime_reads"]) and rec["prime_reads"] == sorted(rec["prime_reads"])
    other = _rt()
    other.s = SimpleNamespace(**{**vars(other.s), "PRIME_CONCERN_EVIDENCE_CLOCK_ENABLED": True})
    [rec2] = _recorded(other, IDLE)
    assert set(rec2["prime_reads"]) - set(rec["prime_reads"]) == {"switch: a kept concern still ages"}


def test_a_list_that_can_not_be_built_costs_no_thought(monkeypatch):
    rt = _rt()

    def broken(*a):
        raise ValueError("no")
    monkeypatch.setitem(type(rt)._prime_reads.__globals__, "prime_reads", broken)  # another test may have imported app again
    [rec] = _recorded(rt, IDLE)
    assert rec["prime_reads"] is None and rec["did_something"] is False


def test_a_list_past_the_cap_costs_the_list_and_not_the_record(monkeypatch):
    rt = _rt()
    monkeypatch.setitem(type(rt)._prime_reads.__globals__, "prime_reads", lambda *a: [f"N{i}" for i in range(81)])
    [rec] = _recorded(rt, IDLE)
    assert rec["prime_reads"] is None and rec["did_something"] is False
