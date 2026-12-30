"""Prime hears that conversation threads stopped (app/prime_loop.py _organ_outage), over HTTP and through a restart. No network."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from uuid import UUID

import pytest
from test_prime_loop import MOVE, T0, runtime

from orion.prime import organ_outage as oo
from orion.prime.state import PrimeStateV1
from orion.schemas.chat_thread import ThreadOutageV1

URL = f"http://dr:8121{oo.OUTAGE_PATH}"
ROW = ThreadOutageV1(outage_id=UUID(int=7), reason="not_kept", started_at=T0 - timedelta(hours=1), detail={"messages": 4})
CID = oo.concern_id(ROW)


def page(still=None, *closed):
    return {"checked_at": T0.isoformat(), "open": still.model_dump(mode="json") if still else None, "recently_closed": [c.model_dump(mode="json") for c in closed]}


def make(answer, bus=None):
    pages = {} if answer is None else {URL: answer}
    rt = runtime(answer=MOVE, extra_pages=pages, bus=bus)
    if bus is None:
        rt.state = PrimeStateV1(last_thought_at=T0)      # inside the refractory: these ticks do not think
    return rt


def tick(rt, minutes=0):
    rt.clock_box["now"] = T0 + timedelta(minutes=minutes)
    asyncio.run(rt.tick())


def test_a_real_tick_seats_it_wakes_prime_and_the_thought_reads_what_happened():
    rt = make(page(ROW))
    tick(rt)
    assert [c.concern_id for c in rt.state.concerns] == [CID] and [c.code for c in rt.state.pending_changes] == ["organ_outage"]
    assert ("act_opened", "predict") in [(k, a["verb"]) for k, a in rt.bus.acts()], "it is a concern like any other, with an act of its own"
    assert not rt.llm.calls
    tick(rt, 4)
    assert "Conversation threads have stopped" in rt.llm.calls[0]["user_prompt"]


def test_it_is_told_once_across_ticks_and_a_restart_and_not_again_when_prime_forgot_it():
    rt = make(page(ROW))
    tick(rt)
    again = make(page(ROW), bus=rt.bus)
    asyncio.run(again.load())
    # Let go long ago: neither held nor waiting, and no longer in the short record.
    again.state = PrimeStateV1(last_thought_at=T0)
    for minutes in (1, 6, 12):
        tick(again, minutes)
    assert CID not in {c.concern_id for c in (*again.state.concerns, *again.state.waiting)}
    assert again.urls.count(URL) == 3, "it asks every 5 minutes, not at every tick"
    tick(again, 13)
    assert again.urls.count(URL) == 3


def test_when_it_is_over_the_concern_closes():
    rt = make(page(ROW))
    tick(rt)
    rt.get_json = make(page(None, ROW.model_copy(update={"closed_at": T0, "detail": {"ended": "works_again"}}))).get_json
    rt.state = rt.state.model_copy(update={"last_thought_at": T0 + timedelta(minutes=6)})
    tick(rt, 6)
    assert not rt.state.concerns and rt.state.concern_record[-1].end == "settled"
    assert [c.code for c in rt.state.pending_changes][-1] == "organ_recovered"


@pytest.mark.parametrize("answer", [None, {"open": None}, {"checked_at": "x"}])
def test_an_answer_it_cannot_read_changes_nothing_and_is_logged(answer, caplog):
    rt = make(page(ROW))
    tick(rt)
    held = rt.state.concerns
    rt.get_json = make(answer).get_json
    rt.state = rt.state.model_copy(update={"last_thought_at": T0 + timedelta(minutes=6)})
    tick(rt, 6)
    assert [c.concern_id for c in rt.state.concerns] == [c.concern_id for c in held]
    assert "prime_organ_outage_" in caplog.text


def test_when_what_was_told_cannot_be_read_nothing_is_told():
    rt = make(page(ROW))
    real = rt.bus.redis.get

    async def get(key):
        if key == oo.TOLD_KEY:
            raise ConnectionError("redis away")
        return await real(key)

    rt.bus.redis.get = get
    tick(rt)
    assert not rt.state.concerns and not rt.state.pending_changes
    rt.bus.redis.get = real
    rt.state = rt.state.model_copy(update={"last_thought_at": T0 + timedelta(minutes=6)})
    tick(rt, 6)
    assert [c.concern_id for c in rt.state.concerns] == [CID]
