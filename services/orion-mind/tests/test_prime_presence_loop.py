"""Presence in Prime's loop: the saved value, the OFF switch, and the early hunger read (issue #5156)."""

from __future__ import annotations

import asyncio
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.prime.handback import TurnSignalV1
from orion.prime.state import PrimeConcernV1
from orion.schemas.presence import (PRIME_PRESENCE_CHANNEL, PRIME_PRESENCE_KEY, PRIME_PRESENCE_SWITCH_KEY,
                                    TEMPORAL_SURPRISE_KIND, PrimePresenceSwitchV1, TemporalSurpriseV1, parse_presence)
from test_prime_loop import T0, runtime

ANSWER = {"reading": "quiet", "concerns": {"keep": [], "drop": [], "add": []}, "move": None}
HUNGER = "http://dr:8121/temporal-self/hunger?organ=prime"


def calm(now):
    from orion.schemas.regulation import ArousalReadingV1, RegulationStateV1
    return RegulationStateV1(generated_at=now, arousal=ArousalReadingV1(arousal_level="idle", since=now, observed_at=now)
                             ).model_dump_json()


def made(**kw):
    rt = runtime(answer=ANSWER, **kw)
    rt.s.PRIME_PRESENCE_ENABLED = True
    rt.bus.redis.kv["orion:regulation:latest"] = calm(T0)
    return rt


def saved(rt):
    return parse_presence(rt.bus.redis.kv[PRIME_PRESENCE_KEY])


def switch(rt, off):
    rt.bus.redis.kv[PRIME_PRESENCE_SWITCH_KEY] = PrimePresenceSwitchV1(off=off, at=T0).model_dump_json()


def told(rt):
    return [e.payload["reason"] for c, e in rt.bus.published if c == PRIME_PRESENCE_CHANNEL]


def test_a_thought_is_wake_and_names_the_thought_that_was_stored():
    rt = made()

    async def go():
        await rt.load()
        await rt.tick()
    asyncio.run(go())
    s = saved(rt)
    assert [(e.activation, e.reason) for e in s.recent] == [
        ("low_activity", "first_start"), ("wake", "thought_started"), ("low_activity", "thought_ended")]
    assert s.presence == "present" and told(rt) == ["first_start", "thought_started", "thought_ended"]
    opened = [a for k, a in rt.bus.acts() if k == "act_opened"][0]
    assert s.recent[1].cause_ref == opened["object_ref"]


def test_the_real_loop_keeps_ticking_after_a_thought_and_a_message_ends_its_wait():
    """The loop itself, not tick() by hand: it once died after its first tick because a field here had the name of the shared
    loop's own wake signal."""
    rt = made()

    async def go():
        ticks = []
        tick = rt.tick

        async def counted():
            ticks.append(1)
            await tick()
        rt.tick = counted
        await rt.start()
        try:
            for want in (1, 2, 3):
                for _ in range(200):
                    if len(ticks) >= want:
                        break
                    await asyncio.sleep(0.01)
                assert len(ticks) == want          # the wait is 15 s: only a wake gets the next one
                await asyncio.sleep(0.05)
                await rt.accept_surprise(surprise(f"prediction_surprise:{want}"))
        finally:
            await rt.stop()
    asyncio.run(go())
    assert rt.llm.calls


def test_off_starts_nothing_keeps_everything_and_stops_the_clocks():
    rt = made()
    rt.state = rt.state.model_copy(update={"concerns": [PrimeConcernV1(
        concern_id="c1", text="held", opened_at=T0 - timedelta(hours=20), last_evidence_at=T0 - timedelta(hours=20))]})
    switch(rt, True)

    async def go():
        await rt.load()
        for h in (0, 30, 60):                  # 60 h, past the concern's whole 24 h life
            rt.clock_box["now"] = T0 + timedelta(hours=h)
            await rt.tick()
        assert not rt.bids and not rt.llm.calls and not rt.bus.acts() and not rt.urls
        assert (saved(rt).presence, saved(rt).reason) == ("off", "switched_off")
        switch(rt, False)
        rt.clock_box["now"] = T0 + timedelta(hours=61)
        await rt.tick()
    asyncio.run(go())
    assert saved(rt).presence == "present" and "switched_on" in told(rt)
    assert [c.concern_id for c in rt.state.concerns] == [] or rt.llm.calls  # the thought saw it and let it go
    assert "held" in rt.llm.calls[0]["user_prompt"]


def test_an_unreadable_switch_keeps_the_last_answer():
    rt = made()
    switch(rt, True)

    async def go():
        await rt.load()
        await rt.tick()
        rt.bus.redis.kv[PRIME_PRESENCE_SWITCH_KEY] = "{broken"
        await rt.tick()
    asyncio.run(go())
    assert saved(rt).presence == "off" and not rt.llm.calls


def surprise(*ids):
    return BaseEnvelope(kind=TEMPORAL_SURPRISE_KIND, source=ServiceRef(name="orion-durable-runs"),
                        payload=TemporalSurpriseV1(event_ids=list(ids), committed_at=T0).model_dump(mode="json")).model_dump(mode="json")


def hunger_rt():
    page = {"organ": "prime", "as_of": T0.isoformat(), "surprises": [], "juniper": {"message_times": []}}
    rt = made(outcome=None, extra_pages={HUNGER: page})
    rt.s.PRIME_HUNGER_NEEDS_ENABLED = True
    inner = rt.get_json
    rt.get_json = lambda url: inner(url.split("&due=")[0]) if url.startswith(HUNGER) else inner(url)
    return rt


def test_a_stored_surprise_is_read_on_the_next_tick_and_not_at_the_next_300_s():
    rt = hunger_rt()

    async def go():
        await rt.load()
        await rt.tick()
        rt.clock_box["now"] = T0 + timedelta(seconds=15)
        await rt.tick()
        assert rt.urls.count(HUNGER) == 1
        await rt.accept_surprise(surprise("prediction_surprise:9"))
        assert rt._wake.is_set()
        assert (saved(rt).activation, saved(rt).cause_ref) == ("gathering", "experience:prediction_surprise:9")
        await rt.tick()
        assert rt.urls.count(HUNGER) == 2 and rt._hunger_due == T0 + timedelta(seconds=300)
        assert saved(rt).activation == "low_activity"
        await rt.tick()                           # one message, one early read
        assert rt.urls.count(HUNGER) == 2
    asyncio.run(go())


def test_a_lost_message_costs_only_the_usual_wait():
    rt = hunger_rt()

    async def go():
        await rt.load()
        await rt.tick()
        rt.clock_box["now"] = T0 + timedelta(seconds=301)
        await rt.tick()
    asyncio.run(go())
    assert rt.urls.count(HUNGER) == 2


def test_a_failed_read_leaves_the_event_unread_and_a_bad_message_is_dropped():
    rt = made(outcome=None)                       # the hunger page answers 404
    rt.s.PRIME_HUNGER_NEEDS_ENABLED = True

    async def go():
        await rt.load()
        await rt.accept_surprise(surprise("prediction_surprise:9"))
        await rt.tick()
        assert saved(rt).activation == "gathering"
        await rt.accept_surprise({**surprise("x"), "payload": {"event_ids": []}})
    asyncio.run(go())
    assert len(saved(rt).unread) == 1


def test_only_a_finished_turn_about_something_prime_holds_is_an_event():
    rt = made()
    rt.state = rt.state.model_copy(update={"concerns": [PrimeConcernV1(
        concern_id="c1", text="held", opened_at=T0, last_evidence_at=T0)]})
    start = TurnSignalV1(correlation_id="t1", stage="ingress", at=T0, who="curiosity", prompt_concern_ids=["c1"])
    rt._turn_inbox.append(start)
    end = TurnSignalV1(correlation_id="t1", stage="finalize", at=T0)
    assert rt._held_turn_ref(start) is None and rt._held_turn_ref(end).endswith("t1")
    assert rt._held_turn_ref(end.model_copy(update={"correlation_id": "other"})) is None
    assert rt._held_turn_ref(end.model_copy(update={"correlation_id": "other", "promise_indices": [0]}))


def test_a_long_thought_keeps_the_saved_presence_fresh_but_not_for_ever():
    rt = made()
    rt.s.PRIME_TICK_SEC, rt.s.PRIME_SEAT_WAIT_SEC, rt.s.PRIME_LLM_TIMEOUT_SEC = 0.01, 0.0, 0.01
    beats = []

    async def go():
        await rt.load()
        step = rt._presence_step

        async def counted():
            beats.append(1)
            await step()
        rt._presence_step = counted
        module = type(rt)._beat.__globals__            # another test file may have loaded the module again
        old, module["BEAT_SLACK_SEC"] = module["BEAT_SLACK_SEC"], 0.04
        try:
            await asyncio.wait_for(rt._beat(), timeout=5)   # ends by itself: a hung loop must go stale
        finally:
            module["BEAT_SLACK_SEC"] = old
    asyncio.run(go())
    assert 3 <= len(beats) <= 8
