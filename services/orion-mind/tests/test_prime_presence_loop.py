"""Presence in Prime's loop: the saved value, the OFF switch, and the early hunger read (issue #5156)."""

from __future__ import annotations

import asyncio
import sys
import time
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


HEARD_WHILE_OFF_KEY = "orion:prime:presence:heard"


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


def test_days_whose_letter_came_due_while_off_are_told_to_the_next_letter():
    from orion.prime import day_letter as dl
    rt = made()
    rt.s.PRIME_DAY_LETTER_ENABLED = True
    rt._day_letter_upkeep = lambda now: asyncio.sleep(0)
    y = dl.yesterday(T0)
    rt.day_letter = dl.finish(rt.day_letter, dl.PrimeDayLetterDoneV1(letter_date=y, outcome="written", closed_at=T0))
    rt.bus.redis.kv[dl.DAY_LETTER_KEY] = rt.day_letter.model_dump_json()
    switch(rt, True)

    async def go():
        await rt.load()
        await rt.tick()
        switch(rt, False)
        rt.clock_box["now"] = T0 + timedelta(days=3)
        await rt.tick()
    asyncio.run(go())
    stored = dl.PrimeDayLetterStateV1.model_validate_json(rt.bus.redis.kv[dl.DAY_LETTER_KEY])
    missed = dl.missed_for(stored, y + timedelta(days=3))          # that day is yesterday now: Prime still writes it
    assert [m.letter_date for m in missed] == [y + timedelta(days=1), y + timedelta(days=2)]
    assert "Prime was off" in missed[0].reason and not dl.handled(stored, y + timedelta(days=3))


def test_a_close_note_that_quotes_the_mark_keeps_its_text():
    rt = made()
    rt._wake_data = {"wake_road": "change", "wake_reason": "first_wake", "wake_ref": None, "wake_also": []}
    note = rt._thought_close_note("woke: I read ' | wake_data: 1' in a note", "did nothing")
    assert note.count(" | wake_data: ") == 1 and "did nothing" in note.split(" | wake_data: ")[0]


def test_a_lost_switch_does_not_turn_prime_back_on():
    rt = made()
    switch(rt, True)

    async def go():
        await rt.load()
        await rt.tick()
        del rt.bus.redis.kv[PRIME_PRESENCE_SWITCH_KEY]
        await rt.tick()
        again = made()                                     # and not after a restart either
        again.bus.redis.kv.update(rt.bus.redis.kv)
        await again.load()
        await again.tick()
        assert saved(again).presence == "off" and not again.llm.calls
        switch(again, False)
        await again.tick()
        assert saved(again).presence == "present"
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


def test_the_beat_keeps_presence_fresh_while_the_loop_is_busy_but_not_for_ever():
    rt = made()
    rt.s.PRIME_TICK_SEC = 0.01
    beats = []

    async def go():
        await rt.load()

        async def counted():
            beats.append(1)
        rt._presence_step = counted
        rt._beat_until = time.monotonic() + 0.06
        beat = asyncio.create_task(rt._beat())
        await asyncio.sleep(0.2)                        # past the limit a hung loop must go stale
        beat.cancel()
    asyncio.run(go())
    assert 2 <= len(beats) <= 8


def test_a_thoughts_limit_covers_two_tries():
    rt = made()
    seen = []

    async def go():
        await rt.load()
        real = rt._ask_model

        async def asked(*a):
            seen.append(rt._beat_until - time.monotonic())
            return await real(*a)
        rt._ask_model = asked
        await rt.tick()
    asyncio.run(go())
    assert seen[0] > 2 * (rt._seat_wait_sec() + float(rt.s.PRIME_LLM_TIMEOUT_SEC))


def test_off_pressed_while_the_tick_reads_or_bids_starts_no_thought():
    for at in ("_upkeep", "bid"):
        rt = made()
        assert hasattr(rt, at)
        real = getattr(rt, at)

        async def pressed(*a, _real=real, _rt=rt, **kw):
            switch(_rt, True)
            return await _real(*a, **kw)
        setattr(rt, at, pressed)

        async def go():
            await rt.load()
            await rt.tick()
        asyncio.run(go())
        assert not rt.llm.calls and not rt.bus.acts(), at
        assert saved(rt).presence == "off" and "thought_started" not in told(rt)


def taken(rt, now):
    from orion.prime.intention import PrimeIntentionOpenV1, PrimeIntentionsStateV1
    op = PrimeIntentionOpenV1(concern_id="c1", event_ref="turn_promise:t:0", source="turn_promise", why="w", thought_id="t",
                              act_id="a", act_horizon_sec=72000, taken_at=now, horizon_at=now + timedelta(hours=20),
                              run_id="r", correlation_id="c")
    return PrimeIntentionsStateV1(open=[op])


def test_back_on_the_moved_clocks_are_saved_with_the_presence_that_says_so():
    """Off 30 h, back on, and the process stops before its first tick is done: the pause must not be lost."""
    rt = made()
    rt.s.PRIME_INTENTION_TAKE_ON_ENABLED = True
    old = T0 - timedelta(hours=1)
    rt.state = rt.state.model_copy(update={"concerns": [PrimeConcernV1(
        concern_id="c1", text="held", opened_at=old, last_evidence_at=old)]})
    rt.intentions = taken(rt, T0)
    switch(rt, True)

    async def go():
        await rt.load()
        await rt.tick()
        switch(rt, False)
        rt.clock_box["now"] = T0 + timedelta(hours=30)

        async def killed():
            raise asyncio.CancelledError
        rt._upkeep = killed
        try:
            await rt.tick()
        except asyncio.CancelledError:
            pass
    asyncio.run(go())
    again = made()
    again.s.PRIME_INTENTION_TAKE_ON_ENABLED = True
    again.bus.redis.kv = rt.bus.redis.kv
    again.clock_box["now"] = T0 + timedelta(hours=30, seconds=15)
    asyncio.run(again.load())
    assert again.state.concerns[0].last_evidence_at == old + timedelta(hours=30)
    assert again.intentions.open[0].horizon_at == T0 + timedelta(hours=50)


def test_turns_heard_while_off_wait_through_a_restart_and_are_folded_once_back():
    rt = made()
    rt.s.PRIME_TURN_HANDBACK_ENABLED = True
    switch(rt, True)

    async def off():
        await rt.load()
        rt._turn_inbox.append(TurnSignalV1(correlation_id="t1", stage="ingress", at=T0, who="curiosity"))
        rt._turn_inbox.append(TurnSignalV1(correlation_id="t1", stage="finalize", at=T0))
        await rt.tick()
        assert len(rt._turn_inbox) == 2
    asyncio.run(off())
    again = made()
    again.s.PRIME_TURN_HANDBACK_ENABLED = True
    again.bus.redis.kv = rt.bus.redis.kv
    assert again._handback_on()

    async def on():
        await again.load()
        assert len(again._turn_inbox) == 2
        switch(again, False)
        await again.tick()
        assert not again._turn_inbox and HEARD_WHILE_OFF_KEY not in again.bus.redis.kv
    asyncio.run(on())


def test_a_failed_presence_read_is_tried_again_and_starts_nothing_new():
    rt = made()
    switch(rt, True)

    async def go():
        await rt.load()
        await rt.tick()
        before = saved(rt)
        rt.presence = None
        real = rt.bus.redis.get

        async def down(key):
            if key == PRIME_PRESENCE_KEY:
                raise ConnectionError("down")
            return await real(key)
        rt.bus.redis.get = down
        await rt.load()
        await rt.tick()
        assert saved(rt) == before and not rt.llm.calls
        rt.bus.redis.get = real
        await rt.tick()
        assert saved(rt).seq == before.seq and saved(rt).since == before.since
    asyncio.run(go())


def test_the_flag_off_takes_the_saved_value_away():
    rt = made()
    asyncio.run(rt.load())
    rt.s.PRIME_PRESENCE_ENABLED = False

    async def go():
        await rt.load()
        await rt.tick()
    asyncio.run(go())
    assert PRIME_PRESENCE_KEY not in rt.bus.redis.kv and rt.llm.calls


def test_a_failed_early_read_costs_nothing_and_the_plan_does_not_move():
    rt = hunger_rt()
    ok = rt.get_json

    async def go():
        await rt.load()
        await rt.tick()
        rt.clock_box["now"] = T0 + timedelta(seconds=285)
        rt.get_json = lambda url: (_ for _ in ()).throw(TimeoutError()) if url.startswith(HUNGER) else ok(url)
        await rt.accept_surprise(surprise("prediction_surprise:9"))
        await rt.tick()
        assert rt._hunger_error and rt.urls.count(HUNGER) == 1
        rt.get_json = ok
        rt.clock_box["now"] = T0 + timedelta(seconds=300)
        await rt.tick()
        assert rt.urls.count(HUNGER) == 2 and rt._hunger_due == T0 + timedelta(seconds=300)
        assert saved(rt).activation == "low_activity"
    asyncio.run(go())


def test_a_surprise_told_after_the_tick_began_is_read_by_that_ticks_read():
    rt = hunger_rt()

    async def go():
        await rt.load()
        real = rt._hunger_upkeep

        async def later(now, inputs):
            rt.clock_box["now"] = now + timedelta(seconds=5)
            await rt.accept_surprise(surprise("prediction_surprise:9"))
            await real(now, inputs)
        rt._hunger_upkeep = later
        await rt.tick()
        assert not saved(rt).unread and rt.urls.count(HUNGER) == 1
    asyncio.run(go())


def test_a_thoughts_close_that_was_not_sent_is_tried_again():
    rt = made()
    module = type(rt)._close.__globals__
    old, module["CLOSE_RETRY_SEC"] = module["CLOSE_RETRY_SEC"], (0, 0)
    real, failed = rt.bus.publish, []

    async def flaky(channel, env):
        if getattr(env, "payload", None) and "wake_data" in str(env.payload) and not failed:
            failed.append(1)
            raise ConnectionError("down")
        await real(channel, env)
    rt.bus.publish = flaky

    async def go():
        await rt.load()
        await rt.tick()
    try:
        asyncio.run(go())
    finally:
        module["CLOSE_RETRY_SEC"] = old
    closed = [a for k, a in rt.bus.acts() if k == "act_closed"]
    assert failed and "wake_data" in str(closed[-1])
