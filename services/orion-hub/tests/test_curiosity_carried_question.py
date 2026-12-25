"""Which holds a curiosity run may skip, and a run that carries its own question.

Design: docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md, "Orion's body still decides".
Three callers, three answers at the daily cap:

* the operator's run-now buttons skip every pacing hold, as before;
* Juniper's chat phrase skips the cooldown, the daily cap and "in conversation", and nothing else;
* ``tick(carry=..., skip=...)`` does the same for a question the run must carry.
"""
from __future__ import annotations

import asyncio
import itertools
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.curiosity import focus as cf
from orion.curiosity.replica.answers import question_act_id
from orion.regulation.arousal_view import (
    AROUSAL_ENGAGED_COOLDOWN_REASON,
    AROUSAL_ENGAGED_REASON,
    AROUSAL_STRAINED_REASON,
)
from orion.schemas.curiosity_self_inquiry_request import SELF_INQUIRY_REQUEST_KIND, CuriositySelfInquiryRequestV1
from orion.schemas.drive_reading import REST_DRIVE_REDIS_KEY
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.regulation import REGULATION_STATE_REDIS_KEY
from scripts.curiosity_investigation import (
    FORCE_OVERRIDABLE_REASONS,
    LINE_INVESTIGATE,
    LINE_SELF_INQUIRY,
    LINE_SELF_SENSE_EVAL,
    PACING_ONLY_REASONS,
    SchedulingGateInputs,
    _line_keys,
    scheduling_block_reason,
)
from scripts.curiosity_self_inquiry_request import CHAT_FORCE_REASONS, handle_self_inquiry_request
from test_curiosity_focus import _loop as _focus_loop
from test_curiosity_investigation import _CortexBus, _energy_reader, _energy_snapshot, _FakeBus
from test_curiosity_self_inquiry import _DefinitionReader, _GrantConn, _mirrors, _self_loop
from test_regulation_arousal_readers import _reader as _arousal_reader, _state as _arousal
from test_rest_drive_readers import _reader as _rest_reader, _tired
from test_rest_mode_panels import _redis as _resting_hosts

PRIME = cf.CarriedQuestion(question="Which part of me asked for the light?", why="two records disagree",
                           correlation_id="prime:t-1")


def _at_the_cap(bus, loop, line, cap):
    """Today's budget is spent and the last run was ten seconds ago: both pacing holds are true."""
    now = datetime.now(timezone.utc)
    bus.redis.values[_line_keys(line)[0]] = (now - timedelta(seconds=10)).isoformat()
    bus.redis.values[loop._daily_key(now, line)] = str(cap)


def _closed_window():
    hour = datetime.now(timezone.utc).hour
    return dict(window_start_hour=(hour + 2) % 24, window_end_hour=(hour + 3) % 24, timezone_name="UTC")


# --- the check itself ----------------------------------------------------------------------------


def _gates():
    for since, done, hour, rest, level, stretch, idle_only, enabled in itertools.product(
            (None, 10.0, 3000.0, 99999.0), (0, 7), (None, 3, 12), (None, 5000.0),
            (None, "idle", "engaged", "strained"), (None, 5000.0), (False, True), (True, False)):
        yield SchedulingGateInputs(
            enabled=enabled, seconds_since_last=since, min_cooldown_sec=1800.0, done_today=done, daily_cap=7,
            local_hour=hour, window_start_hour=8, window_end_hour=22, rest_drive_cooldown_sec=rest,
            arousal_level=level, arousal_engaged_cooldown_sec=stretch, arousal_idle_only=idle_only)


def test_the_operators_skip_is_the_old_one_on_every_input():
    """The old code took the first hold and dropped it when it was in the set. With the operator's full set that
    was right, because nothing it may not skip can stand behind one it may. It must stay the same answer."""
    seen = set()
    for gate in _gates():
        first = scheduling_block_reason(gate)
        seen.add(first)
        old = None if first in FORCE_OVERRIDABLE_REASONS else first
        assert scheduling_block_reason(gate, ignore=FORCE_OVERRIDABLE_REASONS) == old, gate
    # Every hold the check knows was really met, so a new one that is left out of the set shows up here.
    assert seen == FORCE_OVERRIDABLE_REASONS | {None, "disabled"}


def test_the_pacing_skip_answers_the_first_hold_that_is_left():
    held = set()
    for gate in _gates():
        got = scheduling_block_reason(gate, ignore=PACING_ONLY_REASONS)
        assert got not in PACING_ONLY_REASONS
        first = scheduling_block_reason(gate)
        if first not in PACING_ONLY_REASONS:
            assert got == first, gate
        else:
            held.add(got)
    assert held == {None, "outside_window", "rest_drive_cooldown", AROUSAL_STRAINED_REASON, AROUSAL_ENGAGED_REASON,
                    AROUSAL_ENGAGED_COOLDOWN_REASON}


def test_disabled_is_never_ignored():
    gate = SchedulingGateInputs(enabled=False, seconds_since_last=None, min_cooldown_sec=1.0, done_today=0, daily_cap=1)
    assert scheduling_block_reason(gate, ignore=frozenset({"disabled"})) == "disabled"


# --- "reflect on yourself" in chat ----------------------------------------------------------------


SELF_HOLDS = {
    "outside_window": (_closed_window, {}),
    "rest_drive_cooldown": (lambda: dict(rest_drive_reader=_rest_reader()), {REST_DRIVE_REDIS_KEY: _tired}),
    AROUSAL_STRAINED_REASON: (lambda: dict(arousal_reader=_arousal_reader(), arousal_self_inquiry_enabled=True),
                              {REGULATION_STATE_REDIS_KEY: lambda: _arousal("strained")}),
    AROUSAL_ENGAGED_REASON: (lambda: dict(arousal_reader=_arousal_reader(), arousal_self_inquiry_enabled=True),
                             {REGULATION_STATE_REDIS_KEY: lambda: _arousal("engaged")}),
}


def _self_line(hold=None):
    bus = _FakeBus()
    bus.codec = OrionCodec()
    over, readings = SELF_HOLDS[hold] if hold else (dict, {})
    loop = _self_loop(bus, reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=False,
                      **{"self_inquiry_min_cooldown_sec": 7200.0, **over()})
    bus.redis.values.update({k: make() for k, make in readings.items()})
    _at_the_cap(bus, loop, LINE_SELF_INQUIRY, loop.self_inquiry_daily_cap)

    async def _refresh():  # `tick` does this every five minutes; the chat path reads what it left
        for reader in (loop.rest_drive_reader, loop.arousal_reader):
            if reader is not None:
                await reader.refresh(bus, datetime.now(timezone.utc))

    asyncio.run(_refresh())
    return bus, loop


def _chat_phrase(bus, loop):
    env = BaseEnvelope(kind=SELF_INQUIRY_REQUEST_KIND, source=ServiceRef(name="orion-cortex-orch"),
                       payload=CuriositySelfInquiryRequestV1(requested_by="workflow:self_review").model_dump(mode="json"))
    return asyncio.run(handle_self_inquiry_request(bus, loop, {"data": bus.codec.encode(env)}))


@pytest.mark.parametrize("hold", [h for h in SELF_HOLDS if h != AROUSAL_ENGAGED_REASON])
def test_at_the_cap_the_chat_phrase_is_still_held(hold):
    """The fault: `daily_cap` was the first answer, dropping it dropped the check, and the run started."""
    bus, loop = _self_line(hold)
    assert _chat_phrase(bus, loop) == hold
    assert _mirrors(bus) == [] and loop._self_done_today == 0


def test_at_the_cap_the_chat_phrase_runs_when_nothing_else_holds_it():
    bus, loop = _self_line()
    assert asyncio.run(loop.tick_self_inquiry()) == "daily_cap"
    assert _chat_phrase(bus, loop) is None
    assert loop._self_done_today == loop.self_inquiry_daily_cap + 1
    assert CHAT_FORCE_REASONS == PACING_ONLY_REASONS | {AROUSAL_ENGAGED_REASON}


def test_being_in_conversation_holds_the_schedule_but_not_the_chat_phrase():
    """Typing the phrase is a turn with Orion, so this hold would refuse nearly every request (Juniper, 2026-12-24)."""
    bus, loop = _self_line(AROUSAL_ENGAGED_REASON)
    loop.self_inquiry_daily_cap += 1  # room today, so the schedule meets the arousal hold itself
    loop.self_inquiry_min_cooldown_sec = 0.0
    assert asyncio.run(loop.tick_self_inquiry()) == AROUSAL_ENGAGED_REASON
    assert _chat_phrase(bus, loop) is None


@pytest.mark.parametrize("hold", SELF_HOLDS)
def test_the_operators_self_inquiry_button_still_skips_every_pacing_hold(hold):
    bus, loop = _self_line(hold)
    assert asyncio.run(loop.tick_self_inquiry(force=True)) is None
    assert loop._self_done_today == loop.self_inquiry_daily_cap + 1


def test_the_operators_self_sense_eval_still_skips_every_pacing_hold(monkeypatch):
    bus = _FakeBus()
    loop = _self_loop(bus, self_sense_eval_enabled=True, self_sense_eval_daily_cap=1, rest_drive_reader=_rest_reader(),
                      **_closed_window())
    bus.redis.values[REST_DRIVE_REDIS_KEY] = _tired()
    asyncio.run(loop.rest_drive_reader.refresh(bus, datetime.now(timezone.utc)))
    _at_the_cap(bus, loop, LINE_SELF_SENSE_EVAL, 1)
    ran = []

    async def _run(**kw):
        ran.append(kw)

    monkeypatch.setattr(loop, "_run_self_sense_eval", _run)
    assert asyncio.run(loop.tick_self_sense_eval()) == "daily_cap" and ran == []
    assert asyncio.run(loop.tick_self_sense_eval(force=True)) is None and len(ran) == 1


# --- a run that carries its question --------------------------------------------------------------


def _carrying_loop(monkeypatch, *, bus=None, **over):
    """The real investigate loop, at its daily cap and inside its cooldown, with the focus table behind it."""
    loop, table, pool = _focus_loop(monkeypatch, **over)
    for name in ("carry_focus", "free_unregistered"):
        monkeypatch.setitem(type(loop).tick.__globals__, name,
                            (lambda real: lambda _pool, *a, **k: real(pool, *a, **k))(getattr(cf, name)))

    async def _none_queued():
        return 0

    loop._queued_investigations = _none_queued  # type: ignore[assignment]
    if bus is not None:
        loop._bus = bus
    _at_the_cap(loop._bus, loop, LINE_INVESTIGATE, loop.daily_cap)
    return loop, table, pool


def test_the_regular_tick_clears_a_question_whose_run_was_lost(monkeypatch):
    loop, table, pool = _carrying_loop(monkeypatch)
    loop.durable_admission_enabled = True
    asyncio.run(cf.carry_focus(pool, PRIME, run_id="a1a1a1a1a1a1"))
    day = loop._daily_key(table.rows[-1]["offered_at"])
    loop._bus.redis.values[day] = "2"
    asyncio.run(loop.tick())
    assert table.rows[-1]["status"] == cf.TAKEN and loop._bus.redis.values[day] == "2"  # it may still be on its way
    table.now += timedelta(minutes=11)
    for _ in range(2):
        asyncio.run(loop.tick())
        assert str(loop._bus.redis.values[day]) == "1"  # nothing ran, so its day gets the run back, once
    assert table.rows[-1]["status"] == cf.EXPIRED and table.rows[-1]["offered_run_id"] is None


def _spent(loop):
    v = loop._bus.redis.values
    return v[_line_keys(LINE_INVESTIGATE)[0]], v[loop._daily_key(datetime.now(timezone.utc), LINE_INVESTIGATE)]


def _carry(loop, question=PRIME, skip=PACING_ONLY_REASONS):
    return asyncio.run(loop.tick(carry=question, skip=skip))


def _hold_host(loop):
    asyncio.run(loop._rest.refresh(lambda: _resting_hosts("circe")))  # cached for this tick


def _hold_tired(loop):
    loop.rest_drive_reader = _rest_reader()
    loop._bus.redis.values[REST_DRIVE_REDIS_KEY] = _tired()


def _hold_engaged(loop):
    loop.arousal_reader, loop.arousal_pacing_enabled = _arousal_reader(), True
    loop.arousal_engaged_cooldown_multiplier = 2.0
    loop._bus.redis.values[REGULATION_STATE_REDIS_KEY] = _arousal("engaged")


def _hold_backlog(loop):
    async def _one():
        return 1

    loop._queued_investigations = _one
    loop.kickoff_via_cortex = loop.durable_admission_enabled = True
    loop.max_queued_investigations = 1


def _hold_window(loop):
    w = _closed_window()
    loop.window_start_hour, loop.window_end_hour = w["window_start_hour"], w["window_end_hour"]


def _hold_energy(loop):
    loop.energy_stakes_enabled = True
    loop.energy_stakes_reader = _energy_reader(_energy_snapshot(), [])


def _hold_off(loop):
    loop.enabled = False


HOLDS = {
    "host_resting": _hold_host,
    "outside_window": _hold_window,
    "rest_drive_cooldown": _hold_tired,
    AROUSAL_ENGAGED_COOLDOWN_REASON: _hold_engaged,
    "queue_backlog": _hold_backlog,
    "held_off:energy_stakes": _hold_energy,
    "disabled": _hold_off,
}


@pytest.mark.parametrize("hold", HOLDS)
def test_at_the_cap_a_carried_run_is_still_held_and_the_hold_spends_nothing(monkeypatch, hold):
    loop, table, _pool = _carrying_loop(monkeypatch)
    HOLDS[hold](loop)
    before = _spent(loop)
    out = _carry(loop)
    assert (out.state, out.hold, out.run_id) == ("held", hold, None)
    assert table.rows == [] and _spent(loop) == before and not hasattr(loop, "seen_prompt")


def test_the_same_question_starts_once_the_hold_is_gone(monkeypatch):
    loop, _table, _pool = _carrying_loop(monkeypatch)
    _hold_tired(loop)
    assert _carry(loop).hold == "rest_drive_cooldown"
    loop.rest_drive_reader = None
    assert _carry(loop).state == "started"


def test_strain_does_not_hold_it_because_its_bid_does(monkeypatch):
    loop, _table, _pool = _carrying_loop(monkeypatch)
    _hold_engaged(loop)
    loop._bus.redis.values[REGULATION_STATE_REDIS_KEY] = _arousal("strained")
    assert _carry(loop).state == "started"


def test_what_is_not_in_the_skip_set_holds(monkeypatch):
    loop, _table, _pool = _carrying_loop(monkeypatch)
    assert _carry(loop, skip=frozenset()).hold == "daily_cap"
    assert _carry(loop, skip=frozenset({"daily_cap"})).hold == "cooldown"


@pytest.mark.parametrize("kwargs", [
    dict(carry=PRIME, skip=frozenset({"cooldown", "rest_drive_cooldown"})),
    dict(carry=PRIME, skip=FORCE_OVERRIDABLE_REASONS),
    dict(carry=PRIME, force=True),
    dict(skip=PACING_ONLY_REASONS),
])
def test_a_wider_skip_is_refused(monkeypatch, kwargs):
    loop, table, _pool = _carrying_loop(monkeypatch)
    with pytest.raises(ValueError):
        asyncio.run(loop.tick(**kwargs))
    assert table.rows == [] and not hasattr(loop, "seen_prompt")


@pytest.mark.parametrize("origin", ["juniper", "self"])
def test_the_run_carries_its_question_and_leaves_the_waiting_one(monkeypatch, origin):
    loop, table, pool = _carrying_loop(monkeypatch)
    waiting = asyncio.run(cf.queue_focus(pool, question="What is the closet doing at night?", why="she asked",
                                         origin=origin, chat_correlation_id="chat-1")).focus
    cooldown, _count = _spent(loop)
    out = _carry(loop)
    assert out.state == "started" and out.hold is None
    assert PRIME.question in loop.seen_prompt and waiting.question not in loop.seen_prompt
    assert loop.seen_generate_kwargs["retrieval_query"] == PRIME.question
    assert loop.seen_generate_kwargs["curiosity_focus"].question == PRIME.question
    rows = {r["question"]: r for r in table.rows}
    assert (rows[PRIME.question]["status"], rows[PRIME.question]["offered_run_id"]) == ("ran", out.run_id)
    assert (rows[waiting.question]["status"], rows[waiting.question]["offered_run_id"]) == ("pending", None)
    # It counts like any run, and restarts the cooldown.
    new_cooldown, count = _spent(loop)
    assert new_cooldown > cooldown and count == str(loop.daily_cap + 1) and loop._done_today == loop.daily_cap + 1
    # The next regular run takes the question that waited.
    loop._bus.redis.values.clear()
    loop.min_cooldown_sec = 0.0
    assert asyncio.run(loop.tick()) is None
    assert waiting.question in loop.seen_prompt and PRIME.question not in loop.seen_prompt


@pytest.mark.parametrize("carried", [True, False])
def test_the_planner_is_not_offered_a_question_this_run_will_not_show(monkeypatch, carried):
    """Curiosity's planner may refuse a waiting Prime question, which takes it out of the slot."""
    loop, _table, _pool = _carrying_loop(monkeypatch, replica_arm_enabled=True, replica_arm_propensity=1.0,
                                         value_order_enabled=False)
    seen = []

    async def _plan(**kw):
        seen.append(kw["focus_enabled"])
        return SimpleNamespace(view=kw["view"])

    monkeypatch.setitem(type(loop).tick.__globals__, "plan_offer", _plan)
    if carried:
        assert _carry(loop).state == "started"
    else:
        asyncio.run(loop.tick(force=True))
    assert seen == [not carried]


def test_the_two_other_lines_do_not_take_the_turn(monkeypatch):
    loop, _table, _pool = _carrying_loop(monkeypatch)
    loop.self_inquiry_enabled = loop.self_sense_eval_enabled = True

    async def _never(**kw):
        raise AssertionError("another line was offered this tick")

    loop.tick_self_inquiry = loop.tick_self_sense_eval = _never  # type: ignore[assignment]
    assert _carry(loop).state == "started"


def test_through_cortex_the_caller_gets_the_durable_run_id(monkeypatch):
    loop, table, _pool = _carrying_loop(monkeypatch, bus=_CortexBus())
    loop.kickoff_via_cortex = loop.durable_admission_enabled = True
    out = _carry(loop)
    [(_channel, envelope, _reply)] = loop._bus.rpc_calls
    request = DurableRunRequestV1.model_validate(envelope.payload["context"]["metadata"]["durable_run"])
    assert out.state == "started" and out.run_id == request.run_id == table.rows[0]["offered_run_id"]
    assert request.brief.focus.question == PRIME.question
    assert request.brief.parent_act_id == question_act_id(str(table.rows[0]["focus_id"]))
    assert not request.brief.operator_forced, "it bids for its turn like any other run"
    assert table.rows[0]["status"] == "taken"


def test_a_lost_receipt_is_unconfirmed_and_never_starts_a_second_run(monkeypatch):
    loop, _table, _pool = _carrying_loop(monkeypatch, bus=_CortexBus(raise_on_rpc=True))
    loop.kickoff_via_cortex = loop.durable_admission_enabled = True
    first = _carry(loop)
    assert first.state == "unconfirmed" and first.run_id
    again = _carry(loop)
    assert (again.state, again.hold, again.earlier_run_id) == ("held", "question_already_asked", first.run_id)
    assert len(loop._bus.rpc_calls) == 1


@pytest.mark.parametrize("registered", [False, True])
def test_ten_minutes_after_a_lost_receipt_the_question_starts_only_if_no_run_has_it(monkeypatch, registered):
    loop, table, _pool = _carrying_loop(monkeypatch, bus=_CortexBus(raise_on_rpc=True))
    loop.kickoff_via_cortex = loop.durable_admission_enabled = True
    first = _carry(loop)
    loop._bus.raise_on_rpc = False
    table.now += timedelta(minutes=11)
    if registered:
        table.registered_runs.add(first.run_id)
        assert _carry(loop).earlier_run_id == first.run_id
        assert len(loop._bus.rpc_calls) == 1
    else:
        again = _carry(loop)
        assert again.state == "started" and again.run_id != first.run_id
        assert [r["offered_run_id"] for r in table.rows] == [again.run_id]


def test_a_kickoff_that_never_left_hub_is_held_and_gives_everything_back(monkeypatch):
    """Two ways: the request cannot be built, and there is no bus to send it on."""
    loop, table, _pool = _carrying_loop(monkeypatch, bus=_CortexBus())
    loop.kickoff_via_cortex = loop.durable_admission_enabled = True
    before = _spent(loop)

    def _broken(**kw):
        raise ValueError("brief")

    real, loop._run_brief = loop._run_brief, _broken
    with pytest.raises(ValueError):
        _carry(loop)
    assert _spent(loop) == before and table.rows[0]["status"] == "expired" and loop._bus.rpc_calls == []
    loop._run_brief = real

    async def _no_bus(**kw):
        return False

    dispatch, loop._dispatch_durable_run = loop._dispatch_durable_run, _no_bus
    out = _carry(loop)
    assert (out.state, out.hold, out.run_id) == ("held", "run_not_sent", None)
    assert _spent(loop) == before and table.rows[0]["status"] == "expired"
    loop._dispatch_durable_run = dispatch
    assert _carry(loop).state == "started"


def test_an_unsent_run_gives_back_what_it_claimed_and_never_more_than_it_counted(monkeypatch):
    loop, table, _pool = _carrying_loop(monkeypatch, bus=_CortexBus())
    loop.kickoff_via_cortex = loop.durable_admission_enabled = True
    released, before = [], (_spent(loop), loop._last_investigation_monotonic, loop._done_today)
    real = loop._release_offers

    async def _release(run_id, **kinds):
        released.append((run_id, kinds))
        await real(run_id, **kinds)

    async def _uncounted(*a, **kw):  # Redis refused the write
        return False

    def _broken(**kw):
        raise ValueError("brief")

    loop._release_offers, loop._record_investigation, loop._run_brief = _release, _uncounted, _broken
    with pytest.raises(ValueError):
        _carry(loop)
    assert [k for _, k in released] == [
        dict(dream=True, corrections=True, focus=True, consults=True, answers=True)]
    assert (_spent(loop), loop._last_investigation_monotonic, loop._done_today) == before


def test_a_stop_while_cortex_may_have_it_never_allows_a_second_run(monkeypatch):
    loop, table, _pool = _carrying_loop(monkeypatch, bus=_CortexBus())
    loop.kickoff_via_cortex, loop.durable_admission_enabled = True, False
    sent = []

    async def _stopped(*a, **kw):
        sent.append(a)
        raise asyncio.CancelledError()

    loop._bus.rpc_request = _stopped
    with pytest.raises(asyncio.CancelledError):
        _carry(loop)
    first = table.rows[0]["offered_run_id"]
    assert len(sent) == 1 and table.rows[0]["status"] == "taken" and first
    out = _carry(loop)
    assert (out.state, out.hold, out.earlier_run_id) == ("held", "question_already_asked", first)


def test_an_error_after_the_turn_still_tells_the_caller_the_run_id(monkeypatch):
    loop, table, _pool = _carrying_loop(monkeypatch)

    async def _broken(**kw):
        raise RuntimeError("journal")

    loop._journal = _broken  # type: ignore[assignment]
    out = _carry(loop)
    assert out.state == "started" and out.run_id == table.rows[0]["offered_run_id"]
    assert table.rows[0]["status"] == "ran"


def test_an_error_in_the_turn_ends_the_question_as_failed(monkeypatch):
    loop, table, _pool = _carrying_loop(monkeypatch)

    async def _broken(*a, **kw):
        raise RuntimeError("turn")

    loop._generate = _broken  # type: ignore[assignment]
    assert _carry(loop).state == "started" and table.rows[0]["status"] == "failed"


def test_hub_does_not_call_it_queued_or_expiring(monkeypatch):
    from scripts.curiosity_introspect_listener import focus_extra
    from scripts.curiosity_routes import _focus_payload

    loop, table, pool = _carrying_loop(monkeypatch)
    out = _carry(loop)
    row = asyncio.run(cf.read_for_runs(pool, [out.run_id]))[out.run_id]
    payload = _focus_payload(row)
    assert payload["carried"] is True and payload["expires_at"] is None and focus_extra(row)["expires_at"] is None
    assert payload["queued_at"] is None and payload["asked_at"] and focus_extra(row)["queued_at"] is None
    waiting = asyncio.run(cf.queue_focus(pool, question="q", why="w", origin="self", chat_correlation_id="c")).focus
    assert _focus_payload(waiting)["carried"] is False and focus_extra(waiting)["expires_at"]


def test_an_empty_turn_still_started(monkeypatch):
    loop, table, _pool = _carrying_loop(monkeypatch, text="")
    out = _carry(loop)
    assert out.state == "started" and table.rows[0]["status"] == "failed"
    assert table.rows[0]["offered_run_id"] == out.run_id


def test_the_same_question_twice_is_one_run(monkeypatch):
    loop, table, _pool = _carrying_loop(monkeypatch)
    first = _carry(loop)
    after = _spent(loop)
    del loop.seen_prompt
    again = _carry(loop)
    assert (again.state, again.hold, again.run_id, again.earlier_run_id) == (
        "held", "question_already_asked", None, first.run_id)
    assert len(table.rows) == 1 and _spent(loop) == after and not hasattr(loop, "seen_prompt")


def _write_fails(loop, table):
    table.fail_with = RuntimeError("down")


@pytest.mark.parametrize("over,breaks", [
    (dict(enabled=False), None), (dict(graph_down=True), None), ({}, _write_fails)], ids=["focus_off", "graph", "write"])
def test_a_run_that_cannot_record_its_question_does_not_start_without_it(monkeypatch, over, breaks):
    loop, table, _pool = _carrying_loop(monkeypatch, **over)
    if breaks:
        breaks(loop, table)
    before = _spent(loop)
    out = _carry(loop)
    assert (out.state, out.hold) == ("held", "question_not_recorded")
    assert _spent(loop) == before and not hasattr(loop, "seen_prompt")


def test_a_stop_before_the_run_exists_leaves_the_question_free_and_the_slot_empty(monkeypatch):
    loop, table, _pool = _carrying_loop(monkeypatch)

    async def _cancelled(*a, **k):
        raise asyncio.CancelledError()

    before = _spent(loop)
    real, loop._read_personality_cue = loop._read_personality_cue, _cancelled
    with pytest.raises(asyncio.CancelledError):
        _carry(loop)
    [row] = table.rows
    assert (row["status"], row["offered_run_id"]) == ("expired", None) and _spent(loop) == before
    loop._read_personality_cue = real
    assert _carry(loop).state == "started" and len(table.rows) == 1


def test_a_turn_already_running_holds_it(monkeypatch):
    loop, table, _pool = _carrying_loop(monkeypatch)

    async def _both():
        async with loop._run_lock:
            return await asyncio.wait_for(loop.tick(carry=PRIME, skip=PACING_ONLY_REASONS), timeout=5)

    assert asyncio.run(_both()).hold == "already_running" and table.rows == []
