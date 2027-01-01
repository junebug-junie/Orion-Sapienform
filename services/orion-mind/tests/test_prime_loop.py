"""Orion Prime 2A resident loop (app/prime_loop.py) with a fake bus, model and market. No network."""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import UUID

import pytest

from app.prime_loop import STATE_KEY, JuniperTurns, PrimeRuntime
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.curiosity.focus import PENDING_FOCUS_PATH
from orion.introspect.transport import QUEUE_CURIOSITY_FOCUS_REQUEST_CHANNEL, RESULT_KIND
from orion.prime import acts as pa
from orion.prime.wake import PrimeChangeV1
from orion.prime.state import PrimeStateV1
from orion.schemas.introspect import IntrospectResultV1

T0 = datetime(2026, 10, 30, 12, 0, tzinfo=timezone.utc)

BODY = {"ok": True, "age_sec": 30, "strain": {"value": 0.3, "constraint": "lane:agent", "why": "lane:agent at 0.3"},
        "prices": {"heat": {"value": 0.05, "why": "cabinet 24 C"}}}
TEMPORAL = {"day_phase": "afternoon", "active_arc": {"arc_id": "arc1", "subject_label": "heat", "kind": "attention"},
            "arcs_today": [{"arc_id": "arc1", "kind": "attention", "subject_label": "heat", "status": "open"}]}


def curiosity(runs=(), pending=None):
    return {"runs": list(runs), "schedule": {"lines": {"investigate": {"runs_today": 1, "daily_cap": 7}},
                                             "pending_focus": {"available": True, "focus": pending}}}


class Redis:
    def __init__(self):
        self.kv = {}

    async def get(self, key):
        return self.kv.get(key)

    async def set(self, key, value):
        self.kv[key] = value

    async def mset(self, values):
        self.kv.update(values)

    async def delete(self, key):
        self.kv.pop(key, None)

    async def rpush(self, key, value):
        self.kv.setdefault(key, []).append(value)

    async def ltrim(self, key, start, end):
        self.kv[key] = self.kv[key][start:] if end == -1 else self.kv[key][start:end + 1]


class Codec:
    def decode(self, data):
        return SimpleNamespace(ok=True, envelope=BaseEnvelope.model_validate(data))


class Bus:
    def __init__(self, focus_reply=None):
        self.redis = Redis()
        self.codec = Codec()
        self.published = []
        self.rpcs = []
        self.focus_reply = focus_reply or {"ok": True}

    async def publish(self, channel, envelope):
        self.published.append((channel, envelope))

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec):
        self.rpcs.append((channel, envelope))
        if self.focus_reply["ok"]:
            result = IntrospectResultV1(ok=True, operation="queue_curiosity_focus", as_of=T0, total_available=0)
        else:
            result = IntrospectResultV1(ok=False, operation="queue_curiosity_focus", as_of=T0,
                                        error=self.focus_reply["error"])
        reply = BaseEnvelope(kind=RESULT_KIND, correlation_id=envelope.correlation_id, source=ServiceRef(name="orion-hub"),
                             payload=result.model_dump(mode="json"))
        return {"data": reply.model_dump(mode="json")}

    def acts(self):
        return [(e.payload["event_kind"], e.payload["act"]) for c, e in self.published if c == "orion:grammar:event"]


class LLM:
    def __init__(self, answer, on_call=None):
        self.answer = answer
        self.calls = []
        self.on_call = on_call

    def request_json(self, **kw):
        self.calls.append(kw)
        if self.on_call:
            self.on_call()
        return self.answer, None, {}


SETTINGS = SimpleNamespace(
    SERVICE_NAME="orion-mind", SERVICE_VERSION="t", NODE_NAME="test", PRIME_TICK_SEC=15, PRIME_REFRACTORY_SEC=120,
    PRIME_SETTLE_INTERVAL_SEC=300, PRIME_LLM_ROUTE="prime", PRIME_BID_LANE="chat", PRIME_MAX_TOKENS=700,
    PRIME_LLM_TIMEOUT_SEC=60, PRIME_SEAT_WAIT_SEC=600, PRIME_STARVED_LLM_ROUTE="prime_starved",
    PRIME_HOLDBACK_FRACTION=0.0, PRIME_DURABLE_RUNS_URL="http://dr:8121",
    PRIME_HUB_URL="http://hub:8080", WAY_ROUND_SEATS_ENABLED=False,
)


def runtime(*, answer, bus=None, outcome="funded", runs=(), pending=None, holdback=0.0, turns=None, on_call=None,
            now=T0, extra_pages=None, reason="net_positive", net=None, dashboard=None, pending_page=None,
            now_page=None, post_json=None):
    """``dashboard``: an exception the dashboard read raises (else it answers). ``pending_page``: Hub's cheap
    pending-focus answer, or an exception it raises (default: readable, ``pending`` waiting). ``now_page``: what
    GET /temporal-self/now answers, or an exception it raises (default: 404, the now is off). ``rt.urls``: every
    GET, in order."""
    clock = {"now": now}
    pages = {"http://dr:8121/physiology/state": BODY, "http://dr:8121/temporal-self/frame": TEMPORAL,
             "http://dr:8121/pursuits?ended=0": {"live": [], "resting": [], "ended": [], "turns_start_by_themselves": True, "marked": []},
             **(extra_pages or {})}
    urls = []

    def get_json(url):
        urls.append(url)
        if url.startswith("http://dr:8121/temporal-self/now?") and now_page is not None:
            if isinstance(now_page, BaseException):
                raise now_page
            return now_page
        if url.startswith("http://hub:8080/curiosity/api/runs"):
            if dashboard is not None:
                raise dashboard
            return curiosity(runs, pending)
        if url == f"http://hub:8080{PENDING_FOCUS_PATH}":
            page = {"available": True, "focus": pending, "enabled": True} if pending_page is None else pending_page
            if isinstance(page, BaseException):
                raise page
            return page
        if url not in pages:
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        return pages[url]

    bids, released = [], []

    async def bid(want):
        bids.append(want)
        if outcome is None:
            return None
        return SimpleNamespace(outcome=outcome, reason=reason, net=net,
                               binding_constraint="lane:chat" if reason == "capacity_reserved" else None)

    async def release(want_id):
        released.append(want_id)

    rt = PrimeRuntime(settings=SimpleNamespace(**{**vars(SETTINGS), "PRIME_HOLDBACK_FRACTION": holdback}),
                      bus=bus or Bus(), llm=LLM(answer, on_call), get_json=get_json, bid=bid, release=release,
                      clock=lambda: clock["now"], turns=turns or JuniperTurns(),
                      **({"post_json": post_json} if post_json is not None else {}))
    rt.bids, rt.released, rt.clock_box, rt.urls = bids, released, clock, urls
    rt.thought_records = []  # what POST /prime/thought-attention was sent; never the network
    rt._post_record = lambda url, body: rt.thought_records.append((url, dict(body)))
    return rt


MOVE = {"reading": "the cabinet is warming", "concerns": {"add": [{"text": "afternoon heat", "arc_id": "arc1"}]},
        "move": {"kind": "curiosity_focus", "question": "What heats the cabinet after 14:00?", "why": "afternoon heat"}}


def test_a_funded_thought_opens_and_closes_its_act_and_a_treated_question_is_queued():
    rt = runtime(answer=MOVE)
    asyncio.run(rt.tick())
    [want] = rt.bids
    assert want.family == "prime" and want.tier == 1 and want.verb == "infer" and want.lanes == ["chat"]
    # Its own cost ceiling, never the market's one-whole-window default for an unmeasured family.
    assert want.cost.gpu_slot_s_by_lane == {"chat": 60.0}
    assert rt.released == [want.want_id]
    [call] = rt.llm.calls
    assert call["route"] == "prime" and call["thinking"] is False and "first wake" in call["user_prompt"]
    kinds = [(k, a["verb"]) for k, a in rt.bus.acts()]
    # The concern the thought added opens its own act (verb predict) once the thought has closed.
    assert kinds == [("act_opened", "infer"), ("act_opened", "ask"), ("act_closed", "infer"), ("act_opened", "predict")]
    closed = rt.bus.acts()[2][1]
    assert closed["outcome"]["value"] == 1.0 and "move curiosity_focus" in closed["outcome"]["note"]
    [(channel, env)] = rt.bus.rpcs
    assert channel == QUEUE_CURIOSITY_FOCUS_REQUEST_CHANNEL
    assert env.payload["binding"]["invocation_context"] == "prime" and env.payload["args"]["origin"] == "self"
    [nom] = rt.state.open_nominations
    assert nom.arm == "treated" and nom.queued is True
    assert nom.focus_id == pa.prime_focus_id(question=MOVE["move"]["question"], why=MOVE["move"]["why"],
                                             thought_id=nom.thought_id)
    assert [c.text for c in rt.state.concerns] == ["afternoon heat"] and rt.state.pending_changes == []
    # Persisted: a restart resumes the same concerns and the open question.
    saved = PrimeStateV1.model_validate_json(rt.bus.redis.kv[STATE_KEY])
    assert saved.open_nominations[0].focus_id == nom.focus_id


def test_each_thought_keeps_its_own_words_for_the_letter():
    """The daily letter, 2026-12-17: only the newest reading was saved, so every older thought lost Prime's own words."""
    from orion.prime.readings import PRIME_READINGS_KEY, parse_readings

    rt = runtime(answer=MOVE)
    asyncio.run(rt.tick())
    [rec], bad = parse_readings(rt.bus.redis.kv[PRIME_READINGS_KEY])
    thought = next(a for k, a in rt.bus.acts() if k == "act_opened" and a["verb"] == "infer")
    assert bad == 0 and rec.act_id == thought["act_id"] and rec.reading == rt.state.last_reading != ""
    assert [h.text for h in rec.took_up] == ["afternoon heat"] == [h.text for h in rec.still_held] and rec.let_go == []


def test_a_held_promise_reaches_the_kept_words_with_its_own_sentence():
    from orion.prime.readings import PRIME_READINGS_KEY, parse_readings
    from orion.prime.state import PrimeConcernV1

    rt = runtime(answer=MOVE)
    said = 'a promise I made in a chat with Juniper: "I will look at the lamp again"'
    held = PrimeConcernV1(concern_id="bbbbbbbbbbbb2222", text="a promise I made in a chat with Juniper", opened_at=T0,
                          last_evidence_at=T0, promise_text=said)
    rt.state = rt.state.model_copy(update={"concerns": [held]})
    asyncio.run(rt.tick())
    [rec], _ = parse_readings(rt.bus.redis.kv[PRIME_READINGS_KEY])
    assert [(h.text, h.promise) for h in rec.still_held if h.concern_id == held.concern_id] == [(held.text, said)]


def test_a_held_back_question_is_an_act_but_never_sent():
    rt = runtime(answer=MOVE, holdback=1.0)
    asyncio.run(rt.tick())
    assert rt.bus.rpcs == []
    ask = [a for k, a in rt.bus.acts() if a["verb"] == "ask"][0]
    assert ask["test_before"] == "holdback:control"
    assert rt.state.open_nominations[0].arm == "control" and rt.state.open_nominations[0].queued is None


@pytest.mark.parametrize("outcome", ["deferred", None])
def test_no_thought_unless_the_bid_is_funded(outcome):
    rt = runtime(answer=MOVE, outcome=outcome)
    asyncio.run(rt.tick())
    assert rt.llm.calls == [] and rt.bus.acts() == [] and rt.state.pending_changes  # still hungry


def test_a_capacity_deferral_worth_its_price_thinks(caplog):
    # Lane full, net positive: the thought queues at the GPU pool instead of waiting (bind_verdict's rule).
    caplog.set_level(logging.INFO)
    rt = runtime(answer=MOVE, outcome="deferred", reason="capacity_reserved", net=0.67)
    asyncio.run(rt.tick())
    [want] = rt.bids
    assert len(rt.llm.calls) == 1 and rt.bus.acts() and rt.released == [want.want_id]
    assert any(r.getMessage().startswith("prime_bid_queued_at_pool outcome=deferred reason=capacity_reserved "
                                         "binding=lane:chat net=0.67") for r in caplog.records)


@pytest.mark.parametrize("net", [0.0, -0.2, None, float("nan")])
def test_a_capacity_deferral_not_worth_its_price_waits(net):
    rt = runtime(answer=MOVE, outcome="deferred", reason="capacity_reserved", net=net)
    asyncio.run(rt.tick())
    assert rt.llm.calls == [] and rt.bus.acts() == [] and rt.state.pending_changes


def test_no_bid_while_a_juniper_turn_runs():
    turns = JuniperTurns()
    rt = runtime(answer=MOVE, turns=turns)
    with turns.turn():
        asyncio.run(rt.tick())
    assert rt.bids == [] and rt.llm.calls == []


def test_a_thought_overlapping_a_juniper_turn_is_preempted_and_discarded():
    turns = JuniperTurns()

    def juniper_arrives():
        with turns.turn():
            pass

    rt = runtime(answer=MOVE, turns=turns, on_call=juniper_arrives)
    asyncio.run(rt.tick())
    closed = [a for k, a in rt.bus.acts() if k == "act_closed"]
    assert closed[0]["outcome"]["value"] == 0.0 and "preempted" in closed[0]["outcome"]["note"]
    assert closed[0]["outcome"]["note"].startswith("woke: first wake")
    assert rt.bus.rpcs == [] and rt.state.concerns == [] and rt.state.pending_changes  # nothing applied


def test_an_unparseable_answer_is_a_failed_thought_and_the_refractory_holds():
    rt = runtime(answer=None)
    asyncio.run(rt.tick())
    closed = [a for k, a in rt.bus.acts() if k == "act_closed"]
    assert closed[0]["outcome"]["value"] == 0.0 and "failed" in closed[0]["outcome"]["note"]
    rt.clock_box["now"] = T0 + timedelta(seconds=30)
    asyncio.run(rt.tick())
    assert len(rt.bids) == 1  # inside the refractory interval: no second bid


def test_a_pending_focus_refuses_the_move_without_waking_prime_again():
    rt = runtime(answer=MOVE, pending={"question": "from chat", "origin": "self"})
    asyncio.run(rt.tick())
    assert rt.bus.rpcs == [] and rt.state.open_nominations == []
    assert rt.state.pending_changes == [] and "not sent" in rt.state.recent_outcomes[-1]


def test_hub_refusal_is_recorded_and_the_question_closes_zero_on_settle():
    bus = Bus(focus_reply={"ok": False, "error": "a focus is already waiting"})
    rt = runtime(answer=MOVE, bus=bus)
    asyncio.run(rt.tick())
    nom = rt.state.open_nominations[0]
    assert nom.queued is False and "already waiting" in nom.queue_error
    rt.clock_box["now"] = T0 + timedelta(minutes=10)
    asyncio.run(rt.tick())
    closes = [a for k, a in rt.bus.acts() if k == "act_closed" and a["verb"] == "ask"]
    assert closes[0]["act_id"] == nom.act_id and closes[0]["outcome"]["value"] == 0.0
    assert any("not queued" in o for o in rt.state.recent_outcomes)
    # The refusal is news, so the same tick thought again (and here asked again, into a new act).
    assert len(rt.llm.calls) == 2 and "not queued" in rt.llm.calls[1]["user_prompt"]
    assert [n.act_id for n in rt.state.open_nominations] != [nom.act_id]


def test_a_treated_question_settles_when_its_run_ends_and_prime_hears_about_it():
    rt = runtime(answer=MOVE)
    asyncio.run(rt.tick())
    nom = rt.state.open_nominations[0]
    run = {"run_id": "r1", "line": "investigate", "started_at_iso": (T0 + timedelta(hours=1)).isoformat(),
           "outcome_kind": "finished", "focus": {"focus_id": nom.focus_id, "disposition": "explored"}}
    rt2 = runtime(answer={"reading": "ok"}, bus=rt.bus, runs=[run], now=T0 + timedelta(hours=3))
    asyncio.run(rt2.load())
    asyncio.run(rt2.tick())
    ask_close = [a for k, a in rt2.bus.acts() if k == "act_closed" and a["verb"] == "ask"][0]
    assert ask_close["act_id"] == nom.act_id and ask_close["outcome"]["value"] == 1.0
    assert "disposition=explored" in ask_close["outcome"]["note"]
    assert rt2.state.open_nominations == []
    assert any("explored" in o for o in rt2.state.recent_outcomes)
    # News of its own question is a change: the same tick bid for a thought about it.
    assert rt2.bids and "explored" in rt2.llm.calls[0]["user_prompt"]


def test_a_control_outcome_is_never_described_to_prime_as_curiositys_answer():
    rt = runtime(answer=MOVE, holdback=1.0)
    asyncio.run(rt.tick())
    run = {"run_id": "r1", "line": "investigate", "started_at_iso": (T0 + timedelta(hours=1)).isoformat(),
           "outcome_kind": "finished"}
    rt2 = runtime(answer={"reading": "ok"}, bus=rt.bus, runs=[run], now=T0 + timedelta(hours=3))
    asyncio.run(rt2.load())
    asyncio.run(rt2.tick())
    assert any("held back as a control" in o for o in rt2.state.recent_outcomes)
    note = [a for k, a in rt2.bus.acts() if k == "act_closed" and a["verb"] == "ask"][0]["outcome"]["note"]
    assert note.startswith("control run r1")


def test_mind_run_marks_only_juniper_turns():
    """main.mind_run wraps run_mind in JUNIPER_TURNS only for a positively marked Juniper turn."""
    import app.main as main

    seen = []
    orig = main.run_mind
    reply = SimpleNamespace(timing_ms_by_phase={})

    async def _listening() -> bool:
        return False

    still_there = SimpleNamespace(is_disconnected=_listening)
    main.run_mind = lambda body, **kw: seen.append(main.JUNIPER_TURNS.active()) or reply
    try:
        for origin, expected in (("juniper", True), ("orion", False), (None, False)):
            body = SimpleNamespace(trigger="user_turn", utterance_origin=origin, correlation_id="c")
            assert asyncio.run(main.mind_run(body, still_there)) is reply
            assert seen[-1] is expected
    finally:
        main.run_mind = orig


def test_lifespan_starts_prime_on_its_own_bus_without_blocking_and_stops_it(monkeypatch):
    """A bus that cannot connect at boot delays Prime (retry in the task); it never blocks the
    lifespan or run_mind. Off: no bus, no task."""
    import app.main as main
    from fastapi import FastAPI

    made = []

    class FailingBus:
        def __init__(self, **kw):
            made.append(self)
            self.closed = False

        async def connect(self):
            raise ConnectionError("bus down")

        async def close(self):
            self.closed = True

    monkeypatch.setattr(main, "OrionBusAsync", FailingBus)
    monkeypatch.setattr(main, "build_heartbeat_chassis", lambda: SimpleNamespace(
        start_background=_anoop, stop=_anoop))
    monkeypatch.setattr(main.settings, "RPC_HEALTH_PUBLISH_ENABLED", False)
    monkeypatch.setattr(main.settings, "PRIME_CONSENT_ENABLED", False)  # its own lifespan test: test_prime_consent_responder.py
    monkeypatch.setattr(main.settings, "ORION_BUS_ENABLED", True)
    monkeypatch.setattr(main.settings, "PRIME_ENABLED", True)
    # The curiosity replica has its own bus and its own lifespan test (tests/test_replica_loop.py).
    monkeypatch.setattr(main.settings, "CURIOSITY_REPLICA_ENABLED", False)

    async def go():
        async with main.lifespan(FastAPI()):
            assert main.prime_runtime is not None
            await asyncio.sleep(0)
        assert main.prime_runtime is None and made[0].closed

    asyncio.run(go())
    monkeypatch.setattr(main.settings, "PRIME_ENABLED", False)
    made.clear()

    async def off():
        async with main.lifespan(FastAPI()):
            assert main.prime_runtime is None and made == []

    asyncio.run(off())


async def _anoop(*a, **k):
    return None


def test_a_focus_replaced_in_hub_settles_after_two_reads_and_frees_prime():
    rt = runtime(answer=MOVE)
    asyncio.run(rt.tick())
    nom = rt.state.open_nominations[0]
    # A chat focus replaced Prime's: the slot holds another id and no run took Prime's.
    rt2 = runtime(answer={"reading": "ok"}, bus=rt.bus, pending={"focus_id": "chat-focus", "question": "from chat"},
                  now=T0 + timedelta(minutes=10))
    asyncio.run(rt2.load())
    asyncio.run(rt2.tick())
    assert rt2.state.open_nominations[0].gone_reads == 1
    rt2.clock_box["now"] = T0 + timedelta(minutes=16)
    asyncio.run(rt2.tick())
    closes = [a for k, a in rt2.bus.acts() if k == "act_closed" and a["verb"] == "ask"]
    assert closes[0]["act_id"] == nom.act_id and closes[0]["outcome"]["value"] == 0.0
    assert "left Hub's slot" in closes[0]["outcome"]["note"] and rt2.state.open_nominations == []


def test_a_crashing_thought_closes_its_act_and_still_waits_out_the_refractory(monkeypatch):
    rt = runtime(answer=MOVE)
    rt.llm.request_json = lambda **kw: (_ for _ in ()).throw(AssertionError("unreachable"))
    # The loop module's own globals (conftest re-imports `app`, so sys.modules may hold another copy).
    monkeypatch.setitem(PrimeRuntime._ask.__globals__, "build_frame",
                        lambda *a, **k: (_ for _ in ()).throw(ValueError("bad payload")))
    asyncio.run(rt.tick())
    rt.clock_box["now"] = T0 + timedelta(seconds=30)
    asyncio.run(rt.tick())
    closed = [a for k, a in rt.bus.acts() if k == "act_closed"]
    assert len(closed) == 1 and closed[0]["outcome"]["value"] == 0.0 and "bad payload" in closed[0]["outcome"]["note"]
    assert closed[0]["outcome"]["note"].startswith("woke: first wake")
    assert len(rt.bids) == 1   # no hot loop: the second tick is inside the refractory interval


def test_the_market_prices_prime_at_its_ceiling_not_a_whole_window():
    """The live failure (10-30): no history -> one 3600 s window charged -> deferred forever."""
    from orion.physiology.appetite import estimate_cost
    from orion.physiology.families import load_families

    from pathlib import Path

    rt = runtime(answer=MOVE)
    repo = Path(__file__).resolve().parents[3]
    families, err = load_families(repo / "config/physiology/families.yaml")
    assert err is None
    cfg = families.families["prime"]
    cost = estimate_cost(rt._cost_ceiling().model_dump(), cfg, SimpleNamespace(cost_q={}, lane_slot_s_q={},
                                                                                total_slot_s_q=None, wh_q=None))
    assert cost.one_of_slot_s == 60.0 and "gpu_slot_s_by_lane" not in cost.unpriced


# --- concerns as graded acts (Prime step 1) --------------------------------------------------------

LIVE_STATE = (
    '{"schema_version":"prime.state.v1","concerns":[{"concern_id":"777925ef197d44b1","text":"agent lane congestion",'
    '"arc_id":null,"opened_at":"2026-10-30T11:04:46Z","last_evidence_at":"2026-10-30T11:39:35Z"}],'
    '"open_nominations":[],"pending_changes":[],"recent_outcomes":[],"last_thought_at":"2026-10-30T11:00:00Z",'
    '"last_reading":"","thoughts_total":21,"seen_active_arc_id":"arc1","seen_binding":[]}'
)


def _concern_acts(bus):
    return [(k, a) for k, a in bus.acts() if a["verb"] == "predict"]


def test_a_concern_held_before_concern_acts_is_adopted_once_on_the_first_tick():
    bus = Bus()
    bus.redis.kv[STATE_KEY] = LIVE_STATE
    rt = runtime(answer={"reading": "ok"}, bus=bus)
    asyncio.run(rt.load())
    asyncio.run(rt.tick())
    [(kind, act)] = _concern_acts(bus)
    assert kind == "act_opened" and act["act_id"] == pa.concern_act("777925ef197d44b1").act_id
    assert act["actor"] == "prime" and act["goal_ref"] is None and act["object_ref"] == "prime_concern:777925ef197d44b1"
    assert rt.state.concerns[0].act_opened_at == T0
    rt.clock_box["now"] = T0 + timedelta(seconds=15)
    asyncio.run(rt.tick())
    assert len(_concern_acts(bus)) == 1  # never re-opened


def test_dropping_a_concern_closes_its_act_once_even_across_a_restart():
    bus = Bus()
    bus.redis.kv[STATE_KEY] = LIVE_STATE
    rt = runtime(answer={"reading": "ok", "concerns": {"drop": [{"concern_id": "777925ef197d44b1", "why": "moved on"}]}},
                 bus=bus)
    asyncio.run(rt.load())
    rt.state = rt.state.model_copy(update={"pending_changes": [PrimeChangeV1(text="attention moved")]})
    asyncio.run(rt.tick())
    closes = [a for k, a in _concern_acts(bus) if k == "act_closed"]
    assert len(closes) == 1 and closes[0]["outcome"]["value"] == 0.0 and "dropped unresolved" in closes[0]["outcome"]["note"]
    [rec] = PrimeStateV1.model_validate_json(bus.redis.kv[STATE_KEY]).concern_record
    assert rec.published and rec.end == "dropped"
    # A restart reloads the saved state: nothing is re-sent.
    rt2 = runtime(answer={"reading": "ok"}, bus=bus, now=T0 + timedelta(minutes=1))
    asyncio.run(rt2.load())
    asyncio.run(rt2.tick())
    assert len([a for k, a in _concern_acts(bus) if k == "act_closed"]) == 1


def test_a_failed_close_publish_stays_in_the_outbox_and_is_retried_with_the_same_act_id():
    bus = Bus()
    bus.redis.kv[STATE_KEY] = LIVE_STATE
    rt = runtime(answer={"reading": "ok", "concerns": {"drop": [{"concern_id": "777925ef197d44b1", "why": "x"}]}},
                 bus=bus)
    asyncio.run(rt.load())
    rt.state = rt.state.model_copy(update={"pending_changes": [PrimeChangeV1(text="attention moved")]})
    real = bus.publish

    async def flaky(channel, envelope):
        if envelope.payload.get("event_kind") == "act_closed" and envelope.payload["act"]["verb"] == "predict":
            raise ConnectionError("bus blip")
        await real(channel, envelope)

    bus.publish = flaky
    asyncio.run(rt.tick())
    assert not rt.state.concern_record[0].published
    bus.publish = real
    rt.clock_box["now"] = T0 + timedelta(seconds=15)
    asyncio.run(rt.tick())
    [close] = [a for k, a in _concern_acts(bus) if k == "act_closed"]
    assert close["act_id"] == pa.concern_act("777925ef197d44b1").act_id and rt.state.concern_record[0].published


def test_a_treated_question_that_produced_settles_its_concern_at_one():
    move = {**MOVE, "concerns": {"add": [{"text": "afternoon heat"}]},
            "move": {**MOVE["move"], "concern_id": "new"}}
    rt = runtime(answer=move)
    asyncio.run(rt.tick())
    nom = rt.state.open_nominations[0]
    concern_id = rt.state.concerns[0].concern_id
    assert nom.concern_id == concern_id
    run = {"run_id": "r1", "line": "investigate", "started_at_iso": (T0 + timedelta(hours=1)).isoformat(),
           "outcome_kind": "finished", "focus": {"focus_id": nom.focus_id, "disposition": "explored"}}
    rt2 = runtime(answer={"reading": "ok", "concerns": {"keep": [concern_id]}}, bus=rt.bus, runs=[run],
                  now=T0 + timedelta(hours=3))
    asyncio.run(rt2.load())
    asyncio.run(rt2.tick())
    [close] = [a for k, a in _concern_acts(rt.bus) if k == "act_closed"]
    assert close["act_id"] == pa.concern_act(concern_id).act_id and close["outcome"]["value"] == 1.0
    assert nom.act_id in close["outcome"]["note"]
    assert rt2.state.concerns[0].graded == "settled"  # still held: Prime decides whether to keep it
    assert any("concern settled" in o for o in rt2.state.recent_outcomes)
    assert "1 settled" in rt2.llm.calls[0]["user_prompt"]


# --- references on the move ------------------------------------------------------------------------

ARC = "8d87adeca2ce06a5"
ARC_PAGE = {f"http://dr:8121/temporal-self/arcs/{ARC}": {"arc_id": ARC, "kind": "concern", "status": "open",
                                                         "day_id": "2026-10-30"}}


def _ref_move(refs, question=f"What drives arc {ARC}?"):
    return {**MOVE, "move": {**MOVE["move"], "question": question, "refs": refs}}


def test_a_resolvable_ref_travels_to_hub_on_the_request():
    rt = runtime(answer=_ref_move([{"kind": "arc", "id": ARC}]), extra_pages=ARC_PAGE)
    asyncio.run(rt.tick())
    [(_, env)] = rt.bus.rpcs
    assert env.payload["args"]["refs"] == [{"kind": "arc", "id": ARC}]


def test_an_unresolvable_ref_is_dropped_and_the_question_still_goes_without_its_id():
    """2026-12-23: a curiosity run is never sent an id it cannot open, and Prime does not lose the question for it."""
    dead = "act_" + "a1b2c3d4" * 3
    rt = runtime(answer=_ref_move([{"kind": "arc", "id": ARC}, {"kind": "act", "id": dead}]), extra_pages=ARC_PAGE)
    asyncio.run(rt.tick())
    [(_, env)] = rt.bus.rpcs
    assert env.payload["args"]["refs"] == [{"kind": "arc", "id": ARC}] and dead not in str(env.payload)
    rt = runtime(answer=_ref_move([{"kind": "arc", "id": ARC}], question=f"What drives the heat ({ARC}) at noon?"))
    asyncio.run(rt.tick())  # durable-runs answers 404
    [(_, env)] = rt.bus.rpcs
    assert env.payload["args"]["question"] == "What drives the heat at noon?" and "refs" not in env.payload["args"]
    assert f"arc {ARC}: not found" in _infer_note(rt) and rt.state.pending_changes == []


def test_a_question_that_was_only_an_id_nothing_opens_is_refused_and_told_without_waking_prime():
    rt = runtime(answer=_ref_move([{"kind": "arc", "id": ARC}], question=f"arc {ARC}?"))
    asyncio.run(rt.tick())
    assert rt.bus.rpcs == [] and rt.state.open_nominations == []
    assert not [a for k, a in rt.bus.acts() if a["verb"] == "ask"]
    assert "no words left" in rt.state.recent_outcomes[-1] and rt.state.pending_changes == []


def test_a_question_with_no_refs_sends_no_refs_key_so_an_older_hub_accepts_it():
    rt = runtime(answer=MOVE)
    asyncio.run(rt.tick())
    [(_, env)] = rt.bus.rpcs
    assert "refs" not in env.payload["args"]


# --- the pending-focus read (#3366): the move check never waits on the dashboard --------------------

def _infer_note(rt):
    [close] = [a for k, a in rt.bus.acts() if k == "act_closed" and a["verb"] == "infer"]
    return close["outcome"]["note"]


def test_a_slow_dashboard_no_longer_refuses_the_move_when_the_cheap_read_answers():
    # 11-14 live: the dashboard timed out every thought, so the move was refused. The cheap read decides now.
    rt = runtime(answer=MOVE, dashboard=TimeoutError("timed out"))
    asyncio.run(rt.tick())
    [(channel, _env)] = rt.bus.rpcs
    assert channel == QUEUE_CURIOSITY_FOCUS_REQUEST_CHANNEL and len(rt.state.open_nominations) == 1
    assert "move curiosity_focus" in _infer_note(rt)
    # The frame does not read the dashboard at all any more (integration patch 3): no gap line for it.
    assert "(unavailable: TimeoutError: timed out)" not in rt.llm.calls[0]["user_prompt"]
    assert "no focus is waiting for the next run" in rt.llm.calls[0]["user_prompt"]


def test_a_focus_waiting_per_the_cheap_read_refuses_and_shows_even_with_the_dashboard_down():
    rt = runtime(answer=MOVE, dashboard=TimeoutError("timed out"),
                 pending={"origin": "juniper", "question": "what heats the closet at night?"})
    asyncio.run(rt.tick())
    assert rt.bus.rpcs == [] and rt.state.open_nominations == []
    assert "curiosity already has a focus waiting for its next run" in _infer_note(rt)
    assert "a focus is already waiting for the next run (juniper): 'what heats the closet at night?'" in (
        rt.llm.calls[0]["user_prompt"])


@pytest.mark.parametrize("page, said", [
    (TimeoutError("timed out"), "timed out reading whether curiosity already has a focus waiting (no answer from Hub in 4 s)"),
    (urllib.error.URLError(TimeoutError("timed out")), "timed out reading whether curiosity"),
    (urllib.error.HTTPError("u", 404, "not found", {}, None),
     "could not read whether curiosity already has a focus waiting (HTTPError"),
    ({"available": False, "focus": None, "enabled": True},
     "could not read whether curiosity already has a focus waiting (Hub could not read the focus table)"),
    ({"available": True, "focus": "a string"}, "(not a pending-focus payload)"),
    ({"focus": None}, "(not a pending-focus payload)"),
    (["not", "a", "dict"], "(not a pending-focus payload)"),
])
def test_an_unreadable_pending_focus_still_refuses_never_fails_open(page, said):
    rt = runtime(answer=MOVE, pending_page=page)  # the dashboard answers "nothing waiting": not trusted for this
    asyncio.run(rt.tick())
    assert rt.bus.rpcs == [] and rt.state.open_nominations == []
    assert not [a for k, a in rt.bus.acts() if a["verb"] == "ask"]
    note = _infer_note(rt)
    assert "move refused" in note and said in note
    assert len([u for u in rt.urls if u.endswith(PENDING_FOCUS_PATH)]) == 2   # asked twice, never more
    assert "You cannot send a question now" in rt.llm.calls[0]["user_prompt"]
    assert "(whether a focus is waiting for the next run is unknown:" in rt.llm.calls[0]["user_prompt"]


@pytest.mark.parametrize("bad", [TimeoutError("timed out"), {"available": False, "focus": None, "enabled": True}])
def test_one_failed_pending_focus_read_is_asked_again_before_the_thought(bad):
    rt = runtime(answer=MOVE)
    plain, answers = rt.get_json, [bad]

    def get_json(url):
        if url.endswith(PENDING_FOCUS_PATH) and answers:
            page = answers.pop()
            if isinstance(page, BaseException):
                raise page
            return page
        return plain(url)

    rt.get_json = get_json
    asyncio.run(rt.tick())
    assert len(rt.bus.rpcs) == 1 and "no focus is waiting for the next run" in rt.llm.calls[0]["user_prompt"]
    assert "is unknown" not in rt.llm.calls[0]["user_prompt"]


def test_the_dashboard_read_has_its_own_longer_timeout():
    # conftest re-binds ``app`` per test: take the module's own default reader from the class.
    default_get = PrimeRuntime.__init__.__kwdefaults__["get_json"]
    rt = PrimeRuntime(settings=SETTINGS, bus=Bus(), llm=LLM(MOVE))
    assert rt.get_json is default_get and rt.get_json_long.func is default_get
    assert rt.get_json_long.keywords == {"timeout": 30.0}
    tuned = PrimeRuntime(settings=SimpleNamespace(**{**vars(SETTINGS), "PRIME_CURIOSITY_DASHBOARD_TIMEOUT_SEC": 12.5}),
                         bus=Bus(), llm=LLM(MOVE))
    assert tuned.get_json_long.keywords == {"timeout": 12.5}
    assert default_get.__defaults__ == (4.0,)  # the move check keeps the short timeout


def test_the_chore_board_read_has_its_own_longer_timeout():
    default_get = PrimeRuntime.__init__.__kwdefaults__["get_json"]
    rt = PrimeRuntime(settings=SETTINGS, bus=Bus(), llm=LLM(MOVE))
    assert rt.get_json_chore.func is default_get
    assert rt.get_json_chore.keywords == {"timeout": 8.0}
    injected = runtime(answer=MOVE)
    assert injected.get_json_chore is injected.get_json


def test_chore_offer_still_seats_when_durable_runs_now_read_fails(monkeypatch, caplog):
    """Orion review on PR #5603 Q3: durable-runs being unreachable makes read_chore_now return
    None, and a missed now read must never gate seating the daily chore offer."""
    import sys

    monkeypatch.setitem(sys.modules, "requests", None)
    board = {
        "cards": [{"number": 5539, "title": "Fix flaky gate", "column": "open"}],
        "prime_order": [5539],
        "my_order": [5539],
        "orion_overrode": [],
        "taken_today": False,
        "offered_today": False,
        "refused_today": False,
    }
    posted: list[tuple[str, dict]] = []

    def post_json(url: str, body: dict):
        posted.append((url, dict(body)))
        return {"stored": True}

    rt = runtime(
        answer=MOVE,
        extra_pages={"http://hub:8080/api/chores": board},
        post_json=post_json,
    )
    rt.s = SimpleNamespace(**{**vars(rt.s), "PRIME_DURABLE_RUNS_URL": "http://127.0.0.1:1"})
    with caplog.at_level("INFO"):
        asyncio.run(rt._chore_offer(T0))
    assert not any("prime_chore_offer_failed" in r.getMessage() for r in caplog.records)
    assert any("chore_now_unavailable issue=5539" in r.getMessage() for r in caplog.records)
    assert any(c.event_ref == "chore:5539" for c in rt.state.concerns)
    assert any("prime_chore_offered issue=5539" in r.getMessage() and r.getMessage().endswith("seated=True")
               for r in caplog.records)
    assert any(
        url == "http://hub:8080/api/chores/lived" and body.get("verb") == "offered" and body.get("issue") == 5539
        and body.get("concern_id") == rt.state.concerns[-1].concern_id and body.get("seated") is True
        for url, body in posted
    )


def test_a_chore_offered_with_every_slot_full_waits_and_the_log_says_it_is_not_seated(caplog):
    """Orion review on PR #5603 round 2 Q1: the offered log and row alone do not prove Prime holds the chore."""
    from orion.prime.state import MAX_CONCERNS, PrimeConcernV1

    board = {"cards": [{"number": 5539, "title": "Fix flaky gate", "column": "open"}], "prime_order": [5539]}
    posted: list[dict] = []

    def post_json(url: str, body: dict):
        posted.append(dict(body))
        return {"stored": True}

    rt = runtime(answer=MOVE, extra_pages={"http://hub:8080/api/chores": board}, post_json=post_json)
    held = [PrimeConcernV1(concern_id=f"{i:016x}", text=f"concern {i}", opened_at=T0, last_evidence_at=T0)
            for i in range(MAX_CONCERNS)]
    rt.state = rt.state.model_copy(update={"concerns": held})
    with caplog.at_level("INFO"):
        asyncio.run(rt._chore_offer(T0))
    assert [c.concern_id for c in rt.state.concerns] == [c.concern_id for c in held]
    assert [w.event_ref for w in rt.state.waiting] == ["chore:5539"]
    offered = [r.getMessage() for r in caplog.records if "prime_chore_offered" in r.getMessage()]
    assert offered == [f"prime_chore_offered issue=5539 concern={rt.state.waiting[0].concern_id} seated=False"]
    assert [b["verb"] for b in posted] == ["offered"]
    assert (posted[0]["concern_id"], posted[0]["seated"]) == (rt.state.waiting[0].concern_id, False)
    # A slot frees: the contest seats the same concern, and its log names it.
    rt.state = rt.state.model_copy(update={"concerns": held[1:]})
    with caplog.at_level("INFO"):
        rep = rt._run_contest(T0)
    chore = next(c for c in rt.state.concerns if c.event_ref == "chore:5539")
    assert rep.seated == [chore.concern_id]
    assert any(f"prime_concern_contest seated={chore.concern_id}" in r.getMessage() for r in caplog.records)
    # The seat opens an act on that id, so Postgres shows the later seat without the log.
    asyncio.run(rt._flush_concern_acts())
    opened = [a["object_ref"] for k, a in rt.bus.acts() if k == "act_opened" and a["verb"] == "predict"]
    assert f"prime_concern:{posted[0]['concern_id']}" in opened
    # An offer Hub did not store is sent again with what is true then. A refusal carries neither field.
    asyncio.run(rt._post_chore_lived("offered", 5539, "2026-12-21"))
    assert (posted[-1]["concern_id"], posted[-1]["seated"]) == (chore.concern_id, True)
    # Once the concern has left state, placed_concern is None and a retried offer omits both fields.
    rt.state = rt.state.model_copy(update={"concerns": held[1:], "waiting": []})
    asyncio.run(rt._post_chore_lived("offered", 5539, "2026-12-21"))
    assert set(posted[-1]) == {"verb", "issue", "day"}
    asyncio.run(rt._post_chore_lived("refused", 5539, "2026-12-21"))
    assert set(posted[-1]) == {"verb", "issue", "day"}


def _run_chore_hours(hours: int, *, stores=lambda hour: True, on_hour=lambda rt, h: None, unread_at=None,
                     keeps_id=lambda hour: True):
    """Prime's real offer step and contest, hourly from 06:00 Denver, against a stand-in for Hub's store.
    Denver midnight is hour 18. Every slot is held by a concern whose evidence stays fresh.
    Returns the runtime, the offers Hub stored (hour, day, concern_id), and each hour's chore concern id."""
    from orion.chores import turn as chore_turn
    from orion.prime.state import MAX_CONCERNS, PrimeConcernV1

    start = datetime(2026, 12, 21, 13, 0, tzinfo=timezone.utc)
    board = {"cards": [{"number": 5539, "title": "Fix flaky gate", "column": "open"}], "prime_order": [5539],
             "offered_day": None, "offered_issue": None, "offered_concern_id": None}
    clock = {"hour": 0}
    stored: list[tuple[int, str, str]] = []

    def post_json(url: str, body: dict):
        assert url == "http://hub:8080/api/chores/lived"
        assert body["day"] == chore_turn.denver_day(start + timedelta(hours=clock["hour"]))  # Hub answers 422 otherwise
        if not stores(clock["hour"]):
            return {"stored": False}
        board["offered_day"], board["offered_issue"] = body["day"], body["issue"]
        board["offered_concern_id"] = body.get("concern_id") if keeps_id(clock["hour"]) else None
        stored.append((clock["hour"], body["day"], body.get("concern_id")))
        return {"stored": True}

    rt = runtime(answer=MOVE, extra_pages={"http://hub:8080/api/chores": board}, post_json=post_json)
    rt.state = rt.state.model_copy(update={"concerns": [
        PrimeConcernV1(concern_id=f"{i:016x}", text=f"concern {i}", opened_at=start, last_evidence_at=start)
        for i in range(MAX_CONCERNS)]})
    seen: list = []
    for hour in range(hours):
        clock["hour"], now = hour, start + timedelta(hours=hour)
        rt.state = rt.state.model_copy(update={"concerns": [
            c if c.event_ref else c.model_copy(update={"last_evidence_at": now}) for c in rt.state.concerns]})
        on_hour(rt, hour)
        kept = dict(board)
        if hour == unread_at:  # what Hub answers when its Redis read fails: an empty day and an error
            board.update(offered_day=None, offered_issue=None, offered_concern_id=None, order_error="The saved order could not be read.")
        asyncio.run(rt._chore_offer(now))
        if hour == unread_at and not any(h == hour for h, _d, _c in stored):
            board.clear()
            board.update(kept)
        rt._run_contest(now)
        chores = [c.concern_id for c in [*rt.state.concerns, *rt.state.waiting] if c.event_ref == "chore:5539"]
        seen.append(chores[0] if chores else None)
    return rt, stored, seen


def test_a_chore_that_waits_past_denver_midnight_uses_one_day_of_offers():
    """Issue #5624: the second day's offer was spent on a chore that was only waiting, so two days passed with one."""
    _rt, stored, seen = _run_chore_hours(30)
    first = seen[0]
    left = seen.index(next(s for s in seen if s != first))
    assert left > 18  # it really did wait across midnight
    assert [(day, cid) for _h, day, cid in stored if cid == first] == [("2026-12-21", first)]
    # The day it leaves still has its offer.
    assert [day for _h, day, _c in stored] == ["2026-12-21", "2026-12-22"]
    assert stored[1][0] <= left + 1 and stored[1][2] != first


def test_a_chore_seated_after_midnight_is_still_yesterdays_offer():
    """Issue #5624: a seat restarts opened_at, so the offer's day must not be read from it."""
    def on_hour(rt, hour):
        if hour == 20:  # a slot frees
            rt.state = rt.state.model_copy(update={"concerns": rt.state.concerns[1:]})
        if hour == 22:  # a new promise pushes the chore out, as happened live on 2026-12-22
            rt.state = rt.state.model_copy(update={
                "concerns": [c for c in rt.state.concerns if c.event_ref != "chore:5539"]})

    rt, stored, seen = _run_chore_hours(23, on_hour=on_hour)
    assert seen[21] == seen[0]
    assert [(h, day) for h, day, _c in stored] == [(0, "2026-12-21"), (22, "2026-12-22")]


def test_one_unread_board_after_midnight_does_not_repeat_a_stored_chore_offer(caplog):
    """Review of the issue #5624 fix: an unread board has no offered day, which is not the same as an unstored offer."""
    with caplog.at_level("INFO"):
        _rt, stored, seen = _run_chore_hours(22, unread_at=19)
    assert stored == [(0, "2026-12-21", seen[0])]
    assert len([r for r in caplog.records if r.getMessage().startswith("prime_chore_order_unread")]) == 1


def test_a_chore_offer_hub_never_stored_is_still_retried_after_midnight_and_only_once():
    """Hub stores nothing until 02:00 Denver. The retry lands once, under the new day, and is not sent again."""
    _rt, stored, seen = _run_chore_hours(24, stores=lambda hour: hour >= 20)
    assert seen[23] == seen[0]
    assert stored == [(20, "2026-12-22", seen[0])]


def test_a_chore_offered_before_the_id_was_kept_repeats_once_and_then_not_again():
    """Orion's review of PR #5775: Hub stored the day without the id, as for a chore held when this deploys.
    The first midnight costs one day. That retry stores the id, so the second midnight costs none."""
    def renew(rt, hour):  # a concern lives 24 h after its last evidence; only a renewed one meets two midnights
        now = datetime(2026, 12, 21, 13, 0, tzinfo=timezone.utc) + timedelta(hours=hour)
        rt.state = rt.state.model_copy(update={group: [
            c.model_copy(update={"last_evidence_at": now}) if c.event_ref else c for c in getattr(rt.state, group)]
            for group in ("concerns", "waiting")})

    _rt, stored, seen = _run_chore_hours(46, on_hour=renew, keeps_id=lambda hour: hour >= 18)
    assert set(seen) == {seen[0]}  # one chore, held or waiting across both midnights (hours 18 and 42)
    assert stored == [(0, "2026-12-21", seen[0]), (18, "2026-12-22", seen[0])]


def test_prime_is_not_offered_a_second_chore_while_one_is_held_or_waiting():
    """Orion's review of PR #5775: the offer step is the only maker of a chore concern, and it stops at an open one."""
    from orion.prime.state import PrimeConcernV1

    now = datetime(2026, 12, 21, 13, 0, tzinfo=timezone.utc)
    held = PrimeConcernV1(concern_id="a" * 16, text="held chore", event_ref="chore:1", opened_at=now, last_evidence_at=now)
    board = {"cards": [{"number": 2, "title": "Next", "column": "open"}], "prime_order": [2],
             "offered_day": "2026-12-20", "offered_issue": 1, "offered_concern_id": held.concern_id}
    for group in ("concerns", "waiting"):
        rt = runtime(answer=MOVE, extra_pages={"http://hub:8080/api/chores": board},
                     post_json=lambda url, body: pytest.fail(f"posted {body}"))
        rt.state = rt.state.model_copy(update={"concerns": [], "waiting": [], group: [held]})
        asyncio.run(rt._chore_offer(now))
        assert [c.concern_id for c in [*rt.state.concerns, *rt.state.waiting]] == [held.concern_id]
    # The same board with no chore open does offer, so the two checks above are not vacuous.
    sent = []
    rt = runtime(answer=MOVE, extra_pages={"http://hub:8080/api/chores": board},
                 post_json=lambda url, body: sent.append(body) or {"stored": True})
    rt.state = rt.state.model_copy(update={"concerns": [], "waiting": []})
    asyncio.run(rt._chore_offer(now))
    assert [body["issue"] for body in sent] == [2]


# --- reliability (2026-11-03): seat wait, no-model tries, the starved route ----------------------

NO_SEAT = (None, "empty_llm_response", {"gateway_error": {"error": "gpu_pool_unavailable", "reason": "deadline",
                                                          "retry_after_sec": None}})
UPSTREAM_5XX = (None, "empty_llm_response", {"gateway_error": {"error": "upstream_http_5xx", "reason": None,
                                                               "retry_after_sec": None}})


class SeqLLM:
    """Answers each call with the next (parsed, err, meta) in ``results``."""

    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def request_json(self, **kw):
        self.calls.append(kw)
        return self.results.pop(0)


def seq_runtime(results, **kw):
    rt = runtime(answer=MOVE, **kw)
    rt.llm = SeqLLM(results)
    return rt


def _grammar(rt):
    return [e.payload for c, e in rt.bus.published if c == "orion:grammar:event"]


def test_prime_waits_for_a_seat_on_top_of_its_generation_budget_and_bids_only_the_generation():
    rt = seq_runtime([(MOVE, None, {})])
    asyncio.run(rt.tick())
    [call] = rt.llm.calls
    assert call["route"] == "prime" and call["timeout_sec"] == 60 and call["pool_wait_sec"] == 600
    assert rt.bids[0].cost.gpu_slot_s_by_lane == {"chat": 60.0}   # the wait is not a cost
    [opened] = [e for e in _grammar(rt) if e["event_kind"] == "act_opened" and e["act"]["verb"] == "infer"]
    # The act spans the whole try: its horizon covers the seat wait + generation (+ margin).
    assert opened["act"]["expect"]["horizon_sec"] == 600 + 60 + pa.THOUGHT_MARGIN_SEC


def test_a_try_that_got_no_seat_is_not_a_thought_and_the_next_tick_retries_on_the_starved_route():
    rt = seq_runtime([NO_SEAT, (MOVE, None, {})])
    asyncio.run(rt.tick())
    assert rt.bus.acts() == []                                     # no thought act, opened or closed
    assert rt.state.last_thought_at is None and rt.state.pending_changes   # refractory not started
    assert rt.state.no_model_streak == 1 and rt.state.last_try_kind == "no_seat"
    assert rt.released == [rt.bids[0].want_id]                     # the bid's reservation is let go
    assert "never reached the model (no_seat: deadline)" in rt.state.recent_outcomes[-1]
    rt.clock_box["now"] = T0 + timedelta(seconds=15)
    asyncio.run(rt.tick())                                         # the retry: next tick, re-bid
    assert len(rt.bids) == 2
    assert [c["route"] for c in rt.llm.calls] == ["prime", "prime_starved"]
    kinds = [(k, a["verb"]) for k, a in rt.bus.acts() if a["verb"] == "infer"]
    assert kinds == [("act_opened", "infer"), ("act_closed", "infer")]
    assert rt.state.no_model_streak == 0 and rt.state.last_try_kind == "model"
    # The thought saw that its previous try was starved.
    assert "never reached the model" in rt.llm.calls[1]["user_prompt"]


def test_an_upstream_5xx_is_retried_once_at_once():
    rt = seq_runtime([UPSTREAM_5XX, (MOVE, None, {})])
    asyncio.run(rt.tick())
    assert [c["route"] for c in rt.llm.calls] == ["prime", "prime"] and len(rt.bids) == 1
    closed = [a for k, a in rt.bus.acts() if k == "act_closed" and a["verb"] == "infer"]
    assert closed[0]["outcome"]["value"] == 1.0


def test_two_upstream_5xx_in_a_row_are_not_a_thought_and_do_not_escalate():
    rt = seq_runtime([UPSTREAM_5XX, UPSTREAM_5XX])
    asyncio.run(rt.tick())
    assert len(rt.llm.calls) == 2 and rt.bus.acts() == []
    assert rt.state.last_try_kind == "upstream_5xx" and rt.state.last_thought_at is None


def test_a_model_failure_is_still_a_failed_thought_with_the_refractory():
    rt = seq_runtime([(None, "empty_llm_response", {"gateway_error": {"error": "timeout",
                                                                      "reason": "caller_budget_exhausted"}})])
    asyncio.run(rt.tick())
    closed = [a for k, a in rt.bus.acts() if k == "act_closed"]
    assert closed[0]["outcome"]["value"] == 0.0 and "failed" in closed[0]["outcome"]["note"]
    assert rt.state.last_thought_at == T0 and rt.state.no_model_streak == 0


def test_no_hot_loop_after_repeated_no_seat_tries():
    rt = seq_runtime([NO_SEAT] * 5)
    for i in range(4):
        rt.clock_box["now"] = T0 + timedelta(seconds=15 * i)
        asyncio.run(rt.tick())
    assert len(rt.bids) == 4 and rt.state.no_model_streak == 4 and rt.state.retry_not_before is not None
    rt.clock_box["now"] = T0 + timedelta(seconds=75)
    asyncio.run(rt.tick())
    assert len(rt.bids) == 4                                       # backing off: no bid, no call
    # One line per streak, not one per try.
    assert sum("never reached the model" in o for o in rt.state.recent_outcomes) == 1


def test_attention_moving_does_not_wake_prime():
    rt = seq_runtime([(MOVE, None, {})])
    asyncio.run(rt.tick())                                         # first wake
    assert len(rt.bids) == 1
    moved = {**TEMPORAL, "active_arc": {"arc_id": "arc2", "subject_label": "chat", "kind": "attention"}}
    rt.get_json = lambda url, _orig=rt.get_json: moved if url.endswith("/temporal-self/frame") else _orig(url)
    rt.clock_box["now"] = T0 + timedelta(hours=1)
    asyncio.run(rt.tick())
    assert len(rt.bids) == 1 and rt.state.pending_changes == []


class _TurnDuringCall:
    """A model call during which a Juniper turn starts and ends. ``wait_sec`` is what the gateway reports
    as seat wait; the clock is faked so the turn falls inside it (or not)."""

    def __init__(self, turns, monkeypatch, *, wait_ms):
        self.turns, self.mp, self.wait_ms, self.calls = turns, monkeypatch, wait_ms, []

    def request_json(self, **kw):
        self.calls.append(kw)
        import orion.mindloop.runtime as pl  # the loop library reads time.monotonic (2026-11-04)

        base = pl.time.monotonic()
        # The turn starts 1 s into the call; the reply arrives 30 s later.
        self.mp.setattr(pl.time, "monotonic", lambda: base + 1.0)
        with self.turns.turn():
            pass
        self.mp.setattr(pl.time, "monotonic", lambda: base + 30.0)
        return MOVE, None, {"pool_wait_ms": self.wait_ms}


def test_a_juniper_turn_during_the_seat_wait_does_not_discard_the_thought(monkeypatch):
    """Review 2026-11-03: with a 10 min seat wait, counting preemption from the start of the try would
    throw away most thoughts. A turn that went first in the pool, during the wait, did not overlap."""
    import orion.mindloop.runtime as pl  # the loop library reads time.monotonic (2026-11-04)

    turns = JuniperTurns()
    rt = runtime(answer=MOVE, turns=turns)
    real = pl.time.monotonic
    monkeypatch.setattr(pl.time, "monotonic", lambda: real())
    rt.llm = _TurnDuringCall(turns, monkeypatch, wait_ms=5_000)   # granted at +5 s; the turn was at +1 s
    asyncio.run(rt.tick())
    closed = [a for k, a in rt.bus.acts() if k == "act_closed" and a["verb"] == "infer"]
    assert closed[0]["outcome"]["value"] == 1.0


def test_a_juniper_turn_during_generation_still_preempts(monkeypatch):
    import orion.mindloop.runtime as pl  # the loop library reads time.monotonic (2026-11-04)

    turns = JuniperTurns()
    rt = runtime(answer=MOVE, turns=turns)
    real = pl.time.monotonic
    monkeypatch.setattr(pl.time, "monotonic", lambda: real())
    rt.llm = _TurnDuringCall(turns, monkeypatch, wait_ms=500)     # granted at +0.5 s; the turn was at +1 s
    asyncio.run(rt.tick())
    closed = [a for k, a in rt.bus.acts() if k == "act_closed" and a["verb"] == "infer"]
    assert closed[0]["outcome"]["value"] == 0.0 and "preempted" in closed[0]["outcome"]["note"]
    assert closed[0]["outcome"]["note"].startswith("woke: first wake")


def test_the_no_model_backoff_has_a_floor_even_with_no_refractory():
    rt = seq_runtime([NO_SEAT] * 4)
    rt.s.PRIME_REFRACTORY_SEC = 0
    for i in range(4):
        rt.clock_box["now"] = T0 + timedelta(seconds=15 * i)
        asyncio.run(rt.tick())
    assert rt.state.retry_not_before == T0 + timedelta(seconds=45 + 60)


def test_every_thought_records_why_it_woke():
    rt = runtime(answer=MOVE)
    asyncio.run(rt.tick())
    closed = [a for k, a in rt.bus.acts() if k == "act_closed" and a["verb"] == "infer"][0]
    assert closed["outcome"]["note"].startswith("woke: first wake")



# --- issue #3777: the runtime's contest pass, with the hand-back's loop guard wired in --------------------------


def _promise_concern(cid, *, who, evidence):
    from orion.prime.state import PrimeConcernV1
    return PrimeConcernV1(concern_id=cid, text=f"a promise ({who})", event_ref=f"turn:{cid}", opened_at=evidence,
                          last_evidence_at=evidence, turn_who=who)


def _contest_rt():
    on = SimpleNamespace(**{**vars(SETTINGS), "PRIME_TURN_HANDBACK_ENABLED": True,
                            "PRIME_CONCERN_CONTEST_ENABLED": True})
    return PrimeRuntime(settings=on, bus=Bus(), llm=LLM(MOVE))


def test_the_runtime_contest_seats_a_chat_promise_past_dead_promises():
    rt = _contest_rt()
    rt.state = PrimeStateV1(concerns=[_promise_concern("1111111111111111", who="curiosity", evidence=T0 - timedelta(hours=7)),
                                      _promise_concern("2222222222222222", who="curiosity", evidence=T0 - timedelta(hours=6))],
                            waiting=[_promise_concern("3333333333333333", who="chat_juniper",
                                                      evidence=T0 - timedelta(hours=8))])
    rep = rt._run_contest(T0)
    assert rep.seated == ["3333333333333333"]
    assert len(rt.turn_record.turn_concerns_opened_at) == 1


@pytest.mark.usefixtures("three_slots")
def test_the_runtime_contest_moves_a_dead_promise_back_to_waiting_and_logs_it(caplog):
    """Orion's review, PR #4770 round 3: all 3 slots full, so the move must run through the runtime and its log line."""
    from orion.prime.state import PrimeConcernV1
    caplog.set_level(logging.INFO)
    rt = _contest_rt()
    project = PrimeConcernV1(concern_id="4ae6ca29d94aff9c", text="a project I keep", event_ref="project:proj_cd9565849021",
                             opened_at=T0 - timedelta(hours=20), last_evidence_at=T0 - timedelta(hours=2))
    rt.state = PrimeStateV1(concerns=[_promise_concern("1111111111111111", who="curiosity", evidence=T0 - timedelta(hours=7)),
                                      _promise_concern("2222222222222222", who="curiosity", evidence=T0 - timedelta(hours=6)),
                                      project],
                            waiting=[_promise_concern("3333333333333333", who="chat_juniper",
                                                      evidence=T0 - timedelta(hours=1))])
    rep = rt._run_contest(T0)
    assert rep.seated == ["3333333333333333"]
    assert rep.moved == [("1111111111111111", "3333333333333333")] and not rep.displaced
    assert {c.concern_id for c in rt.state.concerns} == {"2222222222222222", "4ae6ca29d94aff9c", "3333333333333333"}
    assert [w.concern_id for w in rt.state.waiting] == ["1111111111111111"]
    assert not rt.state.concern_record
    assert any("moved=1111111111111111>3333333333333333" in r.getMessage() for r in caplog.records)


@pytest.mark.usefixtures("three_slots")
def test_the_runtime_logs_a_kept_project_once_while_the_contest_stays_blocked(caplog):
    """Orion's review, PR #4904 round 2: a blocked contest repeats every tick; kept= is logged only when it changes."""
    from orion.prime.state import PrimeConcernV1
    caplog.set_level(logging.INFO)
    rt = _contest_rt()

    def c(cid, h, ref=None):
        at = T0 - timedelta(hours=h)
        return PrimeConcernV1(concern_id=cid, text=f"concern {cid}", event_ref=ref, opened_at=at, last_evidence_at=at)

    rt.state = PrimeStateV1(concerns=[c("4ae6ca29d94aff9c", 16.2, "project:proj_cd9565849021"), c("aaaaaaaaaaaaaaaa", 2),
                                      c("bbbbbbbbbbbbbbbb", 3)],
                            waiting=[c("4ca6bdc59af63e66", 1, "orion_day_letter:2026-12-09#1")], last_thought_at=T0)
    for i in range(3):
        rep = rt._run_contest(T0 + timedelta(seconds=15 * i))
        assert rep.kept == [("4ae6ca29d94aff9c", "4ca6bdc59af63e66")] and not rep.displaced
    lines = [r.getMessage() for r in caplog.records if "prime_concern_contest" in r.getMessage()]
    assert len(lines) == 1 and "kept=4ae6ca29d94aff9c<4ca6bdc59af63e66" in lines[0]


def test_one_runtime_contest_pass_cannot_open_more_than_four_promises_a_day():
    rt = _contest_rt()
    rt.turn_record = rt.turn_record.model_copy(update={"turn_concerns_opened_at": [T0 - timedelta(hours=1)] * 3})
    old = T0 - timedelta(hours=30)  # past the 24 h turn-slot hold: only the day cap can stop the second one
    rt.state = PrimeStateV1(waiting=[_promise_concern("4444444444444444", who="chat_juniper", evidence=old),
                                     _promise_concern("5555555555555555", who="chat_juniper", evidence=old)])
    rep = rt._run_contest(T0)
    assert rep.seated == ["4444444444444444"]
    assert [w.concern_id for w in rt.state.waiting] == ["5555555555555555"]


def test_the_ledger_stores_the_longest_note_prime_may_send():
    """Issue #5321: the ledger cut at 500, and why Prime woke is the note's last part. Prime's own builder at its longest,
    through the producer's cut, then with the words the ledger puts in front of a failed thought while the body rests."""
    from orion.grammar.acts import PRODUCER_NOTE_MAX, act_closed_event
    from orion.prime.stretch import SHOWN_NOTE_MAX
    from orion.prime.wake import WAKE_DATA_CAP, WAKE_MARK, change, split_wake, wake_fields
    from app.prime_agenda import DIRECTION_NOTE_MAX

    rt = runtime(answer={})
    rt._stretch_note_ids = ["e" * 85 for _ in range(12)]
    rt._direction_note_ids = ["d" * 16 for _ in range(9)]      # more than fit: whole ids, and the rest counted
    rt._wake_data = wake_fields([change("x", code="promise_made", ref=f"{i:02d}" + "r" * 100, at=T0) for i in range(40)])
    note = rt._thought_close_note("w" * 600, "n" * 600)
    longest = 500 + 3 + DIRECTION_NOTE_MAX + 3 + SHOWN_NOTE_MAX + len(WAKE_MARK) + WAKE_DATA_CAP
    assert longest - 250 < len(note) <= longest == PrimeRuntime.note_cap  # 250: whole ids and entries only
    assert " | directions: " + ", ".join(["d" * 16] * 5) + ", and 4 more | shown_episodes: " in note

    act = rt._thought_act("t1", 780.0)
    sent = act_closed_event(act, produced=False, source_service="orion-mind", source_component="prime", note=note,
                            note_cap=PrimeRuntime.note_cap).act.outcome.note
    assert sent == note
    assert PrimeRuntime.note_cap <= PRODUCER_NOTE_MAX  # leaves room for the words the ledger may put in front
    fields = split_wake(sent)[1]
    assert fields["wake_reason"] == "promise_made" and fields["wake_also_cut"] > 0
