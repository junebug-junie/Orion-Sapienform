"""The four callers moved onto cortex in PR #6131 read what cortex-exec really writes, and exec waits long enough for them.

Each caller runs its own code twice: once to see what it asks, once with the reply that cortex-orch's real plan and
cortex-exec's real model step make from one gateway answer. No bus, no GPU."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

SERVICE = Path(__file__).resolve().parents[1]
NO_SEAT = {"error": "gpu_pool_unavailable", "details": {"reason": "shed:cabinet_hot"}}
MODEL = "qwen3.8-flash-next-iq3_s"   # the judge labels only for a model that passed its eval
RELATION = json.dumps({"relation": "unrelated", "target_crystallization_id": None, "confidence": 0.4})
REGISTER = json.dumps({"register": "operational", "reason": "It reports a log."})

_spec = importlib.util.spec_from_file_location("lapilli_lane_round_trip", SERVICE / "evals/lane_requests.py")
lane = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = lane
_spec.loader.exec_module(lane)


def _dream(bus, timeout_sec=None):
    with lane.service("orion-dream") as load:
        return lane._run(load("app.llm").complete(bus, "Join these.", route="metacog_background", timeout_sec=timeout_sec))


def _relation(bus):
    from orion.memory.crystallization import concept_relation
    from orion.memory.crystallization.schemas import MemoryCrystallizationV1

    made = MemoryCrystallizationV1.model_validate(lane._example(MemoryCrystallizationV1))
    return lane._run(concept_relation.resolve_concept_relation(bus, candidate=made, similar_existing=[made], settings=SimpleNamespace(
        TURN_CHANGE_CLASSIFY_ROUTE="metacog_background", SERVICE_NAME="t", SERVICE_VERSION="0", NODE_NAME="t")))


def _hub_relation(bus):
    def node(name):
        return SimpleNamespace(node_id=name, label=name, definition="")

    with lane.service("orion-hub"):
        module = lane._importer("scripts.concept_relation_classifier")
        return lane._run(module._classify_pair_async(bus, node("a"), node("b"), SimpleNamespace(metadata={}), settings=SimpleNamespace(
            SERVICE_NAME="t", SERVICE_VERSION="0", NODE_NAME="t"), timeout_sec=5.0, route="quick"))


def _judge(bus):
    with lane.service("orion-hub"):
        module = lane._importer("scripts.curiosity_finding_register")
        return lane._run(module.judge_finding(bus, intake_channel="c", gateway_service="g", source_ref=lane._me(), route="agent",
                                              question="Why?", answer=lane.LONG))


CALLERS = {"dream_recombine": (_dream, "one line"), "memory_concept_relation": (_relation, RELATION),
           "hub_concept_relation_classify": (_hub_relation, '{"predicate": "supports"}'), "curiosity_finding_judge": (_judge, REGISTER)}


def _ask(call, text="", raw=None):
    """(what exec passed to the gateway client, a function that gives the caller the real reply)."""
    from orion.core.bus.bus_schemas import ChatResponsePayload

    first = lane.LaneBus("x")
    try:
        call(first)
    except ModuleNotFoundError as exc:
        (pytest.fail if os.environ.get("CI") else pytest.skip)(f"a caller's service needs a package this Python lacks: {exc}")
    reply = ChatResponsePayload(content=text, raw=raw or lane.reply_of(text), model_used=MODEL if text else None)
    sent, body = lane.cortex_round_trip(first.sent, reply)
    second = lane.LaneBus("x")
    second._cortex = body
    return sent, lambda: call(second)


@pytest.mark.parametrize("verb", CALLERS)
def test_the_caller_reads_a_real_exec_reply(verb):
    call, good = CALLERS[verb]
    sent, read = _ask(call, good)
    assert sent["req"].options["verb"] == verb
    got = read()
    if verb == "memory_concept_relation":
        assert got.confidence == 0.4   # its failure value is 0.0
    elif verb == "curiosity_finding_judge":
        assert (got.register, got.error, got.model) == ("operational", None, MODEL)
    else:
        assert got == {"dream_recombine": "one line", "hub_concept_relation_classify": "supports"}[verb]


@pytest.mark.parametrize("verb", ["dream_recombine", "memory_concept_relation", "hub_concept_relation_classify"])
def test_a_caller_that_named_no_temperature_still_leaves_it_unset(verb):
    """These three omitted temperature on the direct gateway call, so the model host's own default applied.
    Cortex-exec must not fill 0.7 for them: that would change sampling at deploy, and llm_call_usage cannot show it."""
    sent, _read = _ask(CALLERS[verb][0], "x")
    assert "temperature" not in (sent["req"].options or {})


def test_the_judge_still_sends_temperature_zero():
    sent, _read = _ask(CALLERS["curiosity_finding_judge"][0], "x")
    assert sent["req"].options["temperature"] == 0


@pytest.mark.parametrize("verb, route", [
    ("dream_recombine", "metacog_background"), ("memory_concept_relation", "metacog_background"),
    ("hub_concept_relation_classify", "quick"), ("curiosity_finding_judge", "agent")])
def test_the_gateway_serves_the_route_the_caller_named(verb, route):
    """The gateway drops a call's route for metacog_background when exec says llm_lane=background. That put the judge on a
    model that may not judge, so every finding would have been stored without a label, and with judge_route still 'agent'."""
    sent, _read = _ask(CALLERS[verb][0], "x")
    served, _payload = lane.gateway_payload(sent["req"].model_dump(mode="json"))
    assert served == route


@pytest.mark.parametrize("verb", CALLERS)
def test_a_pool_refusal_is_named_not_read_as_nothing_to_say(verb, caplog):
    call, _good = CALLERS[verb]
    _sent, read = _ask(call, "", NO_SEAT)
    caplog.clear()
    if verb == "dream_recombine":
        with pytest.raises(Exception, match="gpu_pool_unavailable:shed:cabinet_hot"):
            read()
    elif verb == "curiosity_finding_judge":
        got = read()
        assert got.transient and "gpu_pool_unavailable" in got.error
    else:
        read()
        assert "gpu_pool_unavailable:shed:cabinet_hot" in caplog.text


def test_the_gateway_stops_before_the_caller_leaves_and_exec_outwaits_the_gateway():
    """Three clocks. The caller's own number, sent as gateway_read_timeout_sec, is the only one that stops the GPU.

    The caller waits 5 s longer than that, for the way through orch and exec, so the GPU works for nobody only when that
    way takes more than 5 s. exec waits the verb's timeout_ms, which costs no GPU time. Shorter than the caller's number,
    it throws away an answer the caller is still waiting for: 95 s would have done that to a 165 s dream-carry hop."""
    from orion.schemas.dream_carry import DreamCarryBriefV1

    with lane.service("orion-dream") as load:
        carry_sec = load("app.carry")._llm_timeout(DreamCarryBriefV1(trigger_id="manual:x"))
    calls = {verb: call for verb, (call, _good) in CALLERS.items()}
    calls["dream_carry"] = lambda bus: _dream(bus, carry_sec)
    for name, call in calls.items():
        sent, _read = _ask(call, "x")
        body = SimpleNamespace(route=sent["req"].route, options=sent["req"].options)
        with lane.service("orion-llm-gateway") as load:
            gateway_sec = load("app.llm_backend").resolve_caller_budget_sec(body)   # seat wait and generation together
        bus = lane.LaneBus("x")
        call(bus)
        assert bus.waits_sec == gateway_sec + 5.0, name
        assert sent["timeout_sec"] > gateway_sec, name


@pytest.mark.parametrize("direct_lane", [True, False])
def test_a_dream_lease_keeps_the_id_of_the_cycles_act(direct_lane, monkeypatch):
    """gpu_pool_leases.turn_correlation_id = grammar_acts.correlation_id is how a dream's GPU time reaches its act. The id
    now crosses orch and exec on the way to the gateway, by either of orch's two ways to reach exec."""
    from orion.core.bus.bus_schemas import ChatResponsePayload, ServiceRef
    from orion.schemas.cortex.contracts import CortexClientRequest

    act_id = "0f0e0d0c-0b0a-4908-8706-050403020100"   # not lane.CORR, which the harness fills in by itself
    asked = lane.LaneBus("x")
    with lane.service("orion-dream") as load:
        emit = load("app.act_emit")
        token = emit.set_lease_correlation(act_id)   # what the cycle does around its model calls
        try:
            lane._run(load("app.llm").complete(asked, "Join these.", route="metacog_background"))
        finally:
            emit.reset_lease_correlation(token)
    assert str(asked.env.correlation_id) == act_id

    to_exec = []

    class OrchBus(lane.LaneBus):   # exec never answers; only what orch sends it matters
        async def rpc_request(self, channel, env, **_kw):
            if channel.startswith("orion:cortex:exec:request"):
                to_exec.append(env)
            raise TimeoutError(channel)

        async def publish(self, channel, env):
            if channel == "orion:verb:request":
                to_exec.append(env)

        @contextlib.asynccontextmanager
        async def subscribe(self, _channel):
            yield None

        async def iter_messages(self, _pubsub):
            for nothing in ():
                yield nothing

    with lane.service("orion-cortex-orch") as load:
        orch = load("app.orchestrator")
        monkeypatch.setattr(orch.get_settings(), "exec_lane_routing_enabled", direct_lane)
        with pytest.raises((TimeoutError, RuntimeError)):
            lane._run(orch.call_verb_runtime(OrchBus("x"), source=ServiceRef(name="t"), correlation_id=str(asked.env.correlation_id),
                                             client_request=CortexClientRequest.model_validate(asked.sent)))
    assert [str(env.correlation_id) for env in to_exec] == [act_id]

    chat = lane._answering(ChatResponsePayload(content="x", raw=lane.reply_of("x")))
    with lane.service("orion-cortex-exec") as load:
        monkeypatch.setattr(load("app.settings").settings, "service_name", "cortex-exec")   # its own name; its verb runtime asks for it
        intake = load("app.main")
        quiet = SimpleNamespace(bus=AsyncMock())   # exec's service object: every publish goes nowhere
        with patch.object(load("app.executor").LLMGatewayClient, "chat", chat), patch.object(intake, "svc", quiet), \
                patch.object(intake, "_bus_for_rpc", lambda: quiet.bus):
            lane._run((intake.handle if direct_lane else intake._handle_verb_request)(to_exec[0]))
    assert chat.call["correlation_id"] == act_id
    with lane.service("orion-llm-gateway") as load:
        assert load("app.pool_placement").caller_lease_turn_id(chat.call["req"].options) is None   # so the gateway leases under that id
