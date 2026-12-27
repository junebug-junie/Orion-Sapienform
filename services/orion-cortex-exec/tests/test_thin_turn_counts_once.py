"""What cortex-exec stores as Orion's from a thin stance waits until Hub has answered with it (orion/cognition/thin_turn_hold.py).

Escalate, timeout and Stop look the same from here: Hub sends nothing, and the full turn asks again.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import app.chat_stance as cs
from app import main, router, trace_cache
from orion.cognition import thin_turn_hold
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.cortex.schemas import PlanExecutionResult, StepExecutionResult
from orion.schemas.thin_turn import ThinTurnKeptV1
from test_attention_frame_integration import _fake_populate_zephyr_bridge_signal, _human_chat_ctx
from test_router_autonomy_payload_export import _request

THIN, CHAT = "00000000-0000-4000-8000-0000000000a1", "00000000-0000-4000-8000-0000000000c1"
SOURCE = ServiceRef(name="x", version="0", node="n")
ROUTES = pytest.mark.parametrize("route,thin", [("quick_turn", True), (None, False)])


@pytest.fixture(autouse=True)
def _clean():
    thin_turn_hold.reset_for_tests()
    yield
    thin_turn_hold.reset_for_tests()


async def _hub_keeps_it():
    await main.handle_thin_turn_kept(BaseEnvelope(
        kind=thin_turn_hold.THIN_TURN_KEPT_KIND, source=SOURCE, correlation_id=CHAT,
        payload=ThinTurnKeptV1(correlation_id=CHAT, thin_correlation_id=THIN).model_dump(mode="json")))


@ROUTES
@pytest.mark.asyncio
async def test_the_stances_attention_and_beliefs(monkeypatch, route, thin):
    trace, schema, beliefs, reflections = [], [], [], []

    async def persist(frame):
        trace.append(frame.correlation_id)

    async def publish(frame, *, leg=None):
        schema.append((frame.correlation_id, leg))

    class _Runtime:
        def maybe_invoke(self, **_kw):
            reflections.append(1)

    monkeypatch.setenv("ORION_CURIOSITY_FRAME_ENABLED", "true")
    monkeypatch.setattr(cs, "populate_current_turn_llm_signals", _fake_populate_zephyr_bridge_signal)
    monkeypatch.setattr(cs, "persist_chat_attention_salience_trace", persist)
    monkeypatch.setattr(cs, "publish_attention_schema", publish)
    monkeypatch.setattr(cs, "publish_chat_stance_belief_log_sync", lambda **row: beliefs.append(row["ctx"]))
    monkeypatch.setattr(cs, "runtime_service", _Runtime)
    ctx = {**_human_chat_ctx(), "correlation_id": THIN, "session_id": "s", "llm_route": route}
    await cs.build_chat_stance_inputs(ctx)
    await cs.publish_chat_stance_classification(ctx, SimpleNamespace(interaction_regime="relational", task_mode="mixed"))

    at_once = (trace, schema, [c["correlation_id"] for c in beliefs], len(reflections))
    if not thin:
        assert at_once == ([THIN], [(THIN, "stance_react")], [THIN, THIN], 1)
        return
    assert at_once == ([], [], [], 0), "a thin stance may still be thrown away"
    await _hub_keeps_it()
    assert (trace, schema) == ([CHAT], [(CHAT, "stance_react")])
    assert beliefs == [{"correlation_id": CHAT, "session_id": "s"}] * 2 and reflections == []


@ROUTES
@pytest.mark.asyncio
async def test_orion_spoke_last_only_if_they_did(monkeypatch, route, thin):
    """The next stance reads this as when Orion last spoke. Run by the stance and by the short reply alike."""
    marks = []

    async def mark(session):
        marks.append(session)

    monkeypatch.setattr(router, "mark_orion_turn", mark)
    monkeypatch.setattr(router, "call_step_services", AsyncMock(return_value=StepExecutionResult(
        status="success", verb_name="chat_general", step_name="llm_chat_general", order=0, latency_ms=1, node="n",
        result={"LLMGatewayService": {"content": "ok"}})))
    monkeypatch.setattr(router, "prepare_brain_reply_context", AsyncMock(return_value=None))
    ctx = {"mode": "brain", "raw_user_text": "hello", "session_id": "s", "correlation_id": THIN, "llm_route": route}
    await router.PlanRunner().run_plan(bus=object(), source=SOURCE, req=_request(), correlation_id=THIN, ctx=ctx)
    assert marks == ([] if thin else ["s"])
    await _hub_keeps_it()
    assert marks == ["s"]


@ROUTES
@pytest.mark.asyncio
async def test_the_run_is_recorded_and_its_words_are_not_orions_reasoning_yet(monkeypatch, route, thin):
    sent = []

    async def publish(channel, envelope):
        sent.append((channel, str(envelope.correlation_id), envelope.payload))

    cache = trace_cache.TraceCache()
    monkeypatch.setattr(main, "svc", SimpleNamespace(bus=SimpleNamespace(publish=publish)))
    monkeypatch.setattr(main, "get_trace_cache", lambda: cache)
    env = BaseEnvelope(kind="cortex.exec.request", source=SOURCE, correlation_id=THIN, payload={})
    await main._publish_cognition_trace_for_plan_result(
        corr_id=THIN, env=env, ctx={"llm_route": route, "session_id": "s"},
        res=PlanExecutionResult(verb_name="stance_react", request_id="r", status="success", steps=[], final_text="I lean to yes."))
    runs = [s for s in sent if s[0] == main.settings.channel_cognition_trace_pub]
    assert [corr for _, corr, _ in runs] == [THIN], "the work was done: its record stays, under the thin request's id"

    def reasoning():
        return [(corr, p.correlation_id) for c, corr, p in sent if c == main.settings.channel_metacog_trace_pub]

    await main.handle_trace(BaseEnvelope(kind="cognition.trace", source=SOURCE, correlation_id=THIN,
                                         payload=runs[0][2].model_dump(mode="json")))
    assert reasoning() == ([] if thin else [(THIN, THIN)])
    assert len(cache.get_recent(5)) == (0 if thin else 1), "read back to Orion as what they just thought"
    await _hub_keeps_it()
    assert reasoning() == ([(CHAT, CHAT)] if thin else [(THIN, THIN)])
    assert [t.correlation_id for t in cache.get_recent(5)] == [CHAT if thin else THIN]


def test_every_lane_hears_hubs_word():
    import inspect

    assert main.thin_turn_kept_listener.patterns == [thin_turn_hold.THIN_TURN_KEPT_CHANNEL]
    assert "await thin_turn_kept_listener.start_background()" in inspect.getsource(main.main)
