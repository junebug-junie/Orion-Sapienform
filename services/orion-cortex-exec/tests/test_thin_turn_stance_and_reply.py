"""cortex-exec's side of the thin turn: a stance with a small recall, and the thin_reply verb."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import app.grounding_capsule as gc
import app.pcr_chat_memory as pcr
from app.executor import _default_llm_route_for_step  # noqa: F401 -- the route module loads
from app.router import _extract_final_text
from app.settings import Settings, settings
from orion.core.bus.bus_schemas import ServiceRef
from test_router_final_text_assembly import _step

SOURCE = ServiceRef(name="x", version="0", node="n")


def _ctx(route):
    return {"verb": "stance_react", "user_message": "what did we decide about the move?", "llm_route": route,
            "continuity_digest": "recent thread",
            "chat_stance_brief": {"task_mode": "instrumental", "interaction_regime": "instrumental"},
            "turn_change_appraisal": {"novelty_score": 0.72, "shift_kind": "TOPIC"}}


@pytest.mark.parametrize("route,hints", [("quick_turn", {"skip_lived_memory": True}), (None, None), ("agent", None)])
@pytest.mark.asyncio
async def test_the_thin_recall_asks_for_no_lived_memory(monkeypatch, route, hints):
    calls: list[dict] = []

    async def recall(*_a, **kw):
        calls.append(kw)
        return None, {}, "recent thread"

    monkeypatch.setattr(pcr, "run_recall_step", recall)
    await pcr.run_pcr_phase0_and_1(object(), source=SOURCE, ctx=_ctx(route), correlation_id="c", recall_cfg={"enabled": True})
    assert [c.get("task_hints") for c in calls] == [hints]


@pytest.mark.parametrize("route,second", [("quick_turn", 0), (None, 1)])
@pytest.mark.asyncio
async def test_the_thin_turn_recalls_once(monkeypatch, route, second):
    calls: list[dict] = []

    async def recall(*_a, **kw):
        calls.append(kw)
        return None, {}, "older"

    monkeypatch.setattr(pcr, "run_recall_step", recall)
    monkeypatch.setattr(settings, "chat_pcr_post_stance_recall", True)
    out, _, debug = await pcr.run_pcr_phase3(
        object(), source=SOURCE, ctx=_ctx(route), correlation_id="c", recall_cfg={"enabled": True})
    assert len(calls) == second
    if not second:
        assert debug["rule_id"] == "thin_turn" and out.memory_digest == "recent thread"


@pytest.mark.parametrize("route,picks", [("quick_turn", False), (None, True)])
@pytest.mark.asyncio
async def test_the_thin_stance_makes_no_lived_pick(monkeypatch, route, picks):
    seen: list[bool] = []

    async def pick(_ctx, *, enabled, **_kw):
        seen.append(enabled)
        return None

    monkeypatch.setattr(gc, "run_lived_relevance", pick)
    cfg = Settings(ORION_UNIFIED_GROUNDING_ENABLED=True, CHAT_PCR_ENABLED=False)
    object.__setattr__(cfg, "lived_relevance_enabled", True)
    await gc.assemble_stance_grounding(
        bus=SimpleNamespace(redis=None), source=None, ctx={"llm_route": route, "orion_identity_summary": ["I am Orion."]},
        correlation_id="c", recall_cfg={}, stance_step_text='{"stance_harness_slice":{}}', exec_settings=cfg)
    assert seen == [picks]


def test_a_short_replys_json_comes_out_of_what_the_model_wrote_around_it():
    text, _ = _extract_final_text(
        [_step({"content": 'Let me think. {"disposition": "speak", "text": "Bench two."}'})], verb_name="thin_reply")
    assert text == '{"disposition": "speak", "text": "Bench two."}'
