"""Epic 4: recall's continuity_authorship stamp rides phase 1 -> ctx -> grounding capsule."""
from __future__ import annotations

import asyncio

from app.grounding_capsule import build_grounding_capsule
from app.pcr_chat_memory import CONTINUITY_AUTHORSHIP_CTX_KEY, run_pcr_phase0_and_1
from app.settings import settings
from orion.core.bus.bus_schemas import ServiceRef
from orion.schemas.cortex.schemas import StepExecutionResult

STAMP = {
    "schema": "continuity_authorship.v1",
    "user_chars": 120,
    "orion_unprompted_chars": 40,
    "orion_reply_chars": 0,
    "orion_share": 0.25,
    "orion_share_before_bound": 0.9,
    "bound_fired": True,
}


def _phase1(monkeypatch, recall_debug):
    monkeypatch.setattr(settings, "chat_pcr_enabled", True)
    monkeypatch.setattr(settings, "chat_pcr_skip_on_low_info", False)

    async def _fake_recall_step(*args, **kwargs):
        step = StepExecutionResult(
            status="success", verb_name="chat_general", step_name="pcr_continuity_recall",
            order=-1, result={}, latency_ms=1, node="n", logs=[],
        )
        return step, recall_debug, "[Recent thread — continuity only]\nRecent context:\n- x"

    monkeypatch.setattr("app.pcr_chat_memory.run_recall_step", _fake_recall_step)
    ctx = {
        "verb": "chat_general",
        "messages": [{"role": "user", "content": "did the closet fan stall again tonight?"}],
        CONTINUITY_AUTHORSHIP_CTX_KEY: {"stale": True},
    }
    asyncio.run(
        run_pcr_phase0_and_1(
            object(), source=ServiceRef(name="x", version="0", node="n"), ctx=ctx,
            correlation_id="corr-echo", recall_cfg={"enabled": True},
        )
    )
    return ctx


def test_phase1_stamp_reaches_the_capsule_provenance(monkeypatch):
    ctx = _phase1(monkeypatch, {"count": 1, "continuity_authorship": STAMP})
    assert ctx[CONTINUITY_AUTHORSHIP_CTX_KEY] == STAMP
    capsule = build_grounding_capsule(ctx, pcr_ran=True)
    assert capsule.provenance["continuity_authorship"] == STAMP


def test_no_stamp_means_no_provenance_key_not_a_fake_calm(monkeypatch):
    ctx = _phase1(monkeypatch, {"count": 1})
    assert CONTINUITY_AUTHORSHIP_CTX_KEY not in ctx
    capsule = build_grounding_capsule(ctx, pcr_ran=True)
    assert "continuity_authorship" not in capsule.provenance
