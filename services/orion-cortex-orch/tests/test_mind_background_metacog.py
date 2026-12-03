"""cortex-orch forwards a producer's background_metacog=False to orion-mind (Orion, #4141 r2 Q6).

False keeps Mind from spawning its unheld background metacog trigger, which runs on circe gpu3 (issue #4131).
Only an explicit False turns it off; a missing or other value keeps the old default (True).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_guard = Path(__file__).resolve().parent / "_orch_import_guard.py"
_spec = importlib.util.spec_from_file_location("_orch_guard_boot_bg_metacog", _guard)
assert _spec and _spec.loader
_guard_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_guard_mod)

ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, APP_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, LLMMessage  # noqa: E402
from orion.schemas.cortex.schemas import ExecutionPlan, ExecutionStep, PlanExecutionRequest  # noqa: E402


def _build(metadata: dict):
    _guard_mod.ensure_orion_cortex_orch_app()
    from app.mind_runtime import build_mind_run_request

    client = CortexClientRequest(
        verb="chat_general",
        mode="brain",
        context=CortexClientContext(
            messages=[LLMMessage(role="user", content="hi")],
            session_id="s", trace_id="t", user_message="hi", metadata=metadata,
        ),
    )
    plan = PlanExecutionRequest(
        plan=ExecutionPlan(
            verb_name="chat_general",
            steps=[ExecutionStep(verb_name="chat_general", step_name="noop", order=0, services=[])],
        ),
        context={"metadata": {}},
    )
    return build_mind_run_request(
        client, plan, "550e8400-e29b-41d4-a716-446655440000",
        substrate_telemetry_facet={"status": "absent"},
        cognitive_projection_facet={"schema_version": "cognitive.projection.v1", "projection_id": "x"},
    )


@pytest.mark.parametrize("metadata,expected", [
    ({"mind_enabled": True, "background_metacog": False}, False),
    ({"mind_enabled": True, "background_metacog": True}, True),
    ({"mind_enabled": True}, True),
    ({"mind_enabled": True, "background_metacog": "false"}, True),   # only the boolean False turns it off
    ({"mind_enabled": True, "background_metacog": None}, True),
])
def test_background_metacog_reaches_the_mind_request(metadata, expected) -> None:
    req = _build(metadata)
    assert req.background_metacog is expected
    # The wire form Mind reads (orion-mind llm_context copies it to every phase context).
    assert req.model_dump(mode="json")["background_metacog"] is expected
