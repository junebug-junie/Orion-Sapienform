"""Integration patch 7d (Orion's review q6): the stance request carries its turn's workflow label, so the stance's arc
cites are filed under the turn's own organ. Additive: an older payload without it still validates."""

from __future__ import annotations

import ast
from pathlib import Path

from orion.schemas.thought import StanceReactRequestV1

REPO = Path(__file__).resolve().parents[1]


def _req(**kw):
    return StanceReactRequestV1.model_validate({
        "correlation_id": "c", "session_id": None, "user_message": "hi",
        "association": {"correlation_id": "c", "broadcast": None, "broadcast_stale": True,
                        "read_source": "hub_sql_fallback"},
        "repair_bundle": None, "stance_inputs": {"user_message": "hi"}, **kw})


def test_turn_workflow_is_optional_and_carried():
    assert _req().turn_workflow is None
    assert _req(turn_workflow="world_pulse_read").turn_workflow == "world_pulse_read"


def test_hub_sets_the_stance_requests_turn_workflow_from_the_harness_label():
    src = (REPO / "orion/hub/turn_orchestrator.py").read_text()
    call = next(n for n in ast.walk(ast.parse(src))
                if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "StanceReactRequestV1")
    kw = {k.arg: ast.unparse(k.value) for k in call.keywords}
    assert kw["turn_workflow"] == ("turn_workflow_label(payload, reading_only=reading_only, "
                                   "utterance_origin=utterance_origin)")
