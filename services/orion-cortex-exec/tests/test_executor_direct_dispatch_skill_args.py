"""Regression test for a real live incident (2026-08-12): a direct chat-dispatch caller
(services/orion-hub/scripts/api_routes.py's POST /api/debug/container-bringup) sets
CortexChatRequest(metadata={"skill_args": {"service": "..."}}). That metadata survives
Hub -> Gateway -> Orch verbatim into ctx["metadata"] (orion-cortex-orch/app/orchestrator.py's
_build_context sets ctx["metadata"] = req.context.metadata), but _plan_request_from_step_ctx
only read ctx["metadata"]["capability_bridge_skill_args"] (a narrower key meant for nested
LLM-driven capability-bridge calls) -- not the plain "skill_args" key the verb's own
_skill_args() helper (and this same file's PlanExecutionRequest.context.metadata contract)
expects. Confirmed live: skills.docker.compose_service_bringup.v1 always saw service=None
despite the caller setting it correctly.
"""

from uuid import uuid4

from app.executor import _plan_request_from_step_ctx
from orion.schemas.cortex.schemas import ExecutionStep, PlanExecutionRequest


def _skill_args(req: PlanExecutionRequest) -> dict:
    meta = req.context.get("metadata") if isinstance(req.context, dict) else {}
    sa = meta.get("skill_args") if isinstance(meta.get("skill_args"), dict) else {}
    return dict(sa)


def test_plan_request_merges_plain_skill_args_from_metadata():
    step = ExecutionStep(
        verb_name="skills.docker.compose_service_bringup.v1",
        step_name="skills.docker.compose_service_bringup.v1",
        order=0,
        services=[],
    )
    ctx = {
        "plan_metadata": {},
        "metadata": {"skill_args": {"service": "orion-collapse-mirror"}},
    }
    req = _plan_request_from_step_ctx(step, ctx, str(uuid4()))
    assert _skill_args(req).get("service") == "orion-collapse-mirror"


def test_capability_bridge_skill_args_still_overrides_plain_skill_args():
    # Ordering guarantee: capability_bridge_skill_args is applied last and should still win over
    # a plain metadata.skill_args value for the same key, since it's the more specific channel.
    step = ExecutionStep(
        verb_name="skills.biometrics.raw_recent.v1",
        step_name="skills.biometrics.raw_recent.v1",
        order=0,
        services=[],
    )
    ctx = {
        "plan_metadata": {},
        "metadata": {
            "skill_args": {"limit": 10},
            "capability_bridge_skill_args": {"limit": 25},
        },
    }
    req = _plan_request_from_step_ctx(step, ctx, str(uuid4()))
    assert _skill_args(req).get("limit") == 25


# --- turn origin reaches a skill verb (body car Phase 6 spec 6.2 step 1) -------------------------
def _traverse_step():
    return ExecutionStep(verb_name="skills.body.traverse.v1", step_name="skills.body.traverse.v1", order=0, services=[])


def _origin(ctx: dict) -> dict:
    return _plan_request_from_step_ctx(_traverse_step(), ctx, str(uuid4())).context["turn_origin"]


def test_a_hub_chat_turn_carries_junipers_mark_to_the_skill_verb():
    """Before Phase 6 only skill_args survived the rebuild, so a skill verb could not tell a chat turn
    from machine dispatch. The body move verb refuses everything but a chat turn with Juniper."""
    from orion.embodiment.body_traverse import origin_refusal

    ctx = {"plan_metadata": {}, "trigger_source": "cortex-orch", "options": {},
           "metadata": {"utterance_origin": "juniper", "skill_args": {"motion": "forward"}}}
    origin = _origin(ctx)
    assert origin == {"utterance_origin": "juniper", "policy_dispatch_only": False, "options_source": None,
                      "capability_bridge": False, "workflow_subverb": False, "trigger_source": "cortex-orch"}
    assert origin_refusal(origin) is None


def test_machine_dispatch_is_marked_and_refused():
    from orion.embodiment.body_traverse import origin_refusal

    cases = {
        "orion-actions scheduled skill": {"trigger_source": "cortex-orch", "metadata": {},
                                           "options": {"source": "orion-actions", "policy_dispatch_only": True}},
        "capability bridge inside a juniper turn": {
            "trigger_source": "cortex-orch",
            "metadata": {"utterance_origin": "juniper", "capability_bridge": True},
            "options": {"source": "cortex_exec_capability_bridge", "policy_dispatch_only": True}},
        "workflow": {"trigger_source": "cortex-orch", "options": {},
                     "metadata": {"utterance_origin": "juniper", "workflow_subverb": True}},
        "curiosity": {"trigger_source": "cortex-orch", "options": {}, "metadata": {"utterance_origin": "orion"}},
        "harness governor": {"trigger_source": "orion-harness-governor"},
        "hardware watch": {"trigger_source": "orion-hardware-watch", "metadata": {}},
        "nothing set": {},
        "ctx-level dispatch flag": {"trigger_source": "cortex-orch", "policy_dispatch_only": True,
                                    "metadata": {"utterance_origin": "juniper"}},
    }
    for name, ctx in cases.items():
        assert origin_refusal(_origin({"plan_metadata": {}, **ctx})) is not None, name


def test_a_non_string_origin_mark_is_not_trusted():
    origin = _origin({"plan_metadata": {}, "trigger_source": "cortex-orch", "metadata": {"utterance_origin": True}})
    assert origin["utterance_origin"] is None
