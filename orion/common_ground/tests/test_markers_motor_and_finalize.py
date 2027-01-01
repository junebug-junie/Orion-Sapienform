"""Acceptance check 2 at the motor and at finalize: one marker per producer reaches the model for Juniper, and does not for anybody else
unless the list allows it. The real runner builds the prompt and the real finalize chain builds the judge's and the repair's.

The other gates have the same test in their own service: services/orion-hub, orion-thought, orion-cortex-exec (tests/test_listener_fence_*.py).
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from orion.cognition.prompt_render import prompt_environment
from orion.common_ground.fence import fence_run_request, fenced_cortex_client
from orion.common_ground.producers import PRODUCERS
from orion.gpu_pool.placement import ServingPlacement
from orion.harness import runner as runner_module
from orion.harness.finalize import run_harness_finalize_chain
from orion.harness.runner import HarnessRunner, build_coalition_snapshot, build_draft_molecule
from orion.harness.tests.fixtures import make_appraisal, make_grounding_capsule, make_reflection, make_repair_overlay, make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1
from orion.schemas.listener import LISTENERS_BUT_JUNIPER, ListenerV1

SOMEONE = "person-1b4e28ba-2fa1-5d2b-883f-0016d3cca427"
LISTENERS = [ListenerV1(kind="someone", people=[SOMEONE]), ListenerV1(kind="several", people=["juniper", SOMEONE]),
             ListenerV1(kind="unknown"), ListenerV1(kind="public")]


def mark(name: str) -> str:
    return f"MARK-{name}-END"


def request(**more) -> HarnessRunRequestV1:
    capsule = make_grounding_capsule(memory_digest=mark("grounding_capsule"), belief_digest=mark("grounding_capsule"))
    return HarnessRunRequestV1.model_validate({
        "correlation_id": "c-1", "user_message": "THE MESSAGE", "answer_contract": AnswerContract(), "utterance_origin": "juniper",
        "workflow": "chat", "permissions": ContextExecPermissionV1(),
        "thought_event": make_thought(
            grounding_capsule=capsule, strain_refs=[mark("association")], imperative="THE IMPERATIVE", tone="THE TONE",
            autonomy_slice={"dominant_drive": mark("autonomy_state"), "active_tensions": [mark("autonomy_state")]}),
        "situation_prompt_fragment": mark("time_and_cabinet"), "prime_block": mark("prime"), "first_reply": mark("first_reply"),
        "recent_turns": [{"role": "user", "content": mark("their_exchanges")}],
        "earlier_lines": [{"line": mark("earlier_lines"), "said_at": "2026-12-30T10:00:00Z", "turn_end": "stopped"}],
        "repair_pressure_contract": {"mode": "repair_concrete", "rules": [mark("pre_turn_appraisal")]},
        "curiosity_focus": {"focus_id": "a21f96c9", "run_id": "480ee593ead6", "question": mark("curiosity_run"), "origin": "self"},
        "attachments": [{"path": "/x/" + mark("attachments"), "mime": "image/png", "sha256": "0" * 64, "filename": mark("attachments")}],
        "at_the_door": {"speaker": "unknown", "name": mark("at_the_door"), "tell_not_hidden": True},
        "resume_key": mark("resumed_session"),
        "reading_binding": {"invocation_context": "unified_chat", "parent_run_id": mark("tools"), "parent_trace_id": "t"},
        "pending_offers": [mark("open_promises")], "open_promises": [{"id": "p1", "quote": mark("open_promises")}], **more})


@pytest.fixture
def plant(monkeypatch, tmp_path):
    """The producers the runner reads for itself."""
    monkeypatch.setenv("HARNESS_WORKING_NOTES_DIR", str(tmp_path))
    monkeypatch.setattr(runner_module, "read_last_tool_fetch", AsyncMock(return_value={"tool_names": [mark("last_tool_fetch")]}))
    monkeypatch.setattr(runner_module.working_notes, "read_carry", AsyncMock(return_value=None))
    monkeypatch.setattr(runner_module.working_notes, "begin_turn", lambda path: True)
    monkeypatch.setattr(runner_module.working_notes, "render_block", lambda *a, **k: mark("working_notes"))
    monkeypatch.setattr(runner_module, "read_last_turn_refs", AsyncMock(return_value=[]))
    monkeypatch.setattr("orion.ways.chat_start.build_chat_start_reminder", lambda **k: mark("map_reminder"))
    monkeypatch.setattr("orion.harness.attachment_staging.attachments_the_governor_can_open", lambda items, **k: items)
    monkeypatch.setattr(runner_module, "placement_from_route_default", lambda *a: ServingPlacement(
        source="from_lease", role=mark("serving_line"), model=mark("serving_line")))


async def motor_sees(req: HarnessRunRequestV1) -> dict:
    seen: dict = {}

    async def fcc(**kwargs):
        seen.update(kwargs)
        yield {"type": "final", "llm_response": "a reply", "metadata": {"exit_code": 0}}

    harness = HarnessRunner(AsyncMock(), fcc_runner=fcc, served_model_probe=AsyncMock(return_value="m"),
                            pool_state_probe=AsyncMock(return_value=None))
    await harness.run(req)
    return seen


# What the motor and its prompt get. warm_session and task_anchor are a flag and the message itself, so they are looked for by name.
MOTOR = {"time_and_cabinet", "their_exchanges", "first_reply", "prime", "pre_turn_appraisal", "association", "curiosity_run", "earlier_lines",
         "attachments", "grounding_capsule", "autonomy_state", "tools", "resumed_session", "last_tool_fetch", "working_notes", "map_reminder",
         "serving_line", "at_the_door"}
BY_NAME = {"warm_session": "chat_reply", "task_anchor": "task_anchor"}
# In the motor's request or thought, and read by nobody there: the judge's (below), or stance's own (services/orion-thought).
NOT_THE_MOTORS = {"open_promises", "mind_reading", "my_day", "self_prediction"}


def test_every_producer_of_the_motor_has_a_marker():
    motors = {p.name for p in PRODUCERS if any(s.partition(":")[0] in ("run_request", "prompt", "motor", "thought") for s in p.slots)}
    assert motors == MOTOR | set(BY_NAME) | NOT_THE_MOTORS


@pytest.mark.asyncio
async def test_for_juniper_every_marker_arrives_at_the_motor(plant):
    seen = await motor_sees(request())
    assert {n for n in MOTOR if mark(n) in str(seen)} == MOTOR - {"at_the_door"}    # she is not told who she is
    assert set(BY_NAME.values()) <= set(seen) and "no_tools" not in seen


@pytest.mark.asyncio
@pytest.mark.parametrize("listener", LISTENERS, ids=lambda v: v.kind)
async def test_for_anybody_else_only_what_the_list_allows_arrives_at_the_motor(plant, listener):
    seen = await motor_sees(request(listener=listener))
    allowed = {p.name for p in PRODUCERS if listener.kind in p.listeners}
    assert {n for n in MOTOR | NOT_THE_MOTORS if mark(n) in str(seen)} == MOTOR & allowed
    assert not set(BY_NAME.values()) & set(seen)
    assert seen["no_tools"] is True and set(seen) <= {
        "no_tools", "prompt", "correlation_id", "fcc_model_label", "timeout_sec", "turn_workflow", "pool_state", "gpu_lease"}
    assert "THE MESSAGE" in seen["prompt"] and "THE IMPERATIVE" in seen["prompt"]
    assert SOMEONE not in seen["prompt"] and "ORION_CURIOSITY_PG_DSN" not in seen["prompt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("listener", [None, *LISTENERS], ids=lambda v: v.kind if v else "juniper")
async def test_a_history_line_with_words_she_brought_is_for_her_alone(plant, listener):
    """It has a role of its own in a slot that somebody known may have."""
    brought = {"role": "brought", "content": mark("words_juniper_brought")}
    seen = await motor_sees(request(listener=listener, recent_turns=[{"role": "user", "content": "before"}, brought]))
    assert (mark("words_juniper_brought") in str(seen)) is (listener is None)


def judge_reply(**more) -> str:
    return json.dumps(make_reflection(**more).model_dump(mode="json"))


async def finalize_sees(req: HarnessRunRequestV1, monkeypatch) -> tuple[str, list[str]]:
    """Every prompt the finalize chain renders, and the verbs it called."""
    monkeypatch.setenv("HARNESS_FINALIZE_TOOL_LOOP_ENABLED", "true")
    monkeypatch.setenv("HARNESS_PROMISE_LEDGER_ENABLED", "true")
    monkeypatch.setattr("orion.harness.finalize.promise_ledger_enabled", lambda: True)
    prompts, verbs = [], []

    async def cortex(plan_request):
        verbs.append(plan_request.plan.verb_name)
        if plan_request.plan.verb_name == "look_at_camera":
            return {"final_text": mark("finalize_tool_retry")}
        template = plan_request.plan.steps[0].prompt_template
        prompts.append(prompt_environment().from_string(template).render(**plan_request.context))
        return {"final_text": "a repaired reply" if plan_request.plan.verb_name == "orion_response_repair" else judge_reply(
            alignment_verdict="misaligned", recommended_tool="look_at_camera", world_contact_opportunity=True)}

    fenced = req.listener is not None
    thought = req.thought_event
    await run_harness_finalize_chain(
        correlation_id="c-1", draft_text="a draft", thought=thought, grammar_receipts=[], repair_overlay=make_repair_overlay(
            mode="repair_concrete", rule_lines=[mark("pre_turn_appraisal")]),
        draft_molecule=build_draft_molecule(
            correlation_id="c-1", thought=thought, draft_text="a draft", grammar_receipts=[], repair_overlay=make_repair_overlay(),
            coalition_snapshot=build_coalition_snapshot(thought)),
        user_message=req.user_message, voice_contract=None, bus=AsyncMock(),
        cortex_client=fenced_cortex_client(cortex, req.listener) if fenced else cortex, allow_tools=not fenced,
        substrate_client=AsyncMock(return_value=make_appraisal(surprise_level=0.9, alignment_hints=[mark("substrate_appraisal")])),
        situation_notes=mark("time_and_cabinet"), first_reply=mark("first_reply"), earlier_lines=request().earlier_lines,
        pending_offers=[mark("open_promises")], open_promises=request().open_promises, promise_ledger=False if fenced else None)
    return "\n".join(prompts), verbs


FINALIZE = {"time_and_cabinet", "first_reply", "pre_turn_appraisal", "open_promises", "earlier_lines", "substrate_appraisal"}
# On the thought the judge reads in full.
ON_THE_THOUGHT = {"grounding_capsule", "autonomy_state", "association"}


def test_every_producer_of_finalize_has_a_marker():
    assert {p.name for p in PRODUCERS if any(s.startswith("finalize:") for s in p.slots)} == FINALIZE


@pytest.mark.asyncio
async def test_for_juniper_every_marker_arrives_at_the_judge(monkeypatch):
    prompts, verbs = await finalize_sees(request(), monkeypatch)
    assert {n for n in FINALIZE | ON_THE_THOUGHT if mark(n) in prompts} == FINALIZE | ON_THE_THOUGHT
    assert "look_at_camera" in verbs and "a reply to Juniper does not respond" in prompts and "words Juniper will read" in prompts


@pytest.mark.asyncio
@pytest.mark.parametrize("listener", LISTENERS, ids=lambda v: v.kind)
async def test_for_anybody_else_the_judge_and_the_repair_read_only_what_the_list_allows(monkeypatch, listener):
    prompts, verbs = await finalize_sees(fence_run_request(request(), listener, gate="test"), monkeypatch)
    allowed = {p.name for p in PRODUCERS if listener.kind in p.listeners}
    assert {n for n in FINALIZE | ON_THE_THOUGHT if mark(n) in prompts} == FINALIZE & allowed
    assert "look_at_camera" not in verbs and "orion_response_repair" in verbs
    assert "a reply to Juniper does not respond" not in prompts and "Juniper will read" not in prompts


def test_all_listeners_are_tried():
    assert {v.kind for v in LISTENERS} == LISTENERS_BUT_JUNIPER
