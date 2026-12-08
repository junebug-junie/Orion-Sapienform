"""Epic 1b: a reply never speaks a former name as the living name, by the records (orion/harness/lived_names.py)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from orion.harness.runner import HarnessMotorResult, build_coalition_snapshot, build_draft_molecule
from orion.harness.tests.fixtures import make_appraisal, make_reflection, make_repair_overlay, make_thought
from orion.memory.episode.name_aliases import NameAlias
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1
from orion.schemas.thought import GroundingCapsuleV1

ALIASES = [NameAlias("el Coco", "Arturo Sol"), NameAlias("el Coco", "Arturo")]


class _Chain:
    substrate_appraisal = make_appraisal()
    reflection = make_reflection()
    verdict_molecule_id = "verdict-1"
    finalize_changed = False
    response_repair_ran = False
    response_repair_reason = None
    quick_lane_skipped_5b = False
    outcome_molecule = MagicMock(surprise_resolved=True)

    def __init__(self, final_text):
        self.final_text = final_text


async def _run(final_text, *, aliases=ALIASES, status="ran", capsule=None, degraded=False):
    from app import bus_listener

    thought = make_thought(**({"grounding_capsule": capsule} if capsule is not None else {}))
    request = HarnessRunRequestV1(
        correlation_id="00000000-0000-4000-8000-0000000000c1", thought_event=thought,
        user_message="how is the dog?", permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(),
    )
    molecule = build_draft_molecule(
        correlation_id=request.correlation_id, thought=thought, draft_text=final_text,
        grammar_receipts=[], coalition_snapshot=build_coalition_snapshot(thought),
        repair_overlay=make_repair_overlay(),
    )
    motor = HarnessMotorResult(draft_text=final_text, grammar_receipts=[], step_count=3, exit_code=0,
                               draft_molecule=molecule)
    runner = AsyncMock(run=AsyncMock(return_value=motor))
    chain = (AsyncMock(side_effect=bus_listener.SubstrateAppraisalUnavailableError("down")) if degraded
             else AsyncMock(return_value=_Chain(final_text)))
    with patch.object(bus_listener, "HarnessRunner", return_value=runner), \
            patch.object(bus_listener, "run_harness_finalize_chain", chain), \
            patch.object(bus_listener, "load_turn_aliases", AsyncMock(return_value=(list(aliases), status))):
        run = await bus_listener.handle_harness_run_request(AsyncMock(), request, reply_to="r")
    return run, runner.run.await_args.args[0]


@pytest.mark.asyncio
async def test_stale_name_in_the_reply_is_rewritten_and_traced():
    run, _ = await _run("Arturo Sol is curled up by the heater, I bet.")
    assert run.final_text == "el Coco is curled up by the heater, I bet."
    check = run.lived_name_check
    assert check["fired"] is True and check["status"] == "ran" and check["aliases"] == 2
    assert check["reply_rewrites"] == [{"current": "el Coco", "former": "Arturo Sol", "count": 1}]
    # Queryable as JSON on the run artifact.
    assert run.model_dump(mode="json")["lived_name_check"]["fired"] is True


@pytest.mark.asyncio
async def test_past_tense_mention_is_not_rewritten():
    reply = "He was named Arturo Sol when you adopted him, and now he answers to el Coco."
    run, _ = await _run(reply)
    assert run.final_text == reply
    assert run.lived_name_check["fired"] is False and run.lived_name_check["reply_rewrites"] == []


@pytest.mark.asyncio
async def test_turn_with_no_household_names_is_untouched():
    reply = "The cabinet is cool tonight; I am here."
    run, _ = await _run(reply)
    assert run.final_text == reply
    assert run.lived_name_check == {"status": "ran", "aliases": 2, "digest_rewrites": [], "reply_rewrites": [],
                                    "fired": False}


@pytest.mark.asyncio
async def test_unreadable_aliases_leave_the_reply_and_say_so():
    reply = "Arturo Sol is asleep."
    run, _ = await _run(reply, aliases=[], status="unavailable")
    assert run.final_text == reply
    assert run.lived_name_check["status"] == "unavailable" and run.lived_name_check["fired"] is False


@pytest.mark.asyncio
async def test_memory_digest_and_core_page_are_rewritten_before_the_motor():
    capsule = GroundingCapsuleV1(memory_digest="- Juniper said Arturo naps by the crate.",
                                 continuity_digest="no names here")
    run, sent = await _run("He is napping.", capsule=capsule)
    assert sent.thought_event.grounding_capsule.memory_digest == "- Juniper said el Coco naps by the crate."
    assert sent.thought_event.grounding_capsule.continuity_digest == "no names here"
    assert run.lived_name_check["digest_rewrites"] == [{"current": "el Coco", "former": "Arturo", "count": 1}]
    assert run.lived_name_check["fired"] is True
    # The trace keeps what cortex-exec sent.
    assert "Arturo" in (run.memory_digest or "") or run.memory_digest is None


@pytest.mark.asyncio
async def test_degraded_passthrough_is_rewritten_too():
    run, _ = await _run("Arturo is snoring.", degraded=True)
    assert run.final_text == "el Coco is snoring."
    assert run.lived_name_check["reply_rewrites"][0]["former"] == "Arturo"


def test_gate_helper_rewrites_only_with_the_turns_aliases():
    from app.bus_listener import _gate_claims

    motor = HarnessMotorResult(draft_text="", grammar_receipts=[])
    assert _gate_claims("Arturo is here.", motor, "c") == "Arturo is here."
    motor.name_aliases = ALIASES
    assert _gate_claims("Arturo is here.", motor, "c") == "el Coco is here."
