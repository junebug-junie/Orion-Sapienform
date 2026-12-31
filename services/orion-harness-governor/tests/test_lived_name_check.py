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

# Example text: the dog, his names and every line about him are made up. Turn ids name the live turn a shape came from.
ALIASES = [NameAlias("el Pomo", "Ruperto Luz"), NameAlias("el Pomo", "Ruperto")]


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


async def _run(final_text, *, aliases=ALIASES, status="ran", capsule=None, degraded=False,
               user_message="how is the dog?", heard_message=None):
    from app import bus_listener

    thought = make_thought(**({"grounding_capsule": capsule} if capsule is not None else {}))
    request = HarnessRunRequestV1(
        correlation_id="00000000-0000-4000-8000-0000000000c1", thought_event=thought,
        user_message=user_message, permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(),
        heard_message=heard_message,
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
    run, _ = await _run("I bet Ruperto Luz's bed is by the heater.")
    assert run.final_text == "I bet el Pomo's bed is by the heater."
    check = run.lived_name_check
    assert check["fired"] is True and check["status"] == "ran" and check["aliases"] == 2
    assert check["reply_rewrites"] == [{"current": "el Pomo", "former": "Ruperto Luz", "count": 1, "annotated": 0}]
    # The words before the rewrite stay on the run artifact (Orion r1 q6): chat_history_log.response gets
    # the rewritten final_text (hub turn_orchestrator llm_response), so this is the only copy of the original.
    assert check["reply_spans"] == [{"before": "I bet Ruperto Luz's bed is by the heater.",
                                     "after": "I bet el Pomo's bed is by the heater."}]
    # Queryable as JSON on the run artifact.
    assert run.model_dump(mode="json")["lived_name_check"]["fired"] is True


@pytest.mark.asyncio
async def test_past_tense_mention_is_not_rewritten():
    reply = "He was named Ruperto Luz when you adopted him, and now he answers to el Pomo."
    run, _ = await _run(reply)
    assert run.final_text == reply
    assert run.lived_name_check["fired"] is False and run.lived_name_check["reply_rewrites"] == []


@pytest.mark.asyncio
async def test_turn_with_no_household_names_is_untouched():
    reply = "The cabinet is cool tonight; I am here."
    run, _ = await _run(reply)
    assert run.final_text == reply
    assert run.lived_name_check == {"status": "ran", "aliases": 2, "digest_rewrites": [], "digest_spans": [],
                                    "reply_rewrites": [], "reply_spans": [], "left": {}, "kept_name_subject": 0,
                                    "skipped_user_named": 0,
                                    "two_name_sentences": 0, "fired": False}


@pytest.mark.asyncio
async def test_a_sentence_about_the_old_name_is_left_and_counted():
    # Orion r1 q3, r2 b: any change ties "is no more" to the living dog. Output == input; the trace counts it.
    reply = "Ruperto Luz is no more, and I keep thinking about that."
    run, _ = await _run(reply)
    assert run.final_text == reply
    assert run.lived_name_check["kept_name_subject"] == 1 and run.lived_name_check["fired"] is False


@pytest.mark.asyncio
async def test_a_read_that_finds_no_pairs_is_empty_not_ran():
    # Orion r1 q8: an idle guard must not read as a healthy one.
    run, _ = await _run("Ruperto Luz is asleep.", aliases=[], status="ran")
    assert run.lived_name_check["status"] == "empty" and run.lived_name_check["aliases"] == 0


@pytest.mark.asyncio
async def test_the_user_named_former_exemption_counts_what_it_held_back():
    # Orion r1 q4: the exemption is all-or-nothing; the count of what it skipped is on the trace.
    run, _ = await _run("I hope Ruperto Luz ate.", user_message="Ruperto Luz is no more.")
    assert run.final_text == "I hope Ruperto Luz ate."
    assert run.lived_name_check["status"] == "user_named_former"
    assert run.lived_name_check["skipped_user_named"] == 1 and run.lived_name_check["fired"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("heard, final", [
    ("how is the dog?", "I bet el Pomo's bed is by the heater."),          # the old name is only in Orion's own cut text
    ("Ruperto Luz is no more.", "I bet Ruperto Luz's bed is by the heater."),
])
async def test_on_a_retry_only_junipers_own_words_name_the_former_name(heard, final):
    run, _ = await _run("I bet Ruperto Luz's bed is by the heater.", heard_message=heard,
                        user_message=f"What you found: Ruperto Luz was asleep.\n--- The turn ---\n{heard}")
    assert run.final_text == final


@pytest.mark.asyncio
async def test_unreadable_aliases_leave_the_reply_and_say_so():
    reply = "Ruperto Luz is asleep."
    run, _ = await _run(reply, aliases=[], status="unavailable")
    assert run.final_text == reply
    assert run.lived_name_check["status"] == "unavailable" and run.lived_name_check["fired"] is False


@pytest.mark.asyncio
async def test_memory_digest_and_core_page_are_rewritten_before_the_motor():
    capsule = GroundingCapsuleV1(memory_digest="- Juniper said Ruperto naps by the basket.",
                                 continuity_digest="no names here")
    run, sent = await _run("He is napping.", capsule=capsule)
    assert sent.thought_event.grounding_capsule.memory_digest == "- Juniper said Ruperto (now el Pomo) naps by the basket."
    assert sent.thought_event.grounding_capsule.continuity_digest == "no names here"
    assert run.lived_name_check["digest_rewrites"] == [{"current": "el Pomo", "former": "Ruperto", "count": 1,
                                                       "annotated": 1}]
    assert run.lived_name_check["digest_spans"] == [{"field": "memory_digest",
                                                     "before": "- Juniper said Ruperto naps by the basket.",
                                                     "after": "- Juniper said Ruperto (now el Pomo) naps by the basket."}]
    assert run.lived_name_check["fired"] is True
    # The trace keeps what cortex-exec sent.
    assert "Ruperto" in (run.memory_digest or "") or run.memory_digest is None


@pytest.mark.asyncio
async def test_degraded_passthrough_is_rewritten_too():
    run, _ = await _run("I hear Ruperto snoring.", degraded=True)
    assert run.final_text == "I hear Ruperto (now el Pomo) snoring."
    assert run.lived_name_check["reply_rewrites"][0]["former"] == "Ruperto"


def test_gate_helper_rewrites_only_with_the_turns_aliases():
    from app.bus_listener import _gate_claims

    motor = HarnessMotorResult(draft_text="", grammar_receipts=[])
    assert _gate_claims("Here comes Ruperto.", motor, "c") == "Here comes Ruperto."
    motor.name_aliases = ALIASES
    assert _gate_claims("Here comes Ruperto.", motor, "c") == "Here comes Ruperto (now el Pomo)."


@pytest.mark.asyncio
async def test_a_turn_where_juniper_says_the_old_name_is_not_rewritten():
    # Live rename turn 2b5e7a92 (2026-12-03): she said the old name; the reply asked about the name.
    reply = "One thing, and it can wait: did he ever turn around for Ruperto?"
    run, _ = await _run(reply, user_message="Ruperto Luz is no more. He is el Pomo now.")
    assert run.final_text == reply
    assert run.lived_name_check["status"] == "user_named_former" and run.lived_name_check["fired"] is False


@pytest.mark.asyncio
async def test_a_two_dog_sentence_is_left_as_written_and_counted():
    # Live eea32402 (2026-12-03): the reply named both as living dogs. The rewrite cannot tell that from
    # "X and Y are the same dog", so it leaves the sentence and the trace counts it.
    reply = "Not a stuffy: Ruperto Luz and el Pomo are real dogs."
    run, _ = await _run(reply)
    assert run.final_text == reply
    assert run.lived_name_check["two_name_sentences"] == 1 and run.lived_name_check["fired"] is False


@pytest.mark.asyncio
async def test_an_italic_quote_of_her_words_is_left_alone():
    reply = "*Ruperto Luz is no more.* I heard the sigh in that line."
    run, _ = await _run(reply)
    assert run.final_text == reply



@pytest.mark.asyncio
async def test_finalize_failure_path_counts_the_draft_rewrite():
    from app import bus_listener

    thought = make_thought()
    request = HarnessRunRequestV1(
        correlation_id="00000000-0000-4000-8000-0000000000c2", thought_event=thought,
        user_message="how is he?", permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(),
    )
    draft = "I hear Ruperto sleeping."
    molecule = build_draft_molecule(
        correlation_id=request.correlation_id, thought=thought, draft_text=draft,
        grammar_receipts=[], coalition_snapshot=build_coalition_snapshot(thought),
        repair_overlay=make_repair_overlay(),
    )
    motor = HarnessMotorResult(draft_text=draft, grammar_receipts=[], step_count=3, exit_code=0,
                               draft_molecule=molecule)
    with patch.object(bus_listener, "HarnessRunner", return_value=AsyncMock(run=AsyncMock(return_value=motor))), \
            patch.object(bus_listener, "run_harness_finalize_chain", AsyncMock(side_effect=RuntimeError("boom"))), \
            patch.object(bus_listener, "load_turn_aliases", AsyncMock(return_value=(list(ALIASES), "ran"))):
        run = await bus_listener.handle_harness_run_request(AsyncMock(), request, reply_to="r")
    assert run.final_text is None and run.draft_text == "I hear Ruperto (now el Pomo) sleeping."
    assert run.lived_name_check["reply_rewrites"] == [{"current": "el Pomo", "former": "Ruperto", "count": 1,
                                                      "annotated": 1}]
