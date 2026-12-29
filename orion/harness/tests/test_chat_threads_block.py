"""The threads block reaches the prompt whole, leaves a receipt, and backs a sentence in the last check without ever counting against one."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, patch

import pytest
from jinja2 import Environment

from orion.harness import finalize
from orion.harness.finalize import build_finalize_reflect_context, build_response_repair_context, run_finalize_reflection
from orion.harness.prefix import THREADS_BLOCK_BRIEF, compile_harness_prefix
from orion.harness.runner import HarnessRunner, threads_receipt
from orion.harness.tests.fixtures import make_appraisal, make_repair_overlay, make_thought
from orion.hub.turn_orchestrator import _success_frames
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import FinalizeReflectionV1, HarnessRepairOverlayV1, HarnessRunRequestV1, HarnessRunV1

BLOCK = 'THREADS WITH JUNIPER (kept up to 11:55, nothing waiting)\n- The dog\'s limp [aaaaaaaa]. Juniper owes you an answer since 11:40: "Which leg?"'
KEYS = ("chat_thread_ids", "chat_threads_sha256", "chat_threads_health", "chat_threads_hub")
IDS = ["aaaaaaaa-0000-4000-8000-000000000001"]
PROMPTS = Path(finalize.__file__).resolve().parents[1] / "cognition" / "prompts"


def _request(**kw: Any) -> HarnessRunRequestV1:
    return HarnessRunRequestV1(correlation_id="c-threads", thought_event=make_thought(), user_message="ok so back left",
                               permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(), **kw)


def _with_block(**kw: Any) -> HarnessRunRequestV1:
    return _request(chat_threads_block=BLOCK, chat_thread_ids=IDS, chat_threads_health="ok", **kw)


async def _run(request: HarnessRunRequestV1) -> tuple[Any, str]:
    seen: dict[str, Any] = {}

    async def _fcc(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        seen.update(kwargs)
        yield {"type": "final", "llm_response": "answer", "metadata": {"exit_code": 0}}

    with (patch("orion.harness.runner.publish_harness_run_step", AsyncMock()),
          patch("orion.harness.runner.read_last_tool_fetch", AsyncMock(return_value=None))):
        return await HarnessRunner(AsyncMock(), fcc_runner=_fcc).run(request), seen["prompt"]


@pytest.mark.asyncio
async def test_the_block_is_in_the_prompt_once_and_leaves_a_receipt() -> None:
    motor, prompt = await _run(_with_block())
    assert prompt.count(BLOCK) == 1 and THREADS_BLOCK_BRIEF in prompt
    assert motor.threads_receipt == {"chat_thread_ids": IDS, "chat_threads_sha256": hashlib.sha256(BLOCK.encode()).hexdigest(),
                                     "chat_threads_health": "ok"}


@pytest.mark.asyncio
async def test_no_block_means_no_receipt_and_the_prompt_as_it_was() -> None:
    motor, _ = await _run(_request())
    assert motor.threads_receipt is None
    plain = dict(repair_overlay=HarnessRepairOverlayV1(), user_message="hi", situation_prompt_fragment="Situation: x", prime_block="PRIME: y")
    from datetime import datetime, timezone

    now = datetime(2026, 3, 2, tzinfo=timezone.utc)
    assert compile_harness_prefix(make_thought(), now=now, **plain) == compile_harness_prefix(make_thought(), now=now, chat_threads_block=None, **plain)
    assert "THREADS WITH JUNIPER" not in compile_harness_prefix(make_thought(), now=now, **plain)


def test_a_block_that_was_changed_on_the_way_leaves_no_receipt(caplog) -> None:
    with caplog.at_level(logging.ERROR):
        assert threads_receipt(_with_block(), f"head\n{BLOCK[:-20]}\ntail") is None
    assert "chat_threads_not_in_prompt corr=c-threads" in caplog.text and "Which leg" not in caplog.text


def test_what_the_hub_said_it_did_is_kept_also_without_a_block() -> None:
    assert threads_receipt(_request(chat_threads_hub="off"), "p") == {"chat_threads_hub": "off"}
    assert threads_receipt(_with_block(chat_threads_hub="sent"), "p") == {"chat_threads_hub": "sent"}      # sent, and lost on the way
    whole = threads_receipt(_with_block(chat_threads_hub="sent"), f"p {BLOCK}")
    assert whole["chat_threads_hub"] == "sent" and whole["chat_threads_sha256"]


def test_a_record_says_that_it_knows_the_fields_also_when_they_are_empty() -> None:
    """And that it holds nothing in ``chat_threads_hub``, which is how the outage check knows a run that was never offered a block."""
    run = HarnessRunV1(correlation_id="c", final_text="x", finalize_ran=True, step_count=1, compliance_verdict="completed", grounding_status="grounded")
    stored = json.loads(json.dumps(run.model_dump(mode="json")))
    assert {k: stored[k] for k in KEYS} == dict.fromkeys(KEYS)


def test_an_older_hub_sends_no_block() -> None:
    wire = _request().model_dump(mode="json")
    for key in ("chat_threads_block", "chat_thread_ids", "chat_threads_health", "chat_threads_hub"):
        wire.pop(key)
    assert HarnessRunRequestV1.model_validate(wire).chat_threads_block is None


# --- the last check ------------------------------------------------------------------------------


def _reflect_context(notes: str | None = None, threads: str | None = None) -> dict[str, Any]:
    return build_finalize_reflect_context(
        correlation_id="c", draft_text="It was his back left leg.", thought=make_thought(), substrate_appraisal=make_appraisal(),
        repair_overlay=make_repair_overlay(), user_message="which leg was it?", situation_notes=notes, thread_notes=threads)


def _render(name: str, ctx: dict[str, Any]) -> str:
    return Environment(autoescape=False).from_string((PROMPTS / name).read_text()).render(**ctx)


def test_the_judge_reads_the_threads_under_their_own_heading_and_not_as_situation_notes() -> None:
    ctx = _reflect_context("Situation: midday.", BLOCK)
    assert "limp" not in ctx["situation_notes"]
    text = _render("harness_finalize_reflect.j2", ctx)
    assert text.count(BLOCK) == 1
    assert text.index("PERCEPTION CLAIMS CHECK") < text.index("THREAD NOTES") < text.index(BLOCK) < text.index("WORLD-CONTACT OPPORTUNITY")


def test_without_threads_the_judge_reads_what_it_read_before() -> None:
    ctx = _reflect_context("Situation: midday.")
    old = {k: v for k, v in ctx.items() if k != "thread_notes"}
    text = _render("harness_finalize_reflect.j2", ctx)
    assert text == _render("harness_finalize_reflect.j2", old) and "THREAD NOTES" not in text
    assert "for leaving notes unmentioned.\n\n\nWORLD-CONTACT" in text      # the same blank lines as before the section existed


def _reflection(verdict: str, notes: list[str]) -> FinalizeReflectionV1:
    a = make_appraisal()
    return FinalizeReflectionV1(correlation_id="c", thought_event_id="t", substrate_appraisal_id=a.molecule_id, draft_hash=a.draft_hash,
                                imperative="i", tone="t", strain_refs=[], alignment_verdict=verdict, alignment_notes=notes, strain_unresolved=False)


def test_the_repair_never_gets_the_threads_as_fact() -> None:
    ctx = build_response_repair_context(
        correlation_id="c", draft_text="It was his back left leg. The cat came by.", reflection=_reflection("misaligned", ["unsupported claim: the cat"]),
        user_message="u", situation_notes="Situation: no cat today.", thread_notes=BLOCK)
    assert "limp" not in json.dumps(ctx)
    text = _render("orion_response_repair.j2", ctx)
    assert "THREADS WITH JUNIPER" not in text and "earlier talk with Juniper" in text
    assert "earlier talk with Juniper" not in _render("orion_response_repair.j2", {**ctx, "threads_were_shown": False})


@pytest.mark.parametrize(("notes", "verdict", "left"), [
    (["thread: the notes say front right"], "aligned", []),                                                    # nothing else was wrong
    (["Thread: the notes say front right", "unsupported claim: the cat"], "misaligned", ["unsupported claim: the cat"]),
    (["unsupported claim: the cat"], "misaligned", ["unsupported claim: the cat"]),
    ([], "misaligned", []),                                                                                      # a verdict with no reason is not ours to lift
])
def test_a_thread_can_not_count_against_a_sentence(notes, verdict, left, caplog) -> None:
    with caplog.at_level(logging.INFO):
        got = finalize.without_thread_objections(_reflection("misaligned", notes), correlation_id="c-1")
    assert (got.alignment_verdict, got.alignment_notes) == (verdict, left)
    # What code did is on the record, so a lift is never counted as the judge agreeing.
    assert got.judge_verdict == ("misaligned" if verdict == "aligned" else None) and got.thread_notes_dropped == [n for n in notes if n not in left]
    assert ("finalize_thread_notes corr=c-1" in caplog.text) == any(n.lower().startswith("thread:") for n in notes)
    assert "front right" not in caplog.text


def test_a_camera_claim_stays_unsupported_when_only_a_thread_names_her() -> None:
    marked = _reflection("misaligned", ["thread: unsupported claim: the camera saw Rowan at noon; only the notes name Rowan"])
    got = finalize.without_thread_objections(marked, correlation_id="c-1")
    assert got.alignment_notes == ["unsupported claim: the camera saw Rowan at noon; only the notes name Rowan"] and finalize.needs_response_repair(got)
    asks_for_a_look = _reflection("misaligned", ["thread: nothing shows that the camera saw Rowan"]).model_copy(update={"recommended_tool": "look_at_camera"})
    assert finalize.without_thread_objections(asks_for_a_look, correlation_id="c-1").alignment_verdict == "misaligned"


@pytest.mark.asyncio
async def test_the_whole_check_keeps_the_reply_when_only_a_thread_disagrees() -> None:
    from orion.harness.finalize import needs_response_repair

    seen: dict[str, Any] = {}

    async def cortex(request: Any) -> dict[str, Any]:
        seen["ctx"] = request.context
        answer = {"imperative": "i", "tone": "t", "strain_refs": [], "alignment_notes": ["thread: the notes say front right"],
                  "alignment_verdict": "misaligned", "strain_unresolved": False, "world_contact_opportunity": False}
        return {"status": "success", "final_text": json.dumps(answer)}

    async def check(threads: str | None) -> FinalizeReflectionV1:
        with patch.object(finalize, "maybe_quick_lane_verdict", return_value=None):
            reflection, _, _ = await run_finalize_reflection(
                correlation_id="c", draft_text="It was his back left leg.", thought=make_thought(), substrate_appraisal=make_appraisal(),
                user_message="which leg?", cortex_client=cortex, situation_notes="Situation: midday.", thread_notes=threads)
        return reflection

    kept = await check(BLOCK)
    assert seen["ctx"]["thread_notes"] == BLOCK and not needs_response_repair(kept)
    assert needs_response_repair(await check(None))      # the same answer on a turn with no threads is a real objection


TOLD = "You told me it's his back left leg."
SHOWN = 'THREADS WITH JUNIPER (kept up to 11:55, nothing waiting)\n- The dog\'s limp [aaaaaaaa]. IN DOUBT: Juniper said "it is his back left leg" Open since 11:40, last touched 11:50.'
CAMERA = "unsupported claim: the camera saw him run at noon; notes say: nothing"


async def _chain(draft: str, notes: list[str], repaired: str, threads: str | None) -> tuple[Any, list[str], list[Any]]:
    """The whole last check, with the judge's and the repair's answers written here."""
    from orion.harness.finalize import run_harness_finalize_chain
    from orion.harness.runner import build_coalition_snapshot, build_draft_molecule

    asked: list[str] = []
    outcomes: list[Any] = []

    async def cortex(request: Any) -> dict[str, Any]:
        asked.append(request.plan.verb_name)
        if "repair" in request.plan.verb_name:
            return {"status": "success", "final_text": repaired}
        first = len([a for a in asked if "repair" not in a]) == 1
        # The judge may not write what code writes.
        answer = {"imperative": "i", "tone": "t", "strain_refs": [], "alignment_notes": notes if first else [], "alignment_verdict": "misaligned" if first else "aligned",
                  "strain_unresolved": False, "judge_verdict": "aligned", "thread_notes_dropped": ["x"], "thread_sentences_lost": 9, "thread_sentences_lost_text": ["made up"]}
        return {"status": "success", "final_text": json.dumps(answer)}

    async def substrate(_: Any) -> Any:
        return make_appraisal(surprise_level=0.25)

    async def outcome(molecule: Any, **_: Any) -> None:
        outcomes.append(molecule)

    thought = make_thought()
    chain = await run_harness_finalize_chain(
        correlation_id="c", draft_text=draft, thought=thought, grammar_receipts=[], repair_overlay=make_repair_overlay(), user_message="how is he?",
        draft_molecule=build_draft_molecule(correlation_id="c", thought=thought, draft_text=draft, grammar_receipts=[], coalition_snapshot=build_coalition_snapshot(thought),
                                            repair_overlay=make_repair_overlay()),
        voice_contract=None, cortex_client=cortex, substrate_client=substrate, situation_notes="Situation: midday.", thread_notes=threads, outcome_publish_fn=outcome)
    return chain, asked, outcomes


@pytest.mark.asyncio
async def test_a_lifted_verdict_is_on_the_record_and_the_judge_can_not_write_it() -> None:
    chain, asked, outcomes = await _chain(TOLD, ["thread: the notes say front right"], "Is he resting?", SHOWN)
    assert chain.final_text == TOLD and not any("repair" in a for a in asked)
    got = chain.reflection
    assert (got.alignment_verdict, got.judge_verdict, got.thread_notes_dropped) == ("aligned", "misaligned", ["thread: the notes say front right"])
    assert (got.thread_sentences_lost, got.thread_sentences_lost_text) == (0, [])
    assert [o.judge_verdict for o in outcomes] == ["misaligned"]
    plain, _, _ = await _chain(TOLD, [CAMERA], "Is he resting?", None)
    assert plain.reflection.judge_verdict is None and plain.reflection.thread_notes_dropped == []


@pytest.mark.asyncio
@pytest.mark.parametrize("draft", ["You said it is his back left leg.", "You said it is his back left leg and the camera agrees.", "I asked the camera and it is his back left leg."])
async def test_the_words_of_a_thread_never_lift_an_unsupported_claim(draft) -> None:
    """The first may be false too: she may have said "I doubt it is his back left leg", and the keeper kept a piece."""
    chain, asked, _ = await _chain(draft, [f"unsupported claim: {draft}; notes say: nothing"], "Is he resting?", SHOWN)
    assert any("repair" in a for a in asked) and chain.final_text == "Is he resting?" and chain.reflection.judge_verdict is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("repaired", "lost"), [("Is he resting?", 1), ("You told me it's his back left leg. Is he resting?", 0)])
async def test_a_repair_that_takes_out_the_past_with_something_else_leaves_a_mark(repaired, lost, caplog) -> None:
    with caplog.at_level(logging.INFO):
        chain, asked, _ = await _chain(f"{TOLD} The camera saw him run at noon.", [CAMERA], repaired, SHOWN)
    assert any("repair" in a for a in asked) and chain.final_text == repaired
    assert chain.reflection.thread_sentences_lost == lost and f"repair_thread_sentences corr=c lost={lost}" in caplog.text and "back left" not in caplog.text
    # What was lost can be printed back from the turn's own record, as it is stored (Orion's third review of PR #6037, question 3).
    stored = json.loads(HarnessRunV1(correlation_id="c", final_text=chain.final_text, finalize_ran=True, step_count=1, grounding_status="grounded",
                                     compliance_verdict="completed", reflection=chain.reflection).model_dump_json())
    assert stored["reflection"]["thread_sentences_lost_text"] == ([TOLD] if lost else [])
    # The chat frames never hold the draft, so not its lost sentences either.
    frames = _success_frames(HarnessRunV1(**stored), correlation_id="c")
    assert "thread_sentences_lost" in json.dumps(frames) and TOLD not in json.dumps([f for f in frames if f["type"] == "reflection"])
