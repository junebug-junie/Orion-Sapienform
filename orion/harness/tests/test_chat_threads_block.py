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
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import FinalizeReflectionV1, HarnessRepairOverlayV1, HarnessRunRequestV1, HarnessRunV1

BLOCK = 'THREADS WITH JUNIPER (kept up to 11:55, nothing waiting)\n- The dog\'s limp [aaaaaaaa]. Juniper owes you an answer since 11:40: "Which leg?"'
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


def test_a_record_says_that_it_knows_the_fields_also_when_they_are_empty() -> None:
    """The outage check tells "no receipt" from "a governor that never heard of receipts" by the key."""
    run = HarnessRunV1(correlation_id="c", final_text="x", finalize_ran=True, step_count=1, compliance_verdict="completed", grounding_status="grounded")
    stored = json.loads(json.dumps(run.model_dump(mode="json")))
    assert {k: stored[k] for k in ("chat_thread_ids", "chat_threads_sha256", "chat_threads_health")} == dict.fromkeys(
        ("chat_thread_ids", "chat_threads_sha256", "chat_threads_health"))


def test_an_older_hub_sends_no_block() -> None:
    wire = _request().model_dump(mode="json")
    for key in ("chat_threads_block", "chat_thread_ids", "chat_threads_health"):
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
