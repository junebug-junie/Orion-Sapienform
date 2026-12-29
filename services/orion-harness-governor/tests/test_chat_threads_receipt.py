"""The governor puts the threads receipt on every record a motor stands behind, and gives the last check the block as notes of its own."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app import bus_listener
from app.bus_listener import _hydrated_definition_kwargs
from orion.harness.runner import HarnessMotorResult, build_coalition_snapshot, build_draft_molecule, threads_receipt
from orion.harness.tests.fixtures import make_repair_overlay, make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1

BLOCK = "THREADS WITH JUNIPER (kept up to 11:55, nothing waiting)\n- The dog's limp [aaaaaaaa]."


@pytest.mark.asyncio
@pytest.mark.parametrize("shown", [True, False])
async def test_the_stored_record_has_the_receipt_and_the_judge_has_the_block_that_orion_was_shown(shown) -> None:
    thought = make_thought()
    req = HarnessRunRequestV1(correlation_id="c-t", thought_event=thought, user_message="hi", permissions=ContextExecPermissionV1(),
                              answer_contract=AnswerContract(), situation_prompt_fragment="Situation: midday.",
                              chat_threads_block=BLOCK, chat_thread_ids=["t-1"], chat_threads_health="ok", chat_threads_hub="sent")
    draft = build_draft_molecule(correlation_id="c-t", thought=thought, draft_text="a draft", grammar_receipts=[],
                                 coalition_snapshot=build_coalition_snapshot(thought), repair_overlay=make_repair_overlay())
    motor = HarnessMotorResult(draft_text="a draft", grammar_receipts=[], step_count=1, exit_code=0, draft_molecule=draft,
                               threads_receipt=threads_receipt(req, f"head\n{BLOCK}\ntail" if shown else "head\ntail"))
    seen: dict = {}

    async def chain(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop after argument capture")

    bus = AsyncMock()
    with (patch.object(bus_listener, "HarnessRunner", return_value=AsyncMock(run=AsyncMock(return_value=motor))),
          patch.object(bus_listener, "run_harness_finalize_chain", chain)):
        await bus_listener.handle_harness_run_request(bus, req, reply_to="orion:harness:run:result:c-t")
    assert seen["thread_notes"] == (BLOCK if shown else None) and seen["situation_notes"] == "Situation: midday."
    stored = next(c.args[1].payload for c in bus.publish.await_args_list if c.args[0] == bus_listener.settings.channel_harness_run_artifact)
    stored = json.loads(json.dumps(stored))
    assert stored["chat_threads_hub"] == "sent"      # so a block that was lost on the way shows as lost
    if shown:
        assert (stored["chat_thread_ids"], stored["chat_threads_health"]) == (["t-1"], "ok") and len(stored["chat_threads_sha256"]) == 64
    else:
        assert stored["chat_threads_sha256"] is None


def test_a_resumed_session_claims_no_receipt() -> None:
    receipt = {"chat_thread_ids": [], "chat_threads_sha256": "a", "chat_threads_health": "quiet"}
    record = {"requested_session_id": "s", "reported_session_id": "s", "continued": True, "resume_requested": True, "result_is_error": None,
              "resume_key": "run-1", "generation": 2, "reason": "r", "resumes": 1, "plan_session_id": "s", "drives": 2, "carry_chars": 0}
    fresh = _hydrated_definition_kwargs(SimpleNamespace(threads_receipt=receipt, session_continuation={**record, "reported_session_id": "another"}))
    again = _hydrated_definition_kwargs(SimpleNamespace(threads_receipt=receipt, session_continuation=record))
    assert fresh["chat_threads_sha256"] == "a"
    assert "session_continuation" in again and "chat_threads_sha256" not in again
