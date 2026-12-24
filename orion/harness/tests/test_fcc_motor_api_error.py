"""A model call that failed is a failed turn, never Orion's reply.

Claude Code writes "API Error: ..." in place of an answer and exits 1. On 2026-12-15 (turn 50674926) that line was finalized
and saved as what Orion said. For a durable chat message it would also end the message, where a GPU refusal has to wait."""

from __future__ import annotations

import json
from typing import Any

import pytest

from orion.harness import fcc_motor as motor
from orion.harness.tests.test_fcc_motor_cancel import _FakeProc, _patch_spawn
from orion.hub.chat_turn_path import refused_for_no_gpu

REFUSED = ("API Error: 503 GPU pool could not place route 'agent': {}. This is a server-side issue, usually temporary — try again "
           "in a moment. If it persists, check your inference gateway (llm-gateway:8210).")


async def _last(monkeypatch: pytest.MonkeyPatch, text: str, *, exit_code: int = 1, before: tuple = (),
                model: str = "<synthetic>") -> dict[str, Any]:
    lines = [*before, {"type": "assistant", "message": {"model": model, "content": [{"type": "text", "text": text}]}},
             {"type": "result", "subtype": "success", "is_error": exit_code != 0, "result": text}]
    _patch_spawn(monkeypatch, _FakeProc([json.dumps(line) for line in lines], returncode=exit_code))
    return [event async for event in motor.run_fcc_turn(
        prompt="hi", correlation_id="corr-api-error", workspace="/tmp", fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok", claude_bin="claude", timeout_sec=5.0)][-1]


@pytest.mark.parametrize("exit_code", [0, 1])
@pytest.mark.parametrize("reason", ["shed:cabinet_hot", "hold_not_granted:released", "pool_unreachable"])
@pytest.mark.asyncio
async def test_a_refused_model_call_says_no_gpu_and_leaves_no_draft(monkeypatch, reason, exit_code):
    event = await _last(monkeypatch, REFUSED.format(reason), exit_code=exit_code)
    assert (event["type"], event["error_code"]) == ("error", "gpu_pool_unavailable")
    assert not event.get("llm_response") and reason in event["error"]
    # The turn record keeps only the code: orion-durable-runs waits for a card on it.
    assert refused_for_no_gpu(event["error_code"])


@pytest.mark.parametrize("before, served", [
    ((), None),
    (({"type": "assistant", "message": {"model": "qwen", "content": [{"type": "text", "text": "Let me look."}]}},), "qwen")])
@pytest.mark.asyncio
async def test_a_refused_turn_says_whether_a_model_answered_before(monkeypatch, before, served):
    event = await _last(monkeypatch, REFUSED.format("hold_not_granted:released"), before=before)
    assert event["error_code"] == "gpu_pool_unavailable" and event["metadata"]["fcc_served_model"] == served


@pytest.mark.asyncio
async def test_a_subagents_text_after_the_failed_call_does_not_make_it_orions_words(monkeypatch):
    lines = [{"type": "assistant", "message": {"model": "<synthetic>", "content": [{"type": "text", "text": REFUSED}]}},
             {"type": "assistant", "parent_tool_use_id": "t1",
              "message": {"model": "qwen", "content": [{"type": "text", "text": "Found it."}]}},
             {"type": "result", "subtype": "success", "is_error": True, "result": REFUSED}]
    _patch_spawn(monkeypatch, _FakeProc([json.dumps(line) for line in lines], returncode=1))
    event = [event async for event in motor.run_fcc_turn(
        prompt="hi", correlation_id="corr-api-error", workspace="/tmp", fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok", claude_bin="claude", timeout_sec=5.0)][-1]
    assert event["error_code"] == "gpu_pool_unavailable" and not event.get("llm_response")


@pytest.mark.parametrize("text", ["API Error: 500 Internal server error", REFUSED.format("min_ctx_exceeds_class:32768")])
@pytest.mark.asyncio
async def test_another_failed_call_is_a_failure_that_waiting_does_not_cure(monkeypatch, text):
    event = await _last(monkeypatch, text)
    assert (event["type"], event["error_code"]) == ("error", "fcc_provider_error") and not event.get("llm_response")


@pytest.mark.parametrize("text, exit_code, kind", [
    ("The reply said API Error: 503 GPU pool could not place route 'agent'.", 0, "final"),
    ("The reply said API Error: 503 GPU pool could not place route 'agent'.", 1, "error"),
    ("API Error: 500 is what the log shows.", 0, "final"),
    ("API Error: 500 is what the log shows.", 1, "error"),
    (REFUSED.format("shed:cabinet_hot") + " That line is what I would check first.", 0, "final"),
    (REFUSED.format("shed:cabinet_hot") + " That line is what I would check first.", 1, "error")])
@pytest.mark.asyncio
async def test_what_orion_writes_about_an_error_is_kept(monkeypatch, text, exit_code, kind):
    event = await _last(monkeypatch, text, exit_code=exit_code, model="qwen")
    assert event["type"] == kind and event["llm_response"] == text


# The stored day letters of 2026-12-22 and 12-23 (sessions b3373e5d, 24ba4c8e) were written from this line.
OUTPUT_CAP = ("API Error: Claude's response exceeded the 16384 output token maximum. To configure this behavior, set the "
              "CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable.")


@pytest.mark.asyncio
async def test_an_error_line_with_no_status_code_is_a_failed_turn_with_no_draft(monkeypatch):
    thinking = ({"type": "assistant", "message": {"model": "deep.thinker.v1", "content": [
        {"type": "thinking", "thinking": "I need to write the letter."}]}},)
    event = await _last(monkeypatch, OUTPUT_CAP, before=thinking)
    assert (event["type"], event["error_code"]) == ("error", "fcc_provider_error")
    assert not event.get("llm_response") and "output token maximum" in event["error"]


@pytest.mark.asyncio
async def test_a_model_that_opens_with_that_line_is_quoting_it(monkeypatch):
    text = OUTPUT_CAP + " That is what the log says."
    event = await _last(monkeypatch, text, model="qwen")
    assert event["llm_response"] == text


@pytest.mark.asyncio
async def test_an_error_line_in_a_turn_with_no_assistant_text_is_the_clis_own(monkeypatch):
    result = {"type": "result", "subtype": "success", "is_error": True, "result": OUTPUT_CAP}
    _patch_spawn(monkeypatch, _FakeProc([json.dumps(result)], returncode=1))
    event = [e async for e in motor.run_fcc_turn(
        prompt="hi", correlation_id="c", workspace="/tmp", fcc_server_url="http://127.0.0.1:8082",
        auth_token="tok", claude_bin="claude", timeout_sec=5.0)][-1]
    assert event["error_code"] == "fcc_provider_error" and not event.get("llm_response")
