from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, patch

import pytest

from orion.harness.operator_brief import HARNESS_RESPOND_TO_TASK
from orion.harness.runner import HarnessMotorResult, HarnessRunner, build_harness_prompt
from orion.harness.tests.fixtures import make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import GrammarReceiptV1, HarnessRunRequestV1
from orion.schemas.gpu_pool import GpuLeaseRefV1


async def _mock_fcc_runner(**_: Any) -> AsyncIterator[dict[str, Any]]:
    yield {
        "type": "step",
        "step": {
            "type": "assistant",
            "raw": {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "tool_use", "name": "Read", "input": {}},
                    ]
                },
            },
        },
    }
    yield {"type": "final", "llm_response": "internal draft answer", "metadata": {"exit_code": 0}}


@pytest.mark.asyncio
async def test_harness_runner_surfaces_fcc_error_code() -> None:
    async def _error_runner(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {
            "type": "error",
            "error": "fcc turn timed out after 120.0s",
            "error_code": "fcc_timeout",
        }

    request = HarnessRunRequestV1(
        correlation_id="c-timeout",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    runner = HarnessRunner(AsyncMock(), fcc_runner=_error_runner)
    result = await runner.run(request)

    assert result.draft_text == ""
    assert result.compliance_verdict == "failed"
    assert result.grounding_status == "fcc_timeout"


@pytest.mark.asyncio
async def test_harness_runner_collects_grammar_receipts_and_draft() -> None:
    thought = make_thought()
    request = HarnessRunRequestV1(
        correlation_id="c-runner",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    bus = AsyncMock()
    runner = HarnessRunner(bus, fcc_runner=_mock_fcc_runner)

    result = await runner.run(request)

    assert result.draft_text == "internal draft answer"
    assert result.step_count == 1
    assert len(result.grammar_receipts) == 1
    assert result.grammar_receipts[0].tool_name == "Read"
    assert result.draft_molecule is not None
    assert result.draft_molecule.draft_text == "internal draft answer"
    assert result.compliance_verdict == "completed"


@pytest.mark.asyncio
async def test_the_run_record_names_the_definition_the_capsule_hydrated(caplog) -> None:
    from orion.harness.tests.test_core_page_relationship_block import make_grounding_capsule

    capsule = make_grounding_capsule().model_copy(update={
        "provenance": {
            **make_grounding_capsule().provenance,
            "self_definition": {"entry_id": "self-definition:abc", "version": 116},
            "self_definition_status": "cached_after_read_failure",
            "self_definition_read_error": "unreachable",
        },
    })
    thought = make_thought().model_copy(update={"grounding_capsule": capsule})
    request = HarnessRunRequestV1(
        correlation_id="c-def", thought_event=thought, user_message="hi",
        permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(),
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=_mock_fcc_runner).run(request)
    assert result.self_definition_entry_id == "self-definition:abc"
    assert result.self_definition_hydrated_version == 116
    assert result.self_definition_status == "cached_after_read_failure"
    assert result.self_definition_read_error == "unreachable"
    assert "self_definition_read_degraded corr=c-def status=cached_after_read_failure error=unreachable" in caplog.text


@pytest.mark.asyncio
async def test_the_run_record_says_whether_orions_own_pronouns_reached_the_prompt(monkeypatch) -> None:
    """PR #5260, Orion's review Q4 and Q5: Hub's stored prompt is Hub's own build, so the governor reports its own."""
    from orion.harness import prefix
    from orion.harness.tests.test_core_page_relationship_block import make_grounding_capsule

    async def run() -> tuple:
        thought = make_thought()
        thought = thought.model_copy(update={"grounding_capsule": make_grounding_capsule()})
        request = HarnessRunRequestV1(correlation_id="c-own", thought_event=thought, user_message="hi",
                                      permissions=ContextExecPermissionV1(), answer_contract=AnswerContract())
        result = await HarnessRunner(AsyncMock(), fcc_runner=_mock_fcc_runner).run(request)
        return result.lived_block["own_pronouns"], result.lived_block["own_pronouns_line"]

    assert await run() == ("in_prompt", prefix.own_pronouns_line())
    monkeypatch.setattr(prefix, "own_pronouns_line", lambda: None)
    assert await run() == ("missing", None)


@pytest.mark.asyncio
async def test_a_pronoun_report_fault_and_a_gist_report_fault_do_not_hide_each_other(monkeypatch, caplog) -> None:
    """PR #5260 round 2, Q3."""
    from orion.harness import runner as runner_mod

    async def run() -> dict:
        request = HarnessRunRequestV1(correlation_id="c-own", thought_event=make_thought(), user_message="hi",
                                      permissions=ContextExecPermissionV1(), answer_contract=AnswerContract())
        return (await HarnessRunner(AsyncMock(), fcc_runner=_mock_fcc_runner).run(request)).lived_block

    def boom(*_a, **_k):
        raise RuntimeError("boom")

    with monkeypatch.context() as m:
        m.setattr(runner_mod, "own_pronouns_report", boom)
        report = await run()
        assert "skew" in report and "own_pronouns" not in report
        assert "own_pronouns_report_failed" in caplog.text and "lived_block_report_failed" not in caplog.text
    caplog.clear()
    monkeypatch.setattr(runner_mod, "lived_block_report", boom)
    report = await run()
    assert "skew" not in report and "own_pronouns" in report
    assert "lived_block_report_failed" in caplog.text and "own_pronouns_report_failed" not in caplog.text


@pytest.mark.asyncio
async def test_harness_runner_threads_request_mode_into_grammar_collector() -> None:
    """The actual fix, 2026-09-03: HarnessRunRequestV1.mode (new, optional)
    must reach HarnessGrammarCollector's own mode field, which
    record_request_received() used to hardcode as "orion" regardless of the
    real caller -- caught live via a real Hub Agent-mode turn's grammar
    trace."""
    captured: dict[str, Any] = {}
    import orion.harness.runner as runner_module

    real_collector_cls = runner_module.HarnessGrammarCollector

    def _spy_collector(**kwargs: Any):
        captured.update(kwargs)
        return real_collector_cls(**kwargs)

    thought = make_thought()
    request = HarnessRunRequestV1(
        correlation_id="c-agent-mode",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        mode="agent",
    )
    bus = AsyncMock()
    runner = HarnessRunner(bus, fcc_runner=_mock_fcc_runner)

    with patch.object(runner_module, "HarnessGrammarCollector", _spy_collector):
        await runner.run(request)

    assert captured.get("mode") == "agent"


@pytest.mark.asyncio
async def test_harness_runner_defaults_grammar_collector_mode_to_orion_when_request_lacks_it() -> None:
    """Backward compat: HarnessRunRequestV1.mode is new and optional
    (defaults to None when the caller doesn't set it, e.g. a request built
    by an older Hub build that predates this field) -- runner.py's
    getattr(request, "mode", None) read must fall back to "orion", not pass
    None straight through to the collector."""
    captured: dict[str, Any] = {}
    import orion.harness.runner as runner_module

    real_collector_cls = runner_module.HarnessGrammarCollector

    def _spy_collector(**kwargs: Any):
        captured.update(kwargs)
        return real_collector_cls(**kwargs)

    thought = make_thought()
    request = HarnessRunRequestV1(
        correlation_id="c-no-mode",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    bus = AsyncMock()
    runner = HarnessRunner(bus, fcc_runner=_mock_fcc_runner)

    with patch.object(runner_module, "HarnessGrammarCollector", _spy_collector):
        await runner.run(request)

    assert captured.get("mode") == "orion"


@pytest.mark.asyncio
async def test_harness_runner_surfaces_fcc_served_model_from_final_metadata() -> None:
    """A "final" event's metadata.fcc_served_model (the real backend model the
    CLI's stream-json events echoed back, per fcc_motor.py's
    _served_model_from_assistant) should reach HarnessMotorResult -- distinct
    from HarnessRunRequestV1.fcc_model_label, which is only the requested
    ~/.fcc/.env route alias.
    """

    async def _served_model_runner(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {
            "type": "final",
            "llm_response": "internal draft answer",
            "metadata": {
                "exit_code": 0,
                "fcc_model_label": "MODEL_SONNET",
                "fcc_served_model": "/models/gguf/Qwen_Qwen3-8B-Q4_K_M.gguf",
            },
        }

    request = HarnessRunRequestV1(
        correlation_id="c-served-model",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=_served_model_runner).run(request)

    assert result.fcc_served_model == "/models/gguf/Qwen_Qwen3-8B-Q4_K_M.gguf"


@pytest.mark.asyncio
async def test_harness_runner_fcc_served_model_defaults_none_when_discovery_absent() -> None:
    """No "fcc_served_model" key in the final event's metadata (e.g. a backend
    that never echoed a model, or discovery never firing) must not crash and
    must leave the field None so callers fall back to fcc_model_label.
    """
    request = HarnessRunRequestV1(
        correlation_id="c-no-served-model",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=_mock_fcc_runner).run(request)

    assert result.fcc_served_model is None
    assert result.session_continuation is None


@pytest.mark.asyncio
async def test_harness_runner_keeps_session_continuation_from_final_and_error() -> None:
    """A killed turn often has an empty draft. That return path must still carry the record."""

    async def _continued(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {
            "type": "final",
            "llm_response": "picked up",
            "metadata": {
                "exit_code": 0,
                "session_continuation": {
                    "requested_session_id": "sid-asked",
                    "reported_session_id": "sid-asked",
                    "continued": True,
                    "resume_requested": True,
                    "result_is_error": False,
                    "resume_key": "run-cont",
                    "generation": 0,
                    "reason": "resumed_after_running",
                    "resumes": 1,
                    "plan_session_id": "sid-asked",
                    "drives": 1,
                    "carry_chars": 0,
                },
            },
        }

    async def _killed(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {
            "type": "error",
            "error": "claude exited with code -9",
            "error_code": "fcc_nonzero_exit",
            "llm_response": "",
            "metadata": {
                "exit_code": -9,
                "session_continuation": {
                    "requested_session_id": "sid-asked",
                    "reported_session_id": None,
                    "continued": False,
                    "resume_requested": True,
                    "result_is_error": None,
                    "resume_key": "run-cont",
                    "generation": 0,
                    "reason": "resumed_after_running",
                    "resumes": 1,
                    "plan_session_id": "sid-asked",
                    "drives": 1,
                },
            },
        }

    def _request(corr: str) -> HarnessRunRequestV1:
        return HarnessRunRequestV1(
            correlation_id=corr,
            thought_event=make_thought(),
            user_message="hello",
            permissions=ContextExecPermissionV1(),
            answer_contract=AnswerContract(),
        )

    continued = await HarnessRunner(AsyncMock(), fcc_runner=_continued).run(_request("c-continued"))
    killed = await HarnessRunner(AsyncMock(), fcc_runner=_killed).run(_request("c-killed"))
    assert continued.session_continuation == {
        "requested_session_id": "sid-asked",
        "reported_session_id": "sid-asked",
        "continued": True,
        "resume_requested": True,
        "result_is_error": False,
        "resume_key": "run-cont",
        "generation": 0,
        "reason": "resumed_after_running",
        "resumes": 1,
        "plan_session_id": "sid-asked",
        "drives": 1,
        "carry_chars": 0,
    }
    assert killed.draft_text == ""
    assert killed.session_continuation == {
        "requested_session_id": "sid-asked",
        "reported_session_id": None,
        "continued": False,
        "resume_requested": True,
        "result_is_error": None,
        "resume_key": "run-cont",
        "generation": 0,
        "reason": "resumed_after_running",
        "resumes": 1,
        "plan_session_id": "sid-asked",
        "drives": 1,
        "carry_chars": None,
    }


@pytest.mark.asyncio
async def test_harness_runner_threads_served_model_probe_into_prompt() -> None:
    """The pre-turn self-context probe (orion.harness.fcc_motor.
    probe_current_served_model, injectable here as served_model_probe --
    same pattern as fcc_runner) must be called before the prompt is built,
    and its result must land in the compiled prefix's self-context line.
    """
    captured_kwargs: dict[str, Any] = {}

    async def _capturing_fcc_runner(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        captured_kwargs.update(kwargs)
        yield {"type": "final", "llm_response": "answer", "metadata": {"exit_code": 0}}

    probe = AsyncMock(return_value="Qwen3.6-35B-A3B-UD-Q5_K_M12")
    request = HarnessRunRequestV1(
        correlation_id="c-served-model-prompt",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        fcc_model_label="MODEL_SONNET",
    )
    runner = HarnessRunner(
        AsyncMock(), fcc_runner=_capturing_fcc_runner, served_model_probe=probe
    )
    await runner.run(request)

    probe.assert_awaited_once_with("MODEL_SONNET", pool_state=None)
    # No lease: the route's model is stated as its default, never as "serving this turn".
    assert "Qwen3.6-35B-A3B-UD-Q5_K_M12" in captured_kwargs["prompt"]
    assert "Default backend model" in captured_kwargs["prompt"]
    assert "serving this turn" not in captured_kwargs["prompt"]


@pytest.mark.asyncio
async def test_harness_runner_omits_served_model_line_when_probe_fails() -> None:
    """A probe exception must not break the turn or leak into the prompt --
    belt-and-suspenders fail-open on top of probe_current_served_model's
    own internal fail-open."""
    captured_kwargs: dict[str, Any] = {}

    async def _capturing_fcc_runner(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        captured_kwargs.update(kwargs)
        yield {"type": "final", "llm_response": "answer", "metadata": {"exit_code": 0}}

    probe = AsyncMock(side_effect=RuntimeError("gateway unreachable"))
    request = HarnessRunRequestV1(
        correlation_id="c-served-model-probe-fail",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        fcc_model_label="MODEL_SONNET",
    )
    runner = HarnessRunner(
        AsyncMock(), fcc_runner=_capturing_fcc_runner, served_model_probe=probe
    )
    result = await runner.run(request)

    assert result.compliance_verdict == "completed"
    assert "Backend model" not in captured_kwargs["prompt"]


def _pool_state(role: str, model_file: str, profile: str) -> dict[str, Any]:
    return {"roles": [
        {"role": "agent", "kind": "llm", "cards": ["gpu1"], "url": "http://x:8015", "status": "confirmed",
         "profile_name": "agent-default", "model_file": "Route-Default-27B.gguf"},
        {"role": role, "kind": "llm", "cards": ["gpu2"], "url": "http://x:8016", "status": "confirmed",
         "profile_name": profile, "model_file": model_file},
    ]}


@pytest.mark.asyncio
async def test_harness_runner_spilled_held_turn_names_granted_role_not_route_default() -> None:
    """A durable run's hold on the agent class, granted agent-gpu2 (spill): the prompt must name
    the model discovered on agent-gpu2, never the /routes default for `agent`; and the hop key
    inputs carry the granted role."""
    captured_kwargs: dict[str, Any] = {}

    async def _capturing_fcc_runner(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        captured_kwargs.update(kwargs)
        yield {"type": "final", "llm_response": "answer", "metadata": {"exit_code": 0}}

    route_probe = AsyncMock(return_value="Route-Default-27B.gguf")
    pool_probe = AsyncMock(return_value=_pool_state("agent-gpu2", "Spilled-Gpu2-27B.gguf", "gpu2-flex"))
    request = HarnessRunRequestV1(
        correlation_id="c-spilled-held",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        fcc_model_label="llamacpp/agent",
        gpu_lease=GpuLeaseRefV1(lease_id="L1", generation=1, role="agent-gpu2", holder="durable-runs:r1"),
    )
    runner = HarnessRunner(
        AsyncMock(), fcc_runner=_capturing_fcc_runner, served_model_probe=route_probe,
        pool_state_probe=pool_probe,
    )
    result = await runner.run(request)

    route_probe.assert_not_awaited()
    pool_probe.assert_awaited_once()
    prompt = captured_kwargs["prompt"]
    assert "Backend model serving this turn: Spilled-Gpu2-27B.gguf (GPU pool role agent-gpu2, profile gpu2-flex;" in prompt
    assert "Route-Default-27B" not in prompt
    assert result.serving_role == "agent-gpu2"
    assert result.fcc_route == "agent"


@pytest.mark.asyncio
async def test_harness_runner_resolves_route_or_backend_for_the_hop_key(monkeypatch, tmp_path) -> None:
    """Unheld: a llamacpp label keys by route; a non-pool backend by backend; no label falls
    back to the motor's own default label for BOTH the hop key and the route-default probe."""
    env_file = tmp_path / "fcc.env"
    env_file.write_text("MODEL_SONNET=llamacpp/harness\nMODEL_HAIKU=nvidia_nim/z-ai/glm-5.2\n")
    monkeypatch.setenv("HARNESS_FCC_ENV_PATH", str(env_file))

    async def _runner(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {"type": "final", "llm_response": "answer", "metadata": {"exit_code": 0}}

    def _req(label):
        return HarnessRunRequestV1(correlation_id="c-route", thought_event=make_thought(), user_message="hi",
                                   permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(),
                                   fcc_model_label=label)

    probe = AsyncMock(return_value=None)
    unlabeled = await HarnessRunner(AsyncMock(), fcc_runner=_runner, served_model_probe=probe).run(_req(None))
    assert (unlabeled.fcc_route, unlabeled.fcc_backend) == ("harness", None)
    probe.assert_awaited_once_with("MODEL_SONNET", pool_state=None)
    haiku = await HarnessRunner(AsyncMock(), fcc_runner=_runner, served_model_probe=probe).run(_req("MODEL_HAIKU"))
    assert (haiku.fcc_route, haiku.fcc_backend) == (None, "nvidia-nim")


@pytest.mark.asyncio
async def test_harness_runner_held_turn_pool_unreadable_names_role_without_model() -> None:
    captured_kwargs: dict[str, Any] = {}

    async def _capturing_fcc_runner(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        captured_kwargs.update(kwargs)
        yield {"type": "final", "llm_response": "answer", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-held-pool-down",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        gpu_lease=GpuLeaseRefV1(lease_id="L2", generation=1, role="chat", holder="durable-runs:r2"),
    )
    runner = HarnessRunner(
        AsyncMock(), fcc_runner=_capturing_fcc_runner,
        pool_state_probe=AsyncMock(side_effect=RuntimeError("pool down")),
    )
    result = await runner.run(request)

    assert result.compliance_verdict == "completed"
    assert "holds the GPU pool's chat role" in captured_kwargs["prompt"]
    assert "do not name one" in captured_kwargs["prompt"]


@pytest.mark.asyncio
async def test_harness_runner_threads_situation_prompt_fragment_into_prompt() -> None:
    """Regression guard for the 2026-08-22 report ("Orion asked how my
    evening was going at 12:45pm"): HarnessRunRequestV1.situation_prompt_fragment
    (resolved by orion-hub before this request is built) must reach the
    compiled prompt, same treatment as fcc_model_label/served_model above.
    """
    captured_kwargs: dict[str, Any] = {}

    async def _capturing_fcc_runner(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        captured_kwargs.update(kwargs)
        yield {"type": "final", "llm_response": "answer", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-situation-prompt",
        thought_event=make_thought(),
        user_message="hi",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        situation_prompt_fragment="Situation:\n- Local context: midday Saturday, America/Denver.",
    )
    runner = HarnessRunner(AsyncMock(), fcc_runner=_capturing_fcc_runner)
    await runner.run(request)

    assert "Situation:\n- Local context: midday Saturday, America/Denver." in captured_kwargs["prompt"]


@pytest.mark.asyncio
async def test_harness_runner_omits_situation_block_when_fragment_absent() -> None:
    captured_kwargs: dict[str, Any] = {}

    async def _capturing_fcc_runner(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        captured_kwargs.update(kwargs)
        yield {"type": "final", "llm_response": "answer", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-situation-prompt-absent",
        thought_event=make_thought(),
        user_message="hi",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    runner = HarnessRunner(AsyncMock(), fcc_runner=_capturing_fcc_runner)
    await runner.run(request)

    assert "Situation:" not in captured_kwargs["prompt"]


def _step_with_tool_result(*, is_error: bool, text: str) -> dict[str, Any]:
    return _step_with_tool_results([(is_error, text)])


def _step_with_tool_results(blocks: list[tuple[bool, str]]) -> dict[str, Any]:
    return {
        "type": "user",
        "raw": {
            "type": "user",
            "message": {
                "content": [
                    {"type": "tool_result", "is_error": is_error, "content": text}
                    for is_error, text in blocks
                ]
            },
        },
    }


@pytest.mark.asyncio
async def test_harness_runner_tool_failure_streak_counts_repeated_error_kind() -> None:
    """The real substrate for a stuck-loop signal: repeated is_error tool_result blocks
    inside otherwise-normal steps (NOT the once-per-turn fcc-subprocess `error` event)."""

    async def _repeated_denial_runner(**_: Any) -> AsyncIterator[dict[str, Any]]:
        for _ in range(3):
            yield {
                "type": "step",
                "step": _step_with_tool_result(
                    is_error=True, text="Permission to use Bash has been denied"
                ),
            }
        yield {"type": "final", "llm_response": "gave up", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-streak",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=_repeated_denial_runner).run(request)
    assert result.tool_failure_streak_max == 3


@pytest.mark.asyncio
async def test_harness_runner_tool_failure_streak_counts_multiple_errors_within_one_step() -> None:
    """Parallel tool calls in a single assistant turn can produce multiple is_error
    tool_result blocks in ONE step's content array -- the streak must count each,
    not just the once-per-step case the other tests exercise."""

    async def _parallel_denial_runner(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {
            "type": "step",
            "step": _step_with_tool_results(
                [
                    (True, "Permission to use Bash has been denied"),
                    (True, "Permission to use Write has been denied"),
                ]
            ),
        }
        yield {"type": "final", "llm_response": "gave up", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-streak-parallel",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=_parallel_denial_runner).run(request)
    assert result.tool_failure_streak_max == 2


@pytest.mark.asyncio
async def test_harness_runner_tool_failure_streak_resets_on_different_error_kind() -> None:
    async def _alternating_runner(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {"type": "step", "step": _step_with_tool_result(is_error=True, text="Permission denied")}
        yield {"type": "step", "step": _step_with_tool_result(is_error=True, text="Timeout waiting for response")}
        yield {"type": "step", "step": _step_with_tool_result(is_error=True, text="Permission denied")}
        yield {"type": "final", "llm_response": "gave up", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-streak-reset",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=_alternating_runner).run(request)
    assert result.tool_failure_streak_max == 1


@pytest.mark.asyncio
async def test_harness_runner_accumulates_step_char_stats() -> None:
    async def _verbose_runner(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {"type": "step", "step": _step_with_tool_result(is_error=False, text="x" * 100)}
        yield {"type": "step", "step": _step_with_tool_result(is_error=False, text="y" * 300)}
        yield {"type": "final", "llm_response": "done", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-verbose",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=_verbose_runner).run(request)
    assert result.step_char_sum == 400
    assert result.step_char_max == 300


@pytest.mark.asyncio
async def test_harness_runner_error_path_does_not_use_tool_result_streak() -> None:
    """The once-per-turn fcc-subprocess `error` branch is structurally separate from
    the per-step tool_result is_error streak -- confirms they don't get conflated."""

    async def _subprocess_error_runner(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {"type": "step", "step": _step_with_tool_result(is_error=False, text="ok")}
        yield {"type": "error", "error": "fcc crashed", "error_code": "fcc_crash"}

    request = HarnessRunRequestV1(
        correlation_id="c-subprocess-error",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=_subprocess_error_runner).run(request)
    assert result.tool_failure_streak_max == 0
    assert result.compliance_verdict == "failed"


def _result_step(*, output_tokens: int) -> dict[str, Any]:
    return {
        "type": "result",
        "raw": {
            "type": "result",
            "usage": {"input_tokens": 10, "output_tokens": output_tokens},
            "result": "done",
        },
    }


@pytest.mark.asyncio
async def test_harness_runner_captures_real_output_tokens_from_result_event() -> None:
    async def _tokened_runner(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {"type": "step", "step": _step_with_tool_result(is_error=False, text="ok")}
        yield {"type": "step", "step": _result_step(output_tokens=42)}
        yield {"type": "final", "llm_response": "done", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-tokens",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=_tokened_runner).run(request)
    assert result.reasoning_output_tokens == 42


@pytest.mark.asyncio
async def test_harness_runner_ignores_non_result_step_for_output_tokens() -> None:
    """A "step"-type event (not "result") must never be mistaken for the CLI's own
    end-of-turn usage summary, even if it happened to carry a similarly-shaped dict."""

    async def _decoy_runner(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {
            "type": "step",
            "step": {
                "type": "assistant",
                "raw": {"type": "assistant", "usage": {"output_tokens": 999}},
            },
        }
        yield {"type": "final", "llm_response": "done", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-decoy",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=_decoy_runner).run(request)
    assert result.reasoning_output_tokens == 0


def _tool_use_step(tool_name: str) -> dict[str, Any]:
    return {
        "type": "assistant",
        "raw": {
            "type": "assistant",
            "message": {"content": [{"type": "tool_use", "name": tool_name, "input": {}}]},
        },
    }


@pytest.mark.asyncio
async def test_harness_runner_classifies_step_tool_kinds() -> None:
    async def _mixed_runner(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {"type": "step", "step": _tool_use_step("Read")}
        yield {"type": "step", "step": _tool_use_step("mcp__gitnexus__cypher")}
        yield {"type": "step", "step": _tool_use_step("Bash")}
        yield {"type": "step", "step": _tool_use_step("SomeUnlistedMcpTool")}
        yield {"type": "final", "llm_response": "done", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-mixed",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=_mixed_runner).run(request)
    assert result.context_gathering_step_count == 2
    assert result.execution_step_count == 1


async def _mock_fcc_runner_fetch_then_confabulate(**_: Any) -> AsyncIterator[dict[str, Any]]:
    yield {
        "type": "step",
        "step": {
            "type": "assistant",
            "raw": {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "tool_use", "name": "mcp__github__get_file_contents", "input": {}},
                    ]
                },
            },
        },
    }
    yield {
        "type": "final",
        "llm_response": "This is computing in the background right now.",
        "metadata": {"exit_code": 0},
    }


@pytest.mark.asyncio
async def test_harness_runner_flags_tool_provenance_mismatch() -> None:
    thought = make_thought()
    request = HarnessRunRequestV1(
        correlation_id="c-mismatch",
        thought_event=thought,
        user_message="what's live right now?",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    bus = AsyncMock()
    runner = HarnessRunner(bus, fcc_runner=_mock_fcc_runner_fetch_then_confabulate)

    result = await runner.run(request)

    assert result.tool_provenance_audit is not None
    assert "mcp__github__get_file_contents" in result.tool_provenance_audit
    assert result.draft_molecule is not None
    assert result.draft_molecule.tool_provenance_audit == result.tool_provenance_audit
    # Not a motor failure -- grounding_status/compliance_verdict untouched.
    assert result.compliance_verdict == "completed"
    assert result.grounding_status == "grounded"


@pytest.mark.asyncio
async def test_harness_runner_publishes_last_tool_fetch_on_fetch_tool_use() -> None:
    thought = make_thought(session_id="sess-cross-turn")
    request = HarnessRunRequestV1(
        correlation_id="c-cross-turn",
        thought_event=thought,
        user_message="what's live right now?",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    bus = AsyncMock()
    runner = HarnessRunner(bus, fcc_runner=_mock_fcc_runner_fetch_then_confabulate)
    publish_mock = AsyncMock()

    with patch("orion.harness.runner.publish_last_tool_fetch", publish_mock):
        await runner.run(request)

    publish_mock.assert_awaited_once_with(
        bus,
        session_id="sess-cross-turn",
        correlation_id="c-cross-turn",
        tool_names=["mcp__github__get_file_contents"],
    )


@pytest.mark.asyncio
async def test_harness_runner_does_not_publish_last_tool_fetch_when_no_fetch_tool() -> None:
    thought = make_thought()
    request = HarnessRunRequestV1(
        correlation_id="c-no-fetch",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    bus = AsyncMock()
    runner = HarnessRunner(bus, fcc_runner=_mock_fcc_runner)
    publish_mock = AsyncMock()

    with patch("orion.harness.runner.publish_last_tool_fetch", publish_mock):
        await runner.run(request)

    publish_mock.assert_not_awaited()


async def _mock_fcc_runner_fetch_then_error_with_partial(**_: Any) -> AsyncIterator[dict[str, Any]]:
    yield {
        "type": "step",
        "step": {
            "type": "assistant",
            "raw": {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "tool_use", "name": "mcp__github__get_file_contents", "input": {}},
                    ]
                },
            },
        },
    }
    # The real motor only ever carries text in `llm_response` that it already
    # streamed as an assistant step (fcc_motor.run_fcc_turn's `accumulated`).
    yield {
        "type": "step",
        "step": {
            "type": "assistant",
            "raw": {
                "type": "assistant",
                "message": {"content": [{"type": "text", "text": "partial text salvaged before the timeout"}]},
            },
        },
    }
    yield {
        "type": "error",
        "llm_response": "partial text salvaged before the timeout",
        "error_code": "fcc_timeout",
        "error": "fcc turn timed out after 120.0s",
    }


@pytest.mark.asyncio
async def test_harness_runner_does_not_publish_last_tool_fetch_on_partial_draft_error() -> None:
    """Regression: a turn that used a fetch tool but then errored/timed out
    with only a partial draft must NOT record a tool-fetch for continuity --
    the `if not draft_text` early return doesn't catch this case (draft_text
    is non-empty), so the exclusion has to be explicit."""
    thought = make_thought(session_id="sess-partial-error")
    request = HarnessRunRequestV1(
        correlation_id="c-partial-error",
        thought_event=thought,
        user_message="what's in the file?",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    bus = AsyncMock()
    runner = HarnessRunner(bus, fcc_runner=_mock_fcc_runner_fetch_then_error_with_partial)
    publish_mock = AsyncMock()

    with patch("orion.harness.runner.publish_last_tool_fetch", publish_mock):
        result = await runner.run(request)

    assert result.draft_text  # partial draft is non-empty, confirming this exercises the right branch
    assert result.compliance_verdict == "partial"
    publish_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_harness_runner_no_tool_provenance_mismatch_on_normal_turn() -> None:
    thought = make_thought()
    request = HarnessRunRequestV1(
        correlation_id="c-normal",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    bus = AsyncMock()
    runner = HarnessRunner(bus, fcc_runner=_mock_fcc_runner)

    result = await runner.run(request)

    assert result.tool_provenance_audit is None
    assert result.draft_molecule.tool_provenance_audit is None


@pytest.mark.asyncio
async def test_harness_runner_publishes_lifecycle_grammar_on_motor_run() -> None:
    thought = make_thought()
    request = HarnessRunRequestV1(
        correlation_id="c-lifecycle",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    bus = AsyncMock()
    runner = HarnessRunner(bus, fcc_runner=_mock_fcc_runner, node_name="test-node")
    lifecycle_publish = AsyncMock()

    with patch(
        "orion.harness.runner.publish_harness_lifecycle_grammar",
        lifecycle_publish,
    ):
        result = await runner.run(request)

    assert result.step_count > 0
    lifecycle_publish.assert_awaited_once()
    events = lifecycle_publish.await_args.kwargs["events"]
    roles = {e.atom.semantic_role for e in events if e.atom}
    assert "exec_request_received" in roles
    assert "exec_plan_started" in roles
    assert "exec_step_started" in roles
    assert "exec_step_completed" in roles
    assert "exec_result_assembled" in roles
    assembled = next(
        e for e in events if e.atom and e.atom.semantic_role == "exec_result_assembled"
    )
    assert "reasoning_present=True" in assembled.atom.summary
    assert "thinking_source=harness_fcc" in assembled.atom.summary


@pytest.mark.asyncio
async def test_harness_runner_uses_compile_harness_prefix() -> None:
    thought = make_thought(imperative="Check logs first.", tone="direct")
    captured: dict[str, str] = {}

    async def _capture_prompt(*, prompt: str, **__: Any) -> AsyncIterator[dict[str, Any]]:
        captured["prompt"] = prompt
        yield {"type": "final", "llm_response": "done", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-prefix",
        thought_event=thought,
        user_message="what broke?",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    runner = HarnessRunner(AsyncMock(), fcc_runner=_capture_prompt)
    await runner.run(request)

    prompt = captured["prompt"]
    assert "Imperative: Check logs first." in prompt
    assert "Tone: direct" in prompt
    assert "what broke?" in prompt
    assert HARNESS_RESPOND_TO_TASK in prompt


@pytest.mark.asyncio
async def test_harness_runner_reads_prior_tool_fetch_keyed_by_session_id() -> None:
    """Cross-turn continuity: run() must call read_last_tool_fetch with
    thought.session_id -- the same value the write side (publish_last_tool_fetch)
    keys by -- not any cross-service correlation id."""
    thought = make_thought(session_id="sess-continuity")
    request = HarnessRunRequestV1(
        correlation_id="c-continuity",
        thought_event=thought,
        user_message="what did you find?",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    read_mock = AsyncMock(return_value=None)
    runner = HarnessRunner(AsyncMock(), fcc_runner=_mock_fcc_runner)

    with patch("orion.harness.runner.read_last_tool_fetch", read_mock):
        await runner.run(request)

    read_mock.assert_awaited_once_with(runner.bus, session_id="sess-continuity")


@pytest.mark.asyncio
async def test_harness_runner_renders_prior_tool_fetch_in_compiled_prompt() -> None:
    thought = make_thought(session_id="sess-continuity-2")
    captured: dict[str, str] = {}

    async def _capture_prompt(*, prompt: str, **__: Any) -> AsyncIterator[dict[str, Any]]:
        captured["prompt"] = prompt
        yield {"type": "final", "llm_response": "done", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-continuity-2",
        thought_event=thought,
        user_message="what did you find?",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    read_mock = AsyncMock(
        return_value={"tool_names": ["mcp__github__get_file_contents"], "correlation_id": "c-prev", "at": "x"}
    )
    runner = HarnessRunner(AsyncMock(), fcc_runner=_capture_prompt)

    with patch("orion.harness.runner.read_last_tool_fetch", read_mock):
        await runner.run(request)

    assert "Last turn you fetched content via tool: mcp__github__get_file_contents" in captured["prompt"]


@pytest.mark.asyncio
async def test_harness_runner_omits_prior_tool_fetch_line_when_none_found() -> None:
    thought = make_thought(session_id="sess-fresh")
    captured: dict[str, str] = {}

    async def _capture_prompt(*, prompt: str, **__: Any) -> AsyncIterator[dict[str, Any]]:
        captured["prompt"] = prompt
        yield {"type": "final", "llm_response": "done", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-fresh",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    runner = HarnessRunner(AsyncMock(), fcc_runner=_capture_prompt)

    with patch("orion.harness.runner.read_last_tool_fetch", AsyncMock(return_value=None)):
        await runner.run(request)

    assert "Last turn you fetched content via tool" not in captured["prompt"]


# --- the FCC leg's own duration (2026-09-01) --------------------------------
#
# `HARNESS_FCC_TIMEOUT_SEC` (1600s) governs THIS leg and decides
# `grounding_status == "fcc_timeout"`. Nothing measured it: Hub could only time
# the whole unified turn, which also spans the stance leg (<=400s) and the
# finalize chain (<=485s), so up to ~885s of what it saw was not the motor.


@pytest.mark.asyncio
async def test_the_motor_reports_its_own_wall_time() -> None:
    request = HarnessRunRequestV1(
        correlation_id="c-elapsed",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    runner = HarnessRunner(AsyncMock(), fcc_runner=_mock_fcc_runner)
    result = await runner.run(request)

    assert isinstance(result.fcc_elapsed_sec, float)
    assert result.fcc_elapsed_sec >= 0.0


@pytest.mark.asyncio
async def test_a_timed_out_motor_still_reports_its_wall_time() -> None:
    """The case the number exists for. A run that produced no draft still
    consumed the budget, and that is precisely what needs recording."""

    async def _error_runner(**_: Any) -> AsyncIterator[dict[str, Any]]:
        yield {
            "type": "error",
            "error": "fcc turn timed out after 120.0s",
            "error_code": "fcc_timeout",
        }

    request = HarnessRunRequestV1(
        correlation_id="c-timeout-elapsed",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    runner = HarnessRunner(AsyncMock(), fcc_runner=_error_runner)
    result = await runner.run(request)

    assert result.draft_text == ""
    assert isinstance(result.fcc_elapsed_sec, float)


def test_the_run_schema_carries_the_leg_and_defaults_to_absent() -> None:
    """Absent means "no motor leg ran" (refusal paths), NOT "it took no time".

    Resolved through the registry rather than imported directly -- the registry
    is what consumers bind to, and a field can exist on the class while the
    registered model is a different one.
    """
    from orion.schemas.registry import resolve

    model = resolve("HarnessRunV1")
    assert "fcc_elapsed_sec" in model.model_fields

    ran = model(
        correlation_id="c", final_text="t", finalize_ran=True, step_count=3,
        compliance_verdict="completed", grounding_status="grounded",
        fcc_elapsed_sec=1598.4,
    )
    assert model.model_validate(ran.model_dump(mode="json")).fcc_elapsed_sec == 1598.4

    refused = model(
        correlation_id="c", final_text=None, finalize_ran=False, step_count=0,
        compliance_verdict="refused", grounding_status="invalid_request",
    )
    assert refused.fcc_elapsed_sec is None


@pytest.mark.asyncio
async def test_unheld_pool_turn_reads_pool_state_once_and_shares_it_with_the_motor() -> None:
    """GPU pool stage 6.3: one pool-state read per turn feeds both the prompt's route-default line
    and the motor's window (both used to be separate GET /routes reads)."""
    captured_kwargs: dict[str, Any] = {}

    async def _capturing_fcc_runner(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        captured_kwargs.update(kwargs)
        yield {"type": "final", "llm_response": "answer", "metadata": {"exit_code": 0}}

    state = {"roles": [], "cards": []}
    pool_probe = AsyncMock(return_value=state)
    route_probe = AsyncMock(return_value="Route-Default-27B.gguf")
    request = HarnessRunRequestV1(
        correlation_id="c-unheld-pool",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        fcc_model_label="llamacpp/agent",
    )
    await HarnessRunner(AsyncMock(), fcc_runner=_capturing_fcc_runner, served_model_probe=route_probe,
                        pool_state_probe=pool_probe).run(request)
    pool_probe.assert_awaited_once()
    route_probe.assert_awaited_once_with("llamacpp/agent", pool_state=state)
    assert captured_kwargs["pool_state"] is state
    assert "Default backend model for route agent: Route-Default-27B.gguf" in captured_kwargs["prompt"]


@pytest.mark.asyncio
async def test_pool_unreachable_unheld_turn_states_no_model_and_passes_no_state() -> None:
    captured_kwargs: dict[str, Any] = {}

    async def _capturing_fcc_runner(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        captured_kwargs.update(kwargs)
        yield {"type": "final", "llm_response": "answer", "metadata": {"exit_code": 0}}

    request = HarnessRunRequestV1(
        correlation_id="c-unheld-pool-down",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        fcc_model_label="llamacpp/agent",
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=_capturing_fcc_runner,
                                 pool_state_probe=AsyncMock(return_value=None)).run(request)
    assert result.compliance_verdict == "completed"
    assert "pool_state" not in captured_kwargs
    assert "Backend model" not in captured_kwargs["prompt"]
    assert "Default backend model" not in captured_kwargs["prompt"]


@pytest.mark.asyncio
async def test_default_pool_state_probe_asks_for_the_pool_config() -> None:
    """The route view needs the pool's route/class table; the default probe must request it."""
    from unittest.mock import patch

    seen: dict[str, Any] = {}

    async def _fetch(bus, **kw):
        seen.update(kw)
        return None

    with patch("orion.harness.runner.fetch_pool_state", _fetch):
        await HarnessRunner(AsyncMock())._read_pool_state()
    assert seen["include_config"] is True



# --- round-up turns are read-only on GitHub (#4141) -------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("workflow,expected,no_merge", [
    ("session_roundup:roundup-20261202T1015", True, False),
    ("session_roundup", True, False),
    ("session_roundup_other", False, False),
    ("orion_pr_fix:orion-pr-fix-pr6024-r1", False, True),   # may push, may not merge (PR #6041)
    ("chat", False, False),
    (None, False, False),
])
async def test_runner_forwards_the_github_limits_of_a_workflow(workflow, expected, no_merge) -> None:
    seen: dict[str, Any] = {}

    async def _capture(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        seen.update(kwargs)
        async for event in _mock_fcc_runner():
            yield event

    request = HarnessRunRequestV1(
        correlation_id="c-roundup", thought_event=make_thought(), user_message="hello",
        permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(), workflow=workflow,
    )
    await HarnessRunner(AsyncMock(), fcc_runner=_capture).run(request)
    # Passed only when true, so older custom fcc_runner callables keep working.
    assert seen.get("gh_read_only", False) is expected
    assert ("gh_read_only" in seen) is expected
    assert seen.get("gh_no_merge", False) is no_merge and ("gh_no_merge" in seen) is no_merge


@pytest.mark.asyncio
async def test_default_fcc_runner_passes_the_turns_switches_to_run_fcc_turn(monkeypatch) -> None:
    from orion.harness import runner as runner_mod

    seen: dict[str, Any] = {}

    async def _fake_turn(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        seen.update(kwargs)
        yield {"type": "final", "llm_response": "ok", "metadata": {}}

    monkeypatch.setattr(runner_mod, "run_fcc_turn", _fake_turn)
    monkeypatch.setattr(runner_mod, "load_fcc_env", lambda *_a, **_k: {})
    monkeypatch.setattr(runner_mod, "resolve_auth_token", lambda *_a, **_k: "tok")
    async for _ in runner_mod.default_fcc_runner(prompt="p", correlation_id="c", gh_read_only=True, gh_no_merge=True, max_output_tokens=32768,
                                                reply_cap=(ran_under := {})):
        pass
    assert seen["gh_read_only"] is True and seen["gh_no_merge"] is True and seen["max_output_tokens"] == 32768 and seen["reply_cap"] is ran_under


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("workflow, expected", [("orion_day_letter", {"max_output_tokens": 32768}), ("chat", {})])
async def test_runner_forwards_the_day_letters_output_cap_and_keeps_what_it_ran_under(workflow, expected, fails) -> None:
    seen: dict[str, Any] = {}

    async def _capture(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        seen.update(kwargs)
        if "reply_cap" in kwargs:
            kwargs["reply_cap"].update(cap=16384, window=131072)
        if fails:
            yield {"type": "error", "error": "boom", "error_code": "fcc_answer_half_lost"}
            return
        async for event in _mock_fcc_runner():
            yield event

    request = HarnessRunRequestV1(
        correlation_id="c-letter", thought_event=make_thought(), user_message="hello",
        permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(), workflow=workflow,
    )
    result = await HarnessRunner(AsyncMock(), fcc_runner=_capture).run(request)
    assert {k: v for k, v in seen.items() if k == "max_output_tokens"} == expected
    assert result.reply_cap == ({"cap": 16384, "window": 131072} if expected else None)


@pytest.mark.asyncio
async def test_default_fcc_runner_uses_a_project_workspace_and_refuses_outside_the_root(monkeypatch, tmp_path) -> None:
    from orion.dig.project import ProjectError
    from orion.harness import runner as runner_mod

    root = tmp_path / "projects"
    project = root / "proj_abc"
    project.mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    monkeypatch.setenv("ORION_PROJECTS_ROOT", str(root))
    monkeypatch.setenv("HARNESS_FCC_WORKSPACE", "/mnt/orion-fcc/shared")
    seen: dict[str, Any] = {}
    called = {"n": 0}

    async def _fake_turn(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        called["n"] += 1
        seen.update(kwargs)
        yield {"type": "final", "llm_response": "ok", "metadata": {}}

    monkeypatch.setattr(runner_mod, "run_fcc_turn", _fake_turn)
    monkeypatch.setattr(runner_mod, "load_fcc_env", lambda *_a, **_k: {})
    monkeypatch.setattr(runner_mod, "resolve_auth_token", lambda *_a, **_k: "tok")

    async for _ in runner_mod.default_fcc_runner(prompt="p", correlation_id="c", workspace=str(project)):
        pass
    assert seen["workspace"] == str(project)

    seen.clear()
    async for _ in runner_mod.default_fcc_runner(prompt="p", correlation_id="c-env"):
        pass
    assert seen["workspace"] == "/mnt/orion-fcc/shared"

    with pytest.raises(ProjectError, match="not under projects root"):
        async for _ in runner_mod.default_fcc_runner(prompt="p", correlation_id="c-bad", workspace=str(outside)):
            pass
    assert called["n"] == 2


@pytest.mark.asyncio
async def test_harness_runner_forwards_project_workspace_and_refuses_outside_the_root(monkeypatch, tmp_path) -> None:
    from orion.dig.project import ProjectError

    root = tmp_path / "projects"
    project = root / "proj_abc"
    project.mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    monkeypatch.setenv("ORION_PROJECTS_ROOT", str(root))
    seen: dict[str, Any] = {}

    async def _capture(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        seen.update(kwargs)
        async for event in _mock_fcc_runner():
            yield event

    request = HarnessRunRequestV1(
        correlation_id="c-project", thought_event=make_thought(), user_message="take the step",
        permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(), workspace=str(project),
    )
    await HarnessRunner(AsyncMock(), fcc_runner=_capture).run(request)
    assert seen["workspace"] == str(project)

    seen.clear()
    bad = HarnessRunRequestV1(
        correlation_id="c-outside", thought_event=make_thought(), user_message="take the step",
        permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(), workspace=str(outside),
    )
    with pytest.raises(ProjectError, match="not under projects root"):
        await HarnessRunner(AsyncMock(), fcc_runner=_capture).run(bad)
    assert seen == {}
