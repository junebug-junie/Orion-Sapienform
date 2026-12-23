from __future__ import annotations

from uuid import uuid4
from unittest.mock import AsyncMock, patch

import pytest

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.harness.finalize import HarnessFinalizeChainResult
from orion.harness.runner import HarnessMotorResult, build_draft_molecule, build_coalition_snapshot
from orion.harness.tests.fixtures import (
    make_appraisal,
    make_grounding_capsule,
    make_reflection,
    make_repair_overlay,
    make_thought,
)
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1, HarnessRunV1
from orion.schemas.gpu_pool import GpuLeaseRefV1


def _motor_result(thought) -> HarnessMotorResult:
    coalition = build_coalition_snapshot(thought)
    receipts = []
    molecule = build_draft_molecule(
        correlation_id="c-1",
        thought=thought,
        draft_text="internal draft",
        grammar_receipts=receipts,
        coalition_snapshot=coalition,
        repair_overlay=make_repair_overlay(),
    )
    return HarnessMotorResult(
        draft_text="internal draft",
        grammar_receipts=receipts,
        step_count=1,
        exit_code=0,
        draft_molecule=molecule,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("admitted", [False, True])
async def test_harness_run_artifact_published(admitted) -> None:
    from app import bus_listener

    thought = make_thought()
    lease = GpuLeaseRefV1(
        lease_id="lease-1", generation=7, role="agent", holder="durable-runs:r-1",
    ) if admitted else None
    req = HarnessRunRequestV1(
        correlation_id="c-1",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        gpu_lease=lease,
    )
    appraisal = make_appraisal()
    reflection = make_reflection()
    motor = _motor_result(thought)
    finalize_kwargs: dict[str, object] = {}

    async def _fake_finalize_chain(**kwargs: object) -> HarnessFinalizeChainResult:
        finalize_kwargs.update(kwargs)
        from orion.harness.finalize import emit_turn_outcome_molecule, emit_verdict_molecule

        verdict = await emit_verdict_molecule(
            correlation_id="c-1",
            reflection=reflection,
            publish_fn=AsyncMock(),
        )
        outcome = await emit_turn_outcome_molecule(
            correlation_id="c-1",
            thought=thought,
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            draft_text="internal draft",
            final_text="final for juniper",
            finalize_changed=False,
            publish_fn=AsyncMock(),
        )
        return HarnessFinalizeChainResult(
            final_text="final for juniper",
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            outcome_molecule=outcome,
            finalize_changed=False,
            quick_lane_skipped_5b=True,
            verdict_molecule_id="verdict-1",
        )

    bus = AsyncMock()
    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=motor)),
    ), patch.object(bus_listener, "run_harness_finalize_chain", _fake_finalize_chain), patch.object(
        bus_listener,
        "emit_post_turn_closure",
        AsyncMock(return_value=AsyncMock()),
    ):
        run = await bus_listener.handle_harness_run_request(
            bus,
            req,
            reply_to="orion:harness:run:result:c-1",
        )

    assert isinstance(run, HarnessRunV1)
    assert run.finalize_ran is True
    assert run.final_text == "final for juniper"
    assert run.draft_text == "internal draft"
    assert finalize_kwargs["preserve_structured_output"] is False
    assert finalize_kwargs["gpu_lease"] == lease
    assert "resource_lease" not in finalize_kwargs
    assert bus.publish.await_count >= 2
    channels = [call.args[0] for call in bus.publish.await_args_list]
    assert "orion:harness:run:result:c-1" in channels
    assert bus_listener.settings.channel_harness_run_artifact in channels


@pytest.mark.asyncio
async def test_reading_only_request_preserves_structured_output() -> None:
    from app import bus_listener

    thought = make_thought()
    req = HarnessRunRequestV1(
        correlation_id="c-reading-only",
        thought_event=thought,
        user_message="return JSON",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        reading_only=True,
        reply_to="orion:harness:run:result:c-reading-only",
    )
    motor = _motor_result(thought)
    seen: dict[str, object] = {}

    async def _fake_finalize_chain(**kwargs: object) -> HarnessFinalizeChainResult:
        seen.update(kwargs)
        raise RuntimeError("stop after argument capture")

    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=motor)),
    ), patch.object(bus_listener, "run_harness_finalize_chain", _fake_finalize_chain):
        await bus_listener.handle_harness_run_request(
            AsyncMock(),
            req,
            reply_to="orion:harness:run:result:c-reading-only",
        )

    assert seen["preserve_structured_output"] is True


@pytest.mark.asyncio
async def test_finalize_chain_receives_fcc_model_label() -> None:
    from app import bus_listener

    thought = make_thought()
    req = HarnessRunRequestV1(
        correlation_id="c-owner-lane",
        thought_event=thought,
        user_message="night night",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        fcc_model_label="MODEL_SONNET",
    )
    motor = _motor_result(thought)
    seen: dict[str, object] = {}

    async def _fake_finalize_chain(**kwargs: object) -> HarnessFinalizeChainResult:
        seen.update(kwargs)
        raise RuntimeError("stop after argument capture")

    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=motor)),
    ), patch.object(bus_listener, "run_harness_finalize_chain", _fake_finalize_chain):
        await bus_listener.handle_harness_run_request(
            AsyncMock(),
            req,
            reply_to="orion:harness:run:result:c-owner-lane",
        )

    assert seen["fcc_model_label"] == "MODEL_SONNET"


@pytest.mark.asyncio
async def test_harness_run_carries_fcc_served_model_from_motor() -> None:
    """HarnessRunV1.fcc_served_model must come from the motor's own discovery
    (HarnessMotorResult.fcc_served_model), not the requested route alias --
    confirmed live 2026-08-19 that MODEL_SONNET/MODEL_OPUS share one route,
    so the alias alone can't tell backends apart.
    """
    from app import bus_listener

    thought = make_thought()
    req = HarnessRunRequestV1(
        correlation_id="c-served-model",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        fcc_model_label="MODEL_SONNET",
    )
    appraisal = make_appraisal()
    reflection = make_reflection()
    motor = _motor_result(thought)
    motor.fcc_served_model = "/models/gguf/Qwen_Qwen3-8B-Q4_K_M.gguf"

    async def _fake_finalize_chain(**_: object) -> HarnessFinalizeChainResult:
        from orion.harness.finalize import emit_turn_outcome_molecule, emit_verdict_molecule

        verdict = await emit_verdict_molecule(
            correlation_id="c-served-model",
            reflection=reflection,
            publish_fn=AsyncMock(),
        )
        outcome = await emit_turn_outcome_molecule(
            correlation_id="c-served-model",
            thought=thought,
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            draft_text="internal draft",
            final_text="final for juniper",
            finalize_changed=False,
            publish_fn=AsyncMock(),
        )
        return HarnessFinalizeChainResult(
            final_text="final for juniper",
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            outcome_molecule=outcome,
            finalize_changed=False,
            quick_lane_skipped_5b=True,
            verdict_molecule_id="verdict-1",
        )

    bus = AsyncMock()
    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=motor)),
    ), patch.object(bus_listener, "run_harness_finalize_chain", _fake_finalize_chain), patch.object(
        bus_listener,
        "emit_post_turn_closure",
        AsyncMock(return_value=AsyncMock()),
    ):
        run = await bus_listener.handle_harness_run_request(
            bus,
            req,
            reply_to="orion:harness:run:result:c-served-model",
        )

    assert run.fcc_served_model == "/models/gguf/Qwen_Qwen3-8B-Q4_K_M.gguf"


@pytest.mark.asyncio
async def test_harness_run_carries_the_fcc_leg_duration_from_the_motor() -> None:
    """`HarnessRunV1.fcc_elapsed_sec` must come from the motor, not be re-timed.

    Only the motor knows how long the FCC leg ran, and that is the quantity
    HARNESS_FCC_TIMEOUT_SEC (1600s) compares against. The governor re-timing it
    around its own saga would fold in the finalize chain; Hub timing it would
    fold in the stance leg as well. So this is a pure pass-through, and the
    only thing that can break it is the governor dropping the field.
    """
    from app import bus_listener

    thought = make_thought()
    req = HarnessRunRequestV1(
        correlation_id="c-fcc-elapsed",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    appraisal = make_appraisal()
    reflection = make_reflection()
    motor = _motor_result(thought)
    motor.fcc_elapsed_sec = 1598.4

    async def _fake_finalize_chain(**_: object) -> HarnessFinalizeChainResult:
        from orion.harness.finalize import emit_turn_outcome_molecule, emit_verdict_molecule

        verdict = await emit_verdict_molecule(
            correlation_id="c-fcc-elapsed",
            reflection=reflection,
            publish_fn=AsyncMock(),
        )
        outcome = await emit_turn_outcome_molecule(
            correlation_id="c-fcc-elapsed",
            thought=thought,
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            draft_text="internal draft",
            final_text="final for juniper",
            finalize_changed=False,
            publish_fn=AsyncMock(),
        )
        return HarnessFinalizeChainResult(
            final_text="final for juniper",
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            outcome_molecule=outcome,
            finalize_changed=False,
            quick_lane_skipped_5b=True,
            verdict_molecule_id="verdict-1",
        )

    bus = AsyncMock()
    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=motor)),
    ), patch.object(bus_listener, "run_harness_finalize_chain", _fake_finalize_chain), patch.object(
        bus_listener,
        "emit_post_turn_closure",
        AsyncMock(return_value=AsyncMock()),
    ):
        run = await bus_listener.handle_harness_run_request(
            bus,
            req,
            reply_to="orion:harness:run:result:c-fcc-elapsed",
        )

    assert run.fcc_elapsed_sec == 1598.4


@pytest.mark.asyncio
async def test_harness_finalize_chain_failure_preserves_draft_and_partial_finalize() -> None:
    from app import bus_listener
    from orion.harness.finalize import (
        HarnessFinalizeFailedError,
        HarnessFinalizePartialState,
        emit_turn_outcome_molecule,
        emit_verdict_molecule,
    )

    thought = make_thought()
    req = HarnessRunRequestV1(
        correlation_id="c-finalize-fail",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    motor = _motor_result(thought)
    appraisal = make_appraisal()
    reflection = make_reflection()
    verdict = await emit_verdict_molecule(correlation_id="c-finalize-fail", reflection=reflection)
    outcome = await emit_turn_outcome_molecule(
        correlation_id="c-finalize-fail",
        thought=thought,
        substrate_appraisal=appraisal,
        reflection=reflection,
        verdict_molecule=verdict,
        draft_text=motor.draft_text,
        final_text="",
        finalize_changed=False,
        response_repair_ran=True,
        response_repair_reason="misaligned",
        finalize_failed=True,
        failure_reason="RPC timeout",
    )
    partial = HarnessFinalizePartialState(
        substrate_appraisal=appraisal,
        reflection=reflection,
        verdict_molecule=verdict,
        outcome_molecule=outcome,
        quick_lane_skipped_5b=True,
        verdict_molecule_id="verdict-fail",
    )

    bus = AsyncMock()
    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=motor)),
    ), patch.object(
        bus_listener,
        "run_harness_finalize_chain",
        AsyncMock(
            side_effect=HarnessFinalizeFailedError(
                "orion_response_repair exec failed: LLMGatewayService: RPC timeout",
                partial=partial,
            )
        ),
    ):
        run = await bus_listener.handle_harness_run_request(
            bus,
            req,
            reply_to="orion:harness:run:result:c-finalize-fail",
        )

    assert run.finalize_ran is False
    assert run.final_text is None
    assert run.draft_text == "internal draft"
    assert run.step_count == 1
    assert run.substrate_appraisal is appraisal
    assert run.reflection is reflection
    assert run.verdict_molecule_id == "verdict-fail"
    assert run.quick_lane_skipped_5b is True
    assert "orion_response_repair" in (run.grounding_status or "")
    # A required repair that failed is recorded as a repair that ran (#3686 review).
    assert run.response_repair_ran is True
    assert run.response_repair_reason == "misaligned"
    assert run.compliance_verdict == "failed"


@pytest.mark.asyncio
async def test_harness_run_substrate_timeout_degrades_to_draft_passthrough() -> None:
    """Substrate finalize-appraisal RPC timeout (e.g. Fuseki outage) should not hard-fail
    the turn: the harness draft becomes final_text, finalize_ran stays False (honest —
    the real chain didn't run), and finalize_degraded_reason carries the cause so Hub
    can surface a soft notice instead of a red turn_error."""
    from app import bus_listener

    thought = make_thought()
    req = HarnessRunRequestV1(
        correlation_id="c-substrate-timeout",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    motor = _motor_result(thought)

    class _TimingOutSubstrateClient:
        async def finalize_appraisal(self, molecule, *, correlation_id=None):
            raise TimeoutError(
                "RPC timeout waiting on orion:substrate:finalize_appraisal:result:c-substrate-timeout"
            )

    bus = AsyncMock()
    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=motor)),
    ):
        run = await bus_listener.handle_harness_run_request(
            bus,
            req,
            reply_to="orion:harness:run:result:c-substrate-timeout",
            substrate_client=_TimingOutSubstrateClient(),
        )

    assert run.finalize_ran is False
    assert run.final_text == "internal draft"
    assert run.draft_text == "internal draft"
    assert run.finalize_degraded_reason is not None
    # Sanitized: the raw exception text (bus channel name + correlation id) must never
    # flow into this field, since it's rendered verbatim in the user-facing chat UI.
    assert run.finalize_degraded_reason == "substrate appraisal unavailable (RPC timeout)"
    assert "orion:substrate:finalize_appraisal" not in run.finalize_degraded_reason
    assert "c-substrate-timeout" not in run.finalize_degraded_reason
    # motor fixture's compliance_verdict defaults to "completed"; it must be downgraded
    # to "partial" here since finalize genuinely did not run for this turn.
    assert motor.compliance_verdict == "completed"
    assert run.compliance_verdict == "partial"
    channels = [call.args[0] for call in bus.publish.await_args_list]
    assert "orion:harness:run:result:c-substrate-timeout" in channels
    # No system-error event: that channel's tension-rate-limit budget is shared mesh-wide
    # and would be exhausted within a few turns of a sustained substrate outage.
    assert bus_listener.settings.channel_system_error not in channels


@pytest.mark.asyncio
async def test_harness_run_carries_recall_from_grounding_capsule() -> None:
    from app import bus_listener

    capsule = make_grounding_capsule()
    thought = make_thought().model_copy(update={"grounding_capsule": capsule})
    req = HarnessRunRequestV1(
        correlation_id="c-recall",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    appraisal = make_appraisal()
    reflection = make_reflection()
    motor = _motor_result(thought)

    async def _fake_finalize_chain(**_: object) -> HarnessFinalizeChainResult:
        from orion.harness.finalize import emit_turn_outcome_molecule, emit_verdict_molecule

        verdict = await emit_verdict_molecule(
            correlation_id="c-recall",
            reflection=reflection,
            publish_fn=AsyncMock(),
        )
        outcome = await emit_turn_outcome_molecule(
            correlation_id="c-recall",
            thought=thought,
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            draft_text="internal draft",
            final_text="final for juniper",
            finalize_changed=False,
            publish_fn=AsyncMock(),
        )
        return HarnessFinalizeChainResult(
            final_text="final for juniper",
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            outcome_molecule=outcome,
            finalize_changed=False,
            quick_lane_skipped_5b=True,
            verdict_molecule_id="verdict-recall",
        )

    bus = AsyncMock()
    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=motor)),
    ), patch.object(bus_listener, "run_harness_finalize_chain", _fake_finalize_chain), patch.object(
        bus_listener,
        "emit_post_turn_closure",
        AsyncMock(return_value=AsyncMock()),
    ):
        run = await bus_listener.handle_harness_run_request(
            bus,
            req,
            reply_to="orion:harness:run:result:c-recall",
        )

    expected_digest = capsule.memory_digest or capsule.continuity_digest
    assert run.memory_digest == expected_digest
    assert run.recall_debug is not None
    assert run.recall_debug["pcr_ran"] == bool(capsule.provenance.get("pcr_ran"))
    assert run.recall_debug["source"] == "pcr_phase3"


@pytest.mark.asyncio
async def test_harness_run_recall_empty_without_capsule() -> None:
    from app import bus_listener

    thought = make_thought()
    req = HarnessRunRequestV1(
        correlation_id="c-no-recall",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    appraisal = make_appraisal()
    reflection = make_reflection()
    motor = _motor_result(thought)

    async def _fake_finalize_chain(**_: object) -> HarnessFinalizeChainResult:
        from orion.harness.finalize import emit_turn_outcome_molecule, emit_verdict_molecule

        verdict = await emit_verdict_molecule(
            correlation_id="c-no-recall",
            reflection=reflection,
            publish_fn=AsyncMock(),
        )
        outcome = await emit_turn_outcome_molecule(
            correlation_id="c-no-recall",
            thought=thought,
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            draft_text="internal draft",
            final_text="final for juniper",
            finalize_changed=False,
            publish_fn=AsyncMock(),
        )
        return HarnessFinalizeChainResult(
            final_text="final for juniper",
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            outcome_molecule=outcome,
            finalize_changed=False,
            quick_lane_skipped_5b=True,
            verdict_molecule_id="verdict-no-recall",
        )

    bus = AsyncMock()
    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=motor)),
    ), patch.object(bus_listener, "run_harness_finalize_chain", _fake_finalize_chain), patch.object(
        bus_listener,
        "emit_post_turn_closure",
        AsyncMock(return_value=AsyncMock()),
    ):
        run = await bus_listener.handle_harness_run_request(
            bus,
            req,
            reply_to="orion:harness:run:result:c-no-recall",
        )

    assert run.recall_debug is None
    assert run.memory_digest is None


def _raw_bus_message(*, kind: str, reply_to: str, payload: dict) -> dict:
    """Build a codec-encoded raw pubsub message that _handle_bus_message can decode."""
    envelope = BaseEnvelope(
        kind=kind,
        source=ServiceRef(name="test-producer"),
        correlation_id=uuid4(),
        reply_to=reply_to,
        payload=payload,
    )
    return {"type": "message", "data": OrionCodec().encode(envelope)}


@pytest.mark.asyncio
async def test_handle_bus_message_error_path_carries_recall_from_capsule() -> None:
    from app import bus_listener

    capsule = make_grounding_capsule()
    thought = make_thought().model_copy(update={"grounding_capsule": capsule})
    req = HarnessRunRequestV1(
        correlation_id="c-err",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    raw_msg = _raw_bus_message(
        kind="harness.run.request.v1",
        reply_to="orion:harness:run:result:c-err",
        payload=req.model_dump(mode="json"),
    )

    bus = AsyncMock()
    bus.codec = OrionCodec()
    with patch.object(
        bus_listener,
        "handle_harness_run_request",
        AsyncMock(side_effect=RuntimeError("boom")),
    ):
        await bus_listener._handle_bus_message(bus, raw_msg)

    assert bus.publish.await_count == 2
    err_payload = bus.publish.await_args_list[0].args[1].payload
    assert err_payload["compliance_verdict"] == "failed"
    assert err_payload["memory_digest"] == (capsule.memory_digest or capsule.continuity_digest)
    assert err_payload["recall_debug"] is not None
    assert err_payload["recall_debug"]["pcr_ran"] == bool(capsule.provenance.get("pcr_ran"))


@pytest.mark.asyncio
async def test_handle_bus_message_error_path_recall_none_when_request_unbound() -> None:
    from app import bus_listener

    # Payload fails HarnessRunRequestV1.model_validate, so `request` stays None.
    raw_msg = _raw_bus_message(
        kind="harness.run.request.v1",
        reply_to="orion:harness:run:result:c-bad",
        payload={"not": "a valid request"},
    )

    bus = AsyncMock()
    bus.codec = OrionCodec()
    await bus_listener._handle_bus_message(bus, raw_msg)

    assert bus.publish.await_count == 2
    err_payload = bus.publish.await_args_list[0].args[1].payload
    assert err_payload["compliance_verdict"] == "failed"
    assert err_payload["recall_debug"] is None
    assert err_payload["memory_digest"] is None


@pytest.mark.asyncio
async def test_harness_run_publishes_post_turn_closure_on_bus() -> None:
    from app import bus_listener

    thought = make_thought()
    req = HarnessRunRequestV1(
        correlation_id="c-closure",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    appraisal = make_appraisal()
    reflection = make_reflection()
    motor = _motor_result(thought)

    async def _fake_finalize_chain(**kwargs: object) -> HarnessFinalizeChainResult:
        from orion.harness.finalize import emit_turn_outcome_molecule, emit_verdict_molecule

        verdict = await emit_verdict_molecule(
            correlation_id="c-closure",
            reflection=reflection,
            bus=kwargs["bus"],
        )
        outcome = await emit_turn_outcome_molecule(
            correlation_id="c-closure",
            thought=thought,
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            draft_text="internal draft",
            final_text="final for juniper",
            finalize_changed=False,
            bus=kwargs["bus"],
        )
        return HarnessFinalizeChainResult(
            final_text="final for juniper",
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            outcome_molecule=outcome,
            finalize_changed=False,
            quick_lane_skipped_5b=True,
            verdict_molecule_id="verdict-closure",
        )

    bus = AsyncMock()
    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=motor)),
    ), patch.object(bus_listener, "run_harness_finalize_chain", _fake_finalize_chain):
        run = await bus_listener.handle_harness_run_request(
            bus,
            req,
            reply_to="orion:harness:run:result:c-closure",
        )

    assert run.finalize_ran is True
    channels = [call.args[0] for call in bus.publish.await_args_list]
    assert bus_listener.settings.channel_post_turn_closure in channels
    assert bus_listener.settings.channel_harness_run_artifact in channels

    closure_calls = [
        call
        for call in bus.publish.await_args_list
        if call.args[0] == bus_listener.settings.channel_post_turn_closure
    ]
    assert len(closure_calls) == 1
    closure_envelope = closure_calls[0].args[1]
    assert closure_envelope.kind == "harness.post_turn.closure.v1"
    assert closure_envelope.payload["correlation_id"] == "c-closure"
    assert closure_envelope.payload["surprise_unresolved"] is False


@pytest.mark.asyncio
async def test_harness_run_refused_when_thought_deferred() -> None:
    from app import bus_listener

    capsule = make_grounding_capsule()
    thought = make_thought(disposition="defer").model_copy(
        update={"grounding_capsule": capsule}
    )
    req = HarnessRunRequestV1(
        correlation_id="c-defer",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    bus = AsyncMock()
    run = await bus_listener.handle_harness_run_request(
        bus,
        req,
        reply_to="orion:harness:run:result:c-defer",
    )
    assert run.compliance_verdict == "refused"
    assert run.finalize_ran is False
    assert bus.publish.await_count >= 2
    channels = [call.args[0] for call in bus.publish.await_args_list]
    assert "orion:harness:run:result:c-defer" in channels
    assert bus_listener.settings.channel_harness_run_artifact in channels
    # recall carries even when the motor never runs (refusal path)
    assert run.memory_digest == (capsule.memory_digest or capsule.continuity_digest)
    assert run.recall_debug is not None


@pytest.mark.asyncio
async def test_harness_run_carries_recall_on_motor_fail() -> None:
    from app import bus_listener

    capsule = make_grounding_capsule()
    thought = make_thought().model_copy(update={"grounding_capsule": capsule})
    req = HarnessRunRequestV1(
        correlation_id="c-motorfail",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    empty_motor = HarnessMotorResult(
        draft_text="",
        grammar_receipts=[],
        step_count=0,
        exit_code=1,
        draft_molecule=None,
    )

    bus = AsyncMock()
    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=empty_motor)),
    ):
        run = await bus_listener.handle_harness_run_request(
            bus,
            req,
            reply_to="orion:harness:run:result:c-motorfail",
        )

    assert run.finalize_ran is False
    assert run.memory_digest == (capsule.memory_digest or capsule.continuity_digest)
    assert run.recall_debug is not None
    assert run.recall_debug["source"] == "pcr_phase3"


@pytest.mark.asyncio
async def test_a_motor_that_produced_no_draft_still_reports_its_leg_duration() -> None:
    """The case the number matters MOST, and a different code path.

    When the motor returns no draft the governor early-returns before the
    finalize chain, so this does not share a line with the success path tested
    above. A turn that burned the whole 1600s budget and salvaged nothing is
    precisely the one an operator needs the duration for -- and it is the one
    whose journal entry never gets written, leaving the run artifact as the
    only record.
    """
    from app import bus_listener

    thought = make_thought()
    req = HarnessRunRequestV1(
        correlation_id="c-no-draft",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    motor = HarnessMotorResult(
        draft_text="",
        step_count=76,
        exit_code=None,
        compliance_verdict="failed",
        grounding_status="fcc_timeout",
        draft_molecule=None,
        fcc_elapsed_sec=1600.2,
    )

    bus = AsyncMock()
    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=motor)),
    ):
        run = await bus_listener.handle_harness_run_request(
            bus,
            req,
            reply_to="orion:harness:run:result:c-no-draft",
        )

    assert run.final_text is None
    assert run.grounding_status == "fcc_timeout"
    assert run.fcc_elapsed_sec == 1600.2


@pytest.mark.asyncio
async def test_harness_run_carries_source_fetches_from_the_motor() -> None:
    """World-pulse Stage 1 refuses a `done` without tool-trace read evidence
    (orion/world_pulse_read/read_evidence.py). The governor is the only place
    that sees the raw tool_use/tool_result pairs, so dropping the field here
    would turn every real read into `no_read_evidence:harness_unreported`."""
    from app import bus_listener
    from orion.schemas.reading import SourceFetchEvidenceV1

    thought = make_thought()
    req = HarnessRunRequestV1(
        correlation_id="c-fetches",
        thought_event=thought,
        user_message="read this",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    appraisal = make_appraisal()
    reflection = make_reflection()
    motor = _motor_result(thought)
    motor.source_fetches = [
        SourceFetchEvidenceV1(url="https://ex.com/a", tool_name="WebFetch", content_chars=1500)
    ]

    async def _fake_finalize_chain(**_: object) -> HarnessFinalizeChainResult:
        from orion.harness.finalize import emit_turn_outcome_molecule, emit_verdict_molecule

        verdict = await emit_verdict_molecule(
            correlation_id="c-fetches", reflection=reflection, publish_fn=AsyncMock()
        )
        outcome = await emit_turn_outcome_molecule(
            correlation_id="c-fetches",
            thought=thought,
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            draft_text="internal draft",
            final_text="final",
            finalize_changed=False,
            publish_fn=AsyncMock(),
        )
        return HarnessFinalizeChainResult(
            final_text="final",
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=verdict,
            outcome_molecule=outcome,
            finalize_changed=False,
            quick_lane_skipped_5b=True,
            verdict_molecule_id="verdict-1",
        )

    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=motor)),
    ), patch.object(bus_listener, "run_harness_finalize_chain", _fake_finalize_chain), patch.object(
        bus_listener, "emit_post_turn_closure", AsyncMock(return_value=AsyncMock())
    ):
        run = await bus_listener.handle_harness_run_request(
            AsyncMock(), req, reply_to="orion:harness:run:result:c-fetches"
        )

    assert run.source_fetches == motor.source_fetches


@pytest.mark.asyncio
async def test_cut_short_turn_keeps_its_marker_through_repair() -> None:
    """A motor-cut-short draft (orion/harness/cut_short.py) is rewritten by response
    repair into prose that reads finished. The governor must re-attach the marker so
    the turn is never presented as a full answer (live 2026-10-01: "I cannot complete
    this investigation... hit a context wall" shipped as Orion's answer)."""
    from app import bus_listener
    from orion.harness.cut_short import CUT_SHORT_MARKER

    thought = make_thought()
    req = HarnessRunRequestV1(
        correlation_id="c-1",
        thought_event=thought,
        user_message="investigate",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )
    motor = _motor_result(thought)
    motor.draft_text = f"{CUT_SHORT_MARKER}\n- Read returned: real evidence"
    motor.compliance_verdict = "partial"
    motor.grounding_status = "fcc_context_ceiling_exceeded"
    motor.cut_short_reason = "fcc_context_ceiling_exceeded"
    reflection = make_reflection()
    appraisal = make_appraisal()

    async def _fake_finalize_chain(**kwargs: object) -> HarnessFinalizeChainResult:
        return HarnessFinalizeChainResult(
            final_text="Here is the complete answer.",
            substrate_appraisal=appraisal,
            reflection=reflection,
            verdict_molecule=None,
            outcome_molecule=None,
            finalize_changed=True,
            quick_lane_skipped_5b=False,
            verdict_molecule_id="verdict-1",
        )

    with patch.object(
        bus_listener,
        "HarnessRunner",
        return_value=AsyncMock(run=AsyncMock(return_value=motor)),
    ), patch.object(bus_listener, "run_harness_finalize_chain", _fake_finalize_chain), patch.object(
        bus_listener,
        "emit_post_turn_closure",
        AsyncMock(return_value=AsyncMock()),
    ):
        run = await bus_listener.handle_harness_run_request(
            AsyncMock(), req, reply_to="orion:harness:run:result:c-1"
        )

    assert run.final_text.startswith(CUT_SHORT_MARKER)
    assert "Here is the complete answer." in run.final_text
    assert run.compliance_verdict == "partial"
    assert run.grounding_status == "fcc_context_ceiling_exceeded"


@pytest.mark.asyncio
async def test_run_artifact_carries_the_requests_workflow_label() -> None:
    """#3255: the caller's label for the turn's kind rides the request onto the published
    artifact, which is what sql-writer stores in harness_turn_trace.workflow."""
    from app import bus_listener

    thought = make_thought(disposition="defer").model_copy(
        update={"grounding_capsule": make_grounding_capsule()}
    )
    req = HarnessRunRequestV1(
        correlation_id="c-wf",
        thought_event=thought,
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        workflow="endogenous_outreach",
    )
    bus = AsyncMock()
    run = await bus_listener.handle_harness_run_request(bus, req, reply_to="orion:harness:run:result:c-wf")
    assert run.workflow == "endogenous_outreach"
    artifacts = [call.args[1] for call in bus.publish.await_args_list
                 if call.args[0] == bus_listener.settings.channel_harness_run_artifact]
    assert [env.payload["workflow"] for env in artifacts] == ["endogenous_outreach"]

    # No label on the request (an older Hub): the artifact says unknown, not a guess.
    bus = AsyncMock()
    bare = req.model_copy(update={"workflow": None})
    run = await bus_listener.handle_harness_run_request(bus, bare, reply_to="orion:harness:run:result:c-wf")
    assert run.workflow is None


@pytest.mark.asyncio
async def test_run_artifact_stamps_self_report_scope() -> None:
    """A scoped chat stamps the door on the published artifact. Another workflow does not."""
    from app import bus_listener

    from orion.fcc.self_report_tool_hook import self_report_allowed_tools
    from orion.schemas.thought import StanceHarnessSliceV1

    thought = make_thought(
        disposition="defer",
        stance_harness_slice=StanceHarnessSliceV1(
            task_mode="identity_dialogue",
            conversation_frame="reflective",
            interaction_regime="relational",
            answer_strategy="direct",
            needs_self_model_check=True,
        ),
    ).model_copy(update={"grounding_capsule": make_grounding_capsule()})
    req = HarnessRunRequestV1(
        correlation_id="c-scope",
        thought_event=thought,
        user_message="what can't you do right now",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        utterance_origin="juniper",
        workflow="chat",
        prime_block_dropped_lines=3,
        prime_block_dropped_concerns=2,
        prime_block_cut_concerns=0,
    )
    bus = AsyncMock()
    run = await bus_listener.handle_harness_run_request(bus, req, reply_to="orion:harness:run:result:c-scope")
    # What Prime's block left out reaches the stored turn record; 0 stays 0, never "unknown".
    assert (run.prime_block_dropped_lines, run.prime_block_dropped_concerns, run.prime_block_cut_concerns) == (3, 2, 0)
    assert run.self_report_tool_scope is True
    assert run.self_report_allowed_tool_count == len(self_report_allowed_tools())
    artifacts = [call.args[1] for call in bus.publish.await_args_list
                 if call.args[0] == bus_listener.settings.channel_harness_run_artifact]
    assert artifacts[0].payload["self_report_tool_scope"] is True
    assert artifacts[0].payload["self_report_allowed_tool_count"] == len(self_report_allowed_tools())

    quiet = req.model_copy(update={"workflow": "orion_day_letter", "utterance_origin": "orion"})
    bus = AsyncMock()
    run = await bus_listener.handle_harness_run_request(bus, quiet, reply_to="orion:harness:run:result:c-scope")
    assert run.self_report_tool_scope is None
    assert run.self_report_allowed_tool_count is None


@pytest.mark.asyncio
async def test_run_artifact_stamps_stance_contract_and_logs_it(caplog) -> None:
    """Epic 3, Orion r1 on PR #4680 q1/q9: every turn with a stance carries a
    readable invites_emergence / motor_discipline, and one log line names them."""
    import logging

    from app import bus_listener

    from orion.schemas.thought import StanceHarnessSliceV1

    thought = make_thought(
        disposition="defer",
        stance_harness_slice=StanceHarnessSliceV1(
            task_mode="identity_dialogue",
            conversation_frame="identity_emergence",
            interaction_regime="relational",
            answer_strategy="SpeakTheWant",
            needs_self_model_check=True,
            invites_emergence=True,
            invites_emergence_supplied=True,
        ),
    ).model_copy(update={"grounding_capsule": make_grounding_capsule()})
    req = HarnessRunRequestV1(
        correlation_id="c-emerge",
        thought_event=thought,
        user_message="(fixture)",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        utterance_origin="juniper",
        workflow="chat",
    )
    bus = AsyncMock()
    with caplog.at_level(logging.INFO):
        run = await bus_listener.handle_harness_run_request(bus, req, reply_to="orion:harness:run:result:c-emerge")
    assert run.invites_emergence is True
    assert run.motor_discipline == "emergence+self_report"
    artifacts = [call.args[1] for call in bus.publish.await_args_list
                 if call.args[0] == bus_listener.settings.channel_harness_run_artifact]
    assert artifacts[0].payload["invites_emergence"] is True
    assert artifacts[0].payload["motor_discipline"] == "emergence+self_report"
    assert artifacts[0].payload["invites_emergence_supplied"] is True
    assert any(
        "harness_stance_contract corr=c-emerge invites_emergence=True supplied=True" in rec.getMessage()
        for rec in caplog.records
    )

    plain_slice = thought.stance_harness_slice.model_copy(update={"invites_emergence": False})
    plain = req.model_copy(update={"thought_event": thought.model_copy(update={"stance_harness_slice": plain_slice})})
    bus = AsyncMock()
    run = await bus_listener.handle_harness_run_request(bus, plain, reply_to="orion:harness:run:result:c-emerge")
    assert run.invites_emergence is False
    assert run.motor_discipline == "self_report"
