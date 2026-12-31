from __future__ import annotations

from orion.schemas.cortex.schemas import PlanExecutionResult, StepExecutionResult


def _build_trace_metadata(res: PlanExecutionResult, *, req_extra: dict | None = None, ctx: dict | None = None) -> dict:
    from app.main import build_cognition_trace_metadata

    return build_cognition_trace_metadata(res, req_extra=req_extra or {}, ctx=ctx)


def test_a_reply_the_model_did_not_finish_is_marked_on_the_trace() -> None:
    """The step stays "success", so without the mark a scene the council threw away reads as a finished thought."""
    def trace(finish_reason: str) -> dict:
        block = {"content": '{"scene_summary": "a de', "raw": {"choices": [{"finish_reason": finish_reason}]}}
        step = StepExecutionResult(status="success", verb_name="vision_council_interpret", step_name="s", order=0,
                                   result={"LLMGatewayService": block}, latency_ms=1)
        return _build_trace_metadata(PlanExecutionResult(
            verb_name="vision_council_interpret", status="success", mode="brain", steps=[step], final_text=block["content"]))

    cut, whole = trace("length"), trace("stop")
    assert cut["status"] == "success" and cut["cut_short"] is True
    assert whole["cut_short"] is False


def test_metadata_includes_routing_and_presence_flags() -> None:
    res = PlanExecutionResult(
        verb_name="chat_general",
        status="success",
        mode="brain",
        steps=[
            StepExecutionResult(
                status="success",
                verb_name="chat_general",
                step_name="collect_metacog_context",
                order=0,
                result={"MetacogContextService": {}},
                latency_ms=10,
            ),
            StepExecutionResult(
                status="success",
                verb_name="chat_general",
                step_name="synthesize_chat_stance_brief",
                order=1,
                result={"LLMGatewayService": {"stance_brief": "secret"}},
                latency_ms=20,
            ),
            StepExecutionResult(
                status="success",
                verb_name="chat_general",
                step_name="llm_chat_general",
                order=2,
                result={"LLMGatewayService": {"content": "hello"}},
                latency_ms=30,
            ),
        ],
        final_text="hello",
        memory_used=True,
        metadata={"recall_profile": "chat.general.v1"},
    )
    meta = _build_trace_metadata(
        res,
        req_extra={
            "route_intent": "none",
            "session_id": "sess-1",
            "message_id": "msg-1",
        },
    )
    assert meta["verb"] == "chat_general"
    assert meta["mode"] == "brain"
    assert meta["recall_profile"] == "chat.general.v1"
    assert meta["chat_stance_debug_present"] is True
    assert meta["final_text_present"] is True
    assert meta["canonical_final_step_name"] == "llm_chat_general"
    assert meta["session_id"] == "sess-1"
    assert meta["message_id"] == "msg-1"
    assert "secret" not in str(meta)


def test_metadata_includes_repair_pressure_contract_from_ctx() -> None:
    res = PlanExecutionResult(
        verb_name="chat_general",
        status="success",
        mode="brain",
        steps=[],
        final_text="paste-ready answer",
    )
    meta = _build_trace_metadata(
        res,
        ctx={
            "session_id": "sess-rp",
            "metadata": {
                "repair_pressure_contract": {
                    "mode": "concrete_bias",
                    "rules": ["be more specific"],
                },
                "substrate_effect_summary": {
                    "appraisal_kind": "repair_pressure",
                    "level": 0.698,
                    "level_label": "MEDIUM",
                    "confidence": 0.65,
                    "changed_behavior": "concrete_bias",
                    "evidence_count": 7,
                },
            },
        },
    )
    assert meta["substrate_effect_attached"] is True
    assert meta["repair_pressure_contract"]["mode"] == "concrete_bias"
    assert meta["repair_pressure_mode"] == "concrete_bias"
    assert meta["repair_pressure_level_label"] == "MEDIUM"
    assert meta["repair_pressure_changed_behavior"] == "concrete_bias"
    assert meta["substrate_effect_summary"]["evidence_count"] == 7


def test_metadata_keeps_only_a_valid_otel_trace_id() -> None:
    from app.main import build_cognition_trace_metadata

    res = PlanExecutionResult(
        verb_name="chat_general",
        status="success",
        mode="brain",
        steps=[],
        final_text="hi",
    )
    tid = "ab" * 16
    meta = build_cognition_trace_metadata(
        res,
        envelope_trace={
            "otel_trace_id": tid,
            "otel_span_id": "12" * 8,
            "degraded": True,
            "trace_id": "not-the-otel-id",
        },
    )
    assert meta["otel_trace_id"] == tid
    assert "otel_span_id" not in meta
    assert "degraded" not in meta
    assert "not-the-otel-id" not in meta.values()

    bare = build_cognition_trace_metadata(res, envelope_trace={"otel_trace_id": "nope"})
    assert "otel_trace_id" not in bare


def test_metadata_repair_pressure_absent_when_not_attached() -> None:
    res = PlanExecutionResult(
        verb_name="chat_general",
        status="success",
        mode="brain",
        steps=[],
        final_text="hello",
    )
    meta = _build_trace_metadata(res, ctx={"metadata": {}})
    assert meta["substrate_effect_attached"] is False
    assert meta["repair_pressure_contract"] is None
    assert meta["repair_pressure_mode"] is None
