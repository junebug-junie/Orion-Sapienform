from __future__ import annotations

from app.router import (
    _extract_final_text,
    _extract_reasoning_payload,
    _should_fail_empty_runtime_skill_output,
    _structured_output_expected,
    _thinking_enabled_from_ctx,
)
from orion.schemas.cortex.schemas import StepExecutionResult


def _step(payload: dict, *, verb_name: str = "x", step_name: str = "llm") -> StepExecutionResult:
    return StepExecutionResult(
        status="success",
        verb_name=verb_name,
        step_name=step_name,
        order=0,
        result={"LLMGatewayService": payload},
        latency_ms=1,
        node="n",
        logs=[],
        error=None,
    )


def test_shared_final_text_assembly_strips_closed_think_blocks() -> None:
    final_text, diag = _extract_final_text([
        _step({"content": "<think>reasoning</think>{\"mode\":\"manual\",\"title\":\"Arc\",\"body\":\"Kept going.\"}"})
    ], verb_name="journal.compose")
    assert final_text.startswith('{"mode"')
    assert diag["think_tags_detected"] is True
    assert diag["think_stripping_applied"] is True


def test_shared_final_text_assembly_strips_unclosed_think_blocks_safely() -> None:
    final_text, diag = _extract_final_text([
        _step({"content": "Visible answer\n<think>hidden chain"})
    ], verb_name="chat_general")
    assert final_text == "Visible answer"
    assert diag["think_tags_detected"] is True


def test_structured_verb_recovers_json_after_reasoning_prose() -> None:
    final_text, diag = _extract_final_text([
        _step({"content": "Okay, I should think this through. {\"mode\":\"manual\",\"title\":\"Arc\",\"body\":\"Kept going.\"}"})
    ], verb_name="journal.compose")
    assert final_text == '{"mode":"manual","title":"Arc","body":"Kept going."}'
    assert diag["structured_output_sanitized"] is True


def test_stance_react_structured_verb_extracts_json_object() -> None:
    payload = '{"event_id":"t-1","correlation_id":"c-1","imperative":"hi","tone":"warm"}'
    final_text, diag = _extract_final_text([
        _step({"content": f"Stance react output:\\n```json\\n{payload}\\n```"})
    ], verb_name="stance_react")
    assert '"event_id":"t-1"' in final_text
    assert diag["structured_json_extraction_attempted"] is True


def test_harness_finalize_reflect_structured_verb_extracts_json_object() -> None:
    payload = (
        '{"correlation_id":"c-1","thought_event_id":"t-1","substrate_appraisal_id":"a-1",'
        '"draft_hash":"d-1","imperative":"x","tone":"y","strain_refs":[],"alignment_verdict":"aligned",'
        '"alignment_notes":[],"strain_unresolved":false}'
    )
    final_text, diag = _extract_final_text([
        _step({"content": f"Reflection:\\n```json\\n{payload}\\n```"})
    ], verb_name="harness_finalize_reflect")
    assert '"alignment_verdict":"aligned"' in final_text
    assert diag["structured_json_extraction_attempted"] is True


def test_structured_verb_uses_clean_final_answer_not_reasoning_fields() -> None:
    final_text, diag = _extract_final_text([
        _step(
            {
                "content": '{"mode":"manual","title":"Final","body":"Visible answer."}',
                "reasoning_content": "I should draft a response first",
                "reasoning_trace": {"content": "hidden"},
            }
        )
    ], verb_name="journal.compose")
    assert final_text == '{"mode":"manual","title":"Final","body":"Visible answer."}'
    assert diag["source_field"] == "content"


def test_structured_verb_with_only_contaminated_text_is_rejected() -> None:
    final_text, diag = _extract_final_text([
        _step({"content": "Okay, I need to write a journal entry."})
    ], verb_name="concept_induction_journal_synthesize")
    assert final_text == ""
    assert diag["structured_output_rejected"] is True
    assert diag["structured_json_extraction_attempted"] is True


def test_chat_general_preserves_visible_answer_after_think_stripping() -> None:
    final_text, diag = _extract_final_text([
        _step({"content": "<think>scratchpad</think>Here is the answer."})
    ], verb_name="chat_general")
    assert final_text == "Here is the answer."
    assert diag["result_len"] == len("Here is the answer.")


def test_journal_compose_regression_prefers_structured_json_fragment() -> None:
    final_text, _ = _extract_final_text([
        _step({"content": "I will now return JSON.\n{\"mode\":\"manual\",\"title\":\"Grounded Arc\",\"body\":\"Kept going.\"}"})
    ], verb_name="journal.compose")
    assert final_text == '{"mode":"manual","title":"Grounded Arc","body":"Kept going."}'


def test_router_allows_github_compactor_digest_v1() -> None:
    assert _structured_output_expected("github_compactor_digest_v1") is True


def test_router_allows_chat_history_compactor_digest_v1() -> None:
    assert _structured_output_expected("chat_history_compactor_digest_v1") is True


def test_router_allows_substrate_probe_verbs() -> None:
    assert _structured_output_expected("substrate.inspect") is True
    assert _structured_output_expected("substrate.summarize") is True
    assert _structured_output_expected("substrate.observe") is True


def test_github_compactor_digest_regression_strips_think_and_returns_json() -> None:
    final_text, _ = _extract_final_text([
        _step({
            "content": (
                '<think>check format</think>\n'
                '{"card_summary":"Hub polish.","journal_title":"Repo day",'
                '"journal_body":"Merged #9 for hub UI.","pr_refs":["#9"]}'
            )
        })
    ], verb_name="github_compactor_digest_v1")
    assert final_text == (
        '{"card_summary":"Hub polish.","journal_title":"Repo day",'
        '"journal_body":"Merged #9 for hub UI.","pr_refs":["#9"]}'
    )


def test_concept_induction_regression_strips_think_and_returns_json() -> None:
    final_text, _ = _extract_final_text([
        _step({"content": "<think>check format</think>\n{\"mode\":\"manual\",\"title\":\"Synthesis\",\"body\":\"Stable output.\"}"})
    ], verb_name="concept_induction_journal_synthesize")
    assert final_text == '{"mode":"manual","title":"Synthesis","body":"Stable output."}'


def test_structured_verb_recovers_json_from_sibling_payload_field() -> None:
    final_text, diag = _extract_final_text([
        _step(
            {
                "content": "<think>inner monologue only</think>",
                "text": '{"mode":"manual","title":"Recovered","body":"From text field."}',
            }
        )
    ], verb_name="concept_induction_journal_synthesize")
    assert final_text == '{"mode":"manual","title":"Recovered","body":"From text field."}'
    assert diag["source_field"] == "text"
    assert diag["candidate_count"] == 1
    assert diag["rejected_candidate_count"] == 0


def test_structured_verb_keeps_scanning_candidates_after_rejecting_first() -> None:
    final_text, diag = _extract_final_text([
        _step({"text": '{"mode":"manual","title":"Recovered","body":"From text field."}'}),
        _step({"content": "not json at all"}),
    ], verb_name="concept_induction_journal_synthesize")
    assert final_text == '{"mode":"manual","title":"Recovered","body":"From text field."}'
    assert diag["source_field"] == "text"
    assert diag["candidate_count"] == 2
    assert diag["rejected_candidate_count"] == 1


def test_chat_general_does_not_blank_clean_visible_answer() -> None:
    final_text, diag = _extract_final_text([
        _step({"content": "Visible final answer without tags."})
    ], verb_name="chat_general")
    assert final_text == "Visible final answer without tags."
    assert diag["result_len"] == len("Visible final answer without tags.")


def test_chat_general_strips_internal_planning_lead_in() -> None:
    final_text, diag = _extract_final_text([
        _step({"content": "Okay, so the user wants a quick fix.\nI should keep this concise.\nHere is the actual answer."})
    ], verb_name="chat_general")
    assert final_text == "Here is the actual answer."
    assert diag["planning_stripping_applied"] is True


def test_chat_general_marks_truncation_when_finish_reason_length() -> None:
    final_text, diag = _extract_final_text([
        _step({"content": "Partial answer that stops", "raw": {"choices": [{"finish_reason": "length"}]}})
    ], verb_name="chat_general")
    assert final_text.endswith("…")
    assert diag["truncation_detected"] is True


def test_chat_general_strips_close_tag_only_think_compat() -> None:
    final_text, diag = _extract_final_text([
        _step({"content": "internal plan only</think>User-visible answer."})
    ], verb_name="chat_general")
    assert final_text == "User-visible answer."
    assert diag["think_close_tag_only_detected"] is True


def test_chat_general_rejects_remaining_planner_candidate_after_cleanup() -> None:
    final_text, diag = _extract_final_text([
        _step({"content": "Okay, I need to draft this carefully.\nI should ensure it is safe."})
    ], verb_name="chat_general")
    assert final_text == ""
    assert diag["planning_candidate_rejected"] is True


def test_extract_reasoning_payload_preserves_inline_think_when_no_provider_reasoning() -> None:
    _, inline_think_content, thinking_source, _ = _extract_reasoning_payload(
        [
            _step(
                {
                    "content": "Visible answer.",
                    "inline_think_content": "hidden thinking",
                    "thinking_source": "inline_think",
                }
            )
        ],
        think_close_tag_only_detected=True,
    )
    assert inline_think_content == "hidden thinking"
    assert thinking_source == "inline_think_close_tag_only"


def test_extract_reasoning_payload_reasoning_content_is_plain_string_not_trace_dict() -> None:
    """Regression guard for router.py's reasoning_char_count computation
    (len(reasoning_content or "")): reasoning_content must stay a plain string even
    when reasoning_trace is a real dict payload, so the char count reflects only the
    actual reasoning text -- not reasoning_trace's structural fields (trace_id,
    correlation_id, model, etc.) stringified on top. An earlier version of this fix
    computed len(str(reasoning_content or "")) + len(str(reasoning_trace or "")),
    which double-counted this same text plus ~340 chars of dict-repr noise (found
    live in code review)."""
    real_text = "Because the cache was stale, I re-fetched before answering."
    reasoning_content, _, _, reasoning_trace = _extract_reasoning_payload(
        [
            _step(
                {
                    "content": "Visible answer.",
                    "reasoning_content": real_text,
                    "reasoning_trace": {
                        "trace_id": "11111111-1111-1111-1111-111111111111",
                        "correlation_id": "corr-abc",
                        "model": "some-model",
                        "content": real_text,
                    },
                    "thinking_source": "provider_reasoning",
                }
            )
        ],
    )
    assert reasoning_content == real_text
    assert isinstance(reasoning_trace, dict)
    assert len(reasoning_content or "") == len(real_text)


def test_extract_reasoning_payload_falls_back_to_prior_step_results() -> None:
    reasoning_content, inline_think_content, thinking_source, _ = _extract_reasoning_payload(
        [],
        prior_step_results=[
            {
                "result": {
                    "LLMGatewayService": {
                        "inline_think_content": "prior hidden",
                        "thinking_source": "inline_think",
                    }
                }
            }
        ],
        think_close_tag_only_detected=False,
    )
    assert reasoning_content is None
    assert inline_think_content == "prior hidden"
    assert thinking_source == "inline_think_full_block"


def test_extract_reasoning_payload_chat_general_uses_only_llm_chat_general_canonical_step() -> None:
    reasoning_content, inline_think_content, thinking_source, _ = _extract_reasoning_payload(
        [
            _step(
                {"inline_think_content": "authoritative chat thought", "thinking_source": "inline_think"},
                verb_name="chat_general",
                step_name="llm_chat_general",
            ),
            _step(
                {"inline_think_content": "stance thought that must be ignored", "thinking_source": "inline_think"},
                verb_name="chat_general",
                step_name="synthesize_chat_stance_brief",
            ),
        ],
        prior_step_results=[
            {
                "result": {
                    "LLMGatewayService": {
                        "inline_think_content": "follow-on same-corr thought that must not overwrite",
                        "thinking_source": "inline_think",
                    }
                }
            }
        ],
        think_close_tag_only_detected=False,
        canonical_verb_name="chat_general",
        canonical_step_name="llm_chat_general",
    )
    assert reasoning_content is None
    assert inline_think_content == "authoritative chat thought"
    assert thinking_source == "inline_think_full_block"


def test_runtime_skill_empty_final_text_fail_closes() -> None:
    assert _should_fail_empty_runtime_skill_output(
        overall_status="success",
        verb_name="skills.runtime.docker_prune_stopped_containers.v1",
        final_text="",
    ) is True


def test_runtime_skill_extracts_terminal_text_from_final_text_field() -> None:
    final_text, diag = _extract_final_text(
        [
            _step(
                {
                    "ok": True,
                    "status": "dry_run",
                    "final_text": "{\"dry_run\":true,\"matched_container_count\":4}",
                }
            )
        ],
        verb_name="skills.runtime.docker_prune_stopped_containers.v1",
    )
    assert final_text == "{\"dry_run\":true,\"matched_container_count\":4}"
    assert diag["source_field"] == "final_text"
    assert diag["result_len"] > 0


def test_extract_final_text_leaves_identity_inversion_for_post_extract_guard() -> None:
    final_text, diag = _extract_final_text(
        [_step({"content": "You're Oríon. I'm here."})],
        verb_name="chat_general",
    )
    assert final_text.startswith("You're Oríon")
    assert not diag.get("identity_boundary_applied")


def test_runtime_skill_falls_back_to_status_and_error_when_terminal_text_missing() -> None:
    final_text, diag = _extract_final_text(
        [
            _step(
                {
                    "ok": False,
                    "status": "fail",
                    "error": {"message": "docker daemon unavailable"},
                }
            )
        ],
        verb_name="skills.runtime.docker_prune_stopped_containers.v1",
    )
    assert "status=fail" in final_text
    assert "docker daemon unavailable" in final_text
    assert diag["source_field"] == "runtime_fallback"


def test_extract_final_text_surfaces_provider_prompt_tokens_alongside_completion_tokens() -> None:
    final_text, diag = _extract_final_text(
        [_step({"content": "Answer.", "usage": {"prompt_tokens": 128, "completion_tokens": 42}})],
        verb_name="chat_general",
    )
    assert final_text == "Answer."
    assert diag["provider_completion_tokens"] == 42
    assert diag["provider_prompt_tokens"] == 128


def test_extract_final_text_prompt_tokens_falls_back_to_raw_usage() -> None:
    final_text, diag = _extract_final_text(
        [_step({"content": "Answer.", "raw": {"usage": {"prompt_tokens": 99, "completion_tokens": 7}}})],
        verb_name="chat_general",
    )
    assert final_text == "Answer."
    assert diag["provider_completion_tokens"] == 7
    assert diag["provider_prompt_tokens"] == 99


def test_thinking_enabled_from_ctx_true_when_template_kwarg_set() -> None:
    assert _thinking_enabled_from_ctx({"chat_template_kwargs": {"enable_thinking": True}}) is True


def test_thinking_enabled_from_ctx_false_when_absent() -> None:
    assert _thinking_enabled_from_ctx({}) is False


def test_thinking_enabled_from_ctx_false_when_explicitly_false() -> None:
    assert _thinking_enabled_from_ctx({"chat_template_kwargs": {"enable_thinking": False}}) is False


def test_thinking_enabled_from_ctx_never_raises_on_bad_shapes() -> None:
    assert _thinking_enabled_from_ctx({"chat_template_kwargs": "not-a-dict"}) is False
    assert _thinking_enabled_from_ctx({"chat_template_kwargs": None}) is False
    assert _thinking_enabled_from_ctx(None) is False  # type: ignore[arg-type]


def test_understanding_verbs_reach_their_own_reader_whole() -> None:
    """orion/understanding reads a bare list and every fence itself. The structured path keeps only the first object, and would
    repair a cut-off reply into a picture with fewer claims."""
    reply = '[{"text": "a", "evidence": ["E1"]}, {"text": "b", "evidence": ["E2"]}]'
    for verb in ("mind_understanding_v1", "understanding_grade_v1", "mind_expecting_v1"):
        assert _extract_final_text([_step({"content": f"<think>hm</think>{reply}"})], verb_name=verb)[0] == reply
