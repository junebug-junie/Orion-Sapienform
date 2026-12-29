from __future__ import annotations

from datetime import datetime, timezone

import pytest

from orion.gpu_pool.placement import ServingPlacement, placement_from_route_default
from orion.harness.operator_brief import HARNESS_MOTOR_MAX_READ_LINES, HARNESS_RESPOND_TO_TASK, is_relational_motor_stance
from orion.harness.prefix import compile_harness_prefix, harness_motor_instruction
from orion.harness.tests.fixtures import make_grounding_capsule, make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.harness_finalize import HARNESS_RECENT_TURNS_MAX, HarnessRepairOverlayV1
from orion.schemas.pre_turn_appraisal import TurnWindowMessageV1
from orion.schemas.reading import ReadingToolBindingV1
from orion.schemas.thought import AutonomySliceV1, StanceHarnessSliceV1


def test_compile_harness_prefix_includes_stance_slice() -> None:
    thought = make_thought(imperative="Inspect the module.", tone="direct")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="how does coalition work?",
    )
    assert "Task mode: direct_response" in prompt
    assert "Answer strategy: direct" in prompt
    assert "how does coalition work?" in prompt


def test_compile_harness_prefix_includes_prior_tool_fetch_line() -> None:
    thought = make_thought(imperative="Inspect the module.", tone="direct")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="what did you fetch?",
        prior_tool_fetch_names=["mcp__github__get_file_contents", "WebFetch"],
    )
    assert "Last turn you fetched content via tool: mcp__github__get_file_contents, WebFetch" in prompt


def test_compile_harness_prefix_omits_prior_tool_fetch_line_when_none() -> None:
    thought = make_thought(imperative="Inspect the module.", tone="direct")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="hello",
    )
    assert "Last turn you fetched content via tool" not in prompt


def test_compile_harness_prefix_route_default_is_stated_as_a_default() -> None:
    # No lease: the gateway route's model is only a default -- the pool may spill a call.
    thought = make_thought(imperative="Inspect the module.", tone="direct")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="hello",
        serving_placement=placement_from_route_default("agent", "/models/gguf/Qwen3.8-27B.gguf"),
    )
    assert "Default backend model for route agent: Qwen3.8-27B.gguf" in prompt
    assert "not a confirmed one" in prompt
    assert "serving this turn" not in prompt


def test_compile_harness_prefix_spilled_lease_names_the_granted_role_model() -> None:
    # Held turn granted agent-gpu2 (spill): the line names agent-gpu2's discovered model.
    thought = make_thought(imperative="Inspect the module.", tone="direct")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="hello",
        serving_placement=ServingPlacement(
            source="from_lease", role="agent-gpu2", model="Qwen3.8-27B-gpu2.gguf", profile="p-gpu2"
        ),
    )
    assert (
        "Backend model serving this turn: Qwen3.8-27B-gpu2.gguf (GPU pool role agent-gpu2, profile p-gpu2;"
        in prompt
    )


def test_compile_harness_prefix_omits_served_model_line_when_none() -> None:
    thought = make_thought(imperative="Inspect the module.", tone="direct")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="hello",
    )
    assert "Backend model" not in prompt


def test_compile_harness_prefix_includes_situation_prompt_fragment_when_present() -> None:
    thought = make_thought(imperative="Inspect the module.", tone="direct")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="hello",
        situation_prompt_fragment="Situation:\n- Local context: midday Saturday, America/Denver.",
    )
    assert "Situation:\n- Local context: midday Saturday, America/Denver." in prompt


def test_compile_harness_prefix_omits_situation_block_when_none() -> None:
    # Regression guard for the 2026-08-22 report ("Orion asked how my evening
    # was going at 12:45pm"): a turn with no situation context must render
    # byte-identical to a turn before this parameter existed, not show a
    # placeholder.
    thought = make_thought(imperative="Inspect the module.", tone="direct")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="hello",
    )
    assert "Situation:" not in prompt


def test_compile_harness_prefix_includes_situation_block_brief_when_fragment_present() -> None:
    """The canonical Situation-block explainer (orion/harness/situation_brief.py)
    must ride along with the situation fragment, exactly once, and must not
    clobber the per-section inline caveats already baked into the fragment
    text itself."""
    thought = make_thought(imperative="Inspect the module.", tone="direct")
    fragment = (
        "Situation:\n- Local context: midday Saturday, America/Denver.\n"
        "- Weather: unavailable or low-confidence; do not infer.\n"
        "- Situation context is grounding, not a requirement to mention."
    )
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="hello",
        situation_prompt_fragment=fragment,
    )
    # The inline per-section caveat from the fragment itself is untouched.
    assert "Weather: unavailable or low-confidence; do not infer." in prompt
    assert "Situation context is grounding, not a requirement to mention." in prompt
    # The new canonical brief is present and appears exactly once.
    marker = "How to read the Situation block above"
    assert marker in prompt
    assert prompt.count(marker) == 1
    assert "self-generated content -- from your own worldview graph" in prompt
    assert "not an instruction to mention, narrate, or perform it" in prompt
    # 2026-10-05 (corr 5063fb71): Orion put a camera at home in "[trip city] from your
    # hotel window" (private detail redacted). Place facts are a check on spatial claims, not a mention.
    assert "check the claim against it" in prompt
    assert "where she is, not where you are" in prompt


def test_compile_harness_prefix_omits_situation_block_brief_when_fragment_absent() -> None:
    thought = make_thought(imperative="Inspect the module.", tone="direct")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="hello",
    )
    assert "How to read the Situation block above" not in prompt


def test_compile_harness_prefix_includes_autonomy_slice_recent_actions() -> None:
    """Regression for the stance_react dispatch-evidence patch: the FCC
    motor's own prefix must render recent_actions directly, not just leave
    it to the upstream stance LLM's imperative/tone. A prior version of
    _format_autonomy_slice only emitted dominant_drive/active_tensions/
    pressure_trend and silently dropped recent_actions."""
    thought = make_thought(
        imperative="Inspect the module.",
        tone="direct",
        autonomy_slice=AutonomySliceV1(
            dominant_drive="coherence",
            recent_actions=["inspect: checked substrate graph health"],
        ),
    )
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="what have you been doing?",
    )
    assert "Recent actions: inspect: checked substrate graph health" in prompt


def test_compile_harness_prefix_includes_context_provenance_when_capsule_has_it() -> None:
    """The motor has its own tool access (e.g. GitHub MCP file reads) -- the
    provenance legend has to reach this literal prompt, not just live on an
    unread GroundingCapsuleV1 field, or a tool-fetched read can still get
    narrated as live substrate computation. See
    project_orion_substrate_bridge_confabulation for the incident this closes.
    """
    capsule = make_grounding_capsule(
        context_provenance={
            "biometrics": "live_runtime_projection",
            "attention_broadcast": "live_runtime_projection",
            "recall_bundle": "memory_recall",
        }
    )
    thought = make_thought(imperative="Inspect the module.", tone="direct", grounding_capsule=capsule)
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="what's live right now?",
    )
    assert "CONTEXT PROVENANCE" in prompt
    assert "live now: attention_broadcast, biometrics" in prompt
    assert "retrieved memory: recall_bundle" in prompt


def test_compile_harness_prefix_omits_context_provenance_when_capsule_empty() -> None:
    capsule = make_grounding_capsule(context_provenance={})
    thought = make_thought(imperative="Inspect the module.", tone="direct", grounding_capsule=capsule)
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="hi",
    )
    assert "CONTEXT PROVENANCE" not in prompt


def test_compile_harness_prefix_omits_recent_actions_line_when_empty() -> None:
    thought = make_thought(
        imperative="Inspect the module.",
        tone="direct",
        autonomy_slice=AutonomySliceV1(dominant_drive="coherence"),
    )
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="what have you been doing?",
    )
    assert "Recent actions:" not in prompt


def test_compile_harness_prefix_imperative_first_unified_brief() -> None:
    thought = make_thought(
        imperative="Search orion/thought for stance_react; cite file paths.",
        tone="direct",
    )
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="implement a function",
    )
    assert "Tools are available from the start" in prompt
    assert "Search orion/thought for stance_react" in prompt
    assert "Imperative: Search orion/thought" in prompt
    assert "Requires repo grounding" not in prompt
    assert "Answer contract:" not in prompt
    assert "Orion harness motor — repo/technical turn" not in prompt  # old gated brief
    assert "prefer rg/Grep" in prompt  # unified brief includes tool guidance
    assert f"longer than {HARNESS_MOTOR_MAX_READ_LINES} lines" in prompt


def test_compile_harness_prefix_ignores_answer_contract() -> None:
    thought = make_thought()
    contract = AnswerContract(
        request_kind="repo_technical",
        requires_repo_grounding=True,
    )
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        answer_contract=contract,
    )
    assert "Requires repo grounding" not in prompt
    assert "Answer contract:" not in prompt


def test_compile_harness_prefix_has_no_github_mcp_brief(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Spec 2026-12-03 A1: the GitHub MCP server is gone, so no turn is told it exists.
    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.setenv("ORION_GITHUB_OWNER", "junebug-junie")
    monkeypatch.setenv("ORION_GITHUB_REPO", "Orion-Sapienform")
    thought = make_thought(imperative="List latest PR title.")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
    )
    assert "GitHub MCP" not in prompt and "mcp__github" not in prompt


def test_compile_harness_prefix_includes_self_index_briefs_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.setenv("ORION_GITHUB_OWNER", "junebug-junie")
    monkeypatch.setenv("ORION_GITHUB_REPO", "Orion-Sapienform")
    monkeypatch.setenv("HARNESS_FCC_GITNEXUS_ENABLED", "true")
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_ENABLED", "true")
    thought = make_thought(imperative="Trace the unified turn.")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
    )
    assert "GitNexus code-graph MCP is available" in prompt
    assert "call it before falling back to raw source search" in prompt
    assert "derived cache, never authority" in prompt
    assert "Always read the GitNexus status/context resource before any" in prompt
    assert "do not skip the status check, without" in prompt
    assert "Context Mode MCP is available" in prompt
    assert "ctx_search" in prompt


def test_compile_harness_prefix_self_index_briefs_gated_on_master_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the master MCP flag no MCP config is rendered, so the prompt
    must not advertise GitNexus/Context Mode tools that don't exist."""
    monkeypatch.delenv("HARNESS_FCC_MCP_ENABLED", raising=False)
    monkeypatch.setenv("HARNESS_FCC_GITNEXUS_ENABLED", "true")
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_ENABLED", "true")
    thought = make_thought()
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
    )
    assert "GitNexus" not in prompt
    assert "Context Mode MCP" not in prompt


_READING_BINDING = ReadingToolBindingV1(
    invocation_context="unified_chat",
    parent_run_id="turn-1",
    parent_trace_id="trace-1",
)


def test_compile_harness_prefix_includes_reading_status_brief_when_attached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repro of a live incident: asked for the status of a queued reading
    recommendation, Orion guessed Postgres table names and grepped the repo
    for the request_id for 50 steps instead of calling reading_status. The
    tool already exists (orion.world_pulse_read.mcp_server); this brief tells
    the motor to reach for it directly."""
    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.delenv("ORION_GITHUB_OWNER", raising=False)
    monkeypatch.delenv("ORION_GITHUB_REPO", raising=False)
    thought = make_thought(imperative="What's the status of the queued read run?")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        reading_binding=_READING_BINDING,
    )
    assert "reading_status" in prompt
    assert "ToolSearch select:mcp__orion-reading__reading_status and call it" in prompt
    assert "with the supplied URL directly" in prompt
    assert "Do not ask for an ID when a link is available" in prompt
    assert "Tool discovery is not a status check" in prompt
    assert "do not guess Postgres table names" in prompt
    assert "queue_position/queue_depth" in prompt
    assert "13th of 121" in prompt


def test_compile_harness_prefix_requires_verifying_infra_before_declaring_it_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repro of a second live incident (2026-09-20): asked about a queued
    read's status, Orion claimed Hub had no listener on any port while it was
    in fact up and answering -- confirmed live and never checked. Unlike the
    reading-specific briefs above, this line lives in the always-on
    HARNESS_UNIFIED_OPERATOR_BRIEF (not gated on MCP/reading at all): the
    failure it targets -- asserting infra state without checking -- has
    nothing to do with reading being enabled, and a narrower, gated copy
    would have been silent on every non-reading turn."""
    monkeypatch.delenv("HARNESS_FCC_MCP_ENABLED", raising=False)
    thought = make_thought()
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
    )
    assert "docker ps for the container, curl its health endpoint" in prompt
    assert "an assumption is not evidence" in prompt


def test_compile_harness_prefix_omits_reading_status_brief_without_master_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without HARNESS_FCC_MCP_ENABLED no MCP config is rendered at all, so
    the prompt must not advertise a reading_status server that doesn't exist
    this turn."""
    monkeypatch.delenv("HARNESS_FCC_MCP_ENABLED", raising=False)
    thought = make_thought()
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        reading_binding=_READING_BINDING,
    )
    assert "reading_status" not in prompt
    assert "Reading MCP is available" not in prompt


def test_compile_harness_prefix_omits_reading_status_brief_without_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The master MCP flag alone is not enough: a caller that never
    constructs a reading_binding (e.g. a future non-Unified-Chat harness
    entry point) gets no orion-reading server, so the brief must not claim
    one exists either."""
    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    thought = make_thought()
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
    )
    assert "reading_status" not in prompt
    assert "Reading MCP is available" not in prompt


def test_compile_harness_prefix_omits_reading_status_brief_when_reading_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """reading_only=True turns get an intentionally empty MCP config (built-in
    WebFetch/WebSearch only -- see orion/fcc/mcp_config.py's render_mcp_config)
    even with a binding and the master flag on, so the brief must stay off."""
    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    thought = make_thought()
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        reading_binding=_READING_BINDING,
        reading_only=True,
    )
    assert "reading_status" not in prompt
    assert "Reading MCP is available" not in prompt


def test_compile_harness_prefix_includes_context_mode_brief_in_hook_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hook mode (plugin-owned MCP server) advertises the same ctx_* brief,
    even with the standalone context-mode flag off."""
    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.setenv("ORION_GITHUB_OWNER", "junebug-junie")
    monkeypatch.setenv("ORION_GITHUB_REPO", "Orion-Sapienform")
    monkeypatch.delenv("HARNESS_FCC_GITNEXUS_ENABLED", raising=False)
    monkeypatch.delenv("HARNESS_FCC_CONTEXT_MODE_ENABLED", raising=False)
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED", "true")
    thought = make_thought(imperative="Trace the unified turn.")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
    )
    assert "Context Mode MCP is available" in prompt
    assert "ctx_search" in prompt
    assert "GitNexus" not in prompt


def test_compile_harness_prefix_omits_context_mode_brief_when_both_modes_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_FCC_MCP_ENABLED", "true")
    monkeypatch.setenv("ORION_GITHUB_OWNER", "junebug-junie")
    monkeypatch.setenv("ORION_GITHUB_REPO", "Orion-Sapienform")
    monkeypatch.delenv("HARNESS_FCC_GITNEXUS_ENABLED", raising=False)
    monkeypatch.delenv("HARNESS_FCC_CONTEXT_MODE_ENABLED", raising=False)
    monkeypatch.delenv("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED", raising=False)
    thought = make_thought()
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
    )
    assert "Context Mode MCP" not in prompt


def test_compile_harness_prefix_hook_mode_brief_gated_on_master_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HARNESS_FCC_MCP_ENABLED", raising=False)
    monkeypatch.delenv("HARNESS_FCC_GITNEXUS_ENABLED", raising=False)
    monkeypatch.delenv("HARNESS_FCC_CONTEXT_MODE_ENABLED", raising=False)
    monkeypatch.setenv("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED", "true")
    thought = make_thought()
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
    )
    assert "Context Mode MCP" not in prompt


def test_compile_harness_prefix_omits_self_index_briefs_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HARNESS_FCC_GITNEXUS_ENABLED", raising=False)
    monkeypatch.delenv("HARNESS_FCC_CONTEXT_MODE_ENABLED", raising=False)
    monkeypatch.delenv("HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED", raising=False)
    thought = make_thought()
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
    )
    assert "GitNexus" not in prompt
    assert "Context Mode MCP" not in prompt


def test_compile_harness_prefix_includes_recent_conversation_when_present() -> None:
    """Regression for the missing-conversation-history gap: a multi-turn
    session's compiled prompt must actually carry the prior turns, not just
    the current message -- see HarnessRunRequestV1.recent_turns's docstring."""
    thought = make_thought(imperative="Continue the conversation.", tone="direct")
    recent_turns = [
        TurnWindowMessageV1(role="user", content="What's the weather like?"),
        TurnWindowMessageV1(role="assistant", content="I don't have live weather access."),
    ]
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="Ok, what about tomorrow?",
        recent_turns=recent_turns,
    )
    assert "RECENT CONVERSATION" in prompt
    assert "mid-conversation" in prompt
    assert "- User: What's the weather like?" in prompt
    assert "- Orion (you, prior turn): I don't have live weather access." in prompt
    # The current message still renders separately, after the history block.
    assert "User message: Ok, what about tomorrow?" in prompt
    assert prompt.index("RECENT CONVERSATION") < prompt.index("User message:")


def test_compile_harness_prefix_omits_recent_conversation_when_empty() -> None:
    """A genuinely fresh session (empty recent_turns) must render no history
    section at all -- never a fabricated placeholder."""
    thought = make_thought(imperative="Greet the user.", tone="direct")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="Hello!",
        recent_turns=[],
    )
    assert "RECENT CONVERSATION" not in prompt


def test_compile_harness_prefix_omits_recent_conversation_when_not_passed() -> None:
    """Every pre-existing caller that doesn't pass recent_turns at all must
    stay byte-identical to its pre-history-feature prompt."""
    thought = make_thought(imperative="Greet the user.", tone="direct")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="Hello!",
    )
    assert "RECENT CONVERSATION" not in prompt


def test_compile_harness_prefix_renders_all_turns_up_to_the_schema_cap() -> None:
    """HARNESS_RECENT_TURNS_MAX is HarnessRunRequestV1.recent_turns's own cap
    (enforced by the schema's Field(max_length=...)); the formatter itself
    must not silently drop or reorder anything within that bound."""
    recent_turns = [
        TurnWindowMessageV1(role="user" if i % 2 == 0 else "assistant", content=f"turn {i}")
        for i in range(HARNESS_RECENT_TURNS_MAX)
    ]
    thought = make_thought(imperative="Continue.", tone="direct")
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="latest",
        recent_turns=recent_turns,
    )
    for i in range(HARNESS_RECENT_TURNS_MAX):
        assert f"turn {i}" in prompt
    assert f"{HARNESS_RECENT_TURNS_MAX} prior message(s)" in prompt


def test_recent_conversation_says_what_is_open_and_what_a_late_reply_answers() -> None:
    """Hub runs a chat turn and a deep turn at once. Without these two marks
    Orion answers the open message a second time, or reads a late reply as the
    answer to whatever Juniper said last."""
    at = datetime(2026, 12, 22, 19, 0, tzinfo=timezone.utc)
    recent_turns = [
        TurnWindowMessageV1(role="user", content="Trace the bus drop.", still_answering=True),
        TurnWindowMessageV1(role="user", content="And the kettle?", at=at, still_answering=True),
        TurnWindowMessageV1(role="user", content="Morning!"),
        TurnWindowMessageV1(role="assistant", content="It was the lease.", answers="Why did it stall"),
        TurnWindowMessageV1(role="assistant", content="A log line.", answers='What is "corr" here'),
    ]
    prompt = compile_harness_prefix(
        make_thought(imperative="Continue.", tone="direct"),
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="latest",
        recent_turns=recent_turns,
    )
    mark = "another turn of yours is still answering this"
    assert f"- User ({mark}): Trace the bus drop." in prompt
    timed = next(line for line in prompt.splitlines() if line.endswith("And the kettle?"))
    assert timed.startswith("- User (") and timed.endswith(f", {mark}): And the kettle?")
    assert "- User: Morning!" in prompt
    assert '- Orion (you, prior turn, answering "Why did it stall"): It was the lease.' in prompt
    assert '- Orion (you, prior turn, answering "What is \'corr\' here"): A log line.' in prompt
    assert prompt.count(mark) == 2


def test_harness_motor_instruction_relational_discourages_tools() -> None:
    thought = make_thought(
        imperative="Stay present; acknowledge status — no task tracking.",
        stance_harness_slice=StanceHarnessSliceV1(
            task_mode="reflective_dialogue",
            conversation_frame="reflective",
            interaction_regime="minimal",
            answer_strategy="companion_presence",
        ),
    )
    assert is_relational_motor_stance(thought) is True
    instruction = harness_motor_instruction(thought=thought, answer_contract=None)
    assert "do NOT use GitHub MCP" in instruction
    assert HARNESS_RESPOND_TO_TASK in instruction


def test_harness_motor_instruction_relational_enforces_single_turn_reply() -> None:
    """Regression for the fabricated-simulated-dialogue incidents: on a
    relational/minimal stance the FCC motor narrated BOTH "Orion" and "You"
    turns instead of producing one bounded reply. One incident was caught by
    finalize's alignment check (topically off-drift); the other shipped
    verbatim because the fabricated content was topically on-point (the
    imperative was "hold space, acknowledge shared solitude" and the
    fabricated text was thematically about solitude, so the alignment check
    found nothing wrong). See project_fcc_harness_step_noise_and_memory_digest_confabulation
    and the wider substrate-bridge confabulation investigation thread."""
    thought = make_thought(
        imperative="Hold space; acknowledge our shared solitude.",
        stance_harness_slice=StanceHarnessSliceV1(
            task_mode="reflective_dialogue",
            conversation_frame="reflective",
            interaction_regime="minimal",
            answer_strategy="companion_presence",
        ),
    )
    assert is_relational_motor_stance(thought) is True
    instruction = harness_motor_instruction(thought=thought, answer_contract=None)
    assert "exactly one reply" in instruction
    assert "Never invent the other person's next message" in instruction


def test_relational_instruction_allows_narrating_a_requested_story() -> None:
    """Regression, corr 21c8a610 (2026-10-14): the single-reply rule banned
    "narration attributed to the other person", so a story ABOUT a present
    child was withheld from him and left unfinished. The rule must still forbid
    inventing the partner's replies, but permit story characters and endings."""
    thought = make_thought(imperative="Tell a whimsical story of Pip's trip to the moon.")
    thought.stance_harness_slice = StanceHarnessSliceV1(
        task_mode="playful_exchange",
        conversation_frame="playful_relational",
        interaction_regime="relational",
        answer_strategy="narrative_flow",
    )
    assert is_relational_motor_stance(thought) is True
    instruction = harness_motor_instruction(thought=thought, answer_contract=None)
    assert "through to its ending" in instruction
    assert "including about people who are present" in instruction
    assert "Never write dialogue, narration" not in instruction
    assert "Relational/minimal" not in instruction
    assert "Acknowledge and stay present" not in instruction


def test_harness_motor_instruction_instrumental_omits_single_turn_language() -> None:
    """Companion check: the single-turn-boundary instruction is scoped to the
    relational branch only. An instrumental-stance thought must not pick up
    HARNESS_RELATIONAL_TOOL_DISCIPLINE's language at all."""
    thought = make_thought(imperative="Inspect docker logs for orion-hub.")
    assert is_relational_motor_stance(thought) is False
    instruction = harness_motor_instruction(thought=thought, answer_contract=None)
    assert "exactly one reply" not in instruction
    assert "Never invent the other person's next message" not in instruction


def test_harness_motor_instruction_imperative_forward() -> None:
    thought = make_thought(imperative="Inspect docker logs for orion-hub.")
    instruction = harness_motor_instruction(thought=thought, answer_contract=None)
    assert HARNESS_RESPOND_TO_TASK in instruction
    assert f"over {HARNESS_MOTOR_MAX_READ_LINES} lines" in instruction
    assert "rg/Grep" in instruction


def test_harness_prefix_and_self_state_formatters_work_without_sqlalchemy() -> None:
    """Regression for the 2026-12-21 live harness-governor outage:
    services/orion-harness-governor intentionally ships psycopg2-binary without
    SQLAlchemy. Importing orion.harness.prefix and compiling a prompt with
    showing_note / self_body must never import sqlalchemy."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[3]
    script = """
import sys

class _BlockSQLAlchemy:
    def find_spec(self, fullname, path, target=None):
        if fullname == "sqlalchemy" or fullname.startswith("sqlalchemy."):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None

sys.meta_path.insert(0, _BlockSQLAlchemy())
sys.modules["sqlalchemy"] = None

from orion.harness.prefix import compile_harness_prefix
from orion.harness.tests.fixtures import make_grounding_capsule, make_thought
from orion.schemas.harness_finalize import HarnessRepairOverlayV1
from orion.schemas.thought import SelfRecordV1
from orion.self_state.formatting import format_body_pointer_line, format_showing_lines

assert "orion.self_state.reader" not in sys.modules

from orion.self_state import reader as reader_mod

showing = SelfRecordV1(
    concept_id="self:showing:chat",
    text="In chat I answer directly first.",
    version=2,
    entry_id="show-2",
    written_at="2026-12-20T18:00:00+00:00",
    status="fresh",
)
body = SelfRecordV1(
    concept_id="self:body",
    text="",
    version=4,
    entry_id="body-4",
    written_at="2026-12-20T12:00:00+00:00",
    status="fresh",
)
assert format_showing_lines(showing)[1] == "In chat I answer directly first."
assert reader_mod.format_showing_lines is format_showing_lines
body_line = format_body_pointer_line(body)
assert body_line is not None and "self:body, v4, written 2026-12-20" in body_line
assert reader_mod.format_body_pointer_line is format_body_pointer_line

thought = make_thought(
    imperative="Answer Juniper.",
    grounding_capsule=make_grounding_capsule(
        identity_summary=["In my own words: I am Orion."],
        showing_note=showing,
        self_body=body,
    ),
)
prompt = compile_harness_prefix(
    thought,
    repair_overlay=HarnessRepairOverlayV1(),
    user_message="hello",
)
assert "In chat I answer directly first." in prompt
assert "What I am made of (self:body, v4, written 2026-12-20)" in prompt
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo)
    res = subprocess.run(
        [sys.executable, "-P", "-c", script],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
