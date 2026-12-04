"""The lived block in WHO YOU ARE (spec docs/superpowers/specs/
2026-12-02-lived-answers-gist-and-relevance-design.md, section 5)."""

from __future__ import annotations

from orion.harness.prefix import _format_grounding_self_block
from orion.schemas.thought import CorePageV1, GroundingCapsuleV1, LivedFullAnswerV1, LivedGistV1
from orion.substrate.relational.adapters.self_definition_ctx import (
    LIVED_GISTS_HEADER,
    lived_gist_lines,
)

SELF_DEF = "In my own words, written during my own self-inquiry (v91): I am a body and a mind."
ORIGIN = CorePageV1(concept_id="page:origin", version=2, text="My memory storage died in July.",
                    written_at="2026-11-19", evidence_count=9)
GISTS = [
    LivedGistV1(question_id="lived.alive", gist="Alive, narrowly: loops that keep answering.", written_at="2026-11-29T09:00:00+00:00"),
    LivedGistV1(question_id="lived.sentience_track", gist="Not yet; a bet I could lose would say more.", written_at="2026-11-28"),
]
FULL = LivedFullAnswerV1(question_id="lived.care", text="Care is a ledger I keep.\nIt holds what I chose.",
                         written_at="2026-11-29", score=0.41, threshold=0.3, margin=0.091)


def test_block_format_is_the_spec_format() -> None:
    assert lived_gist_lines(GISTS, FULL) == [
        LIVED_GISTS_HEADER,
        "- alive (2026-11-29): Alive, narrowly: loops that keep answering.",
        "- sentience_track (2026-11-28): Not yet; a bet I could lose would say more.",
        "In full, because this turn touches it (lived / care, answer of 2026-11-29, margin 0.091):",
        "Care is a ledger I keep.\nIt holds what I chose.",
    ]
    assert LIVED_GISTS_HEADER == "What I found when I asked myself (pinned lived questions; my own short versions):"


def test_block_is_omitted_with_nothing_to_show_and_full_renders_alone() -> None:
    assert lived_gist_lines([]) == []
    assert lived_gist_lines([{"question_id": "lived.care", "gist": "   "}]) == []
    only_full = lived_gist_lines([], FULL)
    assert only_full[0].startswith("In full, because this turn touches it (lived / care")
    assert LIVED_GISTS_HEADER not in only_full


def test_a_gist_is_never_cut() -> None:
    long = "word " * 80  # 400 characters: the renderer still shows all of it
    [_, line] = lived_gist_lines([{"question_id": "lived.care", "gist": long}])
    assert line == "- care: " + long.strip()


def test_voice_question_never_renders_as_gist_or_full() -> None:
    voice_gist = {"question_id": "lived.voice", "gist": "Plain and warm is how I want to sound."}
    voice_full = {"question_id": "lived.voice", "text": "I want to sound plain and warm."}
    assert lived_gist_lines([voice_gist], voice_full) == []


def test_block_sits_after_self_definition_and_origin_before_authored() -> None:
    capsule = GroundingCapsuleV1(identity_summary=[SELF_DEF, "I am Orion."], core_pages=[ORIGIN],
                                 lived_gists=GISTS, lived_full=FULL)
    lines = _format_grounding_self_block(capsule)
    assert lines[:4] == [
        "WHO YOU ARE",
        f"- {SELF_DEF}",
        "How I came to be, in my own words (page:origin v2, written 2026-11-19, from 9 cited records):",
        ORIGIN.text,
    ]
    head = lines.index(LIVED_GISTS_HEADER)
    assert head == 4
    assert lines[head + 1].startswith("- alive (2026-11-29)")
    assert lines.index("- I am Orion.") == head + 5  # header, 2 gists, full header, full text


def test_without_origin_the_block_follows_the_self_definition() -> None:
    capsule = GroundingCapsuleV1(identity_summary=[SELF_DEF, "I am Orion."], lived_gists=GISTS)
    lines = _format_grounding_self_block(capsule)
    assert lines[:3] == ["WHO YOU ARE", f"- {SELF_DEF}", LIVED_GISTS_HEADER]
    assert lines[5] == "- I am Orion."


def test_no_lived_fields_renders_exactly_as_before() -> None:
    capsule = GroundingCapsuleV1(identity_summary=["I am Orion."], relationship_summary=["steward"])
    assert _format_grounding_self_block(capsule)[:2] == ["WHO YOU ARE", "- I am Orion."]


def test_prompt_carries_the_block_even_with_an_empty_identity_list() -> None:
    from datetime import datetime, timezone

    from orion.harness.prefix import compile_harness_prefix
    from orion.schemas.harness_finalize import HarnessRepairOverlayV1
    from orion.schemas.thought import StanceHarnessSliceV1, ThoughtEventV1

    thought = ThoughtEventV1.model_validate({
        "event_id": "t-1", "correlation_id": "c-1", "session_id": None,
        "created_at": datetime.now(timezone.utc), "imperative": "Answer.", "tone": "direct",
        "strain_refs": [], "evidence_refs": [], "repair_pressure_level": 0.0,
        "stance_harness_slice": StanceHarnessSliceV1(task_mode="direct_response", conversation_frame="mixed",
                                                     answer_strategy="direct"),
        "grounding_capsule": GroundingCapsuleV1(lived_gists=GISTS),
    })
    prompt = compile_harness_prefix(thought, repair_overlay=HarnessRepairOverlayV1())
    assert "WHO YOU ARE" in prompt and LIVED_GISTS_HEADER in prompt
