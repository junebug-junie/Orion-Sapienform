"""Guarded concept-page titles may enter the prompt. Scratch wiki bodies may not."""
from __future__ import annotations

from orion.harness.prefix import _format_grounding_self_block
from orion.schemas.thought import GroundingCapsuleV1


MARKER = "UNIQUE_WIKI_BODY_MUST_NOT_ENTER_THE_CAPSULE"


def test_empty_concept_titles_leave_the_serialized_capsule_unchanged():
    capsule = GroundingCapsuleV1(identity_summary=["I am Orion."])
    dumped = capsule.model_dump()
    assert "concept_page_titles" not in dumped
    text = "\n".join(_format_grounding_self_block(capsule))
    assert "Guarded concept pages" not in text
    assert MARKER not in text


def test_title_index_lists_concept_slugs_and_never_a_scratch_body():
    capsule = GroundingCapsuleV1(
        identity_summary=["I am Orion."],
        memory_digest="a digest",
        concept_page_titles=["drag-race", "office-cat"],
    )
    text = "\n".join(_format_grounding_self_block(capsule))
    assert "DURABLE MEMORY / CONTINUITY" in text
    assert "Guarded concept pages" in text
    assert "drag-race" in text and "office-cat" in text
    assert "orion.dig page" in text
    assert MARKER not in text
    assert "wiki cats" not in text
