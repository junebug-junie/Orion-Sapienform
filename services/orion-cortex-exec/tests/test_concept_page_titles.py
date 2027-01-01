"""Concept-page titles hydrate into the capsule. Scratch wiki files stay out."""
from __future__ import annotations

from app.grounding_capsule import build_grounding_capsule, hydrate_core_pages

MARKER = "UNIQUE_WIKI_BODY_MUST_NOT_ENTER_THE_CAPSULE"
BASE = {
    "orion_identity_summary": ["I am Oríon."],
    "juniper_relationship_summary": ["co-architect"],
    "response_policy_summary": ["Speak plainly."],
    "identity_kernel_source": "configured_yaml",
}


def test_capsule_carries_concept_titles_from_ctx():
    ctx = {**BASE, "orion_concept_page_titles": ["drag-race"]}
    capsule = build_grounding_capsule(ctx, pcr_ran=False, core_pages_enabled=True)
    assert capsule.concept_page_titles == ["drag-race"]
    assert MARKER not in " ".join(capsule.concept_page_titles)


def test_hydrate_asks_for_the_concept_title_lane(monkeypatch):
    asked: list[tuple[str, ...]] = []

    def fake(ctx, lanes=None):
        asked.append(tuple(lanes or ()))
        ctx["orion_concept_page_titles"] = ["drag-race"]

    import app.substrate_felt_state_reader as reader
    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", fake)
    ctx = dict(BASE)
    hydrate_core_pages(ctx, pages=True)
    assert asked
    assert "orion_concept_page_titles" in asked[0]
    capsule = build_grounding_capsule(ctx, pcr_ran=False, core_pages_enabled=True)
    assert capsule.concept_page_titles == ["drag-race"]


def test_scratch_wiki_file_still_never_enters_titles(tmp_path, monkeypatch):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "cats.md").write_text(f"wiki:cats v1\nCats\n{MARKER}\n", encoding="utf-8")
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    ctx = {**BASE, "orion_concept_page_titles": ["drag-race"]}
    capsule = build_grounding_capsule(ctx, pcr_ran=False, core_pages_enabled=True)
    blob = " ".join(capsule.concept_page_titles) + " ".join(p.text for p in capsule.core_pages)
    assert MARKER not in blob
    assert "cats" not in capsule.concept_page_titles
