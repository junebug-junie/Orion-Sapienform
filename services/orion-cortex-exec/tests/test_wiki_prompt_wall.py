"""Scratch wiki bodies stay out of the grounding capsule (wiki scratch swing 1)."""
from __future__ import annotations

import inspect
from pathlib import Path

from app.grounding_capsule import build_grounding_capsule, core_pages_for_ctx, hydrate_core_pages

MARKER = "UNIQUE_WIKI_BODY_MUST_NOT_ENTER_THE_CAPSULE"
BASE = {
    "orion_identity_summary": ["I am Oríon."],
    "juniper_relationship_summary": ["co-architect"],
    "response_policy_summary": ["Speak plainly."],
    "identity_kernel_source": "configured_yaml",
    "orion_core_page_juniper": {
        "concept_id": "page:juniper",
        "content": "Juniper lives in Millbrook, Vermont.",
        "version": 1,
        "evidence_refs": [],
        "created_at": "2026-11-15T08:10:00+00:00",
    },
}


def test_hydrate_and_capsule_ignore_a_fixture_wiki_folder(tmp_path, monkeypatch):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "cats.md").write_text(
        f"wiki:cats v1 turn:t written:2026-12-25T00:00:00Z\nCats\n{MARKER}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    ctx = dict(BASE)
    hydrate_core_pages(ctx, pages=True, voice_note=True)
    pages = core_pages_for_ctx(ctx, enabled=True, voice_note_enabled=True)
    ids = {p.concept_id for p in pages}
    assert ids <= {"page:anchor", "page:juniper", "page:origin", "page:lately", "self:lived:lived.voice"}
    capsule = build_grounding_capsule(ctx, pcr_ran=False, core_pages_enabled=True)
    blob = " ".join(p.text for p in capsule.core_pages)
    assert MARKER not in blob
    assert "page:juniper" in {p.concept_id for p in capsule.core_pages}
    capsule_src = inspect.getsource(inspect.getmodule(hydrate_core_pages))
    assert "ORION_DIG_HOME" not in capsule_src
    assert "/wiki" not in capsule_src
    prefix = Path(__file__).resolve().parents[3] / "orion" / "harness" / "prefix.py"
    prefix_src = prefix.read_text(encoding="utf-8")
    assert "ORION_DIG_HOME" not in prefix_src
    assert "/wiki" not in prefix_src
