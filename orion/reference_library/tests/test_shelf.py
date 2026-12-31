"""Fixture shelf: list, search, no-hit, and the path wall."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import List

import pytest

from orion.reference_library.lexical import tokenize
from orion.reference_library.shelf import ShelfError, library_gate, load_shelf, search

REPO = Path(__file__).resolve().parents[3]
RECALL = REPO / "services" / "orion-recall" / "app" / "lived_memory.py"


def _recall_tokenize(text: str) -> list[str]:
    src = RECALL.read_text(encoding="utf-8")
    start = src.index("# Standard English function words")
    end = src.index("def name_tokens")
    ns: dict = {"re": re, "List": List}
    exec(src[start:end], ns)  # noqa: S102 — the recall scorer, isolated from its imports
    return ns["tokenize"](text)


def test_tokenize_matches_recall():
    sentence = "The cat's hat is on the mat, and it's Orion's."
    assert tokenize(sentence) == _recall_tokenize(sentence)
    assert tokenize(sentence) == ["cat", "hat", "mat", "orion"]


def test_gate_is_off_until_juniper_turns_it_on():
    assert library_gate({}) == (False, "disabled")
    assert library_gate({"REFERENCE_LIBRARY_ENABLED": "1"}) == (False, "library_root_unset")
    assert library_gate({"REFERENCE_LIBRARY_ENABLED": "1", "REFERENCE_LIBRARY_ROOT": "/shelf"}) == (True, None)


def test_search_finds_the_planted_passage_and_says_when_nothing_matches(tmp_path: Path):
    (tmp_path / "canals.md").write_text(
        "# Canals on Mars\nAuthor: Percival Lowell\nClass: book\n\n"
        "Lowell argued that the canals were irrigation works.\n\n"
        "Later photographs showed no canals at all.\n",
        encoding="utf-8",
    )
    documents, passages = load_shelf(tmp_path, forbidden=[])
    assert len(documents) == 1
    assert documents[0].title == "Canals on Mars"
    assert documents[0].author == "Percival Lowell"
    assert documents[0].document_id.startswith("refdoc:")
    found = search(documents, passages, "irrigation works")
    assert found.status == "hits"
    assert len(found.hits) == 1
    assert found.hits[0].passage.passage_id.startswith("refpsg:")
    assert "irrigation" in found.hits[0].passage.text
    assert "canals.md passage 1" == found.hits[0].passage.locator
    miss = search(documents, passages, "xylophone")
    assert miss.status == "no_hits" and miss.hits == ()


def test_list_order_is_by_title(tmp_path: Path):
    (tmp_path / "b.md").write_text("# Beta\nAuthor: Ada\n\nSecond book.\n", encoding="utf-8")
    (tmp_path / "a.md").write_text("# Alpha\nAuthor: Bev\n\nFirst book.\n", encoding="utf-8")
    documents, _ = load_shelf(tmp_path, forbidden=[])
    assert [d.title for d in documents] == ["Alpha", "Beta"]


def test_refuses_a_root_inside_the_repo():
    with pytest.raises(ShelfError, match="refusing library root"):
        load_shelf(REPO / "docs", forbidden=[REPO])


def test_refuses_a_symlink_that_escapes_the_root(tmp_path: Path):
    outside = tmp_path / "outside.md"
    outside.write_text("# Secret\nAuthor: Pat\n\nNot on the shelf.\n", encoding="utf-8")
    root = tmp_path / "shelf"
    root.mkdir()
    (root / "linked.md").symlink_to(outside)
    with pytest.raises(ShelfError, match="outside the library root"):
        load_shelf(root, forbidden=[])


def test_refuses_orion_as_author(tmp_path: Path):
    (tmp_path / "note.md").write_text("# Note\nAuthor: Orion\n\nMy own words.\n", encoding="utf-8")
    with pytest.raises(ShelfError, match="Orion"):
        load_shelf(tmp_path, forbidden=[])


def test_package_does_not_touch_recall_or_chroma():
    package = REPO / "orion" / "reference_library"
    for path in package.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            blob = " ".join(names).lower()
            assert "chroma" not in blob and "lived_memory" not in blob and "embedding" not in blob, path
