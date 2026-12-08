"""``python -P -m orion.dig library``: list and search the shelf. No network, no database."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from orion.dig import __main__ as dig
from orion.dig.brief import DIG_BRIEF_LINE
from orion.reference_library.shelf import load_shelf

REPO = Path(__file__).resolve().parents[3]
GRANT = REPO / "scripts" / "sql" / "2026-12-07_grant_orion_readonly_reference_library.sql"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    return tmp_path


def _shelf(tmp_path: Path):
    root = tmp_path / "shelf"
    root.mkdir()
    (root / "canals.md").write_text(
        "# Canals on Mars\nAuthor: Percival Lowell\nClass: book\n\n"
        "Lowell argued that the canals were irrigation works.\n",
        encoding="utf-8",
    )
    return load_shelf(root, forbidden=[])


def test_off_by_default_is_unavailable_not_an_empty_shelf(home, capsys):
    assert dig.main(["library"]) == 0
    out = capsys.readouterr().out
    assert "unavailable (disabled)" in out
    saved = json.loads(next(Path(home).glob("dig/*/library-1.json")).read_text(encoding="utf-8"))
    assert saved["status"] == "unavailable"
    assert "text" not in saved


def test_list_search_and_open(tmp_path):
    documents, passages = _shelf(tmp_path)
    from orion.dig import library as shelf_cmd

    env = {"REFERENCE_LIBRARY_ENABLED": "1", "REFERENCE_LIBRARY_ROOT": str(tmp_path / "shelf")}
    lines, payload = shelf_cmd.run([], environ=env, documents=documents, passages=passages)
    assert payload["count"] == 1
    assert "Canals on Mars" in "\n".join(lines)
    assert "not a memory" in lines[0]

    lines, payload = shelf_cmd.run(["irrigation"], environ=env, documents=documents, passages=passages)
    assert payload["status"] == "hits"
    assert payload["hits"][0]["kind"] == "retrieved"
    assert "use_kind" not in payload["hits"][0]
    passage_id = payload["hits"][0]["passage_id"]

    lines, payload = shelf_cmd.run(["xylophone"], environ=env, documents=documents, passages=passages)
    assert payload["status"] == "no_hits" and payload["hits"] == []
    assert "no hits" in lines[0].lower()
    assert "irrigation" not in "\n".join(lines)

    lines, payload = shelf_cmd.run(["open", passage_id], environ=env, documents=documents, passages=passages)
    assert payload["kind"] == "opened"
    assert payload["text"].startswith("Lowell argued")


def test_help_and_brief_name_the_shelf():
    assert "library                every document" in dig.HELP
    assert "shelf         a document" in dig.HELP
    assert "`orion.dig library`" in DIG_BRIEF_LINE
    assert "not a memory" in DIG_BRIEF_LINE


def test_grant_file_lets_orion_read_the_three_tables():
    text = GRANT.read_text(encoding="utf-8")
    for table in ("reference_document", "reference_passage", "reference_library_receipt"):
        assert f"GRANT SELECT ON public.{table} TO orion_readonly" in text
