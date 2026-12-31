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


class _Cursor:
    def __init__(self, calls: list) -> None:
        self.calls = calls
        self.description = None

    def execute(self, sql, params=()):
        self.calls.append((sql, params))

    def close(self):
        return None


class _Conn:
    def __init__(self, calls: list) -> None:
        self.calls = calls

    def cursor(self):
        return _Cursor(self.calls)

    def commit(self):
        self.calls.append(("COMMIT", None))

    def rollback(self):
        return None

    def close(self):
        return None


def _enabled(tmp_path: Path, dsn: str | None = "postgresql://shelf/db") -> dict:
    env = {
        "REFERENCE_LIBRARY_ENABLED": "1",
        "REFERENCE_LIBRARY_ROOT": str(tmp_path / "shelf"),
    }
    if dsn is not None:
        env["REFERENCE_LIBRARY_DSN"] = dsn
    return env


def _inserts(calls: list) -> list[tuple]:
    return [item for item in calls if "INSERT INTO reference_library_receipt" in item[0]]


def test_hit_records_one_retrieved_receipt(tmp_path):
    from orion.dig import library as shelf_cmd

    documents, passages = _shelf(tmp_path)
    calls: list = []

    def connect(dsn):
        assert dsn == "postgresql://shelf/db"
        return _Conn(calls)

    lines, payload = shelf_cmd.run(
        ["irrigation"],
        environ=_enabled(tmp_path),
        documents=documents,
        passages=passages,
        dig_id="dig-9",
        connect=connect,
    )
    inserts = _inserts(calls)
    assert len(inserts) == 1
    params = inserts[0][1]
    hit = payload["hits"][0]
    assert params == (
        "dig-9", "retrieved", hit["passage_id"], hit["document_id"], "irrigation", hit["score"], None,
    )
    assert hit["text"] not in params
    assert hit["text"] not in inserts[0][0]
    assert payload["receipts"] == "stored"
    assert hit["text"] in "\n".join(lines)


def test_open_records_one_opened_receipt(tmp_path):
    from orion.dig import library as shelf_cmd

    documents, passages = _shelf(tmp_path)
    _lines, found = shelf_cmd.run(
        ["irrigation"],
        environ=_enabled(tmp_path, dsn=None),
        documents=documents,
        passages=passages,
    )
    passage_id = found["hits"][0]["passage_id"]
    calls: list = []

    def connect(dsn):
        return _Conn(calls)

    lines, payload = shelf_cmd.run(
        ["open", passage_id],
        environ=_enabled(tmp_path),
        documents=documents,
        passages=passages,
        dig_id="dig-9",
        connect=connect,
    )
    inserts = _inserts(calls)
    assert len(inserts) == 1
    assert inserts[0][1][1] == "opened"
    assert inserts[0][1][6] is None
    assert payload["text"] not in inserts[0][1]
    assert payload["receipts"] == "stored"
    assert payload["text"] in "\n".join(lines)


def test_no_hits_records_nothing(tmp_path):
    from orion.dig import library as shelf_cmd

    documents, passages = _shelf(tmp_path)

    def connect(dsn):
        raise AssertionError(dsn)

    lines, payload = shelf_cmd.run(
        ["xylophone"],
        environ=_enabled(tmp_path),
        documents=documents,
        passages=passages,
        dig_id="dig-9",
        connect=connect,
    )
    assert payload["status"] == "no_hits"
    assert payload["hits"] == []
    assert payload["receipts"] == "nothing_to_store"
    assert payload["shelf_documents"] == 1
    assert lines[0].endswith("no hits in 1 document(s). None shares those words.")
    assert "irrigation" not in "\n".join(lines)


def test_list_and_missing_passage_write_no_receipt(tmp_path):
    from orion.dig import library as shelf_cmd

    documents, passages = _shelf(tmp_path)

    def connect(dsn):
        raise AssertionError(dsn)

    _lines, payload = shelf_cmd.run(
        [],
        environ=_enabled(tmp_path),
        documents=documents,
        passages=passages,
        dig_id="dig-9",
        connect=connect,
    )
    assert payload["status"] == "list"
    assert payload["receipts"] == "nothing_to_store"

    lines, payload = shelf_cmd.run(
        ["open", "refpsg:missing"],
        environ=_enabled(tmp_path),
        documents=documents,
        passages=passages,
        dig_id="dig-9",
        connect=connect,
    )
    assert payload["status"] == "no_hits"
    assert "text" not in payload
    assert payload["receipts"] == "nothing_to_store"
    assert "no passage" in lines[0]


def test_connect_raising_still_returns_the_hit_text(tmp_path):
    from orion.dig import library as shelf_cmd

    documents, passages = _shelf(tmp_path)

    def connect(dsn):
        raise RuntimeError("database absent")

    lines, payload = shelf_cmd.run(
        ["irrigation"],
        environ=_enabled(tmp_path),
        documents=documents,
        passages=passages,
        dig_id="dig-9",
        connect=connect,
    )
    assert payload["receipts"] == "receipts_not_stored"
    assert "irrigation" in payload["hits"][0]["text"]
    assert payload["hits"][0]["text"] in "\n".join(lines)


def test_help_and_brief_name_the_shelf():
    assert "library                every document" in dig.HELP
    assert "shelf         a document" in dig.HELP
    assert "`orion.dig library`" in DIG_BRIEF_LINE
    assert "not a memory" in DIG_BRIEF_LINE


def test_grant_file_lets_orion_read_the_three_tables():
    text = GRANT.read_text(encoding="utf-8")
    for table in ("reference_document", "reference_passage", "reference_library_receipt"):
        assert f"GRANT SELECT ON public.{table} TO orion_readonly" in text


def test_hit_with_no_dsn_says_not_connected_and_never_connects(tmp_path):
    from orion.dig import library as shelf_cmd

    documents, passages = _shelf(tmp_path)

    def connect(dsn):
        raise AssertionError(dsn)

    _lines, payload = shelf_cmd.run(
        ["irrigation"],
        environ=_enabled(tmp_path, dsn=""),
        documents=documents,
        passages=passages,
        dig_id="dig-9",
        connect=connect,
    )
    assert payload["status"] == "hits"
    assert payload["receipts"] == "not_connected"


def test_saved_result_file_never_says_stored_when_nothing_was_written(home, tmp_path, monkeypatch, capsys):
    """The live state on 2026-12-08: flag on, empty shelf, empty DSN. The file Orion reads must not say stored."""
    root = tmp_path / "shelf"
    root.mkdir()
    monkeypatch.setenv("REFERENCE_LIBRARY_ENABLED", "1")
    monkeypatch.setenv("REFERENCE_LIBRARY_ROOT", str(root))
    monkeypatch.setenv("REFERENCE_LIBRARY_DSN", "")

    assert dig.main(["library"]) == 0
    assert dig.main(["library", "canals"]) == 0
    out = capsys.readouterr().out
    assert "library: 0 document(s)" in out
    assert 'library "canals": no hits. The shelf is empty: 0 document(s).' in out
    saved = sorted(Path(home).glob("dig/*/library-*.json"))
    assert len(saved) == 2
    for path in saved:
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["receipts"] == "nothing_to_store"
    search = json.loads(saved[-1].read_text(encoding="utf-8"))
    assert search["shelf_documents"] == 0


def test_guard_blocks_the_repo_mounts_the_container_uses(tmp_path):
    """In the harness the code is a copy at /app; the repo is mounted at /repo and the host path."""
    from orion.dig import library as shelf_cmd

    blocked = {str(p) for p in shelf_cmd.shelf_forbidden(home=tmp_path)}
    for path in ("/repo", "/mnt/scripts/Orion-Sapienform", "/mnt/orion-fcc/repo"):
        assert path in blocked
    assert str(tmp_path / ".claude") in blocked


def _live_env(monkeypatch, root: Path) -> None:
    monkeypatch.setenv("REFERENCE_LIBRARY_ENABLED", "1")
    monkeypatch.setenv("REFERENCE_LIBRARY_ROOT", str(root))
    monkeypatch.setenv("REFERENCE_LIBRARY_DSN", "")


def test_one_refused_file_is_named_and_the_rest_of_the_shelf_still_reads(home, tmp_path, monkeypatch, capsys):
    """Issue #4761: a bad file used to stop list, search and open, with no result file written."""
    root = tmp_path / "shelf"
    root.mkdir()
    (root / "canals.md").write_text(
        "# Canals on Mars\nAuthor: Percival Lowell\n\nLowell argued the canals were irrigation works.\n",
        encoding="utf-8",
    )
    (root / "mine.md").write_text("# Mine\nAuthor: Orion\n\nirrigation of my own.\n", encoding="utf-8")
    (root / "binary.txt").write_bytes(b"\xff\xfe irrigation \x80")
    _live_env(monkeypatch, root)

    assert dig.main(["library"]) == 0
    out = capsys.readouterr().out
    assert "Canals on Mars" in out
    assert "2 file(s) refused and skipped" in out
    assert "refused: mine.md" in out and "refused: binary.txt" in out
    saved = json.loads(next(Path(home).glob("dig/*/library-1.json")).read_text(encoding="utf-8"))
    assert saved["count"] == 1
    assert sorted(r["path"] for r in saved["refused"]) == ["binary.txt", "mine.md"]
    assert saved["receipts"] == "nothing_to_store"

    assert dig.main(["library", "irrigation"]) == 0
    out = capsys.readouterr().out
    assert "1 passage(s)" in out
    assert "of my own" not in out
    saved = json.loads(next(Path(home).glob("dig/*/library-2.json")).read_text(encoding="utf-8"))
    assert saved["status"] == "hits" and len(saved["refused"]) == 2

    assert dig.main(["library", "open", "refpsg:0000000000000000"]) == 0
    out = capsys.readouterr().out
    assert "no passage with that id" in out and "refused: mine.md" in out


def test_strict_load_shelf_still_refuses_the_whole_shelf_for_ingest(tmp_path):
    from orion.reference_library.shelf import ShelfError

    root = tmp_path / "shelf"
    root.mkdir()
    (root / "mine.md").write_text("Author: Orion\n\ntext\n", encoding="utf-8")
    with pytest.raises(ShelfError, match="refusing .*mine.md"):
        load_shelf(root, forbidden=[])


def test_search_hit_line_prints_the_author_and_unspecified_when_missing(home, tmp_path, monkeypatch, capsys):
    """Issue #4766: a turn reads the printed page, so the owner sign must be on the hit line."""
    root = tmp_path / "shelf"
    root.mkdir()
    (root / "canals.md").write_text(
        "# Canals on Mars\nAuthor: Percival Lowell\n\nLowell argued the canals were irrigation works.\n",
        encoding="utf-8",
    )
    (root / "loose.md").write_text("# Loose note\n\nirrigation with no owner line.\n", encoding="utf-8")
    _live_env(monkeypatch, root)

    assert dig.main(["library", "irrigation"]) == 0
    hit_lines = [line for line in capsys.readouterr().out.splitlines() if "refpsg:" in line and "score" in line]
    assert len(hit_lines) == 2
    assert any("Canals on Mars — Percival Lowell — canals.md passage 1" in line for line in hit_lines)
    assert any("Loose note — unspecified — loose.md passage 1" in line for line in hit_lines)
    assert all(line.rstrip().endswith("— unknown") for line in hit_lines)
    assert dig.main(["library"]) == 0
    listed = capsys.readouterr().out
    assert listed.count("(note, unknown)") == 2


def test_form_is_on_the_list_line(home, tmp_path, monkeypatch, capsys):
    root = tmp_path / "shelf"
    root.mkdir()
    (root / "page.md").write_text(
        "# Plasma\nAuthor: unspecified\nClass: paper\nForm: tool_digest\nSource: https://arxiv.org/abs/1\n\n"
        "Voyager crossed the plasma boundary.\n",
        encoding="utf-8",
    )
    _live_env(monkeypatch, root)
    assert dig.main(["library"]) == 0
    out = capsys.readouterr().out
    assert "(paper, tool_digest)" in out
    assert dig.main(["library", "arxiv"]) == 0
    search_out = capsys.readouterr().out
    assert "no hits" in search_out
