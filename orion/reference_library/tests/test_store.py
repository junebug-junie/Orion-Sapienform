"""Postgres copy and receipts. The database is a fake ``execute`` or ``connect``."""
from __future__ import annotations

from pathlib import Path

import pytest

from orion.reference_library.shelf import Document, Passage
from orion.reference_library.store import copy_shelf, record_receipts, replace_copy

PASSAGE_TEXT = "Lowell argued that the canals were irrigation works."


def _doc(document_id: str = "refdoc:aaa", sha: str = "sha-same") -> Document:
    return Document(
        document_id=document_id,
        title="Canals on Mars",
        author="Percival Lowell",
        source_class="book",
        source_path="canals.md",
        content_sha256=sha,
    )


def _passage(document_id: str = "refdoc:aaa", text: str = PASSAGE_TEXT) -> Passage:
    return Passage(
        passage_id="refpsg:bbb",
        document_id=document_id,
        locator="canals.md passage 1",
        text=text,
        ordinal=1,
    )


def _scripted(existing):
    calls: list[tuple] = []

    def execute(sql, params=()):
        calls.append((sql, params))
        if sql.startswith("SELECT"):
            return list(existing)
        return None

    return calls, execute


def _kinds(calls) -> list[str]:
    kinds = []
    for sql, _params in calls:
        if sql.startswith("SELECT"):
            kinds.append("select")
        elif "DELETE FROM reference_passage" in sql:
            kinds.append("delete_passage")
        elif "DELETE FROM reference_document" in sql:
            kinds.append("delete_document")
        elif "INSERT INTO reference_document" in sql:
            kinds.append("insert_document")
        elif "INSERT INTO reference_passage" in sql:
            kinds.append("insert_passage")
        else:
            kinds.append(sql)
    return kinds


def test_unchanged_sha_is_left_alone():
    doc = _doc()
    calls, execute = _scripted([(doc.document_id, doc.content_sha256)])
    replace_copy([doc], [_passage()], execute=execute)
    assert _kinds(calls) == ["select"]


def test_changed_sha_rewrites_the_document_and_its_passages():
    doc = _doc(sha="sha-new")
    passage = _passage()
    calls, execute = _scripted([(doc.document_id, "sha-old")])
    replace_copy([doc], [passage], execute=execute)
    assert _kinds(calls) == [
        "select", "delete_passage", "delete_document", "insert_document", "insert_passage",
    ]
    delete_params = [params for sql, params in calls if sql.startswith("DELETE")]
    assert delete_params == [(doc.document_id,), (doc.document_id,)]
    insert_doc = next(params for sql, params in calls if "INSERT INTO reference_document" in sql)
    insert_passage = next(params for sql, params in calls if "INSERT INTO reference_passage" in sql)
    assert insert_doc[-1] == "sha-new"
    assert "sha-new" not in next(sql for sql, _ in calls if "INSERT INTO reference_document" in sql)
    assert insert_passage == (
        passage.passage_id, passage.document_id, passage.locator, passage.text, passage.ordinal,
    )


def test_document_missing_from_the_shelf_is_deleted():
    calls, execute = _scripted([("refdoc:gone", "sha-old")])
    replace_copy([], [], execute=execute)
    assert _kinds(calls) == ["select", "delete_passage", "delete_document"]
    assert [params for _sql, params in calls if not _sql.startswith("SELECT")] == [
        ("refdoc:gone",), ("refdoc:gone",),
    ]


def test_used_is_not_a_receipt_this_layer_writes():
    def execute(sql, params=()):
        raise AssertionError("inserted")

    with pytest.raises(ValueError):
        record_receipts("dig-1", "used", [{"passage_id": "refpsg:bbb"}], execute=execute)


def test_retrieved_receipt_parameters_omit_passage_text():
    seen: list[tuple] = []

    def execute(sql, params=()):
        seen.append((sql, params))

    record_receipts(
        "dig-1",
        "retrieved",
        [{
            "passage_id": "refpsg:bbb",
            "document_id": "refdoc:aaa",
            "query": "irrigation",
            "score": 1.5,
            "text": PASSAGE_TEXT,
        }],
        execute=execute,
    )
    sql, params = seen[0]
    assert params == ("dig-1", "retrieved", "refpsg:bbb", "refdoc:aaa", "irrigation", 1.5, None)
    assert PASSAGE_TEXT not in params
    assert PASSAGE_TEXT not in sql


def test_copy_shelf_without_a_dsn_does_not_connect():
    def connect(dsn):
        raise AssertionError(dsn)

    assert copy_shelf([], [], dsn=None, connect=connect) == "copy_not_stored"
    assert copy_shelf([], [], dsn="", connect=connect) == "copy_not_stored"


def test_copy_shelf_when_connect_raises_returns_copy_not_stored():
    def connect(dsn):
        raise RuntimeError("database absent")

    assert copy_shelf([_doc()], [_passage()], dsn="postgresql://shelf/db", connect=connect) == "copy_not_stored"


def test_copy_shelf_when_execute_raises_returns_copy_not_stored():
    class Conn:
        def cursor(self):
            return self

        def execute(self, sql, params=()):
            raise RuntimeError("write failed")

        description = None

        def close(self):
            return None

        def commit(self):
            raise AssertionError("committed")

        def rollback(self):
            return None

    assert copy_shelf(
        [_doc()], [], dsn="postgresql://shelf/db", connect=lambda _dsn: Conn(),
    ) == "copy_not_stored"


def test_ingest_prints_whether_the_copy_was_stored(tmp_path, monkeypatch, capsys):
    from orion.reference_library.__main__ import main

    root = tmp_path / "shelf"
    root.mkdir()
    (root / "canals.md").write_text(
        "# Canals on Mars\nAuthor: Percival Lowell\n\nWater moved in the canals.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("REFERENCE_LIBRARY_ENABLED", "1")
    monkeypatch.setenv("REFERENCE_LIBRARY_ROOT", str(root))
    monkeypatch.delenv("REFERENCE_LIBRARY_DSN", raising=False)
    assert main(["ingest"]) == 0
    out = capsys.readouterr().out
    assert f"1 document(s), 1 passage(s), copy not stored, root {root.resolve()}" in out

    import orion.reference_library.__main__ as ingest

    monkeypatch.setattr(ingest, "copy_shelf", lambda *args, **kwargs: "stored")
    assert main(["ingest"]) == 0
    stored_out = capsys.readouterr().out
    assert f"copy stored, root {root.resolve()}" in stored_out
    assert "copy not stored" not in stored_out


def test_ingest_flag_off_writes_nothing(monkeypatch, capsys, tmp_path):
    import orion.reference_library.__main__ as ingest

    monkeypatch.delenv("REFERENCE_LIBRARY_ENABLED", raising=False)
    monkeypatch.setenv("REFERENCE_LIBRARY_ROOT", str(tmp_path / "missing"))
    called: list = []
    monkeypatch.setattr(ingest, "copy_shelf", lambda *args, **kwargs: called.append(True))
    assert ingest.main(["ingest"]) == 0
    assert called == []
    assert "unavailable (disabled)" in capsys.readouterr().out


def test_ingest_refused_root_exits_without_writing(monkeypatch, capsys):
    import orion.reference_library.__main__ as ingest

    monkeypatch.setenv("REFERENCE_LIBRARY_ENABLED", "1")
    monkeypatch.setenv("REFERENCE_LIBRARY_ROOT", str(Path(__file__).resolve().parents[3] / "docs"))
    called: list = []
    monkeypatch.setattr(ingest, "copy_shelf", lambda *args, **kwargs: called.append(True))
    assert ingest.main(["ingest"]) == 1
    assert called == []
    captured = capsys.readouterr()
    assert "refusing library root" in captured.err
    assert captured.out == ""
