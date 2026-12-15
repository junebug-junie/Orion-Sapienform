"""Postgres copy of the shelf, and receipts for search and open.

Search still reads the directory. These writes are a copy and a record of
what a dig looked at. A missing database does not change that result.
``use_kind`` stays null here. A later caller writes ``used``.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

Execute = Callable[[str, tuple | dict], Any]

_RECEIPT_KINDS = frozenset({"retrieved", "opened"})

_SELECT_DOCUMENTS = "SELECT document_id, content_sha256 FROM reference_document"

_DELETE_PASSAGES = "DELETE FROM reference_passage WHERE document_id = %s"

_DELETE_DOCUMENT = "DELETE FROM reference_document WHERE document_id = %s"

_INSERT_DOCUMENT = (
    "INSERT INTO reference_document "
    "(document_id, title, author, source_class, source_path, content_sha256) "
    "VALUES (%s, %s, %s, %s, %s, %s)"
)

_INSERT_PASSAGE = (
    "INSERT INTO reference_passage "
    "(passage_id, document_id, locator, text, ordinal) "
    "VALUES (%s, %s, %s, %s, %s)"
)

_INSERT_RECEIPT = (
    "INSERT INTO reference_library_receipt "
    "(dig_id, kind, passage_id, document_id, query, score, use_kind) "
    "VALUES (%s, %s, %s, %s, %s, %s, %s)"
)


def live_connect(dsn: str):
    """Open ``REFERENCE_LIBRARY_DSN``. Tests pass a fake ``connect`` and never call this.

    Five seconds, then give up. A host that never answers must not hold the
    dig result that was already built.
    """
    try:
        import psycopg
    except ImportError:
        import psycopg2
        return psycopg2.connect(dsn, connect_timeout=5)
    return psycopg.connect(dsn, connect_timeout=5)


def replace_copy(documents, passages, *, execute: Execute) -> None:
    """Replace changed documents. An unchanged sha keeps its rows and its passages."""
    existing_rows = execute(_SELECT_DOCUMENTS, ()) or ()
    existing = {row[0]: row[1] for row in existing_rows}
    wanted = {doc.document_id for doc in documents}
    by_doc: dict[str, list] = {}
    for passage in passages:
        by_doc.setdefault(passage.document_id, []).append(passage)

    for document_id in existing:
        if document_id not in wanted:
            _delete_document(execute, document_id)

    for doc in documents:
        if existing.get(doc.document_id) == doc.content_sha256:
            continue
        _delete_document(execute, doc.document_id)
        execute(
            _INSERT_DOCUMENT,
            (
                doc.document_id,
                doc.title,
                doc.author,
                doc.source_class,
                doc.source_path,
                doc.content_sha256,
            ),
        )
        for passage in by_doc.get(doc.document_id, ()):
            execute(
                _INSERT_PASSAGE,
                (
                    passage.passage_id,
                    passage.document_id,
                    passage.locator,
                    passage.text,
                    passage.ordinal,
                ),
            )


def record_receipts(dig_id: str, kind: str, rows: Sequence[Mapping], *, execute: Execute) -> None:
    """Insert ``retrieved`` or ``opened`` receipts. ``used`` is refused. Passage text is not stored."""
    if kind not in _RECEIPT_KINDS:
        raise ValueError(f"receipt kind must be retrieved or opened, not {kind!r}")
    for row in rows:
        execute(
            _INSERT_RECEIPT,
            (
                dig_id,
                kind,
                row.get("passage_id"),
                row.get("document_id"),
                row.get("query"),
                row.get("score"),
                None,
            ),
        )


def copy_shelf(documents, passages, *, dsn: str | None, connect) -> str:
    """Write the shelf copy. Returns ``stored`` or ``copy_not_stored``."""
    if not (dsn or "").strip():
        return "copy_not_stored"
    try:
        _with_db(dsn, connect, lambda execute: replace_copy(documents, passages, execute=execute))
    except Exception:
        return "copy_not_stored"
    return "stored"


def write_receipts(dig_id: str, kind: str, rows: Sequence[Mapping], *, dsn: str | None, connect) -> str:
    """Record receipts. Returns one of four words, and only ``stored`` means rows were written.

    ``nothing_to_store``: a list, a miss, or the off switch. No rows, no connection.
    ``not_connected``: rows exist but ``REFERENCE_LIBRARY_DSN`` is empty. No connection tried.
    ``receipts_not_stored``: a connection or an insert failed.
    ``stored``: the rows were committed.
    """
    if not rows:
        return "nothing_to_store"
    if not (dsn or "").strip():
        return "not_connected"
    try:
        _with_db(
            dsn,
            connect,
            lambda execute: record_receipts(dig_id, kind, rows, execute=execute),
        )
    except Exception:
        return "receipts_not_stored"
    return "stored"


def _delete_document(execute: Execute, document_id: str) -> None:
    execute(_DELETE_PASSAGES, (document_id,))
    execute(_DELETE_DOCUMENT, (document_id,))


def _with_db(dsn: str, connect, work) -> None:
    conn = connect(dsn)
    try:
        work(_execute_on(conn))
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _execute_on(conn) -> Execute:
    def execute(sql: str, params: tuple | dict = ()) -> Any:
        cur = conn.cursor()
        try:
            cur.execute(sql, params)
            if cur.description is not None:
                return cur.fetchall()
            return None
        finally:
            close = getattr(cur, "close", None)
            if close is not None:
                close()
    return execute
