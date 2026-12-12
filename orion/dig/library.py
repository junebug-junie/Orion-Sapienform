"""``python -P -m orion.dig library``: the shelf of documents Juniper chose.

List, search, and open. A hit is a document, not a memory. The command reads
the directory in ``REFERENCE_LIBRARY_ROOT``. It does not call recall or the
shared vector store. Search and open write a receipt when the shelf database
answers. A missing database leaves the lines and the hit text in place.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from orion.reference_library.shelf import (
    Document,
    Hit,
    Passage,
    SearchResult,
    ShelfError,
    shelf_forbidden as _shelf_forbidden,
    library_gate,
    Refused,
    read_shelf,
    open_passage,
    search,
)
from orion.reference_library.store import live_connect, write_receipts

LINE_CHARS = 240



class LibraryError(Exception):
    pass


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "orion").is_dir() and (parent / "services").is_dir():
            return parent
    raise LibraryError("could not find the repo root")


def shelf_forbidden(home: Path | None = None) -> list[Path]:
    """The guard list for this process. See ``orion.reference_library.shelf.shelf_forbidden``."""
    return _shelf_forbidden(_repo_root(), Path.home() if home is None else home)


def _cut(text: str) -> str:
    one = " ".join(text.split())
    if len(one) <= LINE_CHARS:
        return one
    return one[: LINE_CHARS - 1] + "…"


def render_refused(refused: tuple[Refused, ...] | list[Refused]) -> list[str]:
    """One line per skipped file, so a bad file is named instead of taking the shelf down (issue #4761)."""
    return [f"  refused: {r.path} ({r.reason})" for r in refused]


def render_list(documents: tuple[Document, ...] | list[Document],
                refused: tuple[Refused, ...] | list[Refused] = ()) -> list[str]:
    lines = [f"library: {len(documents)} document(s). A hit is a document, not a memory."]
    for doc in documents:
        lines.append(
            f"  {doc.document_id}  {doc.title} — {doc.author} ({doc.source_class}, {doc.form})"
        )
    if refused:
        lines.append(f"library: {len(refused)} file(s) refused and skipped.")
        lines.extend(render_refused(refused))
    return lines


def render_search(query: str, result: SearchResult, shelf_size: int | None = None) -> list[str]:
    shown = " ".join(query.split())
    if result.status == "unavailable":
        return [f'library "{shown}": unavailable ({result.reason})']
    if result.status == "no_hits":
        if shelf_size == 0:
            return [f'library "{shown}": no hits. The shelf is empty: 0 document(s).']
        if shelf_size is None:
            return [f'library "{shown}": no hits. Nothing on the shelf shares those words.']
        return [f'library "{shown}": no hits in {shelf_size} document(s). None shares those words.']
    lines = [f'library "{shown}": {len(result.hits)} passage(s). A hit is a document, not a memory.']
    for hit in result.hits:
        lines.append(
            f"  {hit.passage.passage_id}  {hit.document.title} — {hit.document.author}"
            f" — {hit.passage.locator} — score {hit.score:.4f} — {hit.document.form}"
        )
        lines.append(f"    {_cut(hit.passage.text)}")
    return lines


def render_open(passage: Passage, document: Document) -> list[str]:
    return [
        f"library open {passage.passage_id}",
        f"{document.title} — {document.author} ({document.form})",
        passage.locator,
        passage.text,
        "A hit is a document, not a memory.",
    ]


def _payload_hit(hit: Hit) -> dict:
    return {
        "passage_id": hit.passage.passage_id,
        "document_id": hit.document.document_id,
        "title": hit.document.title,
        "author": hit.document.author,
        "form": hit.document.form,
        "locator": hit.passage.locator,
        "score": hit.score,
        "text": hit.passage.text,
        "kind": "retrieved",
    }


def _receipt_plan(payload: dict) -> tuple[str, list[dict]]:
    """Rows for this result. A list, a miss, and an unknown id record nothing."""
    if payload.get("status") == "hits":
        query = payload.get("query")
        rows = [
            {
                "passage_id": hit.get("passage_id"),
                "document_id": hit.get("document_id"),
                "query": query,
                "score": hit.get("score"),
            }
            for hit in payload.get("hits") or ()
        ]
        return "retrieved", rows
    if payload.get("status") == "opened":
        return "opened", [{
            "passage_id": payload.get("passage_id"),
            "document_id": payload.get("document_id"),
            "query": None,
            "score": None,
        }]
    return "retrieved", []


def _with_receipts(lines: list[str], payload: dict, *, env: dict, dig_id: str, connect) -> tuple[list[str], dict]:
    kind, rows = _receipt_plan(payload)
    dsn = (env.get("REFERENCE_LIBRARY_DSN") or "").strip() or None
    try:
        payload["receipts"] = write_receipts(
            dig_id,
            kind,
            rows,
            dsn=dsn,
            connect=connect if connect is not None else live_connect,
        )
    except Exception:
        payload["receipts"] = "receipts_not_stored"
    return lines, payload


def run(args: list[str], *, environ: Optional[dict] = None,
        documents: Optional[tuple[Document, ...]] = None,
        passages: Optional[tuple[Passage, ...]] = None,
        refused: tuple[Refused, ...] = (),
        dig_id: str = "",
        connect=None) -> tuple[list[str], dict]:
    """Return ``(lines, payload)``. ``unavailable`` is a result, not an exception."""
    env = dict(os.environ if environ is None else environ)
    ok, reason = library_gate(env)
    if not ok:
        payload = {"status": "unavailable", "reason": reason, "kind": None}
        return _with_receipts(
            [f"library: unavailable ({reason})"], payload, env=env, dig_id=dig_id, connect=connect,
        )
    if documents is None or passages is None:
        root = Path(env["REFERENCE_LIBRARY_ROOT"])
        try:
            documents, passages, refused = read_shelf(root, shelf_forbidden())
        except ShelfError as exc:
            raise LibraryError(str(exc)) from exc
    refused_payload = [{"path": r.path, "reason": r.reason} for r in refused]
    if not args:
        payload = {
            "status": "list",
            "count": len(documents),
            "documents": [
                {"document_id": d.document_id, "title": d.title, "author": d.author,
                 "source_class": d.source_class, "form": d.form, "source_path": d.source_path}
                for d in documents
            ],
            "refused": refused_payload,
        }
        return _with_receipts(render_list(documents, refused), payload, env=env, dig_id=dig_id, connect=connect)
    if args[0] == "open":
        if len(args) != 2 or not args[1].startswith("refpsg:"):
            raise LibraryError('usage: library open <passage_id>')
        found = open_passage(passages, documents, args[1])
        if found is None:
            payload = {"status": "no_hits", "passage_id": args[1], "kind": None, "refused": refused_payload}
            miss = [f"library open {args[1]}: no passage with that id."]
            if refused:
                miss += [f"library: {len(refused)} file(s) refused and skipped; the passage may sit in one."]
                miss += render_refused(refused)
            return _with_receipts(
                miss,
                payload, env=env, dig_id=dig_id, connect=connect,
            )
        passage, document = found
        payload = {
            "status": "opened",
            "kind": "opened",
            "passage_id": passage.passage_id,
            "document_id": document.document_id,
            "title": document.title,
            "form": document.form,
            "locator": passage.locator,
            "text": passage.text,
        }
        return _with_receipts(
            render_open(passage, document), payload, env=env, dig_id=dig_id, connect=connect,
        )
    query = " ".join(args)
    result = search(documents, passages, query)
    payload = {
        "status": result.status,
        "query": query,
        "shelf_documents": len(documents),
        "hits": [_payload_hit(h) for h in result.hits],
        "refused": refused_payload,
    }
    lines = render_search(query, result, len(documents))
    if refused:
        lines += [f"library: {len(refused)} file(s) refused and skipped."] + render_refused(refused)
    return _with_receipts(
        lines, payload, env=env, dig_id=dig_id, connect=connect,
    )
