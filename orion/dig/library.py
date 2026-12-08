"""``python -P -m orion.dig library``: the shelf of documents Juniper chose.

List, search, and open. A hit is a document, not a memory. The command reads
the directory in ``REFERENCE_LIBRARY_ROOT``. It does not call recall or the
shared vector store.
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
    forbidden_roots,
    library_gate,
    load_shelf,
    open_passage,
    search,
)

LINE_CHARS = 240


class LibraryError(Exception):
    pass


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "orion").is_dir() and (parent / "services").is_dir():
            return parent
    raise LibraryError("could not find the repo root")


def _cut(text: str) -> str:
    one = " ".join(text.split())
    if len(one) <= LINE_CHARS:
        return one
    return one[: LINE_CHARS - 1] + "…"


def render_list(documents: tuple[Document, ...] | list[Document]) -> list[str]:
    lines = [f"library: {len(documents)} document(s). A hit is a document, not a memory."]
    for doc in documents:
        lines.append(f"  {doc.document_id}  {doc.title} — {doc.author} ({doc.source_class})")
    return lines


def render_search(query: str, result: SearchResult) -> list[str]:
    shown = " ".join(query.split())
    if result.status == "unavailable":
        return [f'library "{shown}": unavailable ({result.reason})']
    if result.status == "no_hits":
        return [f'library "{shown}": no hits. Nothing on the shelf shares those words.']
    lines = [f'library "{shown}": {len(result.hits)} passage(s). A hit is a document, not a memory.']
    for hit in result.hits:
        lines.append(
            f"  {hit.passage.passage_id}  {hit.document.title} — {hit.passage.locator} — score {hit.score:.4f}"
        )
        lines.append(f"    {_cut(hit.passage.text)}")
    return lines


def render_open(passage: Passage, document: Document) -> list[str]:
    return [
        f"library open {passage.passage_id}",
        f"{document.title} — {document.author}",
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
        "locator": hit.passage.locator,
        "score": hit.score,
        "text": hit.passage.text,
        "kind": "retrieved",
    }


def run(args: list[str], *, environ: Optional[dict] = None,
        documents: Optional[tuple[Document, ...]] = None,
        passages: Optional[tuple[Passage, ...]] = None) -> tuple[list[str], dict]:
    """Return ``(lines, payload)``. ``unavailable`` is a result, not an exception."""
    env = dict(os.environ if environ is None else environ)
    ok, reason = library_gate(env)
    if not ok:
        payload = {"status": "unavailable", "reason": reason, "kind": None}
        return [f"library: unavailable ({reason})"], payload
    if documents is None or passages is None:
        root = Path(env["REFERENCE_LIBRARY_ROOT"])
        try:
            documents, passages = load_shelf(root, forbidden_roots(_repo_root(), Path.home()))
        except ShelfError as exc:
            raise LibraryError(str(exc)) from exc
    if not args:
        payload = {
            "status": "list",
            "count": len(documents),
            "documents": [
                {"document_id": d.document_id, "title": d.title, "author": d.author,
                 "source_class": d.source_class, "source_path": d.source_path}
                for d in documents
            ],
        }
        return render_list(documents), payload
    if args[0] == "open":
        if len(args) != 2 or not args[1].startswith("refpsg:"):
            raise LibraryError('usage: library open <passage_id>')
        found = open_passage(passages, documents, args[1])
        if found is None:
            payload = {"status": "no_hits", "passage_id": args[1], "kind": None}
            return [f"library open {args[1]}: no passage with that id."], payload
        passage, document = found
        payload = {
            "status": "opened",
            "kind": "opened",
            "passage_id": passage.passage_id,
            "document_id": document.document_id,
            "title": document.title,
            "locator": passage.locator,
            "text": passage.text,
        }
        return render_open(passage, document), payload
    query = " ".join(args)
    result = search(documents, passages, query)
    payload = {
        "status": result.status,
        "query": query,
        "hits": [_payload_hit(h) for h in result.hits],
    }
    return render_search(query, result), payload
