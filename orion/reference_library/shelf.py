"""The reference shelf: documents Juniper put in one directory.

A hit is a passage from that directory. This module does not read lived
memory, chat history, or the shared vector store, and it does not write them.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

from orion.reference_library.lexical import BM25, tokenize

SOURCE_CLASSES = frozenset({"book", "paper", "article", "technical_doc", "note"})
TEXT_SUFFIXES = frozenset({".txt", ".md"})
_AUTHOR = re.compile(r"^Author:\s*(.+?)\s*$", re.I)
_CLASS = re.compile(r"^Class:\s*(book|paper|article|technical_doc|note)\s*$", re.I)
_FORM = re.compile(r"^Form:\s*(source_text|tool_digest)\s*$", re.I)
_SOURCE = re.compile(r"^Source:\s*\S", re.I)
_HEADING = re.compile(r"^#\s+(.+?)\s*$")
_REFUSED_AUTHORS = frozenset({"orion", "orion sapienform"})


class ShelfError(Exception):
    pass


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    author: str
    source_class: str
    source_path: str
    content_sha256: str
    form: str = "unknown"


@dataclass(frozen=True)
class Passage:
    passage_id: str
    document_id: str
    locator: str
    text: str
    ordinal: int


@dataclass(frozen=True)
class Hit:
    passage: Passage
    document: Document
    score: float


@dataclass(frozen=True)
class SearchResult:
    status: str
    hits: tuple[Hit, ...] = ()
    reason: str | None = None


def library_gate(environ: dict[str, str] | None = None) -> tuple[bool, str | None]:
    """``(True, None)`` when the shelf may be read. Otherwise ``(False, reason)``."""
    env = os.environ if environ is None else environ
    flag = (env.get("REFERENCE_LIBRARY_ENABLED") or "0").strip().lower()
    if flag in {"", "0", "false", "no", "off"}:
        return False, "disabled"
    root = (env.get("REFERENCE_LIBRARY_ROOT") or "").strip()
    if not root:
        return False, "library_root_unset"
    return True, None


def document_id(relative: str) -> str:
    return "refdoc:" + hashlib.sha256(relative.encode()).hexdigest()[:16]


def passage_id(relative: str, ordinal: int) -> str:
    return "refpsg:" + hashlib.sha256(f"{relative}\n{ordinal}".encode()).hexdigest()[:16]


def _is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def forbidden_roots(repo: Path, home: Path) -> list[Path]:
    """Repo, its worktrees, graphify output, and the session directories."""
    roots = [repo, repo / "graphify-out", home / ".claude", home / ".orion"]
    parent = repo.parent
    prefix = repo.name + "-"
    if parent.is_dir():
        for child in parent.iterdir():
            if child.is_dir() and child.name.startswith(prefix):
                roots.append(child)
    return roots


# Where the repo is mounted inside the harness container. The running code there is a copy
# at /app, so walking up from the code finds /app, not these. Orion's FCC sandbox clone is
# a repo checkout too. Paths that do not exist on a host are harmless in the guard.
MOUNTED_REPOS = (
    Path("/repo"),
    Path("/mnt/scripts/Orion-Sapienform"),
    Path("/mnt/orion-fcc/repo"),
)


def shelf_forbidden(running_repo: Path, home: Path) -> list[Path]:
    """The running repo, every mounted repo and its worktrees, and the session directories."""
    roots = forbidden_roots(running_repo, home)
    for repo in MOUNTED_REPOS:
        roots.extend(forbidden_roots(repo, home))
    return list(dict.fromkeys(roots))


def assert_library_root(root: Path, forbidden: list[Path]) -> Path:
    """Resolve ``root`` and refuse the repo, a worktree, or a session directory."""
    resolved = root.expanduser().resolve()
    if resolved == Path(resolved.anchor) or resolved == Path.home():
        raise ShelfError(f"refusing library root {resolved}")
    for blocked in forbidden:
        if _is_inside(resolved, blocked) or resolved == blocked.resolve():
            raise ShelfError(f"refusing library root {resolved}: it sits inside {blocked}")
    if not resolved.is_dir():
        raise ShelfError(f"library root is not a directory: {resolved}")
    return resolved


def _header_and_body(text: str, fallback_title: str) -> tuple[str, str, str, str, str]:
    title = fallback_title
    author = "unspecified"
    source_class = "note"
    form = "unknown"
    body_lines: list[str] = []
    in_header = True
    for line in text.splitlines():
        if in_header:
            if not line.strip():
                continue
            if (m := _HEADING.match(line)) and title == fallback_title:
                title = m.group(1).strip()
                continue
            if m := _AUTHOR.match(line):
                author = m.group(1).strip()
                continue
            if m := _CLASS.match(line):
                source_class = m.group(1).lower()
                continue
            if m := _FORM.match(line):
                form = m.group(1).lower()
                continue
            if _SOURCE.match(line):
                continue
            in_header = False
        body_lines.append(line)
    if author.lower() in _REFUSED_AUTHORS:
        raise ShelfError(f"refusing author {author!r}: the shelf does not hold Orion's own writing")
    if source_class not in SOURCE_CLASSES:
        raise ShelfError(f"unknown source class {source_class!r}")
    return title, author, source_class, form, "\n".join(body_lines).strip()


def _passages(relative: str, document_id_: str, body: str) -> list[Passage]:
    blocks = [b.strip() for b in re.split(r"\n\s*\n", body) if b.strip()]
    out: list[Passage] = []
    for ordinal, block in enumerate(blocks, start=1):
        out.append(Passage(
            passage_id=passage_id(relative, ordinal),
            document_id=document_id_,
            locator=f"{relative} passage {ordinal}",
            text=block,
            ordinal=ordinal,
        ))
    return out


@dataclass(frozen=True)
class Refused:
    path: str
    reason: str


def load_shelf(root: Path, forbidden: list[Path]) -> tuple[tuple[Document, ...], tuple[Passage, ...]]:
    """Read UTF-8 ``.txt`` and ``.md`` files under ``root``. One refused file refuses the whole shelf.

    The ingest command uses this strict form. The dig command uses ``read_shelf``.
    """
    documents, passages, refused = read_shelf(root, forbidden)
    if refused:
        raise ShelfError(refused[0].reason)
    return documents, passages


def read_shelf(root: Path, forbidden: list[Path]) -> tuple[tuple[Document, ...], tuple[Passage, ...], tuple[Refused, ...]]:
    """Like ``load_shelf``, but a refused file is skipped and named, not fatal (issue #4761).

    A bad root still raises: there is no shelf to read.
    """
    resolved = assert_library_root(root, forbidden)
    refused: list[Refused] = []
    documents: list[Document] = []
    passages: list[Passage] = []
    files = sorted(
        p for p in resolved.rglob("*")
        if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES and not any(part.startswith(".") for part in p.parts)
    )
    for path in files:
        shown = path.relative_to(resolved).as_posix()
        try:
            real, relative, raw, header = _read_one(path, resolved, forbidden)
        except ShelfError as exc:
            refused.append(Refused(path=shown, reason=str(exc)))
            continue
        title, author, source_class, form, body = header
        doc_id = document_id(relative)
        documents.append(Document(
            document_id=doc_id,
            title=title,
            author=author,
            source_class=source_class,
            source_path=relative,
            content_sha256=hashlib.sha256(raw.encode()).hexdigest(),
            form=form,
        ))
        passages.extend(_passages(relative, doc_id, body))
    documents.sort(key=lambda d: (d.title.lower(), d.document_id))
    return tuple(documents), tuple(passages), tuple(refused)


def _read_one(path: Path, resolved: Path, forbidden: list[Path]) -> tuple[Path, str, str, tuple[str, str, str, str, str]]:
    real = path.resolve()
    if not _is_inside(real, resolved):
        raise ShelfError(f"refusing {path}: it resolves outside the library root")
    for blocked in forbidden:
        if _is_inside(real, blocked):
            raise ShelfError(f"refusing {path}: it resolves inside {blocked}")
    relative = real.relative_to(resolved).as_posix()
    try:
        raw = real.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        raise ShelfError(f"refusing {path}: not readable as UTF-8 text ({type(exc).__name__})") from exc
    try:
        header = _header_and_body(raw, path.stem.replace("-", " ").replace("_", " "))
    except ShelfError as exc:
        raise ShelfError(f"refusing {path}: {exc}") from exc
    return real, relative, raw, header


def search(documents: tuple[Document, ...] | list[Document],
           passages: tuple[Passage, ...] | list[Passage],
           query: str) -> SearchResult:
    """Passages whose BM25 score is above zero. No shared term means ``no_hits`` and no text."""
    docs = {d.document_id: d for d in documents}
    if not passages:
        return SearchResult(status="no_hits")
    tokens = tokenize(query)
    if not tokens:
        return SearchResult(status="no_hits")
    ranker = BM25([p.text for p in passages])
    scored = [(p, s) for p, s in zip(passages, ranker.scores(tokens)) if s > 0]
    scored.sort(key=lambda item: (-item[1], item[0].passage_id))
    if not scored:
        return SearchResult(status="no_hits")
    hits = tuple(Hit(passage=p, document=docs[p.document_id], score=s) for p, s in scored)
    return SearchResult(status="hits", hits=hits)


def open_passage(passages: tuple[Passage, ...] | list[Passage],
                 documents: tuple[Document, ...] | list[Document],
                 passage_id_: str) -> tuple[Passage, Document] | None:
    docs = {d.document_id: d for d in documents}
    for passage in passages:
        if passage.passage_id == passage_id_:
            return passage, docs[passage.document_id]
    return None
