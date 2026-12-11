"""Write text Orion actually fetched onto the shelf directory.

Search reads that directory. The snapshot table is a different store. A failed
write is a status word, not an exception: the read already happened.
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from orion.reference_library.shelf import ShelfError, _REFUSED_AUTHORS, library_gate

logger = logging.getLogger(__name__)

# Hub cannot mount /mnt/orion-fcc writable. The same host directory is mounted
# here. The harness keeps reading /mnt/orion-fcc/reference-library.
HUB_SHELF_ROOT = "/var/lib/orion/reference-library"


def source_class_for_url(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    if host == "arxiv.org" or host.endswith(".arxiv.org"):
        return "paper"
    return "article"


def title_from_url(url: str) -> str:
    leaf = unquote(urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1])
    leaf = re.sub(r"\.(pdf|html?|php)$", "", leaf, flags=re.I)
    leaf = leaf.replace("-", " ").replace("_", " ").strip()
    if not leaf or leaf.lower() in {"abs", "pdf", "html"}:
        return "Fetched page"
    return leaf[:120]


def shelf_markdown(*, text: str, url: str, title: str | None = None, author: str = "unspecified") -> str:
    """Markdown ingest will accept. Author Orion is refused."""
    cleaned = author.strip() or "unspecified"
    if cleaned.lower() in _REFUSED_AUTHORS:
        raise ShelfError(f"refusing author {cleaned!r}")
    heading = " ".join((title or title_from_url(url)).split())
    if not heading:
        heading = "Fetched page"
    body = text.strip()
    return (
        f"# {heading}\n"
        f"Author: {cleaned}\n"
        f"Class: {source_class_for_url(url)}\n"
        f"\n"
        f"Source: {url}\n"
        f"\n"
        f"{body}\n"
    )


def write_retained_fetch(
    root: Path, *, text: str, url: str, sha256: str, title: str | None = None, author: str = "unspecified",
) -> str:
    """``written``, ``already_there``, ``empty``, or ``root_missing``.

    Raises ``OSError`` when the directory is there but the write fails.
    """
    if not text or not text.strip():
        return "empty"
    if not sha256 or not root.is_dir():
        return "root_missing"
    dest = root / f"{sha256}.md"
    if dest.is_file():
        return "already_there"
    payload = shelf_markdown(text=text, url=url, title=title, author=author)
    tmp = root / f".{sha256}.md.tmp"
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, dest)
    _match_directory_owner(root, dest)
    return "written"


def file_retained_fetch(
    text: str, url: str, sha256: str, *,
    environ: dict[str, str] | None = None,
    root: Path | None = None,
    title: str | None = None,
) -> str:
    """File one retained fetch when the shelf is on. Never raises."""
    env = os.environ if environ is None else environ
    ok, reason = library_gate(env)
    if not ok:
        return reason or "skipped"
    directory = root if root is not None else Path(env["REFERENCE_LIBRARY_ROOT"])
    try:
        status = write_retained_fetch(directory, text=text, url=url, sha256=sha256, title=title)
    except (OSError, ShelfError) as exc:
        logger.warning("shelf_route_not_written url=%s err=%s", url, type(exc).__name__)
        return "not_written"
    return status


def _match_directory_owner(root: Path, dest: Path) -> None:
    """A root-owned file in a uid-1000 directory can be deleted, not edited."""
    try:
        st = root.stat()
        os.chown(dest, st.st_uid, st.st_gid)
    except OSError:
        return
