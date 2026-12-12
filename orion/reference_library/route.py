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

from orion.reference_library.shelf import (
    ShelfError,
    _REFUSED_AUTHORS,
    _is_inside,
    assert_library_root,
    library_gate,
    shelf_forbidden,
)

logger = logging.getLogger(__name__)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")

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


def shelf_markdown(
    *, text: str, url: str, title: str | None = None, author: str = "unspecified", form: str = "tool_digest",
) -> str:
    """Markdown ingest will accept. Author Orion is refused.

    ``form`` says what the body is. ``tool_digest`` is the fetch tool's
    summary. ``source_text`` is the page Hub read itself.
    """
    cleaned = author.strip() or "unspecified"
    if cleaned.lower() in _REFUSED_AUTHORS:
        raise ShelfError(f"refusing author {cleaned!r}")
    heading = " ".join((title or title_from_url(url)).split())
    if not heading:
        heading = "Fetched page"
    label = form.strip() if form.strip() in {"source_text", "tool_digest"} else "tool_digest"
    body = text.strip()
    return (
        f"# {heading}\n"
        f"Author: {cleaned}\n"
        f"Class: {source_class_for_url(url)}\n"
        f"Form: {label}\n"
        f"Source: {url}\n"
        f"\n"
        f"{body}\n"
    )


def write_retained_fetch(
    root: Path, *, text: str, url: str, sha256: str, title: str | None = None,
    author: str = "unspecified", form: str = "tool_digest",
) -> str:
    """``written``, ``already_there``, ``empty``, or ``root_missing``.

    Raises ``OSError`` when the directory is there but the write fails.
    Raises ``ShelfError`` when the directory sits inside the repo or a session folder.
    """
    if not text or not text.strip():
        return "empty"
    if not root.is_dir():
        return "root_missing"
    if not _SHA256.fullmatch(sha256 or ""):
        return "bad_hash"
    assert_library_root(root, shelf_forbidden(_running_repo(), Path.home()))
    dest = root / f"{sha256}.md"
    if dest.is_file():
        return "already_there"
    payload = shelf_markdown(text=text, url=url, title=title, author=author, form=form)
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
    form: str = "tool_digest",
) -> str:
    """File one retained fetch when the shelf is on. Never raises.

    A ``file:`` URL or absolute path inside the repo, a worktree, a session
    directory, or the shelf itself returns ``refused_source``. A shelf root
    inside those trees returns ``refused_root``.
    """
    env = os.environ if environ is None else environ
    ok, reason = library_gate(env)
    if not ok:
        return reason or "skipped"
    directory = root if root is not None else Path(env["REFERENCE_LIBRARY_ROOT"])
    if not source_is_outside(url, directory):
        # Repo roots are the normal document seeds. A warning here would fire on every one of those reads.
        logger.debug("shelf_route_refused_source url=%s", url)
        return "refused_source"
    try:
        status = write_retained_fetch(
            directory, text=text, url=url, sha256=sha256, title=title, form=form,
        )
    except ShelfError as exc:
        logger.warning("shelf_route_refused_root url=%s err=%s", url, exc)
        return "refused_root"
    except OSError as exc:
        logger.warning("shelf_route_not_written url=%s err=%s", url, type(exc).__name__)
        return "not_written"
    return status


def source_is_outside(url: str, shelf_root: Path | None = None) -> bool:
    """Web URLs are outside text. A path inside the repo or the shelf is not."""
    path = _source_path(url)
    if path is None:
        return True
    blocked = shelf_forbidden(_running_repo(), Path.home())
    if shelf_root is not None:
        blocked.append(shelf_root)
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        resolved = path
    for root in blocked:
        if _is_inside(resolved, root):
            return False
    return True


def _source_path(url: str) -> Path | None:
    raw = (url or "").strip()
    if raw.startswith("/"):
        return Path(raw)
    parts = urlsplit(raw)
    if parts.scheme.lower() == "file":
        return Path(unquote(parts.path))
    return None


def _running_repo() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "orion").is_dir() and (parent / "services").is_dir():
            return parent
    return Path("/mnt/scripts/Orion-Sapienform")


def _match_directory_owner(root: Path, dest: Path) -> None:
    """A root-owned file in a uid-1000 directory can be deleted, not edited."""
    try:
        st = root.stat()
        os.chown(dest, st.st_uid, st.st_gid)
    except OSError:
        return
