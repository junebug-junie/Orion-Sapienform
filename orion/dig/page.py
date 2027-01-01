"""``python -P -m orion.dig page <slug>`` and ``pages [--include-archived]`` (Phase 2, Swing 5).

Reads guarded memory pages (core pages ``page:<slug>`` and concept pages ``page:concept:<slug>``)
through Hub so each open is recorded in ``memory_page_read`` (``source_kind='dig.page'`` or
``'dig.pages'``) and opening an archived concept page restores it to ``active``.

Specs:
  docs/superpowers/specs/2026-12-06-core-memory-concept-growth-phase2-design.md
  docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md (Swing 5)
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Callable, Optional

from orion.dig.look import turn_id

HUB_URL_ENV = "ORION_DIG_HUB_URL"
DEFAULT_HUB_URL = "http://host.docker.internal:8080"
HTTP_TIMEOUT_SEC = 15.0

USAGE = (
    "usage: page <slug>\n"
    "       pages [--include-archived]"
)

Post = Callable[[str, dict[str, Any]], Any]


class PageError(Exception):
    pass


def hub_url(environ: Optional[dict[str, str]] = None) -> str:
    env = os.environ if environ is None else environ
    return (env.get(HUB_URL_ENV) or DEFAULT_HUB_URL).rstrip("/")


def _post_json(url: str, payload: dict[str, Any]) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:  # noqa: S310 -- internal Hub URL
        return json.loads(resp.read())


def _call(path: str, payload: dict[str, Any], *, post: Optional[Post] = None,
          environ: Optional[dict[str, str]] = None) -> dict[str, Any]:
    url = hub_url(environ) + path
    try:
        data = (post or _post_json)(url, payload)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            body = json.loads(exc.read().decode("utf-8", errors="replace"))
            if isinstance(body, dict) and body.get("detail"):
                detail = f" ({body['detail']})"
        except Exception:  # noqa: BLE001
            pass
        raise PageError(f"Hub HTTP {exc.code}{detail}") from exc
    except Exception as exc:  # noqa: BLE001
        raise PageError(f"Hub unreachable ({type(exc).__name__})") from exc
    if not isinstance(data, dict):
        raise PageError("Hub returned an unreadable answer")
    return data


def open_page(slug: str, *, post: Optional[Post] = None,
              environ: Optional[dict[str, str]] = None) -> tuple[list[str], dict[str, Any]]:
    clean = str(slug or "").strip().lower()
    if not clean:
        raise PageError(USAGE)
    tid = turn_id(environ)
    data = _call("/api/memory-pages/dig/open", {"slug": clean, "turn_id": tid}, post=post, environ=environ)
    cid = str(data.get("concept_id") or clean)
    ver = data.get("version")
    status = str(data.get("status") or "active")
    restored = bool(data.get("restored"))
    content = str(data.get("content") or "").strip()
    header = f"{cid} v{ver} [{status}]" + (" (restored to active)" if restored else "")
    lines = [header, ""] + (content.splitlines() if content else ["(empty page)"])
    return lines, data


def list_pages(*, include_archived: bool = False, post: Optional[Post] = None,
               environ: Optional[dict[str, str]] = None) -> tuple[list[str], dict[str, Any]]:
    tid = turn_id(environ)
    data = _call(
        "/api/memory-pages/dig/list",
        {"include_archived": bool(include_archived), "turn_id": tid},
        post=post,
        environ=environ,
    )
    pages = data.get("pages") if isinstance(data.get("pages"), list) else []
    lines = ["Guarded memory pages (open one with `orion.dig page <slug>`)."]
    if not pages:
        lines.append("no guarded pages found")
    for row in pages:
        if not isinstance(row, dict):
            continue
        slug = str(row.get("slug") or row.get("concept_id") or "?")
        kind = str(row.get("kind") or "core")
        ver = row.get("version")
        status = str(row.get("status") or "active")
        mark = f" [{status}]" if status != "active" else ""
        lines.append(f"{slug}  ({kind}, v{ver}){mark}")
    return lines, data
