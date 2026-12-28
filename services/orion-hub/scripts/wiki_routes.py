"""Read-only Hub shelf for Orion's scratch wiki (Swing 2).

Spec: docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md ("Swing 2 — idea 6, Hub shelf").
Hub mounts /mnt/orion-fcc read-only, so these routes only read files and never write `.opens.jsonl`
or `.status.jsonl`. Juniper reads; Orion writes.

- ``GET /api/wiki``: slug, folder, title, version, updated_at, archived, status, stale, opens, bytes. No bodies.
- ``GET /api/wiki/{slug:path}/versions/{version}``: that saved version's title, body, and metadata.
- ``GET /api/wiki/{slug:path}``: current body, version list, links, missing links, metadata.
"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException

from orion.dig import wiki as scratch_wiki

logger = logging.getLogger("orion-hub.wiki")

router = APIRouter(prefix="/api/wiki", tags=["wiki"])


def _handle_wiki_error(exc: scratch_wiki.WikiError) -> HTTPException:
    msg = str(exc)
    if "unreadable" in msg:
        logger.warning("wiki_shelf_unreadable error=%s", msg)
        return HTTPException(status_code=503, detail="wiki_unavailable")
    return HTTPException(status_code=400, detail=msg)


@router.get("")
def list_wiki_pages() -> dict[str, Any]:
    try:
        data = scratch_wiki.shelf_list()
    except scratch_wiki.WikiError as exc:
        raise _handle_wiki_error(exc) from exc
    except OSError as exc:
        logger.warning("wiki_shelf_list_failed error=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="wiki_unavailable") from exc
    return {"ok": True, **data}


# Registered before /{slug:path} so nested slugs like folder/page/versions/1 match here.
@router.get("/{slug:path}/versions/{version}")
def get_wiki_version(slug: str, version: int) -> dict[str, Any]:
    try:
        data = scratch_wiki.shelf_version(slug, version)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="wiki_version_not_found") from exc
    except scratch_wiki.WikiError as exc:
        raise _handle_wiki_error(exc) from exc
    except OSError as exc:
        logger.warning("wiki_shelf_version_failed slug=%s version=%s error=%s", slug, version, type(exc).__name__)
        raise HTTPException(status_code=503, detail="wiki_unavailable") from exc
    return {"ok": True, **data}


@router.get("/{slug:path}")
def get_wiki_page(slug: str) -> dict[str, Any]:
    try:
        data = scratch_wiki.shelf_page(slug)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="wiki_page_not_found") from exc
    except scratch_wiki.WikiError as exc:
        raise _handle_wiki_error(exc) from exc
    except OSError as exc:
        logger.warning("wiki_shelf_read_failed slug=%s error=%s", slug, type(exc).__name__)
        raise HTTPException(status_code=503, detail="wiki_unavailable") from exc
    return {"ok": True, **data}
