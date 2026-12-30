"""Hub shelf for Orion's scratch wiki and ways.

Spec: docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md ("Swing 2 — idea 6, Hub shelf")
and docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (section 9, Juniper's clear).

- ``GET /api/wiki``: slug, folder, title, version, kind, topic, from, cleared, stats (for ways), updated_at, archived, status, stale, opens, bytes. No bodies.
- ``GET /api/wiki/{slug:path}/versions/{version}``: that saved version's title, body, and metadata.
- ``GET /api/wiki/{slug:path}``: current body, version list, links, missing links, metadata.
- ``POST /api/wiki/{slug:path}/clear``: Juniper's one-click clear of one version of a marked page or way.
"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from orion.dig import wiki as scratch_wiki
from scripts.docker_caller_guard import refuse_docker_network_caller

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


@router.get("/ways")
def list_wiki_ways() -> dict[str, Any]:
    """Ways with their full denominator records (offered, used, skipped, settled, rested, cleared, topic)."""
    try:
        data = scratch_wiki.shelf_list()
        root = scratch_wiki.wiki_root()
        from orion.ways.record import is_way_rested
        ways = [
            {**p, "rested": is_way_rested(root, p["slug"])}
            for p in data.get("pages", [])
            if p.get("kind") == "way"
        ]
    except scratch_wiki.WikiError as exc:
        raise _handle_wiki_error(exc) from exc
    except OSError as exc:
        logger.warning("wiki_ways_list_failed error=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="wiki_unavailable") from exc
    return {"ok": True, "ways": ways, "count": len(ways)}


@router.get("/map")
def get_wiki_map() -> dict[str, Any]:
    """Map summary for Hub: hubs, loose ends, blank spots, clears status, and quiet state."""
    try:
        root = scratch_wiki.wiki_root()
        from orion.ways.record import clears_status, is_map_quiet
        pages, clean = scratch_wiki.load_map_index(root, current_turn_id="hub")
        in_deg: dict[str, int] = {s: 0 for s in pages}
        blank_spots: set[str] = set()
        for s, info in pages.items():
            for target in info["links"]:
                if target in pages:
                    in_deg[target] += 1
                elif s in clean:
                    blank_spots.add(target)
        ranked = sorted(pages, key=lambda s: (-(len(pages[s]["links"]) + in_deg[s]), s))
        hubs = [s for s in ranked if len(pages[s]["links"]) + in_deg[s] > 0][:10]
        loose = [s for s in sorted(pages) if len(pages[s]["links"]) == 0 and in_deg[s] == 0]
        c_status, _ = clears_status(root)
    except scratch_wiki.WikiError as exc:
        raise _handle_wiki_error(exc) from exc
    except OSError as exc:
        logger.warning("wiki_map_failed error=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="wiki_unavailable") from exc
    return {
        "ok": True,
        "page_count": len(pages),
        "quiet": is_map_quiet(root),
        "clears_status": c_status,
        "hubs": hubs,
        "loose_ends": loose,
        "blank_spots": sorted(blank_spots),
    }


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


@router.post("/{slug:path}/clear")
def clear_wiki_page(slug: str, request: Request, version: int | None = None) -> dict[str, Any]:
    """Juniper's one-click clear of one version of a marked page or way. Refuses Docker callers (Orion's sandbox)."""
    refuse_docker_network_caller(request)
    try:
        data = scratch_wiki.shelf_clear(slug, version, cleared_by="juniper")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="wiki_page_not_found") from exc
    except scratch_wiki.WikiError as exc:
        raise _handle_wiki_error(exc) from exc
    except OSError as exc:
        logger.warning("wiki_shelf_clear_failed slug=%s error=%s", slug, type(exc).__name__)
        raise HTTPException(status_code=503, detail="wiki_read_only") from exc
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
