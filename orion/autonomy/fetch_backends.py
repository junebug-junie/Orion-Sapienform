from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
import urllib.request

logger = logging.getLogger("orion.autonomy.fetch_backends")

_FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v2/search"


async def firecrawl_search_backend(query: str, *, max_articles: int, api_key: str) -> dict:
    """Tier B readonly search via Firecrawl REST API."""

    def _call() -> dict:
        payload = json.dumps({"query": query, "limit": max(1, int(max_articles))}).encode("utf-8")
        req = urllib.request.Request(
            _FIRECRAWL_SEARCH_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                body = resp.read().decode("utf-8")
            parsed = json.loads(body) if body.strip() else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            return {"success": False, "error": f"http_{exc.code}", "detail": detail}
        except Exception as exc:  # noqa: BLE001
            return {"success": False, "error": str(exc) or type(exc).__name__}

        if not isinstance(parsed, dict):
            return {"success": False, "error": "invalid_response"}

        if not parsed.get("success"):
            return {"success": False, "error": "api_error", "detail": str(parsed.get("error") or "")[:200]}

        # v2 nests search hits under data["web"]; a search that finds nothing answers
        # {"web": []} (live 2026-12-25). Anything else is a changed contract, not an
        # empty day, so it is an error that names the keys seen.
        data = parsed.get("data")
        hits = data.get("web") if isinstance(data, dict) else None
        if not isinstance(hits, list):
            seen = ",".join(sorted(str(k) for k in data)) if isinstance(data, dict) else type(data).__name__
            return {"success": False, "error": f"unexpected_shape data={seen[:120]}"}

        urls: list[str] = []
        articles: list[dict] = []
        for item in hits:
            url = item.get("url") if isinstance(item, dict) else None
            if not url:
                continue
            urls.append(str(url))
            articles.append(
                {
                    "url": str(url),
                    "title": str(item.get("title") or ""),
                    "description": str(item.get("description") or ""),
                }
            )
        if hits and not urls:
            return {"success": False, "error": "unexpected_shape hits_without_url"}
        return {"success": bool(urls), "urls": urls, "articles": articles}

    result = await asyncio.to_thread(_call)
    if result.get("error"):
        logger.warning(
            "firecrawl_search_failed error=%s detail=%s", result["error"], result.get("detail") or ""
        )
    return result
