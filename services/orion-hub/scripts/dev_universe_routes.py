"""Hub's read-only window onto the Claude universe sessions table.

GET /api/dev-universe/sessions reads the map server's /sessions.json
(orion/dev_universe/serve.py on athena, HUB_DEV_UNIVERSE_URL) and returns it unchanged.
Hub is served over https on the tailnet and the map server over plain http, so the
browser cannot fetch the map server from a Hub page (mixed content). Hub fetches it
server-side instead, which also keeps CORS off on the map server.

This is the only path Hub reads from the map server. Hub never proxies /term,
/term/ws, /pair, /sessions/token or /resume (Orion's rule from issue #4193): those
need the pairing cookie on the map server's own origin, and Hub pages load CDN scripts.
Open and Resume in the Hub tab open a new tab on the map server's origin instead.
tests/test_dev_sessions_hub_tab.py checks that no Hub route reaches those paths.
"""

from __future__ import annotations

import ipaddress
from typing import Any

import httpx
from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from app.settings import settings

router = APIRouter(prefix="/api/dev-universe", tags=["dev-universe"])

UPSTREAM_PATH = "/sessions.json"  # the only map-server path Hub ever requests
TIMEOUT_SECONDS = 8.0


# Hub listens on 0.0.0.0:8080 (host network), so the LAN can reach it. The map server
# refuses to serve anything but loopback and the tailnet, because session prompts and
# folders are private. This route keeps the same rule: loopback (tailscale serve proxies
# to 127.0.0.1) and Tailscale addresses only.
_TAILNET = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))


def client_allowed(host: str | None) -> bool:
    try:
        ip = ipaddress.ip_address((host or "").split("%")[0])
    except ValueError:
        return False
    if getattr(ip, "ipv4_mapped", None):
        ip = ip.ipv4_mapped
    return ip.is_loopback or any(ip in net for net in _TAILNET)


def upstream_url(base: str) -> str:
    return (base or "").rstrip("/") + UPSTREAM_PATH


@router.get("/sessions")
async def dev_universe_sessions(
    request: Request,
    q: str = Query("", max_length=200),
    source: str = Query("", pattern="^(|claude|cursor)$"),
    live: str = Query("", pattern="^(|running|ended|on-screen)$"),
    headless: str = Query("", pattern="^(|show|only)$"),
    limit: int = Query(100, ge=1, le=1000),
) -> JSONResponse:
    if not client_allowed(request.client.host if request.client else None):
        return JSONResponse({"error": "sessions are shown to loopback and tailnet clients only"}, status_code=403)
    base = str(getattr(settings, "HUB_DEV_UNIVERSE_URL", "") or "").strip()
    if not base:
        return JSONResponse({"error": "HUB_DEV_UNIVERSE_URL is not set"}, status_code=503)
    params: dict[str, Any] = {"q": q, "source": source, "live": live, "headless": headless, "limit": limit}
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS, follow_redirects=False) as client:
            resp = await client.get(upstream_url(base), params=params)
    except httpx.HTTPError as exc:
        return JSONResponse({"error": f"map server unreachable at {base}: {exc}"[:400]}, status_code=502)
    try:
        body = resp.json() if "json" in resp.headers.get("content-type", "") else None
    except ValueError:
        body = None
    if resp.status_code != 200 or not isinstance(body, dict):
        err = body.get("error") if isinstance(body, dict) else (resp.text or "")[:200]
        return JSONResponse({"error": f"map server HTTP {resp.status_code}: {err}"[:400]}, status_code=502)
    # Hub has no pairing cookie: say so, whatever the upstream said.
    body["paired"] = False
    body["map_url"] = base.rstrip("/")
    return JSONResponse(body, headers={"Cache-Control": "no-store"})
