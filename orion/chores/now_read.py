"""The chores organ reads Orion's now back before an offer is seated.

Organ ``chores`` (config/integration/organs.yaml). The read is
``GET /temporal-self/now?organ=chores`` and the close is
``POST /temporal-self/now/use``. The now hides this organ's own events, so the
cite list is often empty. An empty list is an honest close. The read never
chooses the issue and never starts the turn. It never raises.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional

from orion.temporal_self.now import record_use

logger = logging.getLogger("orion.chores.now_read")

NOW_ORGAN = "chores"
NOW_ROUTE = "/temporal-self/now"
USE_ROUTE = "/temporal-self/now/use"
NOW_TIMEOUT_SEC = 5.0


def chore_cites(items: Iterable[Mapping[str, Any]]) -> list[str]:
    """Shown items that are about a chore. The server keeps at most a few."""
    out: list[str] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        event_id = str(item.get("event_id") or "")
        if not event_id:
            continue
        refs = [str(r) for r in (item.get("related_refs") or [])] + [str(r) for r in (item.get("held_refs") or [])]
        if item.get("source_kind") == "chore" or event_id.startswith("chore:") or "orion:chores" in refs:
            out.append(event_id)
    return out


class _StdlibResponse:
    """The two fields ``read_chore_now`` reads off a requests-style response."""

    def __init__(self, status_code: int, body: bytes):
        self.status_code = int(status_code)
        self._body = body

    def json(self) -> Any:
        if not self._body:
            return None
        return json.loads(self._body.decode("utf-8"))


class _StdlibHttp:
    """Default client. orion-mind has no requests, httpx, or aiohttp."""

    def get(self, url: str, *, params: Optional[Mapping[str, Any]] = None,
            timeout: Optional[float] = None) -> _StdlibResponse:
        return self._open("GET", url, params=params, timeout=timeout)

    def post(self, url: str, *, json: Any = None,  # noqa: A002 -- matches the injected client's name
             timeout: Optional[float] = None) -> _StdlibResponse:
        return self._open("POST", url, payload=json, timeout=timeout)

    def _open(self, method: str, url: str, *, params: Optional[Mapping[str, Any]] = None,
              payload: Any = None, timeout: Optional[float] = None) -> _StdlibResponse:
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        data = None
        headers: dict[str, str] = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                return _StdlibResponse(getattr(resp, "status", 200), resp.read())
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read() if exc.fp is not None else b""
            finally:
                exc.close()
            return _StdlibResponse(int(exc.code), body)


def read_chore_now(base_url: str, *, issue: int, citing_ref: str, http: Any = None) -> Optional[dict]:
    """Read the now and close it with the cites ``record_use`` kept. None when it could not be read."""
    root = str(base_url or "").strip().rstrip("/")
    if not root or int(issue) <= 0:
        return None
    try:
        if http is None:
            http = _StdlibHttp()
        resp = http.get(
            f"{root}{NOW_ROUTE}",
            params={"organ": NOW_ORGAN, "run_ref": citing_ref},
            timeout=NOW_TIMEOUT_SEC,
        )
        if resp.status_code != 200:
            logger.info("chore_now_unavailable issue=%s status=%s", issue, resp.status_code)
            return None
        now = resp.json() or {}
        if not isinstance(now, Mapping):
            now = {}
    except Exception as exc:  # noqa: BLE001 -- a missed now does not block the offer
        logger.info("chore_now_unavailable issue=%s err=%s", issue, type(exc).__name__)
        return None
    shown_id = now.get("shown_id")
    items = now.get("items") or []
    shown_ids = [str(item.get("event_id")) for item in items if isinstance(item, Mapping) and item.get("event_id")]
    result = record_use(
        shown_id=str(shown_id or ""),
        reader_organ=NOW_ORGAN,
        shown_event_ids=shown_ids,
        cites=chore_cites(items) if shown_id else [],
        citing_ref=citing_ref,
        cited_at=datetime.now(timezone.utc),
    )
    kept = [row.event_id for row in result.uses]
    status = None
    if shown_id:
        try:
            posted = http.post(
                f"{root}{USE_ROUTE}",
                json={"shown_id": shown_id, "citing_ref": citing_ref, "cites": kept},
                timeout=NOW_TIMEOUT_SEC,
            )
            status = posted.status_code
        except Exception as exc:  # noqa: BLE001
            logger.info("chore_now_use_failed issue=%s err=%s", issue, type(exc).__name__)
    logger.info("chore_now_read issue=%s shown_id=%s items=%d cites=%d use_status=%s",
                issue, shown_id, len(items), len(kept), status)
    return {"shown_id": shown_id, "items": len(items), "cites": kept, "use_status": status}
