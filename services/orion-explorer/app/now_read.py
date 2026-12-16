"""Explorers read Orion's now, and say when an experience shown there became the start of a look (CLAUDE.md integration gate).

Organ ``exploration`` (config/integration/organs.yaml). At most one read an hour: ``GET /temporal-self/now`` stores a row each time, and
a look does not change by what the now shows (context-led looks wait for the replay). The read is closed with
``POST /temporal-self/now/use``: with the shown experience the first time a look starts from one, else with no cites before the next
read. Code picks these cites, so they are in ``CODE_CITED_ORGANS`` (orion/temporal_self/now.py). Never raises.
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.request
from datetime import datetime, timedelta
from typing import Any, Callable, Optional
from urllib.parse import urlencode

logger = logging.getLogger("orion-explorer.now")

NOW_ORGAN = "exploration"
NOW_ROUTE = "/temporal-self/now"
USE_ROUTE = "/temporal-self/now/use"
EVERY = timedelta(hours=1)
TIMEOUT_SEC = 5.0


def _http(url: str, body: Optional[dict] = None) -> Any:
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:  # noqa: S310 -- an internal service URL
        return json.loads(resp.read() or b"{}")


class NowReader:
    def __init__(self, base_url: str, http: Callable[..., Any] = _http) -> None:
        self.base, self.http = base_url.rstrip("/"), http
        self.read_at: Optional[datetime] = None
        self.shown_id: Optional[str] = None
        self.shown: frozenset[str] = frozenset()
        self.run_ref = ""
        self.reads = self.uses = 0
        self.last_error: Optional[str] = None

    async def look_starts(self, work_id: str, start_ref: str, now: datetime) -> bool:
        """Called when a look starts. True when its start was shown in the now, and that use was recorded."""
        if self.read_at is None or now - self.read_at >= EVERY:
            await self.close([])
            self.run_ref, self.read_at = f"exploration_work:{work_id}", now
            got = await self._call(f"{NOW_ROUTE}?{urlencode({'organ': NOW_ORGAN, 'run_ref': self.run_ref})}")
            if got is not None:
                self.reads += 1
                self.shown_id = got.get("shown_id")
                self.shown = frozenset(str(i["event_id"]) for i in got.get("items") or [] if isinstance(i, dict) and i.get("event_id"))
        if start_ref not in self.shown:
            return False
        self.run_ref = f"exploration_work:{work_id}"
        return await self.close([start_ref])

    async def close(self, cites: list[str]) -> bool:
        shown_id, self.shown_id, self.shown = self.shown_id, None, frozenset()
        if not shown_id:
            return False
        got = await self._call(USE_ROUTE, {"shown_id": shown_id, "citing_ref": self.run_ref, "cites": cites})
        self.uses += bool(got is not None and cites)
        return got is not None and bool(cites)

    async def _call(self, path: str, body: Optional[dict] = None) -> Optional[dict]:
        if not self.base:
            return None
        try:
            got = await asyncio.to_thread(self.http, self.base + path, *([body] if body is not None else []))
            self.last_error = None
            return got if isinstance(got, dict) else {}
        except Exception as exc:  # noqa: BLE001 -- a look does not need the now
            self.last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            logger.info("now_unavailable err=%s", self.last_error)
            return None

    def health(self) -> dict[str, Any]:
        return {"reads": self.reads, "uses": self.uses, "read_at": self.read_at, "last_error": self.last_error}


__all__ = ["NOW_ORGAN", "NowReader"]
