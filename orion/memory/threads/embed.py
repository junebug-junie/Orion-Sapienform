"""The embedding server that recall uses. It only computes."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

REST_AFTER = 2           # misses in a row
REST_SEC = 60.0
KEEP_AT_MOST = 5000


class HostEmbed:
    """When it does not answer the search goes by words only, and ``missed`` counts how often. After two misses in a row it is left
    alone for a minute, so a server that hangs costs one turn seconds and not minutes."""

    def __init__(self, url: str = "http://127.0.0.1:8320/embedding", post: Any = None, *, timeout_sec: float = 20.0, clock: Callable[[], float] = time.monotonic):
        import httpx

        self.url, self.post, self.timeout_sec, self.clock = url, post or httpx.post, timeout_sec, clock
        self.known: dict[str, list[float]] = {}
        self.asked = self.missed = self._in_a_row = 0
        self._rests_until = 0.0

    def __call__(self, text: str) -> Optional[list[float]]:
        if not text.strip():
            return None
        if text not in self.known:
            if self.clock() < self._rests_until:
                self.missed += 1
                return None
            self.asked += 1
            try:
                reply = self.post(self.url, json={"doc_id": "chat-threads", "text": text}, timeout=self.timeout_sec)
                reply.raise_for_status()
                found = [float(x) for x in reply.json()["embedding"]]
            except Exception:      # any failure at all is "by words only", never a lost run
                self.missed += 1
                self._in_a_row += 1
                if self._in_a_row >= REST_AFTER:
                    self._rests_until, self._in_a_row = self.clock() + REST_SEC, 0
                return None
            self._in_a_row = 0
            if len(self.known) >= KEEP_AT_MOST:
                self.known.clear()
            self.known[text] = found
        return self.known[text]

    def report(self) -> dict[str, int]:
        return {"asked": self.asked, "not_answered": self.missed}
