"""Serve the Claude universe sketch: the page, its scripts, and a fresh snapshot.

Run on the host (it reads ~/.claude transcripts, which no container can see):

    python -m orion.dev_universe.serve --host 100.92.216.81 --port 8790

Read-only. The only writes are the snapshot and parse cache under
~/.orion/dev-universe/. GET /snapshot.json rebuilds when the cached snapshot is
older than --ttl seconds, or on ?refresh=1.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from orion.dev_universe import snapshot as snapshot_mod

STATIC_DIR = Path(__file__).parent / "static"
STATIC_FILES = {
    "universe.html": "text/html; charset=utf-8",
    "universe.js": "text/javascript; charset=utf-8",
    "universe-core.js": "text/javascript; charset=utf-8",
}


# A forced rebuild runs gh and re-reads transcripts; one per this many seconds is plenty.
MIN_REFRESH_SECONDS = 15.0


class SnapshotCache:
    def __init__(self, state_dir: Path, ttl: float, window_days: float, builder=snapshot_mod.run):
        self.state_dir, self.ttl, self.window_days, self.builder = state_dir, ttl, window_days, builder
        self.lock = threading.Lock()

    def get(self, refresh: bool = False) -> bytes:
        path = self.state_dir / "snapshot.json"
        with self.lock:
            age = (time.time() - path.stat().st_mtime) if path.exists() else None
            stale = age is None or age >= self.ttl
            forced = refresh and (age is None or age >= MIN_REFRESH_SECONDS)
            if stale or forced:
                self.builder(state_dir=self.state_dir, window_days=self.window_days)
            return path.read_bytes()


def make_handler(cache: SnapshotCache, allowed_hosts: set[str] | None = None):
    """allowed_hosts: hostnames the Host header may carry. A page on another site that
    rebinds its DNS name to this address arrives with its own name and is refused."""
    allowed = {h.lower() for h in (allowed_hosts or {"127.0.0.1", "localhost"})}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
            if host not in allowed:
                self._send(403, b"host not allowed", "text/plain")
                return
            url = urlparse(self.path)
            if url.path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
                return
            if url.path in ("/", "/index.html"):
                name = "universe.html"
            elif url.path.startswith("/static/"):
                name = url.path[len("/static/"):]
            elif url.path == "/snapshot.json":
                refresh = parse_qs(url.query).get("refresh") == ["1"]
                try:
                    body = cache.get(refresh=refresh)
                except Exception as exc:  # report the failure, never serve a fake universe
                    self._send(500, json.dumps({"error": str(exc)[:500]}).encode(), "application/json")
                    return
                self._send(200, body, "application/json")
                return
            else:
                self._send(404, b"not found", "text/plain")
                return
            if name not in STATIC_FILES:
                self._send(404, b"not found", "text/plain")
                return
            self._send(200, (STATIC_DIR / name).read_bytes(), STATIC_FILES[name])

        def log_message(self, fmt: str, *args) -> None:
            pass

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Serve the Claude universe sketch")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--ttl", type=float, default=120.0)
    ap.add_argument("--days", type=float, default=14.0)
    ap.add_argument("--state-dir", type=Path, default=snapshot_mod.DEFAULT_STATE_DIR)
    ap.add_argument("--allow-host", action="append", default=[],
                    help="extra Host header name to accept, e.g. athena (repeatable)")
    args = ap.parse_args(argv)
    cache = SnapshotCache(args.state_dir, args.ttl, args.days)
    allowed = {args.host, "127.0.0.1", "localhost", *args.allow_host}
    server = ThreadingHTTPServer((args.host, args.port), make_handler(cache, allowed))
    print(f"Claude universe on http://{args.host}:{args.port}/", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
