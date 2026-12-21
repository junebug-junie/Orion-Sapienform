"""The chores now read must work in orion-mind, which has no requests package."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.chores.now_read import read_chore_now  # noqa: E402


class _NowHandler(BaseHTTPRequestHandler):
    gets: list[str] = []
    posts: list[dict] = []

    def log_message(self, _format, *_args):
        return

    def do_GET(self):
        type(self).gets.append(self.path)
        body = json.dumps({"shown_id": "shown-1", "items": []}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        type(self).posts.append(payload)
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")


def test_the_default_now_read_works_when_requests_is_missing(monkeypatch):
    """orion-mind has no requests. The offer used to crash here and never seat a chore."""
    monkeypatch.setitem(sys.modules, "requests", None)
    _NowHandler.gets = []
    _NowHandler.posts = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _NowHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        got = read_chore_now(
            f"http://{host}:{port}", issue=5539, citing_ref="prime_concern:test")
    finally:
        server.shutdown()
        server.server_close()
    assert got is not None
    assert got["shown_id"] == "shown-1"
    assert got["use_status"] == 200
    assert _NowHandler.gets and "organ=chores" in _NowHandler.gets[0]
    assert _NowHandler.posts == [{"shown_id": "shown-1", "citing_ref": "prime_concern:test", "cites": []}]


def test_a_now_read_that_cannot_start_does_not_raise(monkeypatch):
    monkeypatch.setitem(sys.modules, "requests", None)
    got = read_chore_now("http://127.0.0.1:1", issue=1, citing_ref="prime_concern:test")
    assert got is None


def test_a_non_200_plain_text_now_response_returns_none(monkeypatch):
    """Code review: exercise _StdlibHttp's HTTPError branch on a 503 non-JSON body."""
    monkeypatch.setitem(sys.modules, "requests", None)

    class _UnavailableHandler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            return

        def do_GET(self):
            body = b"service unavailable"
            self.send_response(503)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _UnavailableHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        got = read_chore_now(f"http://{host}:{port}", issue=5539, citing_ref="prime_concern:test")
    finally:
        server.shutdown()
        server.server_close()
    assert got is None
