"""serve.py: routes, refresh, and a failed rebuild reported as an error, not a page."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from orion.dev_universe import serve


def _start(cache):
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(cache))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_routes_and_refresh(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "MIN_REFRESH_SECONDS", 0.0)
    calls = []

    def builder(*, state_dir, window_days):
        calls.append(window_days)
        (state_dir / "snapshot.json").write_text(json.dumps({"n": len(calls)}))

    cache = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=builder)
    server, base = _start(cache)
    try:
        assert b"Claude universe" in urllib.request.urlopen(base + "/").read()
        assert b"UniverseCore" in urllib.request.urlopen(base + "/static/universe-core.js").read()
        assert json.loads(urllib.request.urlopen(base + "/snapshot.json").read()) == {"n": 1}
        assert json.loads(urllib.request.urlopen(base + "/snapshot.json").read()) == {"n": 1}  # cached
        assert json.loads(urllib.request.urlopen(base + "/snapshot.json?refresh=1").read()) == {"n": 2}
        for bad in ("/static/../serve.py", "/static/snapshot.py", "/nope"):
            try:
                urllib.request.urlopen(base + bad)
                raise AssertionError(bad)
            except urllib.error.HTTPError as exc:
                assert exc.code == 404
    finally:
        server.shutdown()


def test_failed_build_is_an_error(tmp_path):
    def builder(**_):
        raise RuntimeError("transcripts unreadable")

    server, base = _start(serve.SnapshotCache(tmp_path, ttl=0, window_days=7, builder=builder))
    try:
        urllib.request.urlopen(base + "/snapshot.json")
        raise AssertionError("expected 500")
    except urllib.error.HTTPError as exc:
        assert exc.code == 500 and "transcripts unreadable" in exc.read().decode()
    finally:
        server.shutdown()


def test_forced_refresh_is_rate_limited(tmp_path):
    calls = []

    def builder(*, state_dir, window_days):
        calls.append(1)
        (state_dir / "snapshot.json").write_text("{}")

    cache = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=builder)
    cache.get()
    cache.get(refresh=True)
    assert len(calls) == 1  # a second forced rebuild within MIN_REFRESH_SECONDS is ignored


def test_foreign_host_header_is_refused(tmp_path):
    (tmp_path / "snapshot.json").write_text("{}")
    server, base = _start(serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=lambda **_: None))
    try:
        req = urllib.request.Request(base + "/snapshot.json", headers={"Host": "evil.example:80"})
        try:
            urllib.request.urlopen(req)
            raise AssertionError("expected 403")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403
        assert urllib.request.urlopen(base + "/snapshot.json").read() == b"{}"
    finally:
        server.shutdown()
