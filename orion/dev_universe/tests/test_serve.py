"""serve.py: routes, Host and Origin guards, pairing, live state, and the terminal gate."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import stat
import time

import aiohttp
from aiohttp.test_utils import TestClient, TestServer

from orion.dev_universe import serve

KEY = "k" * 40


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = _free_port()
ORIGIN = f"http://127.0.0.1:{PORT}"


def _app(tmp_path, *, live=None, builder=None, tmux_exists=lambda n: True, bridge=None):
    def default_builder(*, state_dir, window_days):
        (state_dir / "snapshot.json").write_text(json.dumps({"built": True}))

    async def echo_bridge(name, send, receive, rows, cols):
        await send(f"attached {name} {rows}x{cols}".encode())
        async for msg in receive():
            await send(b"got:" + (msg.encode() if isinstance(msg, str) else msg))
            return 0

    snaps = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=builder or default_builder)
    lives = serve.LiveCache(source=live or (lambda: {"status": "ok", "error": None, "sessions": []}))
    return serve.make_app(snapshots=snaps, lives=lives, key=KEY, allowed_hosts={"127.0.0.1", "localhost"},
                          allowed_origins={ORIGIN}, tmux_exists=tmux_exists, bridge=bridge or echo_bridge)


def _run(app, fn):
    async def go():
        client = TestClient(TestServer(app, host="127.0.0.1", port=PORT))
        await client.start_server()
        try:
            return await fn(client)
        finally:
            await client.close()
    return asyncio.run(go())


def test_routes_refresh_and_404s(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "MIN_REFRESH_SECONDS", 0.0)
    calls = []

    def builder(*, state_dir, window_days):
        calls.append(1)
        (state_dir / "snapshot.json").write_text(json.dumps({"n": len(calls)}))

    async def fn(c):
        assert "Claude universe" in await (await c.get("/")).text()
        assert "UniverseCore" in await (await c.get("/static/universe-core.js")).text()
        assert await (await c.get("/snapshot.json")).json() == {"n": 1}
        assert await (await c.get("/snapshot.json")).json() == {"n": 1}
        assert await (await c.get("/snapshot.json?refresh=1")).json() == {"n": 2}
        for bad in ("/static/serve.py", "/static/..%2Fserve.py", "/nope"):
            assert (await c.get(bad)).status == 404, bad
    _run(_app(tmp_path, builder=builder), fn)


def test_forced_refresh_is_rate_limited(tmp_path):
    calls = []

    def builder(*, state_dir, window_days):
        calls.append(1)
        (state_dir / "snapshot.json").write_text("{}")

    cache = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=builder)
    cache.get()
    cache.get(refresh=True)
    assert len(calls) == 1


def test_failed_build_is_an_error_not_a_page(tmp_path):
    def builder(**_):
        raise RuntimeError("transcripts unreadable")

    async def fn(c):
        r = await c.get("/snapshot.json")
        assert r.status == 500 and "transcripts unreadable" in await r.text()
    _run(_app(tmp_path, builder=builder), fn)


def test_foreign_host_header_is_refused(tmp_path):
    async def fn(c):
        assert (await c.get("/", headers={"Host": "evil.example:8790"})).status == 403
        assert (await c.get("/", headers={"Host": "localhost:8790"})).status == 200
    _run(_app(tmp_path), fn)


def test_pairing_sets_cookie_and_live_reports_it(tmp_path):
    async def fn(c):
        assert (await c.get("/pair?key=wrong", allow_redirects=False)).status == 403
        assert (await (await c.get("/live.json")).json())["paired"] is False
        r = await c.get(f"/pair?key={KEY}", allow_redirects=False)
        assert r.status == 302
        assert (await (await c.get("/live.json")).json())["paired"] is True
    _run(_app(tmp_path), fn)


def test_terminal_needs_pairing_exact_origin_page_token_and_a_real_cc_session(tmp_path):
    async def fn(c):
        good = {"Origin": ORIGIN}
        assert (await c.get("/term?s=cc-a")).status == 403  # not paired
        await c.get(f"/pair?key={KEY}", allow_redirects=False)
        page = await c.get("/term?s=cc-a")
        assert page.status == 200 and "script-src 'self'" in page.headers["Content-Security-Policy"]
        html = await page.text()
        token = html.split('name="term-token" content="')[1].split('"')[0]
        assert serve.check_term_token(KEY, "cc-a", token)
        assert (await c.get("/term?s=bash")).status == 404

        async def refused(url, headers, status):
            try:
                await c.ws_connect(url, headers=headers)
                raise AssertionError(f"expected {status} for {url} {headers}")
            except aiohttp.WSServerHandshakeError as exc:
                assert exc.status == status, (url, headers, exc.status)

        ok = f"/term/ws?s=cc-a&t={token}"
        # Same host, another port: same-site to the browser, so it carries the cookie. Refused.
        await refused(ok, {"Origin": f"http://127.0.0.1:{PORT + 1}"}, 403)
        await refused(ok, {"Origin": "http://evil.example"}, 403)
        await refused(ok, {}, 403)
        # The cookie alone is not enough: the per-page token is required and bound to the name.
        await refused("/term/ws?s=cc-a", good, 403)
        await refused(f"/term/ws?s=cc-b&t={token}", good, 403)
        await refused(f"/term/ws?s=cc-a&t={serve.term_token(KEY, 'cc-a', now=time.time() - 10_000)}", good, 403)
        for bad_name in ("bash", "cc-a;rm"):
            await refused(f"/term/ws?s={bad_name}&t={serve.term_token(KEY, bad_name)}", good, 404)
        ws = await c.ws_connect(ok + "&rows=30&cols=100", headers=good)
        assert (await ws.receive_bytes()) == b"attached cc-a 30x100"
        await ws.send_str("hi")
        assert (await ws.receive_bytes()) == b"got:hi"
        await ws.close()
    _run(_app(tmp_path, tmux_exists=lambda n: n in ("cc-a", "cc-b")), fn)


def test_vendored_scripts_are_served_and_others_are_not(tmp_path):
    async def fn(c):
        assert (await c.get("/static/vendor/xterm.js")).status == 200
        assert (await c.get("/static/vendor/three.module.min.js")).status == 200
        assert (await c.get("/static/vendor/LICENSE-three")).status == 404
        html = await (await c.get("/")).text()
        assert "cdn.jsdelivr" not in html
    _run(_app(tmp_path), fn)


def test_no_page_loads_third_party_script():
    for name in ("universe.html", "universe.js", "terminal.html", "terminal.js"):
        assert "cdn." not in (serve.STATIC_DIR / name).read_text(), name


def test_key_file_is_private_and_stable(tmp_path):
    k1 = serve.load_or_create_key(tmp_path)
    k2 = serve.load_or_create_key(tmp_path)
    assert k1 == k2 and len(k1) >= 32
    assert stat.S_IMODE(os.stat(tmp_path / "key").st_mode) == 0o600
    os.chmod(tmp_path / "key", 0o644)
    serve.load_or_create_key(tmp_path)  # a loosened key file is tightened again
    assert stat.S_IMODE(os.stat(tmp_path / "key").st_mode) == 0o600
    assert stat.S_IMODE(os.stat(tmp_path).st_mode) == 0o700


def test_hostname_parsing():
    assert serve._hostname("athena:8790") == "athena"
    assert serve._hostname("http://100.92.216.81:8790") == "100.92.216.81"
    assert serve._hostname("[::1]:8790") == "::1"
    assert serve._hostname(None) == ""
