"""serve.py: routes, Host and Origin guards, pairing, live state, and the terminal gate."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import stat
import re
import threading
import time

import aiohttp
from aiohttp.test_utils import TestClient, TestServer
from pathlib import Path

from orion.dev_universe import serve

KEY = "k" * 40
# A script, stylesheet or module fetched from another origin (a plain link to GitHub is fine).
REMOTE_LOAD = re.compile(r"""(<script[^>]*\ssrc|<link[^>]*\shref|\bimport\b[^;'"]*|\bimport\s*\()\s*=?\s*['"](https?:)?//""", re.I)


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


def test_a_missing_snapshot_waits_for_the_first_build(tmp_path):
    """A missing file has no last snapshot to hand back. The first reader waits."""
    started = threading.Event()
    release = threading.Event()

    def builder(*, state_dir, window_days):
        started.set()
        assert release.wait(5)
        (state_dir / "snapshot.json").write_text(json.dumps({"n": 1}))

    cache = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=builder)
    got = {}

    def read():
        t0 = time.time()
        got["body"] = cache.get()
        got["elapsed"] = time.time() - t0

    reader = threading.Thread(target=read)
    reader.start()
    assert started.wait(2)
    reader.join(0.2)
    assert reader.is_alive()
    release.set()
    reader.join(5)
    assert not reader.is_alive()
    assert json.loads(got["body"]) == {"n": 1}
    assert got["elapsed"] >= 0.2


def test_an_asked_refresh_waits_for_the_new_snapshot(tmp_path, monkeypatch):
    """An asked refresh still waits. A background rebuild would return the old file."""
    monkeypatch.setattr(serve, "MIN_REFRESH_SECONDS", 0.0)
    started = threading.Event()
    release = threading.Event()
    calls = []

    def builder(*, state_dir, window_days):
        calls.append(1)
        if len(calls) > 1:
            started.set()
            assert release.wait(5)
        (state_dir / "snapshot.json").write_text(json.dumps({"n": len(calls)}))

    cache = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=builder)
    assert json.loads(cache.get()) == {"n": 1}
    got = {}

    def refresh():
        t0 = time.time()
        got["body"] = cache.get(refresh=True, min_age=0.0)
        got["elapsed"] = time.time() - t0

    worker = threading.Thread(target=refresh)
    worker.start()
    assert started.wait(2)
    worker.join(0.2)
    assert worker.is_alive()
    release.set()
    worker.join(5)
    assert not worker.is_alive()
    assert json.loads(got["body"]) == {"n": 2}
    assert got["elapsed"] >= 0.2


def test_a_reader_gets_the_last_snapshot_while_a_rebuild_runs(tmp_path):
    """Hub waits 8 seconds. A rebuild on athena now takes about a minute, and the
    cache used to hold every reader until that rebuild finished."""
    started = threading.Event()
    release = threading.Event()
    calls = []

    def builder(*, state_dir, window_days):
        calls.append(1)
        if len(calls) > 1:
            started.set()
            assert release.wait(5)
        (state_dir / "snapshot.json").write_text(json.dumps({"n": len(calls)}))

    cache = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=builder)
    assert json.loads(cache.get()) == {"n": 1}

    rebuild = threading.Thread(target=lambda: cache.get(refresh=True, min_age=0.0))
    rebuild.start()
    assert started.wait(2)
    got = {}

    def read():
        t0 = time.time()
        got["body"] = cache.get()
        got["parsed"] = cache.parsed()
        got["elapsed"] = time.time() - t0

    reader = threading.Thread(target=read)
    reader.start()
    reader.join(1)
    release.set()
    rebuild.join(5)
    assert not reader.is_alive()
    assert json.loads(got["body"]) == {"n": 1}
    assert got["parsed"] == {"n": 1}
    assert got["elapsed"] < 0.5
    assert json.loads(cache.get()) == {"n": 2}


def test_parsed_pairs_the_bytes_with_the_mtime_of_the_same_file(tmp_path, monkeypatch):
    """A rebuild can replace snapshot.json between the read and the mtime check.
    The sessions table must not keep the old parse under the new mtime."""
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps({"n": 1}))
    cache = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=lambda **_: None)
    real_read = Path.read_bytes
    swapped = {"done": False}

    def read_then_replace(self):
        data = real_read(self)
        if self == path and not swapped["done"]:
            swapped["done"] = True
            path.write_text(json.dumps({"n": 2}))
            os.utime(path, ns=(time.time_ns() + 1_000_000, time.time_ns() + 1_000_000))
        return data

    monkeypatch.setattr(Path, "read_bytes", read_then_replace)
    assert cache.parsed() == {"n": 2}
    assert cache.parsed() == {"n": 2}


def test_parsed_does_not_keep_an_old_dict_when_only_the_mtime_matches(tmp_path):
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps({"n": 1}))
    cache = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=lambda **_: None)
    assert cache.parsed() == {"n": 1}
    stamp = path.stat()
    replacement = tmp_path / "snapshot.next"
    replacement.write_text(json.dumps({"n": 2}))
    replacement.replace(path)
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert path.stat().st_size == stamp.st_size
    assert path.stat().st_mtime_ns == stamp.st_mtime_ns
    assert cache.parsed() == {"n": 2}


def test_read_refuses_bytes_that_do_not_match_the_file_stamp(tmp_path, monkeypatch):
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps({"n": 1}))
    cache = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=lambda **_: None)
    real_read = Path.read_bytes
    n = {"i": 0}

    def always_replace(self):
        data = real_read(self)
        if self == path:
            n["i"] += 1
            path.write_text(json.dumps({"n": n["i"] + 1}))
            os.utime(path, ns=(time.time_ns() + n["i"] * 1_000_000, time.time_ns() + n["i"] * 1_000_000))
        return data

    monkeypatch.setattr(Path, "read_bytes", always_replace)
    try:
        cache.get()
    except OSError as exc:
        assert "snapshot.json" in str(exc)
    else:
        raise AssertionError("unpaired snapshot bytes were served")


def test_a_stale_snapshot_is_rebuilt_in_the_background(tmp_path):
    started = threading.Event()
    release = threading.Event()
    calls = []

    def builder(*, state_dir, window_days):
        calls.append(1)
        if len(calls) > 1:
            started.set()
            assert release.wait(5)
        out = state_dir / "snapshot.json"
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"n": len(calls)}))
        tmp.replace(out)

    cache = serve.SnapshotCache(tmp_path, ttl=0.01, window_days=7, builder=builder)
    assert json.loads(cache.get()) == {"n": 1}
    time.sleep(0.02)
    got = {}

    def read():
        t0 = time.time()
        got["body"] = cache.get()
        got["elapsed"] = time.time() - t0

    reader = threading.Thread(target=read)
    reader.start()
    reader.join(1)
    assert started.wait(2)
    release.set()
    reader.join(1)
    assert not reader.is_alive()
    body = got["body"]
    elapsed = got["elapsed"]
    path = tmp_path / "snapshot.json"
    for _ in range(50):
        if json.loads(path.read_text()) == {"n": 2}:
            break
        time.sleep(0.02)
    assert json.loads(body) == {"n": 1}
    assert elapsed < 0.5
    assert json.loads(path.read_text()) == {"n": 2}
    cache.ttl = 3600
    assert json.loads(cache.get()) == {"n": 2}


def test_two_stale_readers_start_one_background_rebuild(tmp_path):
    started = threading.Event()
    release = threading.Event()
    calls = []

    def builder(*, state_dir, window_days):
        calls.append(1)
        if len(calls) > 1:
            started.set()
            assert release.wait(5)
        out = state_dir / "snapshot.json"
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"n": len(calls)}))
        tmp.replace(out)

    cache = serve.SnapshotCache(tmp_path, ttl=0.01, window_days=7, builder=builder)
    assert json.loads(cache.get()) == {"n": 1}
    time.sleep(0.02)
    readers = [threading.Thread(target=cache.get) for _ in range(2)]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join(1)
        assert not reader.is_alive()
    assert started.wait(2)
    time.sleep(0.05)
    assert len(calls) == 2
    release.set()
    path = tmp_path / "snapshot.json"
    for _ in range(50):
        if json.loads(path.read_text()) == {"n": 2}:
            break
        time.sleep(0.02)
    assert json.loads(path.read_text()) == {"n": 2}


def test_a_failed_background_rebuild_waits_before_trying_again(tmp_path, monkeypatch):
    calls = []

    def builder(*, state_dir, window_days):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("rebuild failed")
        (state_dir / "snapshot.json").write_text(json.dumps({"n": 1}))

    monkeypatch.setattr(serve, "MIN_REFRESH_SECONDS", 0.2)
    cache = serve.SnapshotCache(tmp_path, ttl=0.01, window_days=7, builder=builder)
    assert json.loads(cache.get()) == {"n": 1}
    time.sleep(0.02)
    cache.get()
    for _ in range(50):
        if len(calls) >= 2 and not cache._bg_running:
            break
        time.sleep(0.02)
    assert len(calls) == 2
    cache.get()
    time.sleep(0.05)
    assert len(calls) == 2
    time.sleep(0.25)
    cache.get()
    for _ in range(50):
        if len(calls) >= 3:
            break
        time.sleep(0.02)
    assert len(calls) == 3
    assert json.loads(cache.get()) == {"n": 1}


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


def test_key_file_rotates_without_restart(tmp_path):
    keys = serve.KeyFile(tmp_path)
    k1 = keys.current()
    assert keys.current() == k1  # unchanged file: same key, no rewrite
    (tmp_path / "key").unlink()
    k2 = keys.current()
    assert k2 != k1 and len(k2) >= 32 and (tmp_path / "key").read_text().strip() == k2


def test_key_file_rewrite_in_place_with_same_size_and_mtime_rotates(tmp_path):
    """Every key is 43 characters. A rewrite that keeps the inode, size and mtime must
    still rotate: the contents are what count (Orion r2 on #4192, question 6)."""
    import os
    import secrets

    keys = serve.KeyFile(tmp_path)
    k1 = keys.current()
    path = tmp_path / "key"
    st = path.stat()
    k2 = secrets.token_urlsafe(32)
    assert len(k2) == len(k1)
    with open(path, "r+") as fh:  # same inode
        fh.write(k2 + "\n")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))  # same mtime
    after = path.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (st.st_ino, st.st_size, st.st_mtime_ns)
    assert keys.current() == k2


def test_deleting_the_key_unpairs_browsers_and_closes_open_terminals(tmp_path, monkeypatch):
    """Revoking is real: no restart, an already-attached terminal is cut too."""
    monkeypatch.setattr(serve, "KEY_WATCH_SECONDS", 0.05)
    keys = serve.KeyFile(tmp_path / "state")
    old = keys.current()

    async def held_bridge(name, send, receive, rows, cols):
        await send(b"attached")
        async for _ in receive():
            pass  # keeps the session attached until the websocket closes
        return 0

    snaps = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=lambda **_: None)
    lives = serve.LiveCache(source=lambda: {"status": "ok", "error": None, "sessions": []})
    events = []
    app = serve.make_app(snapshots=snaps, lives=lives, key=keys.current, allowed_hosts={"127.0.0.1"},
                         allowed_origins={ORIGIN}, tmux_exists=lambda n: True, bridge=held_bridge,
                         attach_log=events.append)

    async def fn(c):
        await c.get(f"/pair?key={old}", allow_redirects=False)
        token = serve.term_token(old, "cc-a")
        ws = await c.ws_connect(f"/term/ws?s=cc-a&t={token}", headers={"Origin": ORIGIN})
        assert (await ws.receive_bytes()) == b"attached"
        (tmp_path / "state" / "key").unlink()
        msg = await asyncio.wait_for(ws.receive(), timeout=5)
        assert msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED), msg
        assert ws.close_code == 4001
        assert (await (await c.get("/live.json")).json())["paired"] is False
        assert (await c.get("/term?s=cc-a")).status == 403
        assert keys.current() != old
        for _ in range(100):
            if any(e["event"] == "detach" for e in events):
                break
            await asyncio.sleep(0.02)
    _run(app, fn)
    assert [e.get("reason") for e in events if e["event"] == "detach"] == ["key_rotated"]


def test_no_page_loads_third_party_script_from_any_own_file():
    """Every non-vendored file the server serves, not a fixed list: a new page cannot
    quietly add a CDN script to the origin the terminal shares."""
    own = [n for n in serve.STATIC_FILES if not n.startswith("vendor/")]
    assert "terminal.js" in own and "universe.html" in own
    for name in own + ["terminal.html"]:
        text = (serve.STATIC_DIR / name).read_text()
        assert "cdn." not in text, name
        assert not REMOTE_LOAD.search(text), (name, REMOTE_LOAD.search(text).group(0))


def test_key_watcher_fails_closed_when_the_key_cannot_be_read(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "KEY_WATCH_SECONDS", 0.05)
    calls = {"n": 0}

    def flaky_key():
        calls["n"] += 1
        if calls["n"] > 1:
            raise PermissionError("key unreadable")
        return KEY

    async def held_bridge(name, send, receive, rows, cols):
        await send(b"attached")
        async for _ in receive():
            pass
        return 0

    snaps = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=lambda **_: None)
    lives = serve.LiveCache(source=lambda: {"status": "ok", "error": None, "sessions": []})
    app = serve.make_app(snapshots=snaps, lives=lives, key=flaky_key, allowed_hosts={"127.0.0.1"},
                         allowed_origins={ORIGIN}, tmux_exists=lambda n: True, bridge=held_bridge)

    async def fn(c):
        c.session.cookie_jar.update_cookies({serve.COOKIE: KEY})
        ws = await c.ws_connect(f"/term/ws?s=cc-a&t={serve.term_token(KEY, 'cc-a')}", headers={"Origin": ORIGIN})
        assert (await ws.receive_bytes()) == b"attached"
        await asyncio.wait_for(ws.receive(), timeout=5)
        assert ws.close_code == 4001
    _run(app, fn)


def test_every_attach_and_detach_is_logged_with_the_browser(tmp_path):
    """#4192 Orion Q7: typing from any attached browser lands in the transcript as
    Juniper's, so each attach is recorded: which browser, when, and how many others."""
    events = []

    async def held_bridge(name, send, receive, rows, cols):
        await send(b"attached")
        async for _ in receive():
            pass
        return 0

    snaps = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=lambda **_: None)
    lives = serve.LiveCache(source=lambda: {"status": "ok", "error": None, "sessions": []})
    app = serve.make_app(snapshots=snaps, lives=lives, key=KEY, allowed_hosts={"127.0.0.1"},
                         allowed_origins={ORIGIN}, tmux_exists=lambda n: True, bridge=held_bridge,
                         attach_log=events.append)

    async def fn(c):
        await c.get(f"/pair?key={KEY}", allow_redirects=False)
        url = f"/term/ws?s=cc-a&t={serve.term_token(KEY, 'cc-a')}"
        first = await c.ws_connect(url, headers={"Origin": ORIGIN, "User-Agent": "browser-one"})
        await first.receive_bytes()
        second = await c.ws_connect(url, headers={"Origin": ORIGIN, "User-Agent": "browser-two"})
        await second.receive_bytes()
        await second.close()
        await first.close()
        for _ in range(100):  # the detach line is written after the socket closes
            if sum(e["event"] == "detach" for e in events) == 2:
                break
            await asyncio.sleep(0.02)
    _run(app, fn)
    attaches = [e for e in events if e["event"] == "attach"]
    detaches = [e for e in events if e["event"] == "detach"]
    assert [(e["user_agent"], e["others_attached"], e["tmux"]) for e in attaches] == [
        ("browser-one", 0, "cc-a"), ("browser-two", 1, "cc-a")]
    assert all(e["remote"] == "127.0.0.1" and e["origin"] == ORIGIN for e in attaches)
    assert {e["attach_id"] for e in detaches} == {e["attach_id"] for e in attaches}
    assert all(e["seconds"] >= 0 and e["reason"] == "browser_closed" for e in detaches)


def test_attach_log_file_is_private_and_append_only(tmp_path):
    log = serve.AttachLog(tmp_path)
    log({"event": "attach", "tmux": "cc-a"})
    log({"event": "detach", "tmux": "cc-a"})
    lines = (tmp_path / "attach.jsonl").read_text().splitlines()
    assert [json.loads(x)["event"] for x in lines] == ["attach", "detach"]
    assert stat.S_IMODE(os.stat(tmp_path / "attach.jsonl").st_mode) == 0o600


def test_a_failing_attach_log_does_not_cut_the_terminal(tmp_path):
    def broken(_event):
        raise OSError("disk full")

    snaps = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=lambda **_: None)
    lives = serve.LiveCache(source=lambda: {"status": "ok", "error": None, "sessions": []})

    async def echo_bridge(name, send, receive, rows, cols):
        await send(b"attached")
        return 0

    app = serve.make_app(snapshots=snaps, lives=lives, key=KEY, allowed_hosts={"127.0.0.1"},
                         allowed_origins={ORIGIN}, tmux_exists=lambda n: True, bridge=echo_bridge,
                         attach_log=broken)

    async def fn(c):
        await c.get(f"/pair?key={KEY}", allow_redirects=False)
        ws = await c.ws_connect(f"/term/ws?s=cc-a&t={serve.term_token(KEY, 'cc-a')}", headers={"Origin": ORIGIN})
        assert (await ws.receive_bytes()) == b"attached"
        await ws.close()
    _run(app, fn)


def _ts(peers, me=1):
    return {"Self": {"UserID": me}, "Peer": {str(i): p for i, p in enumerate(peers)}}


def test_tailnet_check_names_peers_of_another_login_or_shared_in():
    """#4192 Orion Q5: the map is unauthenticated on the tailnet, so 'only Juniper's
    devices' must be checked, not assumed from one look at tailscale status."""
    assert serve.tailnet_foreign_peers(lambda: _ts([{"UserID": 1, "HostName": "a"}])) == ("ok", [])
    assert serve.tailnet_foreign_peers(lambda: _ts([])) == ("ok", [])
    got = serve.tailnet_foreign_peers(lambda: _ts([{"UserID": 1, "HostName": "a"}, {"UserID": 2, "HostName": "friend"},
                                                   {"UserID": 1, "HostName": "shared", "ShareeNode": True}]))
    assert got == ("ok", ["friend", "shared"])


def test_tailnet_check_reads_unreadable_as_unknown_not_clean():
    def boom():
        raise FileNotFoundError("tailscale")
    assert serve.tailnet_foreign_peers(boom)[0] == "unknown"
    assert serve.tailnet_foreign_peers(lambda: {"Peer": {}})[0] == "unknown"  # no Self


def test_main_refuses_a_tailnet_bind_with_foreign_or_unknown_peers(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(serve.web, "run_app", lambda *a, **k: started.append(k))
    args = ["--host", "100.64.0.9", "--state-dir", str(tmp_path / "s")]
    monkeypatch.setattr(serve, "_tailscale_status", lambda: _ts([{"UserID": 2, "HostName": "friend"}]))
    assert serve.main(args) == 2 and not started
    monkeypatch.setattr(serve, "_tailscale_status", lambda: (_ for _ in ()).throw(RuntimeError("down")))
    assert serve.main(args) == 2 and not started
    assert serve.main(args + ["--allow-foreign-peers"]) == 0 and len(started) == 1
    monkeypatch.setattr(serve, "_tailscale_status", lambda: _ts([{"UserID": 1, "HostName": "mine"}]))
    assert serve.main(args) == 0 and len(started) == 2
    # Loopback never asks tailscale.
    monkeypatch.setattr(serve, "_tailscale_status", lambda: (_ for _ in ()).throw(AssertionError("asked")))
    assert serve.main(["--host", "127.0.0.1", "--state-dir", str(tmp_path / "s")]) == 0


def test_detach_reason_when_the_tmux_side_ends_first(tmp_path):
    events = []

    async def ends_now(name, send, receive, rows, cols):
        await send(b"attached")
        return 0  # the Claude session exited: tmux closes the client

    snaps = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=lambda **_: None)
    lives = serve.LiveCache(source=lambda: {"status": "ok", "error": None, "sessions": []})
    app = serve.make_app(snapshots=snaps, lives=lives, key=KEY, allowed_hosts={"127.0.0.1"},
                         allowed_origins={ORIGIN}, tmux_exists=lambda n: True, bridge=ends_now,
                         attach_log=events.append)

    async def fn(c):
        await c.get(f"/pair?key={KEY}", allow_redirects=False)
        ws = await c.ws_connect(f"/term/ws?s=cc-a&t={serve.term_token(KEY, 'cc-a')}", headers={"Origin": ORIGIN})
        await ws.receive_bytes()
        await ws.receive()  # the server's close
        for _ in range(100):
            if any(e["event"] == "detach" for e in events):
                break
            await asyncio.sleep(0.02)
    _run(app, fn)
    assert [e.get("reason") for e in events if e["event"] == "detach"] == ["session_ended"]


def test_main_refuses_any_address_the_tailnet_check_cannot_cover(tmp_path, monkeypatch):
    """#4192 review: 0.0.0.0 or a LAN address would serve the map to the LAN, which the
    tailnet peer check never sees."""
    started = []
    monkeypatch.setattr(serve.web, "run_app", lambda *a, **k: started.append(k))
    monkeypatch.setattr(serve, "_tailscale_status", lambda: _ts([{"UserID": 1, "HostName": "mine"}]))
    for host in ("0.0.0.0", "::", "192.168.1.20", "athena"):
        assert serve.main(["--host", host, "--state-dir", str(tmp_path / "s")]) == 2, host
    assert not started
    assert serve.main(["--host", "fd7a:115c:a1e0::9", "--state-dir", str(tmp_path / "s")]) == 0
    assert serve.main(["--host", "0.0.0.0", "--allow-foreign-peers", "--state-dir", str(tmp_path / "s")]) == 0


def test_detach_is_logged_with_a_reason_when_the_bridge_fails(tmp_path):
    events = []

    async def broken_bridge(name, send, receive, rows, cols):
        raise OSError("out of ptys")

    snaps = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7, builder=lambda **_: None)
    lives = serve.LiveCache(source=lambda: {"status": "ok", "error": None, "sessions": []})
    app = serve.make_app(snapshots=snaps, lives=lives, key=KEY, allowed_hosts={"127.0.0.1"},
                         allowed_origins={ORIGIN}, tmux_exists=lambda n: True, bridge=broken_bridge,
                         attach_log=events.append)

    async def fn(c):
        await c.get(f"/pair?key={KEY}", allow_redirects=False)
        ws = await c.ws_connect(f"/term/ws?s=cc-a&t={serve.term_token(KEY, 'cc-a')}", headers={"Origin": ORIGIN})
        await ws.receive()
        for _ in range(100):
            if any(e["event"] == "detach" for e in events):
                break
            await asyncio.sleep(0.02)
    _run(app, fn)
    assert [e.get("reason") for e in events if e["event"] == "detach"] == ["bridge_error"]



# ----- the control plane reads (Patch 2 + 3) -------------------------------------------------

def _control_upstream(seen: list):
    """A fake control plane that records every request it gets."""
    from aiohttp import web as _web

    async def any_route(request):
        seen.append((request.method, request.path, dict(request.query), request.headers.get("Accept")))
        if request.method != "GET":
            return _web.json_response({"error": "a POST reached the control plane"}, status=418)
        return _web.json_response({"path": request.path, "query": dict(request.query)})

    app = _web.Application()
    app.router.add_route("*", "/{tail:.*}", any_route)
    return app


def _with_upstream(tmp_path, fn, *, control_url=None, paired=True):
    seen: list = []

    async def go():
        upstream = TestServer(_control_upstream(seen), host="127.0.0.1", port=0)
        await upstream.start_server()
        snaps = serve.SnapshotCache(tmp_path, ttl=3600, window_days=7,
                                    builder=lambda **_: (tmp_path / "snapshot.json").write_text("{}"))
        app = serve.make_app(snapshots=snaps, lives=serve.LiveCache(source=lambda: {"status": "ok", "sessions": []}),
                             key=KEY, allowed_hosts={"127.0.0.1", "localhost"}, allowed_origins={ORIGIN},
                             control_url=control_url or f"http://127.0.0.1:{upstream.port}")
        client = TestClient(TestServer(app, host="127.0.0.1", port=PORT))
        await client.start_server()
        try:
            if paired:
                await client.get(f"/pair?key={KEY}", allow_redirects=False)
            return await fn(client)
        finally:
            await client.close()
            await upstream.close()
    asyncio.run(go())
    return seen


def test_the_three_control_plane_reads_are_proxied(tmp_path):
    async def fn(c):
        r = await c.get("/control/tangents?status=open&junk=1")
        assert r.status == 200 and await r.json() == {"path": "/tangents", "query": {"status": "open"}}
        assert (await (await c.get("/control/digest?since=12")).json()) == {"path": "/digest", "query": {"since": "12"}}
        assert (await (await c.get("/control/events?since=3")).json()) == {"path": "/events", "query": {"since": "3"}}
    seen = _with_upstream(tmp_path, fn)
    assert [s[:3] for s in seen] == [("GET", "/tangents", {"status": "open"}), ("GET", "/digest", {"since": "12"}),
                                     ("GET", "/events", {"since": "3"})]
    assert all(s[3] == "application/json" for s in seen)  # never the SSE stream


def test_control_plane_reads_need_the_pairing_cookie(tmp_path):
    async def fn(c):
        for path in serve.CONTROL_READS:
            r = await c.get(path + "?since=0")
            assert r.status == 401, path
            assert "not paired" in (await r.json())["error"]
        c.session.cookie_jar.update_cookies({serve.COOKIE: "wrong" * 8})
        assert (await c.get("/control/digest")).status == 401
    assert _with_upstream(tmp_path, fn, paired=False) == []  # nothing reached the control plane


def test_no_control_plane_post_goes_through_the_map(tmp_path):
    async def fn(c):
        for path in ("/control/tangents/t-aaaaaa/resolve", "/control/handoffs", "/control/handoffs/stop",
                     "/control/events", "/control/sessions", "/control/prime/start", "/control/tangents"):
            r = await c.post(path, json={"command_id": "x" * 10, "actor": "juniper", "authority_class": "execute"})
            assert r.status in (404, 405), (path, r.status)
    assert _with_upstream(tmp_path, fn) == []  # the fake control plane saw nothing at all


def test_the_map_has_no_route_that_forwards_a_post_to_the_control_plane(tmp_path):
    app = _app(tmp_path)
    posts = sorted(r.resource.canonical for r in app.router.routes() if r.method not in ("GET", "HEAD"))
    assert posts == ["/resume"]  # the one POST the map has starts a resume, never a control-plane call
    control = {r.resource.canonical for r in app.router.routes() if r.resource.canonical.startswith("/control")}
    assert control == set(serve.CONTROL_READS) == {"/control/tangents", "/control/digest", "/control/events"}


def test_a_down_control_plane_answers_503_with_a_reason(tmp_path):
    dead = f"http://127.0.0.1:{_free_port()}"

    async def fn(c):
        r = await c.get("/control/digest")
        body = await r.json()
        assert r.status == 503 and "not answering" in body["error"] and body["reason"]
    _with_upstream(tmp_path, fn, control_url=dead)
